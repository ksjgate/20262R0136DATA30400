"""Fine-tuning BERT as a bi-encoder with learning-to-rank losses.

    python train_ltr.py train     # fine-tune on the 18k training split, keep the epoch with best val R@10
    python train_ltr.py predict   # best checkpoint -> Kaggle CSV and top-100 candidates

Ranking list per training query (five reviews of one instance):
    [gold product] + H hard negatives sampled from the BM25 top-50 (gold removed)
                   + every other product in the batch (in-batch negatives)
Losses (--loss):
    listwise  : softmax cross-entropy over the whole list (ListNet top-1 / InfoNCE), default
    pairwise  : RankNet, -log sigmoid(s_pos - s_neg) averaged over all negatives
    pointwise : binary cross-entropy, positive and negative terms averaged separately
Scores are cosine similarities divided by a temperature tau.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_dense_retrieval"))
from dense import DEVICE, BertEncoder, doc_text, encode_instances, review_texts, search  # noqa: E402
from common import DEFAULT_DATA_DIR, SEED, load_data, retrieval_metrics, set_seed, split_train_val, write_submission  # noqa: E402

BM25_TRAIN = ROOT.parent / "baseline_BM25" / "outputs" / "bm25_top100_train.npz"


def ltr_loss(scores, pos_col, kind, invalid, bias=None):
    """scores (B, L); pos_col (B,) column of each query's gold; invalid (B, L) columns to ignore."""
    if kind == "listwise":
        return F.cross_entropy(scores.masked_fill(invalid, -1e4), pos_col)
    rows = torch.arange(scores.shape[0], device=scores.device)
    neg = ~invalid
    neg[rows, pos_col] = False
    pos = scores[rows, pos_col]
    if kind == "pairwise":
        loss = F.softplus(scores - pos[:, None])  # = -log sigmoid(s_pos - s_neg)
        return (loss * neg).sum() / neg.sum()
    if kind == "pointwise":
        logits = scores + bias
        pos_loss = F.softplus(-logits[rows, pos_col]).mean()
        neg_loss = (F.softplus(logits) * neg).sum() / neg.sum()
        return 0.5 * (pos_loss + neg_loss)
    raise ValueError(kind)


class Run:
    def __init__(self, args):
        set_seed()
        self.args = args
        self.catalog, self.train, self.test = load_data(args.data_dir)
        self.train_idx, val_idx = split_train_val(len(self.train), args.n_val, SEED)
        self.val = [self.train[i] for i in val_idx]
        self.id2row = {it["item_id"]: i for i, it in enumerate(self.catalog)}
        self.val_gold = np.array([self.id2row[q["item_id"]] for q in self.val])
        self.doc_texts = [doc_text(it) for it in self.catalog]
        self.out_dir = ROOT / args.run_name
        self.ckpt_dir = self.out_dir / "checkpoint"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(self, enc):
        D = enc.encode(self.doc_texts, self.args.d_max_len, 256)
        Q = encode_instances(enc, self.val, "mean", self.args.q_max_len)
        idx, score = search(Q, D, k=100)
        return retrieval_metrics(idx, self.val_gold), D, idx, score

    # ------------------------------------------------------------------ train
    def fit(self):
        a = self.args
        z = np.load(BM25_TRAIN)
        qid2row = {q: i for i, q in enumerate(z["query_ids"])}
        queries, golds, negs = [], [], []
        for i in self.train_idx:
            t = self.train[i]
            g = self.id2row[t["item_id"]]
            cand = z["row_idx"][qid2row[t["query_id"]]][: a.neg_pool]
            queries.append(review_texts(t))
            golds.append(g)
            negs.append(cand[cand != g])
        golds = np.array(golds)

        enc = BertEncoder(a.model, "mean").to(DEVICE)
        if a.grad_ckpt:  # recompute activations in backward: ~3x less memory, ~30% slower
            enc.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # fail fast with an OOM error instead of silently spilling into (very slow) shared system memory
        torch.cuda.set_per_process_memory_fraction(0.9)
        bias = torch.nn.Parameter(torch.zeros((), device=DEVICE)) if a.loss == "pointwise" else None
        params = list(enc.parameters()) + ([bias] if bias is not None else [])
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
        steps_per_epoch = len(queries) // a.batch_size
        total = steps_per_epoch * a.epochs if a.max_steps <= 0 else a.max_steps
        from transformers import get_linear_schedule_with_warmup

        sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
        rng = np.random.default_rng(SEED)
        gen = torch.Generator().manual_seed(SEED)
        H, B = a.hard_negs, a.batch_size
        log_f = open(self.out_dir / "train_log.jsonl", "w", encoding="utf-8")
        history, best_r10, step_total = [], -1.0, 0

        m0, *_ = self.evaluate(enc)
        print("epoch 0 (pretrained)", m0, flush=True)
        history.append({"epoch": 0, **m0})

        for epoch in range(1, a.epochs + 1):
            enc.train()
            perm = torch.randperm(len(queries), generator=gen).numpy()
            t0, run_loss = time.time(), 0.0
            for step in range(steps_per_epoch):
                b = perm[step * B : (step + 1) * B]
                doc_rows = []
                for i in b:
                    doc_rows.append(golds[i])
                    if H:
                        doc_rows.extend(rng.choice(negs[i], size=H, replace=False))
                doc_rows = np.asarray(doc_rows)
                rev = [txt for i in b for txt in queries[i]]
                lens = torch.tensor([len(queries[i]) for i in b], device=DEVICE)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r_emb = enc(enc.tokenize(rev, a.q_max_len).to(DEVICE))
                    d_emb = enc(enc.tokenize([self.doc_texts[r] for r in doc_rows], a.d_max_len).to(DEVICE))
                # same query construction as inference: normalize reviews, average, normalize
                r_emb = F.normalize(r_emb.float(), dim=-1)
                owner = torch.repeat_interleave(torch.arange(len(b), device=DEVICE), lens)
                q = torch.zeros(len(b), r_emb.shape[1], device=DEVICE).index_add_(0, owner, r_emb) / lens[:, None]
                q = F.normalize(q, dim=-1)
                d = F.normalize(d_emb.float(), dim=-1)
                scores = q @ d.T / a.tau
                pos_col = torch.arange(len(b), device=DEVICE) * (1 + H)
                doc_t = torch.as_tensor(doc_rows, device=DEVICE)
                gold_t = torch.as_tensor(golds[b], device=DEVICE)
                invalid = doc_t[None, :] == gold_t[:, None]  # own gold appearing again elsewhere
                invalid[torch.arange(len(b), device=DEVICE), pos_col] = False
                loss = ltr_loss(scores, pos_col, a.loss, invalid, bias)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                run_loss += loss.item()
                step_total += 1
                if (step + 1) % a.log_every == 0:
                    rec = {"epoch": epoch, "step": step + 1, "loss": run_loss / a.log_every, "lr": sched.get_last_lr()[0],
                           "sec_per_step": (time.time() - t0) / (step + 1)}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss {rec['loss']:.4f} "
                          f"({rec['sec_per_step']:.2f}s/step)", flush=True)
                    run_loss = 0.0
                if 0 < a.max_steps <= step_total:
                    break
            m, *_ = self.evaluate(enc)
            history.append({"epoch": epoch, **m})
            print(f"epoch {epoch} val {m}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if m["R@10"] > best_r10:
                best_r10 = m["R@10"]
                enc.model.save_pretrained(self.ckpt_dir)
                enc.tokenizer.save_pretrained(self.ckpt_dir)
            if 0 < a.max_steps <= step_total:
                break
        log_f.close()
        with open(self.out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "history": history}, f, indent=2)
        print("best val R@10", best_r10, "checkpoint", self.ckpt_dir.relative_to(ROOT))

    # ------------------------------------------------------------------ predict
    def predict(self):
        a = self.args
        enc = BertEncoder(str(self.ckpt_dir), "mean").to(DEVICE)
        m, D, idx_val, sc_val = self.evaluate(enc)
        print("val", m)
        out = self.out_dir / "outputs"
        out.mkdir(exist_ok=True)
        np.savez_compressed(out / "ltr_top100_val.npz", query_ids=np.array([q["query_id"] for q in self.val]),
                            row_idx=idx_val, score=sc_val)
        # all 20k training instances (fitting + validation split): hard negatives for the reranker
        idx_tr, sc_tr = search(encode_instances(enc, self.train, "mean", a.q_max_len), D, k=100)
        np.savez_compressed(out / "ltr_top100_train.npz", query_ids=np.array([q["query_id"] for q in self.train]),
                            row_idx=idx_tr, score=sc_tr)
        idx, score = search(encode_instances(enc, self.test, "mean", a.q_max_len), D, k=100)
        qids = [q["query_id"] for q in self.test]
        np.savez_compressed(out / "ltr_top100_test.npz", query_ids=np.array(qids), row_idx=idx, score=score)
        catalog_ids = np.array([it["item_id"] for it in self.catalog])
        write_submission(out / "ltr_submission.csv", qids, catalog_ids[idx[:, :10]], set(catalog_ids))
        with open(self.out_dir / "final_report.json", "w", encoding="utf-8") as f:
            json.dump({"val_pool50k": m}, f, indent=2)
        print("wrote", (out / "ltr_submission.csv").relative_to(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["train", "predict"])
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--run_name", default="runs/listwise_bm25neg", help="output folder under baseline_fine-tuning/")
    p.add_argument("--model", default="bert-base-uncased")
    p.add_argument("--loss", choices=["listwise", "pairwise", "pointwise"], default="listwise")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--hard_negs", type=int, default=3, help="BM25 hard negatives per query (0 = in-batch only)")
    p.add_argument("--neg_pool", type=int, default=50, help="sample hard negatives from the BM25 top-N")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--q_max_len", type=int, default=128)
    p.add_argument("--d_max_len", type=int, default=256)
    p.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=0, help="debug: stop after this many steps")
    args = p.parse_args()
    run = Run(args)
    run.fit() if args.stage == "train" else run.predict()


if __name__ == "__main__":
    main()
