"""Bi-encoder retriever v2: any Hugging Face encoder, listwise LTR loss, BM25 + dense hard negatives.

    python biencoder.py train   --run runs/bi_contriever_syn --model facebook/contriever-msmarco         --synthetic llm/synthetic_val.jsonl llm/synthetic_nontrain.jsonl      # + GPT-4o mini synthetic pairs
    python biencoder.py predict --run runs/bi_contriever_syn                  # -> outputs/top100_{train,val,test}.npz

Starting checkpoint: facebook/contriever-msmarco (bert-base-uncased -> contrastive pretraining on Wikipedia + CCNet
-> MS MARCO fine-tuning; see MODELS.md for the sources).

Differences from ../baseline_fine-tuning/train_ltr.py
- the base encoder, pooling and text prefixes are arguments;
- hard negatives come from the union of the BM25 and baseline bi-encoder top-N lists;
- the query can be the average of the five review vectors ("mean") or one encoding of the
  concatenated reviews ("concat");
- --all_train trains on all 20,000 instances for the test submission (validation numbers are then not
  meaningful and the last epoch is kept).
Loss: softmax cross-entropy of the gold over [gold, hard negatives, in-batch products] (listwise), tau = 0.05.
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
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
sys.path.insert(0, str(ROOT.parent / "baseline_dense_retrieval"))
from common import DEFAULT_DATA_DIR, SEED, load_data, retrieval_metrics, set_seed, split_train_val, write_submission  # noqa: E402
from dense import DEVICE, BertEncoder, doc_text, review_texts, search  # noqa: E402

NEG_RUNS = {
    "bm25": ROOT.parent / "baseline_BM25" / "outputs" / "bm25_top100_train.npz",
    "ltr": ROOT.parent / "baseline_fine-tuning" / "runs" / "listwise_bm25neg" / "outputs" / "ltr_top100_train.npz",
}


BM25_CFG = ROOT.parent / "baseline_BM25" / "results" / "bm25_best_config.json"


def load_rows(path, query_ids):
    z = np.load(path)
    pos = {q: i for i, q in enumerate(z["query_ids"])}
    return z["row_idx"][np.array([pos[q] for q in query_ids])]


def bm25_top(catalog, instances, k):
    """BM25 (tuned baseline config) top-k catalog rows for arbitrary instances."""
    from bm25 import BM25Retriever
    from common import Tokenizer

    cfg = json.loads(BM25_CFG.read_text(encoding="utf-8"))
    r = BM25Retriever(catalog, Tokenizer(stem=cfg["stem"], remove_stopwords=cfg["stopwords"]))
    r.build(cfg["fields"], cfg["k1"], cfg["b"])
    idx, _ = r.search(r.encode_queries(instances, cfg["query"]), k=k)
    return idx


def load_synthetic(paths):
    """LLM-generated reviews (llm_augment.py) as extra training instances: query_id SYN_<item_id>."""
    out = []
    for p in paths:
        with open(ROOT / p, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if x["reviews"]:
                    out.append({"query_id": "SYN_" + x["item_id"], "item_id": x["item_id"],
                                "reviews": [{"text": t} for t in x["reviews"]]})
    return out


class Texts:
    def __init__(self, catalog, a):
        self.a = a
        self.docs = [a.d_prefix + doc_text(it) for it in catalog]

    def reviews(self, inst):
        return [self.a.q_prefix + t for t in review_texts(inst)]

    def concat(self, inst):
        return self.a.q_prefix + " | ".join(review_texts(inst))


def embed_queries(enc, texts: Texts, instances, a, grad=False):
    """(n, dim) L2-normalized query vectors; with grad=True runs in training mode (one batch)."""
    if a.query_mode == "concat":
        strs = [texts.concat(q) for q in instances]
        if grad:
            return F.normalize(enc(enc.tokenize(strs, a.q_max_len).to(DEVICE)).float(), dim=-1)
        return enc.encode(strs, a.q_max_len, 128).float()
    strs = [t for q in instances for t in texts.reviews(q)]
    lens = torch.tensor([len(q["reviews"]) for q in instances], device=DEVICE)
    if grad:
        E = F.normalize(enc(enc.tokenize(strs, a.r_max_len).to(DEVICE)).float(), dim=-1)
    else:
        E = enc.encode(strs, a.r_max_len, 512).float()
    owner = torch.repeat_interleave(torch.arange(len(instances), device=DEVICE), lens)
    Q = torch.zeros(len(instances), E.shape[1], device=DEVICE).index_add_(0, owner, E) / lens[:, None]
    return F.normalize(Q, dim=-1)


class Run:
    def __init__(self, a):
        set_seed()
        self.a = a
        self.catalog, self.train, self.test = load_data(a.data_dir)
        self.id2row = {it["item_id"]: i for i, it in enumerate(self.catalog)}
        self.fit_idx, val_idx = split_train_val(len(self.train), 2000, SEED)
        if a.all_train:
            self.fit_idx = np.arange(len(self.train))
        self.val = [self.train[i] for i in val_idx]
        self.val_gold = np.array([self.id2row[q["item_id"]] for q in self.val])
        self.texts = Texts(self.catalog, a)
        self.out = ROOT / a.run
        self.out.mkdir(parents=True, exist_ok=True)

    def evaluate(self, enc):
        D = enc.encode(self.texts.docs, self.a.d_max_len, 256)
        Q = embed_queries(enc, self.texts, self.val, self.a).half()
        idx, score = search(Q, D, k=100)
        return retrieval_metrics(idx, self.val_gold), D, idx, score

    def fit(self):
        a = self.a
        fit = [self.train[i] for i in self.fit_idx]
        fit_q = [q["query_id"] for q in fit]
        golds = np.array([self.id2row[q["item_id"]] for q in fit])
        lists = [load_rows(p, fit_q)[:, : a.neg_pool] for p in NEG_RUNS.values()]
        pools = []
        for i, g in enumerate(golds):
            u = np.unique(np.concatenate([L[i] for L in lists]))
            pools.append(u[u != g])
        if a.synthetic:  # extra (synthetic reviews, product) pairs; hard negatives from BM25 only
            syn = load_synthetic(a.synthetic)
            syn_gold = np.array([self.id2row[q["item_id"]] for q in syn])
            for row, g in zip(bm25_top(self.catalog, syn, a.neg_pool), syn_gold):
                pools.append(row[row != g])
            fit, golds = fit + syn, np.concatenate([golds, syn_gold])
            print(f"training pairs: {len(fit) - len(syn)} real + {len(syn)} synthetic", flush=True)

        enc = BertEncoder(a.model, a.pooling).to(DEVICE)
        if a.grad_ckpt:
            if enc.model.supports_gradient_checkpointing:
                enc.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:  # e.g. MPNet: wrap each encoder layer by hand
                from functools import partial
                from torch.utils.checkpoint import checkpoint
                for layer in enc.model.encoder.layer:
                    layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)
        torch.cuda.set_per_process_memory_fraction(0.92)
        groups = [{"params": list(enc.parameters()), "lr": a.lr}]
        if a.cat_weight > 0:  # multi-task: leaf category of the reviews and of the product; fit labels only
            cats = {c: k for k, c in enumerate(sorted({t["category_path"] for t in self.train}))}
            row_cat = np.full(len(self.catalog), -100)
            for t in (self.train[i] for i in self.fit_idx):
                row_cat[self.id2row[t["item_id"]]] = cats[t["category_path"]]
            inst_cat = np.array([cats[x["category_path"]] if "category_path" in x else -100 for x in fit])
            heads = torch.nn.ModuleList([torch.nn.Linear(enc.dim, len(cats)) for _ in range(2)]).to(DEVICE)
            groups.append({"params": list(heads.parameters()), "lr": 1e-3})
        opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01)
        steps_per_epoch = len(fit) // a.batch_size
        total = steps_per_epoch * a.epochs if a.max_steps <= 0 else a.max_steps
        from transformers import get_linear_schedule_with_warmup

        sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
        rng = np.random.default_rng(SEED)
        gen = torch.Generator().manual_seed(SEED)
        H, B = a.hard_negs, a.batch_size
        log_f = open(self.out / "train_log.jsonl", "a", encoding="utf-8")
        hist, best, step_total = [], -1.0, 0
        if not a.all_train and a.eval_epoch0:
            m0, *_ = self.evaluate(enc)
            print("epoch 0", m0, flush=True)
            hist.append({"epoch": 0, **m0})
        for epoch in range(1, a.epochs + 1):
            enc.train()
            perm = torch.randperm(len(fit), generator=gen).numpy()
            t0, run_loss = time.time(), 0.0
            for step in range(steps_per_epoch):
                b = perm[step * B : (step + 1) * B]
                doc_rows = []
                for i in b:
                    doc_rows.append(golds[i])
                    doc_rows.extend(rng.choice(pools[i], size=H, replace=False))
                doc_rows = np.asarray(doc_rows)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    q = embed_queries(enc, self.texts, [fit[i] for i in b], a, grad=True)
                    d = enc(enc.tokenize([self.texts.docs[r] for r in doc_rows], a.d_max_len).to(DEVICE))
                d = F.normalize(d.float(), dim=-1)
                scores = q @ d.T / a.tau
                pos_col = torch.arange(len(b), device=DEVICE) * (1 + H)
                doc_t = torch.as_tensor(doc_rows, device=DEVICE)
                gold_t = torch.as_tensor(golds[b], device=DEVICE)
                invalid = doc_t[None, :] == gold_t[:, None]
                invalid[torch.arange(len(b), device=DEVICE), pos_col] = False
                loss = F.cross_entropy(scores.masked_fill(invalid, -1e4), pos_col)
                if a.cat_weight > 0:
                    cat_loss = 0.0
                    for head, vec, y in ((heads[0], q, inst_cat[b]), (heads[1], d, row_cat[doc_rows])):
                        y = torch.as_tensor(y, device=DEVICE)
                        if (y >= 0).any():
                            cat_loss = cat_loss + F.cross_entropy(head(20 * vec.float()), y)
                    loss = loss + a.cat_weight * cat_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                run_loss += loss.item()
                step_total += 1
                if (step + 1) % a.log_every == 0:
                    rec = {"epoch": epoch, "step": step + 1, "loss": run_loss / a.log_every,
                           "sec_per_step": (time.time() - t0) / (step + 1)}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss {rec['loss']:.4f} "
                          f"({rec['sec_per_step']:.2f}s/step)", flush=True)
                    run_loss = 0.0
                if 0 < a.max_steps <= step_total:
                    break
            if a.all_train:  # no clean validation: keep the last epoch
                enc.model.save_pretrained(self.out / "checkpoint")
                enc.tokenizer.save_pretrained(self.out / "checkpoint")
                print(f"epoch {epoch} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
            else:
                m, *_ = self.evaluate(enc)
                hist.append({"epoch": epoch, **m})
                print(f"epoch {epoch} val {m} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                if m["R@10"] > best:
                    best = m["R@10"]
                    enc.model.save_pretrained(self.out / "checkpoint")
                    enc.tokenizer.save_pretrained(self.out / "checkpoint")
            if 0 < a.max_steps <= step_total:
                break
        log_f.close()
        with open(self.out / "history.json", "w", encoding="utf-8") as f:
            json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "history": hist}, f, indent=2)

    def predict(self):
        a = self.a
        enc = BertEncoder(str(self.out / "checkpoint"), a.pooling).to(DEVICE)
        m, D, idx_val, sc_val = self.evaluate(enc)
        print("val", m, "(not a clean estimate with --all_train)" if a.all_train else "")
        out = self.out / "outputs"
        out.mkdir(exist_ok=True)
        np.savez_compressed(out / "top100_val.npz", query_ids=np.array([q["query_id"] for q in self.val]),
                            row_idx=idx_val, score=sc_val)
        for name, insts in (("train", self.train), ("test", self.test)):
            idx, sc = search(embed_queries(enc, self.texts, insts, a).half(), D, k=100)
            qids = [q["query_id"] for q in insts]
            np.savez_compressed(out / f"top100_{name}.npz", query_ids=np.array(qids), row_idx=idx, score=sc)
        catalog_ids = np.array([it["item_id"] for it in self.catalog])
        write_submission(out / "submission.csv", qids, catalog_ids[idx[:, :10]], set(catalog_ids))
        with open(self.out / "final_report.json", "w", encoding="utf-8") as f:
            json.dump({"val_pool50k": m, "all_train": a.all_train}, f, indent=2)
        print("wrote", (out / "submission.csv").relative_to(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["train", "predict"])
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="facebook/contriever-msmarco")
    p.add_argument("--pooling", default="mean", choices=["mean", "cls"])
    p.add_argument("--q_prefix", default="")
    p.add_argument("--d_prefix", default="")
    p.add_argument("--query_mode", default="mean", choices=["mean", "concat"])
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--all_train", action="store_true")
    p.add_argument("--synthetic", nargs="*", default=[], help="llm/synthetic_*.jsonl files to add as training pairs")
    p.add_argument("--cat_weight", type=float, default=0.0, help="weight of the category classification loss")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--hard_negs", type=int, default=3)
    p.add_argument("--neg_pool", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--r_max_len", type=int, default=128)
    p.add_argument("--q_max_len", type=int, default=512, help="concat query length")
    p.add_argument("--d_max_len", type=int, default=256)
    p.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval_epoch0", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=0)
    a = p.parse_args()
    run = Run(a)
    run.fit() if a.stage == "train" else run.predict()


if __name__ == "__main__":
    main()
