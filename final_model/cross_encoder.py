"""Cross-encoder reranker trained with a listwise learning-to-rank loss.

    python cross_encoder.py train --run runs/ce_deberta --model microsoft/deberta-v3-large         --p_max 254 --r_max 64 --q_max 250 --lr 1e-5 --epochs 1     # fit on the 18k fitting split
    (scoring of the final candidates: ce_fill.py v1)

Training writes <resume_dir>/<run name> every --save_every steps; rerunning the same command continues from there.

Input sequence (one per query-product pair):
    [CLS] review_1 [SEP] review_2 [SEP] ... review_5 [SEP] product text [SEP]
Each review is cut to --r_max tokens, the five reviews together to --q_max, the product text to --p_max.
The product text is title. store. features. description (cleaned).

Training list per query: the gold product + (G-1) negatives sampled each epoch from the union of the BM25 and
fine-tuned bi-encoder top-50 for that query (gold removed). Loss: softmax cross-entropy of the gold over the
list (ListNet top-1). Gradients are accumulated over --queries_per_step lists.

Reranking: the top --k candidates of a first-stage run are scored; candidates below k keep their first-stage
order underneath, so Recall@100 of the first stage is preserved.
"""
import argparse
import json
import os
import pickle
import shutil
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
from dense import doc_text, review_texts  # noqa: E402

NEG_RUNS = {
    "bm25": ROOT.parent / "baseline_BM25" / "outputs" / "bm25_top100_train.npz",
    "ltr": ROOT.parent / "baseline_fine-tuning" / "runs" / "listwise_bm25neg" / "outputs" / "ltr_top100_train.npz",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_rows(path, query_ids):
    z = np.load(path)
    pos = {q: i for i, q in enumerate(z["query_ids"])}
    return z["row_idx"][np.array([pos[q] for q in query_ids])]


class PairBuilder:
    """Token ids of every product and review (no special tokens), cached on disk per tokenizer/limits."""

    def __init__(self, tokenizer, catalog, instances, cache: Path, p_max: int, r_max: int):
        self.cls, self.sep, self.pad = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id
        # BERT-style encoders get segment ids: 0 for the query reviews, 1 from the product text on
        self.segments = "token_type_ids" in tokenizer.model_input_names
        if cache.exists():
            with open(cache, "rb") as f:
                self.prod, self.rev = pickle.load(f)
            return
        t = time.time()

        def ids(texts, max_len):
            out = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            return [np.asarray(x, np.int32) for x in out]

        self.prod = ids([doc_text(it) for it in catalog], p_max)
        flat = ids([t for inst in instances for t in review_texts(inst)], r_max)
        self.rev, s = {}, 0
        for inst in instances:
            n = len(inst["reviews"])
            self.rev[inst["query_id"]] = flat[s : s + n]
            s += n
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump((self.prod, self.rev), f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"tokenized products and reviews ({time.time() - t:.0f}s)", flush=True)

    def add_instances(self, tokenizer, instances, r_max):
        """Tokenize reviews of extra instances (e.g. synthetic ones); not cached."""
        new = [inst for inst in instances if inst["query_id"] not in self.rev]
        flat = tokenizer([t for inst in new for t in review_texts(inst)], add_special_tokens=False,
                         truncation=True, max_length=r_max)["input_ids"]
        s = 0
        for inst in new:
            n = len(inst["reviews"])
            self.rev[inst["query_id"]] = [np.asarray(x, np.int32) for x in flat[s : s + n]]
            s += n

    def query_part(self, qid, q_max):
        parts, budget = [np.array([self.cls], np.int32)], q_max
        for r in self.rev[qid]:
            if budget <= 0:
                break
            r = r[:budget]
            parts += [r, np.array([self.sep], np.int32)]
            budget -= len(r)
        return np.concatenate(parts)

    def pair(self, qpart, row):
        s = np.concatenate([qpart, self.prod[row], np.array([self.sep], np.int32)])
        if self.segments:  # the first product token is stored as -(id + 1); collate() turns it back and starts segment 1
            s[len(qpart)] = -s[len(qpart)] - 1
        return s

    def collate(self, seqs):
        L = max(len(s) for s in seqs)
        ids = np.full((len(seqs), L), self.pad, np.int64)
        mask = np.zeros((len(seqs), L), np.int64)
        tt = np.zeros((len(seqs), L), np.int64)
        for i, s in enumerate(seqs):
            neg = s < 0
            ids[i, : len(s)] = np.where(neg, -s - 1, s)
            mask[i, : len(s)] = 1
            if neg.any():
                tt[i, neg.argmax() : len(s)] = 1
        out = (torch.from_numpy(ids).to(DEVICE), torch.from_numpy(mask).to(DEVICE))
        return out + (torch.from_numpy(tt).to(DEVICE),) if self.segments else out


def load_model(name_or_path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path)
    # fp32 master weights: some hub checkpoints (DeBERTa-v3) are stored in fp16, and AdamW on fp16 weights gives NaN
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1, dtype=torch.float32)
    return tok, model.to(DEVICE)


def limits(model, own=False):
    """Token limits (p_max, r_max, q_max, own_max). 512-position encoders (BERT) get shorter parts so that
    [CLS] query [SEP] product [SEP] (+ 2 product reviews) fits in 512 tokens; long-context encoders keep longer limits."""
    if model.config.max_position_embeddings > 514:  # RoBERTa: 514 positions = 512 tokens + 2 offset
        return 320, 128, 448, 96
    return (192, 64, 192, 56) if own else (254, 64, 250, 0)


def logits(model, ids, mask, token_type_ids=None):
    kw = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
    with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
        return model(input_ids=ids, attention_mask=mask, **kw).logits.squeeze(-1).float()


@torch.no_grad()
def score_candidates(model, pb, query_ids, cands, q_max, batch_size=64):
    """cands (n, k) catalog rows -> scores (n, k). Pairs are length-sorted to limit padding."""
    model.eval()
    n, k = cands.shape
    qparts = {q: pb.query_part(q, q_max) for q in query_ids}
    lens = np.array([[len(qparts[q]) + len(pb.prod[r]) for r in cands[i]] for i, q in enumerate(query_ids)]).ravel()
    order = np.argsort(-lens, kind="stable")
    out = np.empty(n * k, np.float32)
    t = time.time()
    for s in range(0, len(order), batch_size):
        flat = order[s : s + batch_size]
        seqs = [pb.pair(qparts[query_ids[f // k]], cands[f // k, f % k]) for f in flat]
        out[flat] = logits(model, *pb.collate(seqs)).cpu().numpy()
    model.train()
    print(f"  scored {n * k} pairs ({(n * k) / (time.time() - t):.0f} pairs/s)", flush=True)
    return out.reshape(n, k)


MIX_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def mix_scores(ce, lam, c=30):
    """z(CE score) + lam * z(1 / (c + first-stage rank)), per query; lam = 0 is the plain cross-encoder order."""
    prior = 1.0 / (c + np.arange(1, ce.shape[1] + 1, dtype=np.float64))
    cez = (ce - ce.mean(1, keepdims=True)) / (ce.std(1, keepdims=True) + 1e-6)
    return cez + lam * ((prior - prior.mean()) / prior.std())[None]


def rerank_order(cands_full, scores, k):
    """Reorder the first k candidates by score; the rest keep their first-stage order."""
    top = np.take_along_axis(cands_full[:, :k], np.argsort(-scores, axis=1, kind="stable"), axis=1)
    return np.concatenate([top, cands_full[:, k:]], axis=1)


RESUME_KEYS = ("model", "lr", "epochs", "warmup", "max_steps", "group", "queries_per_step", "neg_runs", "synthetic",
               "all_train", "p_max", "r_max", "q_max")


def resume_args(a):
    return {k: str(getattr(a, k)) for k in RESUME_KEYS}


def save_resume(a, res, tok, model, opt, sched, rng, pos):
    """Model, optimizer, schedule, RNG and loop position; written to a temporary folder first so a stop never
    leaves half a state. A rerun of the same command continues from it (end-of-epoch checkpoints are separate)."""
    tmp = res.with_name(res.name + "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp / "model")
    tok.save_pretrained(tmp / "model")
    torch.save({**pos, "opt": opt.state_dict(), "sched": sched.state_dict(), "np_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(), "args": resume_args(a)},
               tmp / "state.pt")
    shutil.rmtree(res, ignore_errors=True)
    tmp.rename(res)
    print(f"  saved resume state at epoch {pos['epoch']} step {pos['step']}", flush=True)


class Run:
    def __init__(self, args):
        set_seed()
        self.a = args
        self.catalog, self.train, self.test = load_data(args.data_dir)
        self.id2row = {it["item_id"]: i for i, it in enumerate(self.catalog)}
        self.fit_idx, val_idx = split_train_val(len(self.train), 2000, SEED)
        self.val = [self.train[i] for i in val_idx]
        self.val_q = [q["query_id"] for q in self.val]
        self.val_gold = np.array([self.id2row[q["item_id"]] for q in self.val])
        self.out = ROOT / args.run
        self.out.mkdir(parents=True, exist_ok=True)

    def builder(self, tok):
        # keyed by tokenizer, so a base model and its fine-tuned checkpoints share one cache
        tag = f"{type(tok).__name__}_{len(tok)}_p{self.a.p_max}_r{self.a.r_max}"
        return PairBuilder(tok, self.catalog, self.train + self.test, ROOT / "cache" / f"tokens_{tag}.pkl",
                           self.a.p_max, self.a.r_max)

    def val_cands(self):
        return load_rows(str(ROOT / self.a.cands).format("val"), self.val_q)

    def evaluate(self, model, pb, n_q=None, k=None):
        cands = self.val_cands()
        k = k or self.a.k
        sel = np.arange(len(self.val_q)) if n_q is None else np.arange(n_q)
        sc = score_candidates(model, pb, [self.val_q[i] for i in sel], cands[sel, :k], self.a.q_max)
        m = retrieval_metrics(rerank_order(cands[sel], sc, k), self.val_gold[sel])
        m0 = retrieval_metrics(cands[sel], self.val_gold[sel])
        return m, m0, sc

    # ------------------------------------------------------------------ train
    def fit(self):
        a = self.a
        res = Path(a.resume_dir) / Path(a.run).name  # written every --save_every steps; a rerun continues from it
        resuming = (res / "state.pt").exists()
        tok, model = load_model(str(res / "model") if resuming else a.model)
        if a.grad_ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if DEVICE.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.92)
        pb = self.builder(tok)
        fit_idx = np.arange(len(self.train)) if a.all_train else self.fit_idx
        fit = [self.train[i] for i in fit_idx]
        fit_q = [q["query_id"] for q in fit]
        golds = np.array([self.id2row[q["item_id"]] for q in fit])
        neg_lists = [load_rows(NEG_RUNS[r], fit_q)[:, : a.neg_depth] for r in a.neg_runs]
        pools = []
        for i, g in enumerate(golds):
            u = np.unique(np.concatenate([L[i] for L in neg_lists]))
            pools.append(u[u != g])
        if a.synthetic:  # LLM-generated (reviews, product) pairs; negatives from BM25
            from biencoder import bm25_top, load_synthetic

            syn = load_synthetic(a.synthetic)
            pb.add_instances(tok, syn, a.r_max)
            syn_gold = np.array([self.id2row[q["item_id"]] for q in syn])
            for row, g in zip(bm25_top(self.catalog, syn, a.neg_depth), syn_gold):
                pools.append(row[row != g])
            fit_q += [q["query_id"] for q in syn]
            golds = np.concatenate([golds, syn_gold])
            fit = fit + syn
            print(f"training lists: {len(fit) - len(syn)} real + {len(syn)} synthetic", flush=True)

        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        steps_per_epoch = len(fit) // a.queries_per_step
        total = steps_per_epoch * a.epochs if a.max_steps <= 0 else a.max_steps
        from transformers import get_linear_schedule_with_warmup

        sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
        rng = np.random.default_rng(SEED)
        log_f = open(self.out / "train_log.jsonl", "a", encoding="utf-8")
        best, step_total, hist = -1.0, 0, []
        start_epoch, start_step, perm = 1, 0, None
        if resuming:
            st = torch.load(res / "state.pt", weights_only=False)
            assert st["args"] == resume_args(a), f"resume state was written with other arguments: {st['args']}"
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            rng.bit_generator.state = st["np_rng"]
            torch.set_rng_state(st["torch_rng"])
            torch.cuda.set_rng_state_all(st["cuda_rng"])
            start_epoch, start_step, perm = st["epoch"], st["step"], st["perm"]
            best, step_total, hist = st["best"], st["step_total"], st["hist"]
            print(f"resumed at epoch {start_epoch} step {start_step}/{steps_per_epoch}", flush=True)
        model.train()
        for epoch in range(start_epoch, a.epochs + 1):
            first = 0
            if epoch == start_epoch and perm is not None:
                first = start_step
            else:
                perm = rng.permutation(len(fit))
            t0, run_loss = time.time(), 0.0
            for step in range(first, steps_per_epoch):
                for qi in perm[step * a.queries_per_step : (step + 1) * a.queries_per_step]:
                    qp = pb.query_part(fit_q[qi], a.q_max)
                    negs = rng.choice(pools[qi], size=a.group - 1, replace=False)
                    seqs = [pb.pair(qp, golds[qi])] + [pb.pair(qp, r) for r in negs]
                    s = logits(model, *pb.collate(seqs))
                    loss = F.cross_entropy(s[None], torch.zeros(1, dtype=torch.long, device=DEVICE)) / a.queries_per_step
                    loss.backward()
                    run_loss += loss.item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step_total += 1
                if step_total % a.log_every == 0:
                    rec = {"epoch": epoch, "step": step + 1, "loss": run_loss / a.log_every,
                           "lr": sched.get_last_lr()[0], "sec_per_step": (time.time() - t0) / (step + 1 - first)}
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    print(f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss {rec['loss']:.4f} "
                          f"({rec['sec_per_step']:.2f}s/step)", flush=True)
                    run_loss = 0.0
                if a.eval_every and step_total % a.eval_every == 0:
                    m, m0, _ = self.evaluate(model, pb, n_q=500, k=30)
                    print(f"  quick val (500 q, top-30): R@10 {m['R@10']:.4f} (first stage {m0['R@10']:.4f})", flush=True)
                    hist.append({"step": step_total, "quick_R@10": m["R@10"]})
                if 0 < a.max_steps <= step_total:
                    break
                if a.save_every and step_total % a.save_every == 0 and step + 1 < steps_per_epoch:
                    save_resume(a, res, tok, model, opt, sched, rng,
                                dict(epoch=epoch, step=step + 1, perm=perm, best=best, step_total=step_total, hist=hist))
            m, m0, sc = self.evaluate(model, pb)
            print(f"epoch {epoch} val {m} (first stage R@10 {m0['R@10']:.4f}) {(time.time() - t0) / 60:.1f} min", flush=True)
            hist.append({"epoch": epoch, **m})
            if m["R@10"] > best:
                best = m["R@10"]
                model.save_pretrained(self.out / "checkpoint")
                tok.save_pretrained(self.out / "checkpoint")
            if 0 < a.max_steps <= step_total or epoch == a.stop_after_epoch:
                break
        log_f.close()
        with open(self.out / "history.json", "w", encoding="utf-8") as f:
            json.dump({"args": {k: str(v) for k, v in vars(a).items()}, "history": hist}, f, indent=2)
        shutil.rmtree(res, ignore_errors=True)
        print("best val R@10", best)

    # ------------------------------------------------------------------ rerank
    def rerank(self):
        a = self.a
        tok, model = load_model(str(self.out / "checkpoint"))
        pb = self.builder(tok)
        out = self.out / "outputs"
        out.mkdir(exist_ok=True)
        tag = f"{Path(a.cands).name.replace('_top100_{}.npz', '')}_k{a.k}"  # first-stage run + depth
        if a.split == "val":
            m, m0, sc = self.evaluate(model, pb)
            print("val", m, "first stage", m0)
            cands = self.val_cands()
            np.savez_compressed(out / f"ce_scores_val_{tag}.npz", query_ids=np.array(self.val_q),
                                row_idx=cands[:, : a.k], score=sc)
            grid = {}
            for lam in MIX_GRID:  # weight of the first-stage rank, chosen here and reused for test
                grid[lam] = retrieval_metrics(rerank_order(cands, mix_scores(sc, lam), a.k), self.val_gold)
                print(f"  mix {lam:.2f}: R@10 {grid[lam]['R@10']:.4f} MRR@10 {grid[lam]['MRR@10']:.4f}")
            best = max(MIX_GRID, key=lambda l: (grid[l]["R@10"], grid[l]["MRR@10"]))
            with open(out / f"val_report_{tag}.json", "w", encoding="utf-8") as f:
                json.dump({"cands": a.cands, "k": a.k, "reranked": m, "first_stage": m0, "best_mix": best,
                           "mix_grid": {str(l): v for l, v in grid.items()}}, f, indent=2)
            print("best mix", best, grid[best])
            return
        lam = a.mix
        if lam is None:
            with open(out / f"val_report_{tag}.json", encoding="utf-8") as f:
                lam = json.load(f)["best_mix"]
        test_q = [q["query_id"] for q in self.test]
        cands = load_rows(str(ROOT / a.cands).format("test"), test_q)
        start, prev = 0, None
        if a.reuse_k:  # pairs are scored independently, so reuse a shallower run and score only the new columns
            stem = Path(a.cands).name.replace("_top100_{}.npz", "")
            prev = np.load(out / f"ce_scores_test_{stem}_k{a.reuse_k}.npz")
            assert list(prev["query_ids"]) == test_q and (prev["row_idx"] == cands[:, : a.reuse_k]).all()
            start = a.reuse_k
        sc = score_candidates(model, pb, test_q, cands[:, start : a.k], a.q_max)
        if prev is not None:
            sc = np.concatenate([prev["score"], sc], axis=1)
        np.savez_compressed(out / f"ce_scores_test_{tag}.npz", query_ids=np.array(test_q),
                            row_idx=cands[:, : a.k], score=sc)
        final = rerank_order(cands, mix_scores(sc, lam), a.k)
        catalog_ids = np.array([it["item_id"] for it in self.catalog])
        name = f"ce_{tag}_mix{lam}_submission.csv"
        write_submission(out / name, test_q, catalog_ids[final[:, :10]], set(catalog_ids))
        print("wrote", (out / name).relative_to(ROOT), "mix", lam)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["train", "rerank"])
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="microsoft/deberta-v3-large")
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--cands", default="outputs/rrf_bm25_ltr_top100_{}.npz", help="first-stage run, {} = val/test")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--k", type=int, default=50, help="rerank depth")
    p.add_argument("--mix", type=float, default=None, help="test: weight of the first-stage rank (default: best on val)")
    p.add_argument("--reuse_k", type=int, default=0, help="test: reuse saved scores of this shallower depth")
    p.add_argument("--p_max", type=int, default=320)
    p.add_argument("--r_max", type=int, default=128)
    p.add_argument("--q_max", type=int, default=448)
    p.add_argument("--group", type=int, default=16, help="list size: gold + group-1 negatives")
    p.add_argument("--neg_depth", type=int, default=50)
    p.add_argument("--neg_runs", nargs="+", default=["bm25", "ltr"], choices=list(NEG_RUNS))
    p.add_argument("--synthetic", nargs="*", default=[], help="llm/synthetic_*.jsonl files to add as training lists")
    p.add_argument("--all_train", action="store_true", help="train on all 20k instances (final model)")
    p.add_argument("--queries_per_step", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--stop_after_epoch", type=int, default=0,
                   help="stop after this epoch, keeping the --epochs learning-rate schedule (used for the RoBERTa run)")
    p.add_argument("--save_every", type=int, default=250, help="steps between resume states (0: off)")
    p.add_argument("--resume_dir", default=str(Path(os.environ.get("LOCALAPPDATA", ROOT)) / "ce_resume"),
                   help="outside OneDrive: model + optimizer states are several GB")
    args = p.parse_args()
    run = Run(args)
    run.fit() if args.stage == "train" else run.rerank()


if __name__ == "__main__":
    main()
