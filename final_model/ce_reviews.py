"""Review-aware cross-encoder: a training product's own reviews are part of the product text.

    python ce_reviews.py train --run runs/ce_rev_deberta --init runs/ce_deberta/checkpoint --lr 1e-5   # 1 epoch from the v1 CE
    (scoring of the final candidates: ce_fill.py rev)

Training writes <resume_dir>/<run name> every --save_every steps (model, optimizer, schedule, RNG states). If the process is
stopped, rerunning the same command continues from the last state; the folder is removed when training ends.

Input: [CLS] query reviews [SEP] ... product text [SEP] product review 1 [SEP] product review 2 [SEP].
Products without training reviews have nothing after the product text.

Training (listwise softmax over gold + 15 negatives from the BM25 and bi-encoder lists, as in cross_encoder.py): the
query uses n_q = 3 or 4 of the instance's five reviews. With probability 0.5 the gold product is "seen" and shows up to
2 of the other reviews as its own; otherwise it has none. n_q is drawn independently of seen/unseen, so the query length
does not reveal it. A negative that is a fit product shows 2 random reviews of its own, as at test time; the query's
own reviews are never shown on both sides.

Validation uses the proxy of mlp_rerank.py: for a random half of the validation queries 2 reviews are the answer's
reviews and the other 3 are the query; unseen queries use 3 random reviews. Both models score the same 3-review queries.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cross_encoder as C  # noqa: E402
from common import DEFAULT_DATA_DIR, SEED, load_data, set_seed, split_train_val, write_submission  # noqa: E402

PROD_REV, P_SEEN = 2, 0.49


class Ctx:
    def __init__(self, a, init):
        set_seed()
        self.a = a
        self.catalog, self.train, self.test = load_data(DEFAULT_DATA_DIR)
        self.id2row = {it["item_id"]: i for i, it in enumerate(self.catalog)}
        self.fit_idx, self.val_idx = split_train_val(len(self.train), 2000, SEED)
        self.tok, self.model = C.load_model(init)
        p_max, r_max, self.q_max, own_max = C.limits(self.model, own=True)
        if own_max != 96:  # 512-token encoder: shorter product reviews
            a.own_max = own_max
        tag = f"{type(self.tok).__name__}_{len(self.tok)}_p{p_max}_r{r_max}"
        self.pb = C.PairBuilder(self.tok, self.catalog, self.train + self.test, ROOT / "cache" / f"tokens_{tag}.pkl", p_max, r_max)

    def query(self, qid, idx=None):
        rev = self.pb.rev[qid]
        rev = rev if idx is None else [rev[j] for j in idx]
        parts, budget = [np.array([self.pb.cls], np.int32)], self.q_max
        for r in rev:
            if budget <= 0:
                break
            r = r[:budget]
            parts += [r, np.array([self.pb.sep], np.int32)]
            budget -= len(r)
        return np.concatenate(parts)

    def pair(self, q, row, own):
        """own: list of token arrays of the product's reviews (may be empty)."""
        s = self.pb.pair(q, row)
        sep = np.array([self.pb.sep], np.int32)
        return np.concatenate([s] + [x for r in own for x in (r[: self.a.own_max], sep)]) if own else s

    def own_reviews(self, idx, rng):
        """row -> 2 random reviews for the given training instances."""
        out = {}
        for i in idx:
            rev = self.pb.rev[self.train[i]["query_id"]]
            out[self.id2row[self.train[i]["item_id"]]] = [rev[j] for j in rng.permutation(len(rev))[:PROD_REV]]
        return out


@torch.no_grad()
def score(ctx, model, queries, cands, own, batch=64):
    model.eval()
    n, k = cands.shape
    lens = np.array([[len(q) + len(ctx.pb.prod[r]) + sum(min(len(x), ctx.a.own_max) for x in own(i, r)) for r in cands[i]]
                     for i, q in enumerate(queries)]).ravel()
    order, out, t = np.argsort(-lens, kind="stable"), np.empty(n * k, np.float32), time.time()
    for s in range(0, len(order), batch):
        flat = order[s : s + batch]
        seqs = [ctx.pair(queries[f // k], cands[f // k, f % k], own(f // k, cands[f // k, f % k])) for f in flat]
        out[flat] = C.logits(model, *ctx.pb.collate(seqs)).cpu().numpy()
    model.train()
    print(f"  scored {n * k} pairs ({(n * k) / (time.time() - t):.0f} pairs/s)", flush=True)
    return out.reshape(n, k)


def proxy(ctx):
    rng = np.random.default_rng(SEED)
    val = [ctx.train[i] for i in ctx.val_idx]
    seen = rng.random(len(val)) < 0.5
    fit_own = ctx.own_reviews(ctx.fit_idx, rng)
    q_idx, gold_own = [], []
    for x, s in zip(val, seen):
        p = rng.permutation(5)
        q_idx.append(p[:3])
        gold_own.append([ctx.pb.rev[x["query_id"]][j] for j in p[3:5]] if s else [])
    rows = np.array([ctx.id2row[x["item_id"]] for x in val])
    return val, seen, rows, q_idx, gold_own, fit_own


def train(a):
    out = ROOT / a.run
    res = Path(a.resume_dir) / Path(a.run).name  # written every --save_every steps; a rerun continues from it
    resuming = (res / "state.pt").exists()
    init = str(res / "model") if resuming else str(ROOT / a.init) if (ROOT / a.init).exists() else a.init
    ctx = Ctx(a, init)  # local checkpoint or hub name
    model, pb = ctx.model, ctx.pb
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    torch.cuda.set_per_process_memory_fraction(0.92)
    fit = [ctx.train[i] for i in ctx.fit_idx]
    fq = [x["query_id"] for x in fit]
    golds = np.array([ctx.id2row[x["item_id"]] for x in fit])
    neg_lists = [C.load_rows(C.NEG_RUNS[r], fq)[:, :50] for r in a.negs]
    pools = []
    for i, g in enumerate(golds):
        u = np.unique(np.concatenate([L[i] for L in neg_lists]))
        pools.append(u[u != g])
    row2fit = {r: i for i, r in enumerate(golds)}
    rng = np.random.default_rng(SEED)
    steps = len(fit) // 4
    total = steps * a.epochs if a.max_steps <= 0 else min(a.max_steps, steps * a.epochs)
    from transformers import get_linear_schedule_with_warmup

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    out.mkdir(parents=True, exist_ok=True)
    model.train()
    perm = np.concatenate([rng.permutation(len(fit)) for _ in range(a.epochs)])  # one fresh order per epoch; epochs=1 matches the earlier runs
    start = 0
    if resuming:
        st = torch.load(res / "state.pt", weights_only=False)
        same = {k: str(getattr(a, k)) for k in ("init", "lr", "epochs", "warmup", "max_steps", "own_max", "negs")}
        assert st["args"] == same, f"resume state was written with other arguments: {st['args']}"
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["np_rng"]
        torch.set_rng_state(st["torch_rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        start = st["step"]
        print(f"resumed at step {start}/{total}", flush=True)
    t0, run = time.time(), 0.0
    for step in range(start, total):
        for qi in perm[step * 4 : (step + 1) * 4]:
            p = rng.permutation(5)
            nq = rng.integers(3, 5)
            q = ctx.query(fq[qi], p[:nq])
            gold_own = [pb.rev[fq[qi]][j] for j in p[nq : nq + PROD_REV]] if rng.random() < 0.5 else []
            seqs = [ctx.pair(q, golds[qi], gold_own)]
            for r in rng.choice(pools[qi], size=15, replace=False):
                own = []
                if r in row2fit:
                    rev = pb.rev[fq[row2fit[r]]]
                    own = [rev[j] for j in rng.permutation(5)[: len(gold_own) if gold_own and len(gold_own) < 2 else PROD_REV]]
                seqs.append(ctx.pair(q, r, own))
            s = C.logits(model, *pb.collate(seqs))
            loss = F.cross_entropy(s[None], torch.zeros(1, dtype=torch.long, device=C.DEVICE)) / 4
            loss.backward()
            run += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0:
            print(f"step {step + 1}/{total} loss {run / 50:.4f} ({(time.time() - t0) / (step + 1 - start):.2f}s/step)", flush=True)
            run = 0.0
        if a.save_every and (step + 1) % a.save_every == 0 and step + 1 < total:
            save_resume(a, res, ctx, opt, sched, rng, step + 1)
    model.save_pretrained(out / "checkpoint")
    ctx.tok.save_pretrained(out / "checkpoint")
    with open(out / "train_args.json", "w", encoding="utf-8") as f:
        json.dump({k: str(v) for k, v in vars(a).items()}, f, indent=2)
    shutil.rmtree(res, ignore_errors=True)


def save_resume(a, res, ctx, opt, sched, rng, step):
    """Model, optimizer, schedule and RNG states; written to a temporary folder first so a stop never leaves half a state."""
    tmp = res.with_name("resume_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    ctx.model.save_pretrained(tmp / "model")
    ctx.tok.save_pretrained(tmp / "model")
    torch.save({"step": step, "opt": opt.state_dict(), "sched": sched.state_dict(), "np_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "args": {k: str(getattr(a, k)) for k in ("init", "lr", "epochs", "warmup", "max_steps", "own_max", "negs")}},
               tmp / "state.pt")
    shutil.rmtree(res, ignore_errors=True)
    tmp.rename(res)
    print(f"  saved resume state at step {step}", flush=True)


def evaluate(a):
    ctx = Ctx(a, str(ROOT / a.run / "checkpoint"))
    val, seen, gold, q_idx, gold_own, fit_own = proxy(ctx)
    qs = [ctx.query(x["query_id"], j) for x, j in zip(val, q_idx)]
    cands = C.load_rows(str(ROOT / a.cands).format("val"), [x["query_id"] for x in val])[:, : a.k]
    own = lambda i, r: gold_own[i] if r == gold[i] else fit_own.get(r, [])  # noqa: E731
    none = lambda i, r: []  # noqa: E731
    _, v1 = C.load_model(str(ROOT / (a.v1 or a.init)))
    S = {"v1, 3-review query": score(ctx, v1, qs, cands, none), "review-aware": score(ctx, ctx.model, qs, cands, own)}
    res = {}
    for name, s in S.items():
        for lam in C.MIX_GRID:
            o = np.take_along_axis(cands, np.argsort(-C.mix_scores(s, lam), 1, kind="stable"), 1)
            h = (o[:, :10] == gold[:, None]).any(1)
            res[f"{name} mix {lam}"] = v = [float(h[seen].mean()), float(h[~seen].mean()),
                                            float(P_SEEN * h[seen].mean() + (1 - P_SEEN) * h[~seen].mean())]
            print(f"{name:20s} mix {lam}: seen {v[0]:.4f} unseen {v[1]:.4f} test-like {v[2]:.4f}", flush=True)
    out = ROOT / a.run / "outputs"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"proxy_scores_k{a.k}.npz", row_idx=cands, seen=seen, gold=gold,
                        v1=S["v1, 3-review query"], rev=S["review-aware"])
    with open(out / "proxy_report.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


def test(a):
    ctx = Ctx(a, str(ROOT / a.run / "checkpoint"))
    own = ctx.own_reviews(range(len(ctx.train)), np.random.default_rng(SEED))
    tq = [x["query_id"] for x in ctx.test]
    cands = C.load_rows(str(ROOT / a.cands).format("test"), tq)[:, : a.k]
    s = score(ctx, ctx.model, [ctx.query(q) for q in tq], cands, lambda i, r: own.get(r, []))
    out = ROOT / a.run / "outputs"
    out.mkdir(exist_ok=True)
    name = f"{Path(a.cands).name.replace('_top100_{}.npz', '')}_k{a.k}"
    np.savez_compressed(out / f"scores_test_{name}.npz", query_ids=np.array(tq), row_idx=cands, score=s)
    o = np.take_along_axis(cands, np.argsort(-C.mix_scores(s, a.mix), 1, kind="stable"), 1)
    ids = np.array([it["item_id"] for it in ctx.catalog])
    write_submission(out / f"ce_rev_{name}_mix{a.mix}_submission.csv", tq, ids[o[:, :10]], set(ids))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["train", "val", "test"])
    p.add_argument("--run", required=True)
    p.add_argument("--init", required=True, help="v1 cross-encoder checkpoint (cross_encoder.py)")
    p.add_argument("--cands", default="outputs/rrf3ctrsyn_top100_{}.npz", help="val/test stages: first-stage run (fuse.py)")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--mix", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--own_max", type=int, default=96, help="tokens per product review")
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--save_every", type=int, default=500, help="steps between resume states (0: off)")
    p.add_argument("--resume_dir", default=str(Path(os.environ.get("LOCALAPPDATA", ROOT)) / "ce_resume"),
                   help="outside a synced folder: one state is ~5 GB for a large encoder")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--v1", default=None, help="val stage: v1 cross-encoder to compare with (default: --init)")
    p.add_argument("--negs", nargs="+", default=["bm25", "ltr"], help="hard-negative lists (top-50 of each, cross_encoder.NEG_RUNS)")
    p.add_argument("--warmup", type=float, default=0.05, help="share of steps with linear warm-up")
    a = p.parse_args()
    {"train": train, "val": evaluate, "test": test}[a.stage](a)
