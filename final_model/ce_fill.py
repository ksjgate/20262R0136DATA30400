"""Cross-encoder scores for the top-100 first-stage candidates (fusion RRF(BM25, LTR, contriever+syn), see fuse.py).

    python ce_fill.py v1  --split val  --ckpt runs/ce_deberta/checkpoint                     # -> outputs/ce_v1_val_rrf3ctrsyn_k100.npz
    python ce_fill.py rev --split test --ckpt runs/ce_rev_deberta/checkpoint --tag revd        # -> outputs/ce_revd_test_rrf3ctrsyn_k100.npz

Candidates: validation = RRF(BM25, LTR bi-encoder, contriever+syn), weights 0.4/0.2/0.4, k=30, over the validation
queries; test = the same fusion with the expanded BM25 (outputs/rrf3x_ctrsyn_top100_test.npz from bm25_expand.py). Rows keep
the fusion order, so the column index is the fusion rank.

rev, validation: the query and product reviews follow the draws of mlp_rerank.py exactly (same seeded RNG calls):
a "seen" gold shows the 2 reviews whose metadata plays its training reviews, the query is the other 3, and every fit
product shows the same 2 reviews its metadata features use. Test: full 5-review queries, every training product
shows 2 random reviews (as `ce_reviews.py test`).

Scores are saved every 100k pairs (outputs/<name>_partial.npz); a stopped run continues from there.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
sys.path.insert(0, str(ROOT))
import cross_encoder as C  # noqa: E402
from common import DEFAULT_DATA_DIR, SEED, load_data, split_train_val  # noqa: E402
from fuse import RUNS, fusion_spec, load_run, rrf  # noqa: E402

OUT = "outputs/ce_{}_{}_rrf3{}_k100.npz"  # model tag, split, dense part of the fusion
DENSE = "ctrsyn"
V1 = None  # set from --ckpt


def candidates(split, catalog, train, test):
    if split == "test":
        z = np.load(ROOT / "outputs" / f"rrf3x_{DENSE}_top100_test.npz")
        q = [x["query_id"] for x in test]
        assert list(z["query_ids"]) == q
        return q, z["row_idx"][:, :100]
    _, val_idx = split_train_val(len(train), 2000, SEED)
    q = [train[i]["query_id"] for i in val_idx]
    runs, w = fusion_spec(DENSE)
    return q, rrf([load_run(str(RUNS[r]).format("val"), q) for r in runs], w, 30)[:, :100]


def short():
    return DENSE


BLOCK = 100_000


@torch.no_grad()
def score_pairs(model, collate, seqs_fn, n, batch=64, part=None, key=""):
    """seqs_fn(i) -> token array of pair i; pairs sorted by length to limit padding.
    part: file that keeps the scores of finished blocks, so a stopped run continues from the last finished block
    (used only when it was written for the same key and pair count); the caller deletes it once the result is saved."""
    model.eval()
    out, t, start = np.empty(n, np.float32), time.time(), 0
    if part is not None and part.exists():
        with np.load(part) as z:  # closed at once: Windows cannot replace an open file
            if str(z["key"]) == key and int(z["n"]) == n:
                start = int(z["done"])
                out[:start] = z["score"]
        if start:
            print(f"  resumed: {start}/{n} pairs already scored", flush=True)
    for b0 in range(start, n, BLOCK):  # blocks keep the token arrays of at most 100k pairs in memory
        ids = np.arange(b0, min(n, b0 + BLOCK))
        seqs = [seqs_fn(i) for i in ids]
        order = np.argsort([-len(s) for s in seqs], kind="stable")
        for s in range(0, len(ids), batch):
            idx = order[s : s + batch]
            out[ids[idx]] = C.logits(model, *collate([seqs[i] for i in idx])).cpu().numpy()
        print(f"  {ids[-1] + 1}/{n} pairs, {time.time() - t:.0f}s", flush=True)
        if part is not None:
            tmp = part.with_name(part.stem + "_tmp.npz")
            np.savez(tmp, key=key, n=n, done=ids[-1] + 1, score=out[: ids[-1] + 1])
            tmp.replace(part)
    print(f"  scored {n} pairs ({n / max(time.time() - t, 1e-6):.0f} pairs/s)", flush=True)
    return out


def reuse_scores(q, L, path):
    """Scores of the same (query, product) pairs from an earlier output of the same model over other candidates.
    A pair's score does not depend on the other candidates, so only the pairs missing there need scoring."""
    S = np.full(L.shape, np.nan, np.float32)
    if path:
        with np.load(ROOT / path) as z:  # read each array once (indexing an npz decompresses it every time)
            oq, orows, oscore = list(z["query_ids"]), z["row_idx"], z["score"]
        pos = {x: i for i, x in enumerate(oq)}
        for i, x in enumerate(q):
            old = dict(zip(orows[pos[x]].tolist(), oscore[pos[x]].tolist()))
            S[i] = [old.get(r, np.nan) for r in L[i].tolist()]
    miss = [(int(i), int(j)) for i, j in zip(*np.where(np.isnan(S)))]
    print(f"{len(miss)} of {L.size} pairs to score" + (f" (the rest reused from {path})" if path else ""), flush=True)
    return S, miss


def v1(split, catalog, train, test, reuse=None):
    q, L = candidates(split, catalog, train, test)
    S, miss = reuse_scores(q, L, reuse)
    tok, model = C.load_model(str(ROOT / V1))
    p_max, r_max, q_max, _ = C.limits(model)
    a = argparse.Namespace(p_max=p_max, r_max=r_max)
    tag = f"{type(tok).__name__}_{len(tok)}_p{a.p_max}_r{a.r_max}"
    pb = C.PairBuilder(tok, catalog, train + test, ROOT / "cache" / f"tokens_{tag}.pkl", a.p_max, a.r_max)
    qparts = {x: pb.query_part(x, q_max) for x in q}
    dest = ROOT / OUT.format("v1", split, short())
    part = dest.with_name(dest.stem + "_partial.npz")
    s = score_pairs(model, pb.collate, lambda k: pb.pair(qparts[q[miss[k][0]]], L[miss[k]]), len(miss),
                    part=part, key=f"v1|{V1}|{split}|{DENSE}")
    for (i, j), v in zip(miss, s):
        S[i, j] = v
    np.savez_compressed(dest, query_ids=np.array(q), row_idx=L, score=S)
    part.unlink(missing_ok=True)


def rev(split, catalog, train, test, ckpt, tag, reuse=None):
    import ce_reviews as R

    q, L = candidates(split, catalog, train, test)
    ctx = R.Ctx(argparse.Namespace(own_max=96), str(ROOT / ckpt))
    pb, id2row = ctx.pb, ctx.id2row
    if split == "test":
        own = ctx.own_reviews(range(len(train)), np.random.default_rng(SEED))
        queries = [ctx.query(x) for x in q]
        own_fn = lambda i, r: own.get(r, [])  # noqa: E731
    else:
        fit_idx, val_idx = split_train_val(len(train), 2000, SEED)
        rng = np.random.default_rng(SEED)  # the RNG calls of mlp_rerank.py, in the same order
        seen = rng.random(len(val_idx)) < 0.5
        prod = {}
        for i in fit_idx:
            p = rng.permutation(5)[:2]
            prod[id2row[train[i]["item_id"]]] = [pb.rev[train[i]["query_id"]][j] for j in p]
        queries, gold_own, gold = [], [], []
        for k, i in enumerate(val_idx):
            x, p = train[i], rng.permutation(5)
            queries.append(ctx.query(x["query_id"], p[:3]))
            gold.append(id2row[x["item_id"]])
            gold_own.append([pb.rev[x["query_id"]][j] for j in p[3:5]] if seen[k] else [])
        own_fn = lambda i, r: gold_own[i] if r == gold[i] else prod.get(r, [])  # noqa: E731
    S, miss = reuse_scores(q, L, reuse)
    dest = ROOT / OUT.format(tag, split, short())
    part = dest.with_name(dest.stem + "_partial.npz")
    s = score_pairs(ctx.model, pb.collate, lambda k: ctx.pair(queries[miss[k][0]], L[miss[k]], own_fn(miss[k][0], L[miss[k]])),
                    len(miss), part=part, key=f"rev|{ckpt}|{split}|{DENSE}")
    for (i, j), v in zip(miss, s):
        S[i, j] = v
    np.savez_compressed(dest, query_ids=np.array(q), row_idx=L, score=S)
    part.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", choices=["v1", "rev"])
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--ckpt", required=True, help="v1: cross_encoder.py checkpoint; rev: ce_reviews.py checkpoint")
    p.add_argument("--tag", default="rev", help="rev: output name, outputs/ce_<tag>_<split>_rrf3<dense>_k100.npz")
    p.add_argument("--dense", default="ctrsyn", help="dense part of the fusion (fuse.py RUNS key or COMBOS name)")
    p.add_argument("--reuse", default=None, help="optional: earlier output of the same model whose pair scores are reused")
    a = p.parse_args()
    DENSE = a.dense
    if a.model == "v1":
        V1 = a.ckpt
    cat, tr, te = load_data(DEFAULT_DATA_DIR)
    if a.model == "rev":
        rev(a.split, cat, tr, te, a.ckpt, a.tag, a.reuse)
    else:
        v1(a.split, cat, tr, te, a.reuse)
