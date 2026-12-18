"""Reciprocal-rank fusion (RRF) of candidate lists saved as top-100 .npz files.

    python fuse.py --runs bm25 ltr ctrsyn --k 30 --weights 0.4 0.2 0.4 --name rrf3ctrsyn   # final first stage
    python fuse.py --runs bm25 ltr ctrsyn --name rrf_grid                                   # grid search over weights and k

Each run is a pair of files <prefix>_{val,test}.npz with arrays query_ids, row_idx (n, 100), score (n, 100).
score(product) = sum_r w_r / (k + rank_r(product)), ranks starting at 1; products missing from a list add 0.
Weights and k are chosen on the validation split; the same setting is applied to the test queries.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
from common import DEFAULT_DATA_DIR, SEED, load_data, retrieval_metrics, split_train_val, write_submission  # noqa: E402

RUNS = {
    "bm25": ROOT.parent / "baseline_BM25" / "outputs" / "bm25_top100_{}.npz",
    "ltr": ROOT.parent / "baseline_fine-tuning" / "runs" / "listwise_bm25neg" / "outputs" / "ltr_top100_{}.npz",
    "ctrsyn": ROOT / "runs" / "bi_contriever_syn" / "outputs" / "top100_{}.npz",  # contriever-msmarco + synthetic pairs
}

# named dense combinations for fusions with more than one dense run: name -> (dense runs, weights incl. BM25 and LTR)
COMBOS = {}


def fusion_spec(name):
    """Dense run name or combo -> (all runs, weights) of the fusion with BM25 and LTR."""
    dense, w = COMBOS.get(name, ((name,), (0.4, 0.2, 0.4)))
    return ("bm25", "ltr") + tuple(dense), w


def load_run(path, query_ids):
    z = np.load(path)
    pos = {q: i for i, q in enumerate(z["query_ids"])}
    order = np.array([pos[q] for q in query_ids])
    return z["row_idx"][order]


def rrf(lists, weights, k=60, depth=100, top=100):
    """lists: [(n, depth) row indices]. Returns (n, top) fused row indices, best first."""
    n = lists[0].shape[0]
    out = np.empty((n, top), np.int64)
    for i in range(n):
        acc = {}
        for L, w in zip(lists, weights):
            for rank, row in enumerate(L[i, :depth], start=1):
                acc[row] = acc.get(row, 0.0) + w / (k + rank)
        best = sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
        rows = [r for r, _ in best]
        out[i, : len(rows)] = rows
        if len(rows) < top:  # cannot happen with two full lists, kept for safety
            out[i, len(rows):] = -1
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["bm25", "ltr"])
    p.add_argument("--weights", nargs="+", type=float, default=None, help="fixed weights; default: grid search on val")
    p.add_argument("--k", type=int, default=60)
    p.add_argument("--name", default="rrf_bm25_ltr")
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    args = p.parse_args()

    catalog, train, test = load_data(args.data_dir)
    id2row = {it["item_id"]: i for i, it in enumerate(catalog)}
    _, val_idx = split_train_val(len(train), 2000, SEED)
    val = [train[i] for i in val_idx]
    val_q = [q["query_id"] for q in val]
    gold = np.array([id2row[q["item_id"]] for q in val])
    vl = [load_run(str(RUNS[r]).format("val"), val_q) for r in args.runs]

    for r, L in zip(args.runs, vl):
        print(f"{r:6s} alone  R@10 {retrieval_metrics(L, gold)['R@10']:.4f}")
    if args.weights is None:  # grid over the simplex (step 0.1) and k
        grid = []
        if len(args.runs) == 2:
            grid = [(w, 1 - w) for w in np.round(np.arange(0.1, 1.0, 0.1), 2)]
        else:
            import itertools
            for ws in itertools.product(np.round(np.arange(0.1, 1.0, 0.1), 2), repeat=len(args.runs) - 1):
                if sum(ws) < 1:
                    grid.append((*ws, round(1 - sum(ws), 2)))
        results = []
        for k in (10, 30, 60, 100):
            for ws in grid:
                m = retrieval_metrics(rrf(vl, ws, k), gold)
                results.append((m["R@10"], m["MRR@10"], k, ws, m))
        results.sort(key=lambda t: (-t[0], -t[1]))
        for r10, _, k, ws, m in results[:5]:
            print(f"k={k:3d} weights={ws}  R@10 {r10:.4f} R@100 {m['R@100']:.4f} MRR@10 {m['MRR@10']:.4f}")
        _, _, args.k, weights, m_val = results[0]
    else:
        weights = tuple(args.weights)
        m_val = retrieval_metrics(rrf(vl, weights, args.k), gold)
    print("chosen", args.k, weights, m_val)

    test_q = [q["query_id"] for q in test]
    tl = [load_run(str(RUNS[r]).format("test"), test_q) for r in args.runs]
    fused = rrf(tl, weights, args.k)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    catalog_ids = np.array([it["item_id"] for it in catalog])
    write_submission(out / f"{args.name}_submission.csv", test_q, catalog_ids[fused[:, :10]], set(catalog_ids))
    vf = rrf(vl, weights, args.k)
    np.savez_compressed(out / f"{args.name}_top100_val.npz", query_ids=np.array(val_q), row_idx=vf,
                        score=np.zeros(vf.shape, np.float32))
    np.savez_compressed(out / f"{args.name}_top100_test.npz", query_ids=np.array(test_q), row_idx=fused,
                        score=np.zeros(fused.shape, np.float32))
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    with open(res / f"{args.name}.json", "w", encoding="utf-8") as f:
        json.dump({"runs": args.runs, "weights": list(weights), "k": args.k, "val_pool50k": m_val}, f, indent=2)
    print("wrote", f"outputs/{args.name}_submission.csv")


if __name__ == "__main__":
    main()
