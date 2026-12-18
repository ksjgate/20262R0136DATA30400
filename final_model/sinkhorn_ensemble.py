"""Average MLP reranker scores and apply Sinkhorn one-to-one post-processing.

Each training product appears exactly once in train, so we assume each test product is the answer of at most about one
test query. Per query, scores are z-normalised and averaged over the given MLP runs; P = softmax(S / T) over the 100
candidates, then columns (products) are capped at total mass 1 and rows renormalised, repeated --iters times. The
top-10 of P is written as the submission.

    python sinkhorn_ensemble.py --names mlp_ctr_deberta mlp_ctr_deb_rob mlp_ctr_all10 --T 0.2 --iters 50 --out submission.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
from common import DEFAULT_DATA_DIR, load_data, write_submission  # noqa: E402


def zscore(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def sinkhorn(S, rows, T, iters):
    u, inv = np.unique(rows, return_inverse=True)
    inv = inv.reshape(rows.shape)
    P = np.exp((S - S.max(1, keepdims=True)) / T)
    P /= P.sum(1, keepdims=True)
    for _ in range(iters):
        col = np.bincount(inv.ravel(), P.ravel(), len(u))
        P = P / np.maximum(col, 1)[inv]
        P /= P.sum(1, keepdims=True)
    return P


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True, help="MLP runs: outputs/<name>_scores_test.npz")
    p.add_argument("--T", type=float, default=0.2)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    catalog, _, _ = load_data(DEFAULT_DATA_DIR)
    ids = np.array([it["item_id"] for it in catalog])
    runs = [np.load(ROOT / "outputs" / f"{n}_scores_test.npz") for n in a.names]
    rows, qids = runs[0]["row_idx"], list(runs[0]["query_ids"])
    for r in runs:
        assert (r["row_idx"] == rows).all() and list(r["query_ids"]) == qids, "runs must share candidates"
    S = sum(zscore(r["score"]) for r in runs) / len(runs)
    P = sinkhorn(S, rows, a.T, a.iters)
    top = np.take_along_axis(rows, np.argsort(-P, 1, kind="stable"), 1)[:, :10]
    write_submission(str(ROOT / a.out), qids, ids[top], set(ids))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
