"""Review-metadata features for the second-stage ranker (mlp_rerank.py).

Why: the reviews of one product cluster in time (median gap 0.46 years between two disjoint review sets of the same
product, 2.45 years for another product of the same leaf category; AUC 0.83 for telling them apart). Helpful votes
(AUC 0.65), review length (0.59), verified share (0.56) and rating (0.56) carry weaker product signals. About half of
the test answers are training products, whose five reviews and their metadata are known, so comparing the query
reviews with a candidate's training reviews adds evidence the text models do not use. Products without training
reviews get missing values for these features.

The validation answers are never training products, so the ranker is trained on a proxy built from the validation
split. For a random half of the validation queries the answer is made "seen": 2 of its 5 reviews play the product's
training reviews and the other 3 play the query (only their metadata is used here; the cross-encoder score comes from
the full query). Every candidate that is a training product also keeps only 2 random reviews, and the query side
always has 3, so the feature distributions match between seen answers and seen distractors. At test time the same
3/2 subsampling is drawn several times and the predictions are averaged (mlp_rerank.py).

Features per (query, candidate):
  time:  cross-encoder score (z-scored per query), the cross-encoder + rank mix, first-stage rank, whether the
         candidate is a training product, Gaussian KDE log-density of the query times under the product's times
         (bandwidth 0.5 and 1.5 years), gap between median times
  all:   + absolute differences of mean log helpful votes, mean rating, verified share and mean log length,
         spread of the product's times, product mean log helpful votes, and three query-only values (spread of the
         query times, mean rating, mean log helpful votes)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
sys.path.insert(0, str(ROOT))
from cross_encoder import mix_scores  # noqa: E402

YEAR_MS = 365.25 * 86400e3
N_QUERY, N_PROD = 3, 2  # reviews on each side, as in the proxy
P_SEEN = 0.49  # share of test answers that are training products (estimated from Kaggle, see README)
FEATURES = {
    "time": ["mix", "ce_z", "log_rank", "has_time", "ll_bw0.5", "ll_bw1.5", "d_median"],
    "all": ["mix", "ce_z", "log_rank", "has_time", "ll_bw0.5", "ll_bw1.5", "d_median", "d_helpful", "d_rating",
            "d_verified", "d_length", "prod_time_sd", "query_time_sd", "query_rating", "query_helpful",
            "prod_helpful"],
}


def review_meta(inst):
    """(n_reviews, 5): time in years, log1p helpful votes, rating, verified, log1p text length."""
    return np.array([[r["timestamp"] / YEAR_MS, np.log1p(r["helpful_vote"]), r["rating"],
                      float(r["verified_purchase"]), np.log1p(len(r["text"]))] for r in inst["reviews"]])


def kde_ll(q, p, bw):
    """q: (..., nq), p: (..., np) times. Mean log Gaussian-KDE density of q under p, over the last axis."""
    d = (q[..., :, None] - p[..., None, :]) / bw
    dens = np.exp(-0.5 * d ** 2).mean(-1) / (bw * np.sqrt(2 * np.pi))
    return np.log(dens + 1e-4).mean(-1)


def features(cands, ce, qmeta, pmeta, mix, kind):
    """cands, ce: (n, K); qmeta: list of (3, 5) arrays; pmeta: dict row -> (2, 5) array. Returns (n, K, F)."""
    n, K = cands.shape
    full = kind == "all"
    X = np.full((n, K, len(FEATURES[kind])), np.nan, np.float32)
    X[..., 0] = mix_scores(ce, mix)
    X[..., 1] = mix_scores(ce, 0.0)
    X[..., 2] = np.log1p(np.arange(K))[None]
    rows = np.array(list(pmeta))
    table = np.full((max(cands.max(), rows.max()) + 1, N_PROD, 5), np.nan)
    table[rows] = np.stack([pmeta[r] for r in rows])
    P = table[cands]  # (n, K, N_PROD, 5), NaN for products without training reviews
    Q = np.stack(qmeta)  # (n, N_QUERY, 5)
    has = ~np.isnan(P[:, :, 0, 0])
    X[..., 3] = has
    qt, pt = np.broadcast_to(Q[:, None, :, 0], (n, K, Q.shape[1]))[has], P[..., 0][has]
    X[..., 4][has] = kde_ll(qt, pt, 0.5)
    X[..., 5][has] = kde_ll(qt, pt, 1.5)
    X[..., 6][has] = np.abs(np.median(qt, -1) - np.median(pt, -1))
    if full:
        X[..., 12:15] = np.stack([Q[:, :, 0].std(1), Q[:, :, 2].mean(1), Q[:, :, 1].mean(1)], -1)[:, None]
        X[..., 7:11][has] = np.abs(np.broadcast_to(Q[:, None, :, 1:5].mean(2), (n, K, 4))[has] - P[..., 1:5][has].mean(1))
        X[..., 11][has] = pt.std(-1)
        X[..., 15][has] = P[..., 1][has].mean(-1)
    return X


def load_scores(path, query_ids):
    z = np.load(path)
    assert list(z["query_ids"]) == list(query_ids)
    return z["row_idx"], z["score"]
