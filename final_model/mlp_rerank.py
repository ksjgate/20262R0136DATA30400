"""Second-stage ranker: an MLP over cross-encoder scores and review-metadata features, trained with the listwise
softmax loss (no gradient boosting).

    python mlp_rerank.py --ce "outputs/ce_v1d_{}_rrf3ctrsyn_k100.npz" --ce2 "outputs/ce_revd_{}_rrf3ctrsyn_k100.npz" --name mlp_ctr_deberta

Inputs: the top-100 candidates of the first stage with the scores of one cross-encoder (--ce) and any number of
other scorers over the same candidates (--ce2), each file outputs/ce_<tag>_{val,test}_rrf3ctrsyn_k100.npz (ce_fill.py).
Features: see features.py (cross-encoder score, its mix with the first-stage rank, review-time and review-metadata
comparisons with the candidate's training reviews); every --ce2 scorer adds z(score) and its rank mix.
Missing values (candidates that are not training products) are set to 0 after standardisation; `has_time` marks them.
Model: Linear(F, 64) - ReLU - Dropout - Linear(64, 64) - ReLU - Linear(64, 1), 3 models averaged.
Loss: softmax cross-entropy over the K candidates of a query (the gold is one of them), as for the cross-encoder.

Proxy (validation answers are never training products): for a random half of the validation queries the answer is
made "seen" (2 of its 5 reviews play its training reviews, the other 3 the query). test-like R@10 = 0.49 x seen half
+ 0.51 x unseen half, by 5-fold cross-validation over the validation queries. The test model is fitted on all
validation queries; at test time the 3/2 review subsampling is drawn --draws times and the scores are summed.
Writes outputs/<name>_scores_{val,test}.npz (val: out-of-fold scores) for sinkhorn_ensemble.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
sys.path.insert(0, str(ROOT))
from common import DEFAULT_DATA_DIR, SEED, load_data, split_train_val, write_submission  # noqa: E402
from cross_encoder import mix_scores  # noqa: E402
from features import FEATURES, N_PROD, N_QUERY, P_SEEN, features, load_scores, review_meta  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Scaler:
    def __init__(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mu, self.sd = np.nanmean(flat, 0), np.nanstd(flat, 0) + 1e-6

    def __call__(self, X):
        return torch.from_numpy(np.nan_to_num((X - self.mu) / self.sd).astype(np.float32))


def second(a, split, qids, cands):
    out = []
    for pat in a.ce2:
        rows, s = load_scores(ROOT / pat.format(split), qids)
        assert (rows == cands).all(), "--ce2 must score the same candidates in the same order"
        out.append(s)
    return out


def add2(X, ce2, mix):
    """Two columns per extra cross-encoder: z(score) and its rank mix."""
    cols = [np.stack([mix_scores(s, 0.0), mix_scores(s, mix)], -1).astype(np.float32) for s in ce2]
    return np.concatenate([X] + cols, -1)


def make(nf, hidden, dropout):
    if hidden == 0:
        return nn.Linear(nf, 1)
    return nn.Sequential(nn.Linear(nf, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, 1))


def fit(X, Y, a):
    """X: (n, K, F) tensor, Y: (n,) gold position (-1: gold not in the list, query skipped)."""
    keep = Y >= 0
    X, Y = X[keep], Y[keep]
    models = []
    for _ in range(a.ensemble):
        m = make(X.shape[-1], a.hidden, a.dropout)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
        m.train()
        for _ in range(a.epochs):
            for b in torch.randperm(len(X)).split(64):
                loss = F.cross_entropy(m(X[b]).squeeze(-1), Y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        models.append(m.eval())
    return models


@torch.no_grad()
def predict(models, X):
    return np.mean([m(X).squeeze(-1).numpy() for m in models], 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", choices=list(FEATURES), default="all")
    p.add_argument("--ce", required=True, help="cross-encoder scores, {} = val/test; rows in first-stage order")
    p.add_argument("--ce2", nargs="*", default=[], help="more cross-encoders over the same candidates: each adds z(score) and its rank mix")
    p.add_argument("--mix", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=64, help="0 = linear scorer")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ensemble", type=int, default=3, help="models from consecutive draws of the seeded RNG, averaged")
    p.add_argument("--draws", type=int, default=10)
    p.add_argument("--name", default="mlp_meta")
    p.add_argument("--no_test", action="store_true")
    a = p.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(8)

    catalog, train, test = load_data(DEFAULT_DATA_DIR)
    id2row = {it["item_id"]: i for i, it in enumerate(catalog)}
    meta = review_meta

    def feats(cands, ce, qm, pm, ce2):
        return add2(features(cands, ce, qm, pm, a.mix, a.features), ce2, a.mix)

    fit_idx, val_idx = split_train_val(len(train), 2000, SEED)
    val = [train[i] for i in val_idx]
    vq = [x["query_id"] for x in val]
    gold = np.array([id2row[x["item_id"]] for x in val])
    rng = np.random.default_rng(SEED)

    # proxy draws (the same seeded RNG calls as ce_fill.py rev --split val)
    seen = rng.random(len(val)) < 0.5
    pmeta = {id2row[train[i]["item_id"]]: meta(train[i])[rng.permutation(5)[:N_PROD]] for i in fit_idx}
    qmeta = []
    for x, g, s in zip(val, gold, seen):
        m = meta(x)[rng.permutation(5)]
        qmeta.append(m[:N_QUERY])
        if s:
            pmeta[g] = m[N_QUERY:N_QUERY + N_PROD]
    cands, ce = load_scores(ROOT / a.ce.format("val"), vq)
    n, K = cands.shape
    ce2 = second(a, "val", vq, cands)
    Xraw = feats(cands, ce, qmeta, pmeta, ce2)
    hit_pos = cands == gold[:, None]
    Y = torch.from_numpy(np.where(hit_pos.any(1), hit_pos.argmax(1), -1))

    def proxy_metrics(S):
        o = np.take_along_axis(cands, np.argsort(-S, 1, kind="stable"), 1)
        hit = (o[:, :10] == gold[:, None]).any(1)
        return {"seen_R@10": float(hit[seen].mean()), "unseen_R@10": float(hit[~seen].mean()),
                "test_like_R@10": float(P_SEEN * hit[seen].mean() + (1 - P_SEEN) * hit[~seen].mean())}

    S_cv = np.zeros((n, K))
    fold = np.arange(n) % 5
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        sc = Scaler(Xraw[tr])
        S_cv[te] = predict(fit(sc(Xraw[tr]), Y[tr], a), sc(Xraw[te]))
    res = {"baseline (mix only)": proxy_metrics(Xraw[..., 0]), "MLP, 5-fold CV": proxy_metrics(S_cv)}
    for k, v in res.items():
        print(f"{k:20s} " + "  ".join(f"{m} {x:.4f}" for m, x in v.items()), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    np.savez_compressed(ROOT / "outputs" / f"{a.name}_scores_val.npz", query_ids=np.array(vq), row_idx=cands, score=S_cv)
    out = {"args": vars(a), "proxy": res}
    if a.no_test:
        with open(ROOT / "results" / f"{a.name}.json", "w", encoding="utf-8") as g:
            json.dump(out, g, indent=2)
        return

    sc = Scaler(Xraw)
    models = fit(sc(Xraw), Y, a)
    tq = [q["query_id"] for q in test]
    tc, tce = load_scores(ROOT / a.ce.format("test"), tq)
    tce2 = second(a, "test", tq, tc)
    all_meta = {id2row[x["item_id"]]: meta(x) for x in train}
    q_all = [meta(q) for q in test]
    S = np.zeros(tc.shape)
    for d in range(a.draws):
        pm = {r: m[rng.permutation(len(m))[:N_PROD]] for r, m in all_meta.items()}
        qm = [m[rng.permutation(len(m))[:N_QUERY]] for m in q_all]
        S += predict(models, sc(feats(tc, tce, qm, pm, tce2)))
    order = np.take_along_axis(tc, np.argsort(-S, 1, kind="stable"), 1)
    ids = np.array([it["item_id"] for it in catalog])
    write_submission(ROOT / "outputs" / f"{a.name}_submission.csv", tq, ids[order[:, :10]], set(ids))
    np.savez_compressed(ROOT / "outputs" / f"{a.name}_scores_test.npz", query_ids=np.array(tq), row_idx=tc, score=S)
    base = np.take_along_axis(tc, np.argsort(-mix_scores(tce, a.mix), 1, kind="stable"), 1)
    train_rows = list(all_meta)
    out["test_top1_train_share"] = {"before": float(np.isin(base[:, 0], train_rows).mean()),
                                    "after": float(np.isin(order[:, 0], train_rows).mean())}
    out["test_top10_overlap_with_base"] = float(np.mean([len(set(x[:10]) & set(y[:10])) / 10 for x, y in zip(order, base)]))
    with open(ROOT / "results" / f"{a.name}.json", "w", encoding="utf-8") as g:
        json.dump(out, g, indent=2)
    print("test:", out["test_top1_train_share"], "top-10 overlap with base", round(out["test_top10_overlap_with_base"], 3))


if __name__ == "__main__":
    main()
