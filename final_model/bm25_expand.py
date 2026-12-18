"""BM25 with document expansion: a training product's own reviews are added to its text.

    python bm25_expand.py --dense ctrsyn     # -> outputs/rrf3x_ctrsyn_top100_test.npz (test candidates of the final model)

Proxy (validation answers are never training products, so plain validation cannot measure this): for a random half of
the validation queries the answer is made "seen" with 2 of its 5 reviews as document text; every query uses the other 3
reviews for BM25, and other training products also get 2 random reviews. test-like = 0.49 seen + 0.51 unseen.
The expansion weight is chosen by the test-like R@10 of the fusion RRF(BM25, LTR, dense) with weights 0.4/0.2/0.4, k=30.
Test: all 20,000 training products with their 5 reviews, weight * 2/5 to keep the same amount of added text; the
fused top-100 is saved as the test candidates.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
sys.path.insert(0, str(ROOT))
import bm25  # noqa: E402

bm25.FIELDS = bm25.FIELDS + ("real",)
from biencoder import BM25_CFG  # noqa: E402
from common import DEFAULT_DATA_DIR, SEED, Tokenizer, load_data, split_train_val, write_submission  # noqa: E402
from fuse import RUNS, fusion_spec, load_run, rrf  # noqa: E402

W, K_RRF, P_SEEN = (0.4, 0.2, 0.4), 30, 0.49
WEIGHTS = (0.0, 0.1, 0.25, 0.5)
cfg = json.loads(BM25_CFG.read_text(encoding="utf-8"))


def index(catalog, real):
    docs = [dict(it, real=real.get(it["item_id"], "")) for it in catalog]
    return bm25.BM25Retriever(docs, Tokenizer(stem=cfg["stem"], remove_stopwords=cfg["stopwords"]))


def search(r, instances, w):
    r.build({**cfg["fields"], "real": w}, cfg["k1"], cfg["b"])
    return r.search(r.encode_queries(instances, cfg["query"]), k=100)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dense", default="ctrsyn", help="dense run of the fusion (fuse.py RUNS key or COMBOS name)")
    dense = p.parse_args().dense
    suf = "_" + dense
    catalog, train, test = load_data(DEFAULT_DATA_DIR)
    id2row = {it["item_id"]: i for i, it in enumerate(catalog)}
    fit_idx, val_idx = split_train_val(len(train), 2000, SEED)
    val = [train[i] for i in val_idx]
    vq = [x["query_id"] for x in val]
    gold = np.array([id2row[x["item_id"]] for x in val])
    rng = np.random.default_rng(SEED)
    seen = rng.random(len(val)) < 0.5
    text = lambda x, js: " ".join(x["reviews"][j]["text"] for j in js)  # noqa: E731
    real = {train[i]["item_id"]: text(train[i], rng.permutation(5)[:2]) for i in fit_idx}
    short = []
    for x, s in zip(val, seen):
        p = rng.permutation(5)
        short.append({"query_id": x["query_id"], "reviews": [x["reviews"][j] for j in p[:3]]})
        if s:
            real[x["item_id"]] = text(x, p[3:])
    runs, W = fusion_spec(dense)
    other = [load_run(str(RUNS[r]).format("val"), vq) for r in runs[1:]]

    def score(L, k=10):
        h = (L[:, :k] == gold[:, None]).any(1)
        return float(h[seen].mean()), float(h[~seen].mean()), float(P_SEEN * h[seen].mean() + (1 - P_SEEN) * h[~seen].mean())

    res, best = {}, None
    r = index(catalog, real)
    for w in WEIGHTS:
        b = search(r, short, w)
        f = rrf([b] + other, W, K_RRF)
        out = {"bm25": score(b), "rrf3": score(f), "rrf3_R@100": score(f, 100)}
        res[str(w)] = out
        print(f"w={w}: " + " | ".join(f"{k} seen {v[0]:.4f} unseen {v[1]:.4f} test-like {v[2]:.4f}" for k, v in out.items()),
              flush=True)
        if best is None or out["rrf3"][2] > best[0]:
            best = (out["rrf3"][2], w)
    w = best[1]
    print("chosen weight (by RRF test-like):", w)

    tq = [x["query_id"] for x in test]
    full = {x["item_id"]: text(x, range(5)) for x in train}
    b = search(index(catalog, full), test, w * 2 / 5)
    f = rrf([b] + [load_run(str(RUNS[k]).format("test"), tq) for k in runs[1:]], W, K_RRF)
    ids = np.array([it["item_id"] for it in catalog])
    np.savez_compressed(ROOT / "outputs" / f"rrf3x{suf}_top100_test.npz", query_ids=np.array(tq), row_idx=f,
                        score=np.zeros(f.shape, np.float32))
    write_submission(ROOT / "outputs" / f"rrf3x{suf}_submission.csv", tq, ids[f[:, :10]], set(ids))
    with open(ROOT / "results" / f"bm25_expand{suf}.json", "w", encoding="utf-8") as g:
        json.dump({"proxy_seen_unseen_testlike": res, "weight": w}, g, indent=2)


if __name__ == "__main__":
    main()
