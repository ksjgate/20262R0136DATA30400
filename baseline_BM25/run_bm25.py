"""BM25 baseline: review-to-product matching.

    python run_bm25.py tune      # staged grid search on the held-out validation split
    python run_bm25.py predict   # final config -> validation report, Kaggle CSVs, top-100 candidates

Validation protocol (shared with every later method): 2,000 train instances held out with seed 42,
ranked against the full 50,000-product catalog. Removing the train products from the test candidates
was tried and rejected on Kaggle (public R@10 0.316 vs 0.579): many test answers are train products.
That variant is still written as an ablation (`*_excl_train`).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from bm25 import FIELDS, QUERY_MODES, BM25Retriever
from common import (
    DEFAULT_DATA_DIR,
    ROOT,
    SEED,
    Tokenizer,
    candidate_mask,
    load_data,
    retrieval_metrics,
    set_seed,
    split_train_val,
    write_submission,
)

RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = ROOT / "outputs"
BEST_CONFIG = RESULTS_DIR / "bm25_best_config.json"

BASE_CONFIG = {
    "stem": True,
    "stopwords": True,
    "fields": {"title": 1.0, "store": 1.0, "features": 1.0, "description": 1.0},
    "query": "tf",
    "k1": 1.2,
    "b": 0.75,
}


def describe(cfg: dict) -> str:
    fw = ",".join(f"{f[0]}{cfg['fields'].get(f, 0):g}" for f in FIELDS)
    return (
        f"stem={int(cfg['stem'])} stop={int(cfg['stopwords'])} fields[{fw}] "
        f"query={cfg['query']} k1={cfg['k1']:g} b={cfg['b']:g}"
    )


class Validator:
    def __init__(self, data_dir, n_val):
        self.catalog, self.train, self.test = load_data(data_dir)
        _, val_idx = split_train_val(len(self.train), n_val, SEED)
        self.val = [self.train[i] for i in val_idx]
        self.id2row = {it["item_id"]: i for i, it in enumerate(self.catalog)}
        self.gold = np.array([self.id2row[q["item_id"]] for q in self.val])
        # ablation only: candidate pools without train products (32k for val, 30k for test)
        val_items = {q["item_id"] for q in self.val}
        self.val_mask_excl = candidate_mask(self.catalog, [t["item_id"] for t in self.train if t["item_id"] not in val_items])
        self.test_mask_excl = candidate_mask(self.catalog, [t["item_id"] for t in self.train])
        self._retrievers = {}
        self._reviews = {}

    def retriever(self, cfg) -> BM25Retriever:
        key = (cfg["stem"], cfg["stopwords"])
        if key not in self._retrievers:
            self._retrievers[key] = BM25Retriever(self.catalog, Tokenizer(stem=cfg["stem"], remove_stopwords=cfg["stopwords"]))
            self._reviews[key] = self._retrievers[key].review_matrix(self.val)
        return self._retrievers[key]

    def evaluate(self, cfg, exclude_train=False) -> dict:
        retr = self.retriever(cfg)
        retr.build(cfg["fields"], cfg["k1"], cfg["b"])
        R, A = self._reviews[(cfg["stem"], cfg["stopwords"])]
        idx, _ = retr.search(retr.query_weights(R, A, cfg["query"]), k=100,
                             mask=self.val_mask_excl if exclude_train else None)
        return retrieval_metrics(idx, self.gold)


# ----------------------------------------------------------------------------- tune
def tune(args):
    set_seed()
    v = Validator(args.data_dir, args.n_val)
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    key = lambda r: (r["metrics"]["R@10"], r["metrics"]["MRR@10"])

    def run_stage(stage, configs):
        stage_rows = []
        for cfg in configs:
            t = time.time()
            m = v.evaluate(cfg)
            row = {"stage": stage, "config": cfg, "desc": describe(cfg), "metrics": m}
            rows.append(row)
            stage_rows.append(row)
            print(f"[{stage:12s}] R@10={m['R@10']:.4f} R@100={m['R@100']:.4f} MRR@10={m['MRR@10']:.4f} "
                  f"({time.time() - t:4.1f}s)  {row['desc']}", flush=True)
        return max(stage_rows, key=key)["config"]

    def variants(cfg, **changes):
        out = []
        for k, values in changes.items():
            for val in values:
                c = json.loads(json.dumps(cfg))
                c[k] = val
                out.append(c)
        return out

    def search_round(best, r):
        # 1) tokenization
        best = run_stage(f"r{r}/tokenizer", [
            {**best, "stem": False, "stopwords": True},
            {**best, "stem": True, "stopwords": True},
            {**best, "stem": True, "stopwords": False},
        ])
        # 2) how the five reviews are merged into a query
        best = run_stage(f"r{r}/query", variants(best, query=list(QUERY_MODES)))
        # 3) which metadata fields are indexed (round 1 only: an ablation, weights are tuned below)
        if r == 1:
            field_sets = [
                {"title": 1.0},
                {"title": 1.0, "store": 1.0},
                {"title": 1.0, "store": 1.0, "features": 1.0},
                {"title": 1.0, "store": 1.0, "features": 1.0, "description": 1.0},
            ]
            best = run_stage(f"r{r}/fields", variants(best, fields=field_sets))
        # 4) field weights (term-frequency boost for short, precise fields)
        grids = {"title": (1.0, 2.0, 3.0, 5.0), "store": (0.0, 1.0, 2.0, 3.0),
                 "features": (0.5, 1.0, 1.5), "description": (0.0, 0.25, 0.5, 1.0)}
        for field, grid in grids.items():
            if field in best["fields"]:
                fw = best["fields"]
                best = run_stage(f"r{r}/w_{field}", variants(best, fields=[{**fw, field: w} for w in grid]))
        # 5) BM25 parameters
        best = run_stage(f"r{r}/k1_b", [{**best, "k1": k1, "b": b}
                                         for k1 in (0.9, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
                                         for b in (0.5, 0.75, 0.9, 1.0)])
        return best

    # two rounds of coordinate search: round 1 doubles as the ablation table,
    # round 2 re-checks every choice under the BM25 parameters found in round 1
    best = dict(BASE_CONFIG)
    for r in range(1, args.rounds + 1):
        best = search_round(best, r)

    # candidate-pool ablation for the final configuration
    m_ex = v.evaluate(best, exclude_train=True)
    rows.append({"stage": "pool=excl-train", "config": best,
                 "desc": describe(best) + " | 32k pool without train products", "metrics": m_ex})
    print(f"[pool=excl-train] R@10={m_ex['R@10']:.4f}  {describe(best)}")

    with open(RESULTS_DIR / "bm25_tuning.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(RESULTS_DIR / "bm25_tuning.md", "w", encoding="utf-8") as f:
        f.write(f"# BM25 tuning on validation split (n={args.n_val}, seed={SEED})\n\n")
        f.write("Stages run in order; each stage starts from the best config of the previous one.\n\n")
        f.write("| stage | config | R@1 | R@10 | R@50 | R@100 | MRR@10 |\n|---|---|---|---|---|---|---|\n")
        for r in rows:
            m = r["metrics"]
            f.write(f"| {r['stage']} | `{r['desc']}` | {m['R@1']:.4f} | {m['R@10']:.4f} | "
                    f"{m['R@50']:.4f} | {m['R@100']:.4f} | {m['MRR@10']:.4f} |\n")
    with open(BEST_CONFIG, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    print(f"\nbest: {describe(best)}\nsaved {BEST_CONFIG.relative_to(ROOT)}")


# ----------------------------------------------------------------------------- predict
def predict(args):
    set_seed()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else BASE_CONFIG
    print("config:", describe(cfg))
    v = Validator(args.data_dir, args.n_val)
    retr = v.retriever(cfg)
    retr.build(cfg["fields"], cfg["k1"], cfg["b"])
    catalog_ids = np.array([it["item_id"] for it in v.catalog])
    OUTPUT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    report = {"config": cfg}
    for name, excl in (("val_pool50k", False), ("val_pool32k_excl_train", True)):
        report[name] = v.evaluate(cfg, exclude_train=excl)
        print(name, report[name])

    def dump(name, instances):
        Q = retr.encode_queries(instances, cfg["query"])
        idx, score = retr.search(Q, k=100)
        np.savez_compressed(OUTPUT_DIR / f"bm25_top100_{name}.npz",
                            query_ids=np.array([q["query_id"] for q in instances]), row_idx=idx, score=score)
        return idx

    # test submission over the full catalog
    test_qids = [q["query_id"] for q in v.test]
    idx = dump("test", v.test)
    write_submission(OUTPUT_DIR / "bm25_submission.csv", test_qids, catalog_ids[idx[:, :10]], set(catalog_ids))
    # ablation: train products removed from the candidates (Kaggle showed this hurts)
    idx_ex, _ = retr.search(retr.encode_queries(v.test, cfg["query"]), k=10, mask=v.test_mask_excl)
    write_submission(OUTPUT_DIR / "bm25_submission_excl_train.csv", test_qids, catalog_ids[idx_ex], set(catalog_ids))

    # candidates for later re-ranking / hard-negative mining
    dump("val", v.val)
    dump("train", v.train)

    with open(RESULTS_DIR / "bm25_final_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("wrote outputs/bm25_submission.csv and outputs/bm25_submission_excl_train.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["tune", "predict"])
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--rounds", type=int, default=2, help="coordinate-search rounds for `tune`")
    p.add_argument("--config", type=Path, default=BEST_CONFIG)
    args = p.parse_args()
    tune(args) if args.stage == "tune" else predict(args)


if __name__ == "__main__":
    main()
