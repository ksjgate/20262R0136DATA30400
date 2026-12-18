"""Shared utilities: seeding, data loading, text cleaning, tokenization, evaluation, submission I/O."""
import csv
import html
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np

SEED = 42
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT.parent  # catalog.json etc. live in the project root
TOP_K = 10


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # BM25 itself does not need PyTorch
        pass


# ----------------------------------------------------------------------------- data
def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data(data_dir: Path = DEFAULT_DATA_DIR):
    data_dir = Path(data_dir)
    catalog = load_json(data_dir / "catalog.json")
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    assert len(catalog) == 50_000 and len(train) == 20_000 and len(test) == 19_858
    return catalog, train, test


def split_train_val(n_train: int, n_val: int = 2000, seed: int = SEED):
    """Fixed hold-out split of train_gold.json, shared by every method in the project."""
    rng = random.Random(seed)
    val_idx = sorted(rng.sample(range(n_train), n_val))
    val_set = set(val_idx)
    train_idx = [i for i in range(n_train) if i not in val_set]
    return train_idx, val_idx


def candidate_mask(catalog, excluded_item_ids) -> np.ndarray:
    """Boolean mask over catalog rows; False for items that can never be an answer."""
    excluded = set(excluded_item_ids)
    return np.array([item["item_id"] not in excluded for item in catalog], dtype=bool)


# ----------------------------------------------------------------------------- text
_TAG = re.compile(r"<[^>]+>")
_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_ASIN = re.compile(r"\[\[ASIN:\s*\w+\s*([^\]]*)\]\]")  # keep the linked product name, drop the code
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = _VIDEO.sub(" ", text)
    text = _ASIN.sub(r" \1 ", text)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    # fold accents (e.g. "Décor" -> "Decor") so they survive the ASCII tokenizer
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return _SPACE.sub(" ", text).strip()


_TOKEN = re.compile(r"[a-z0-9]+")


class Tokenizer:
    """Lowercase alphanumeric tokens, optional English stop-word removal and Snowball stemming."""

    def __init__(self, stem: bool = True, remove_stopwords: bool = True):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        self.stemmer = None
        if stem:
            import Stemmer

            self.stemmer = Stemmer.Stemmer("english")
        self.stopwords = set(ENGLISH_STOP_WORDS) if remove_stopwords else set()
        self._cache = {}

    def _norm(self, tok: str):
        out = self._cache.get(tok)
        if out is None:
            if tok in self.stopwords or (len(tok) < 2 and not tok.isdigit()):
                out = ""
            else:
                out = self.stemmer.stemWord(tok) if self.stemmer else tok
            self._cache[tok] = out
        return out

    def __call__(self, text: str):
        toks = (self._norm(t) for t in _TOKEN.findall(clean_text(text).lower()))
        return [t for t in toks if t]


# ----------------------------------------------------------------------------- metrics
def retrieval_metrics(ranked_idx: np.ndarray, gold_idx: np.ndarray, ks=(1, 10, 50, 100)) -> dict:
    """ranked_idx: (n, K) catalog row indices, best first; gold_idx: (n,) catalog row index."""
    hits = ranked_idx == gold_idx[:, None]
    found = hits.any(axis=1)
    rank = np.where(found, hits.argmax(axis=1) + 1, 0)
    out = {}
    for k in ks:
        if k <= ranked_idx.shape[1]:
            out[f"R@{k}"] = float(((rank > 0) & (rank <= k)).mean())
    rr10 = np.where((rank > 0) & (rank <= 10), 1.0 / np.maximum(rank, 1), 0.0)
    out["MRR@10"] = float(rr10.mean())
    return out


# ----------------------------------------------------------------------------- submission
def write_submission(path: Path, query_ids, ranked_item_ids, catalog_ids=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for qid, items in zip(query_ids, ranked_item_ids):
            items = list(items)[:TOP_K]
            assert len(items) == TOP_K and len(set(items)) == TOP_K, qid
            if catalog_ids is not None:
                assert all(i in catalog_ids for i in items), qid
            writer.writerow([qid] + items)
