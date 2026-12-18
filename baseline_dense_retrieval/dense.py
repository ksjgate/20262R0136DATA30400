"""BERT bi-encoder utilities shared by the dense-retrieval and fine-tuning baselines.

- product text  : cleaned metadata fields joined into one passage
- query vector  : each of the five reviews is encoded separately and the review vectors are averaged
                  ("mean"), or the reviews are concatenated into one 512-token passage ("concat")
- search        : cosine similarity, exact top-k on the GPU over all 50,000 products
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
from common import clean_text  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALL_FIELDS = ("title", "store", "features", "description")


def doc_text(item: dict, fields=ALL_FIELDS) -> str:
    parts = [clean_text(item.get(f) or "") for f in fields]
    return ". ".join(p for p in parts if p)


def review_texts(instance: dict):
    return [clean_text(r["text"]) for r in instance["reviews"]]


def pool(hidden: torch.Tensor, mask: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "cls":
        return hidden[:, 0]
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-6)


class BertEncoder(torch.nn.Module):
    """One BERT shared by queries (reviews) and documents (products)."""

    def __init__(self, name_or_path: str = "bert-base-uncased", pooling: str = "mean"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path)
        self.pooling = pooling

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size

    def tokenize(self, texts, max_len: int):
        return self.tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")

    def forward(self, batch) -> torch.Tensor:
        hidden = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        return pool(hidden, batch["attention_mask"], self.pooling)

    @torch.no_grad()
    def encode(self, texts, max_len: int, batch_size: int = 256) -> torch.Tensor:
        """L2-normalized embeddings (n, dim) in float16 on DEVICE; length-sorted batches limit padding."""
        was_training = self.training
        self.eval()
        order = np.argsort([-len(t) for t in texts], kind="stable")
        out = torch.empty(len(texts), self.dim, dtype=torch.float16, device=DEVICE)
        for s in range(0, len(texts), batch_size):
            ids = order[s : s + batch_size]
            batch = self.tokenize([texts[i] for i in ids], max_len).to(DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                emb = self(batch)
            out[torch.as_tensor(ids, device=DEVICE)] = F.normalize(emb.float(), dim=-1).half()
        self.train(was_training)
        return out


def encode_catalog(encoder: BertEncoder, catalog, fields=ALL_FIELDS, max_len: int = 256, batch_size: int = 256):
    return encoder.encode([doc_text(it, fields) for it in catalog], max_len, batch_size)


def encode_instances(encoder: BertEncoder, instances, mode: str = "mean", max_len: int = 128, batch_size: int = 512):
    """Query vectors (n, dim), L2-normalized."""
    if mode == "concat":
        texts = [" ".join(review_texts(inst)) for inst in instances]
        return encoder.encode(texts, 512, batch_size // 4)
    if mode != "mean":
        raise ValueError(mode)
    texts = [t for inst in instances for t in review_texts(inst)]
    lens = torch.tensor([len(inst["reviews"]) for inst in instances], device=DEVICE)
    E = encoder.encode(texts, max_len, batch_size).float()
    owner = torch.repeat_interleave(torch.arange(len(instances), device=DEVICE), lens)
    Q = torch.zeros(len(instances), E.shape[1], device=DEVICE).index_add_(0, owner, E) / lens[:, None]
    return F.normalize(Q, dim=-1).half()


@torch.no_grad()
def search(Q: torch.Tensor, D: torch.Tensor, k: int = 100, batch_size: int = 1024):
    """Exact cosine top-k. Returns numpy (row_idx int32, score float32), best first."""
    D = D.float()
    idx, score = [], []
    for s in range(0, Q.shape[0], batch_size):
        S = Q[s : s + batch_size].float() @ D.T
        sc, ix = S.topk(k, dim=1)
        idx.append(ix.int().cpu().numpy())
        score.append(sc.cpu().numpy())
    return np.concatenate(idx), np.concatenate(score)
