"""Sparse-matrix BM25 over catalog metadata.

Each catalog field (title, store, features, description) is tokenized once into its own
term-count matrix. A document's term frequency is the weighted sum of its field counts
(a BM25F-style simplification), so field weights, k1 and b can be changed without
re-tokenizing. Scoring all queries against all 50k products is one sparse matrix product.
"""
import numpy as np
import scipy.sparse as sp

FIELDS = ("title", "store", "features", "description")
QUERY_MODES = ("tf", "log", "rdf", "binary")


class BM25Retriever:
    def __init__(self, catalog, tokenizer):
        self.tokenizer = tokenizer
        self.n_docs = len(catalog)
        field_tokens = {f: [tokenizer(item.get(f) or "") for item in catalog] for f in FIELDS}
        self.vocab = {}
        for f in FIELDS:
            for toks in field_tokens[f]:
                for t in toks:
                    if t not in self.vocab:
                        self.vocab[t] = len(self.vocab)
        self.field_tf = {f: self._count_matrix(field_tokens[f]) for f in FIELDS}
        self.W_T = None  # (V, N) BM25 term weights, set by build()

    def _count_matrix(self, token_lists) -> sp.csr_matrix:
        indptr, indices = [0], []
        for toks in token_lists:
            indices.extend(self.vocab[t] for t in toks if t in self.vocab)
            indptr.append(len(indices))
        m = sp.csr_matrix(
            (np.ones(len(indices), np.float32), np.asarray(indices, np.int32), np.asarray(indptr, np.int64)),
            shape=(len(token_lists), len(self.vocab)),
        )
        m.sum_duplicates()
        return m

    # ------------------------------------------------------------------ index side
    def build(self, field_weights: dict, k1: float = 1.2, b: float = 0.75) -> None:
        tf = None
        for f, w in field_weights.items():
            if w > 0:
                tf = w * self.field_tf[f] if tf is None else tf + w * self.field_tf[f]
        tf = tf.tocsr()
        tf.eliminate_zeros()
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))  # Lucene variant, always >= 0
        norm = np.repeat(k1 * (1.0 - b + b * dl / avgdl), np.diff(tf.indptr))
        data = idf[tf.indices] * tf.data * (k1 + 1.0) / (tf.data + norm)
        W = sp.csr_matrix((data.astype(np.float32), tf.indices, tf.indptr), shape=tf.shape)
        self.W_T = W.T.tocsr()

    # ------------------------------------------------------------------ query side
    def review_matrix(self, instances):
        """Returns (R, A): R is (n_reviews, V) term counts, A is (n_instances, n_reviews) membership."""
        texts = [r["text"] for inst in instances for r in inst["reviews"]]
        R = self._count_matrix([self.tokenizer(t) for t in texts])
        lens = np.array([len(inst["reviews"]) for inst in instances])
        A = sp.csr_matrix(
            (np.ones(len(texts), np.float32), np.arange(len(texts)), np.concatenate([[0], np.cumsum(lens)])),
            shape=(len(instances), len(texts)),
        )
        return R, A

    @staticmethod
    def query_weights(R, A, mode: str = "tf") -> sp.csr_matrix:
        """How the five reviews are merged into one query vector.

        tf     : term counts over the concatenated reviews
        log    : 1 + log(tf)
        rdf    : number of the five reviews that mention the term (1..5)
        binary : 1 if any review mentions the term
        """
        if mode == "rdf":
            Rb = R.copy()
            Rb.data[:] = 1.0
            return (A @ Rb).tocsr()
        Q = (A @ R).tocsr()
        if mode == "log":
            Q.data = 1.0 + np.log(Q.data)
        elif mode == "binary":
            Q.data[:] = 1.0
        elif mode != "tf":
            raise ValueError(mode)
        return Q

    def encode_queries(self, instances, mode: str = "tf"):
        R, A = self.review_matrix(instances)
        return self.query_weights(R, A, mode)

    # ------------------------------------------------------------------ search
    def search(self, Q, k: int = 100, mask: np.ndarray = None, batch_size: int = 1000):
        """Top-k catalog rows per query. mask[i] == False removes catalog row i from the ranking."""
        Q = Q.astype(np.float32).tocsr()
        n = Q.shape[0]
        top_idx = np.empty((n, k), np.int32)
        top_score = np.empty((n, k), np.float32)
        for s in range(0, n, batch_size):
            S = (Q[s : s + batch_size] @ self.W_T).toarray()
            if mask is not None:
                S[:, ~mask] = -np.inf
            part = np.argpartition(-S, k, axis=1)[:, :k]
            part_score = np.take_along_axis(S, part, axis=1)
            order = np.argsort(-part_score, axis=1, kind="stable")
            top_idx[s : s + batch_size] = np.take_along_axis(part, order, axis=1)
            top_score[s : s + batch_size] = np.take_along_axis(part_score, order, axis=1)
        return top_idx, top_score
