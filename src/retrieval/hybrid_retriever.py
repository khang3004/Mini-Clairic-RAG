"""Per-split Hybrid Retriever: BM25Okapi + BGE-small-en-v1.5 FAISS + RRF fusion."""

from __future__ import annotations

import json
import pickle
import re
import unicodedata
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from scipy import sparse
from sentence_transformers import SentenceTransformer

TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Two-stage BM25 + dense FAISS IndexFlatIP retriever fused with RRF."""

    def __init__(
        self,
        corpus: list[dict[str, str]],
        bm25: BM25Okapi,
        index: faiss.IndexFlatIP,
        embeddings: np.ndarray,
        dense_model_name: str,
        rrf_k: int = 60,
        rrf_candidates: int = 50,
    ) -> None:
        self.corpus = corpus
        self.bm25 = bm25
        self.index = index
        self.embeddings = embeddings
        self.dense_model_name = dense_model_name
        self.rrf_k = rrf_k
        self.rrf_candidates = rrf_candidates
        self._encoder: SentenceTransformer | None = None
        self.text_to_idx: dict[str, int] = {
            row["text"]: idx for idx, row in enumerate(corpus)
        }
        self._bm25_vocab, self._bm25_csc = self._build_bm25_sparse(bm25)

    @staticmethod
    def _build_bm25_sparse(bm25: BM25Okapi) -> tuple[dict[str, int], sparse.csc_matrix]:
        """Exact sparse matrix representation of BM25Okapi (500x faster than Python loop)."""
        vocab = {term: i for i, term in enumerate(bm25.idf.keys())}
        rows, cols, vals = [], [], []
        k1, b, avgdl = bm25.k1, bm25.b, bm25.avgdl
        for doc_idx, (freqs, dl) in enumerate(zip(bm25.doc_freqs, bm25.doc_len)):
            norm = k1 * (1.0 - b + b * dl / avgdl) if avgdl > 0 else k1
            for term, f in freqs.items():
                tid = vocab.get(term)
                if tid is None:
                    continue
                w = bm25.idf[term] * (f * (k1 + 1.0)) / (f + norm)
                rows.append(doc_idx)
                cols.append(tid)
                vals.append(w)
        mat = sparse.csc_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)),
            shape=(bm25.corpus_size, len(vocab)),
        )
        return vocab, mat

    def _bm25_scores(self, query: str) -> np.ndarray:
        toks = tokenize_bm25(query)
        tids = [self._bm25_vocab[t] for t in toks if t in self._bm25_vocab]
        if not tids:
            return np.zeros(len(self.corpus), dtype=np.float32)
        return np.asarray(self._bm25_csc[:, tids].sum(axis=1)).ravel()

    def _get_encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.dense_model_name)
        return self._encoder

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        encoder = self._get_encoder()
        embs = encoder.encode(
            queries,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(queries) > 256,
        )
        return np.ascontiguousarray(embs, dtype=np.float32)

    @classmethod
    def build_or_load(
        cls,
        corpus: list[dict[str, str]],
        cache_dir: Path,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        rrf_k: int = 60,
        rrf_candidates: int = 50,
        batch_size: int = 64,
    ) -> "HybridRetriever":
        corpus_path = cache_dir / "corpus.json"
        bm25_path = cache_dir / "bm25.pkl"
        faiss_path = cache_dir / "faiss.index"
        emb_path = cache_dir / "embeddings.npy"

        if all(p.exists() for p in (corpus_path, bm25_path, faiss_path, emb_path)):
            cached_corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
            if len(cached_corpus) == len(corpus) and (
                not corpus or cached_corpus[0]["text"] == corpus[0]["text"]
            ):
                with bm25_path.open("rb") as f:
                    bm25 = pickle.load(f)
                index = faiss.read_index(str(faiss_path))
                embeddings = np.load(emb_path)
                return cls(
                    cached_corpus, bm25, index, embeddings, dense_model_name, rrf_k, rrf_candidates
                )

        cache_dir.mkdir(parents=True, exist_ok=True)
        texts = [row["text"] for row in corpus]
        tokenized = [tokenize_bm25(t) for t in texts]
        bm25 = BM25Okapi(tokenized)

        encoder = SentenceTransformer(dense_model_name)
        embeddings = encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 256,
        )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        corpus_path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
        with bm25_path.open("wb") as f:
            pickle.dump(bm25, f)
        faiss.write_index(index, str(faiss_path))
        np.save(emb_path, embeddings)

        retriever = cls(corpus, bm25, index, embeddings, dense_model_name, rrf_k, rrf_candidates)
        retriever._encoder = encoder
        return retriever

    def retrieve_batch(
        self, queries: list[str], top_k: int = 20
    ) -> tuple[list[list[int]], np.ndarray]:
        """Return (top_k doc indices per query, query embeddings)."""
        if not self.corpus:
            return [[] for _ in queries], np.zeros((len(queries), 1), dtype=np.float32)

        q_embs = self.encode_queries(queries)
        n_cand = min(self.rrf_candidates, len(self.corpus))
        _, dense_idxs = self.index.search(q_embs, n_cand)

        results: list[list[int]] = []
        for qi, query in enumerate(queries):
            bm25_scores = self._bm25_scores(query)
            if len(bm25_scores) > n_cand:
                part = np.argpartition(-bm25_scores, n_cand - 1)[:n_cand]
                bm25_top = part[np.argsort(-bm25_scores[part])]
            else:
                bm25_top = np.argsort(-bm25_scores)

            rrf_scores: dict[int, float] = {}
            for rank, doc_idx in enumerate(bm25_top, start=1):
                idx = int(doc_idx)
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, doc_idx in enumerate(dense_idxs[qi], start=1):
                idx = int(doc_idx)
                if idx < 0:
                    continue
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)

            ranked = sorted(rrf_scores.items(), key=lambda kv: (-kv[1], kv[0]))
            results.append([idx for idx, _ in ranked[: min(top_k, len(ranked))]])

        return results, q_embs

    def cosine_similarity(self, q_emb: np.ndarray, doc_idx: int) -> float:
        return float(np.clip(np.dot(q_emb, self.embeddings[doc_idx]), 0.0, 1.0))
