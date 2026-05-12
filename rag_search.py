"""
RAG Search Engine
=================
Two-stage hybrid retrieval in a single class.

  ┌─────────────────────────────────────────────────────────┐
  │  engine.add("some text")          ← store any string    │
  │  results = engine.search("query") ← hybrid retrieval    │
  │  results.show()                   ← pretty-print        │
  └─────────────────────────────────────────────────────────┘

Retrieval strategy
──────────────────
  Top 3  → Similarity search  (TF-IDF cosine, bigrams)
             Fast, keyword-aware.  Catches exact terms, names, codes.

  Next 3 → Semantic search    (sentence-transformer embeddings)
             Meaning-aware.  Finds paraphrases and related concepts
             even when no words overlap.

Install
───────
  pip install scikit-learn sentence-transformers numpy

  First .add() or .search() downloads the model (~80 MB) automatically.
  Swap the model via model_name=:
      all-MiniLM-L6-v2   ← default, small & fast
      all-mpnet-base-v2  ← slower, higher quality
      BAAI/bge-base-en   ← strong open-source alternative
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import List, Optional, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── result containers ────────────────────────────────────────────────────────

@dataclass
class Hit:
    text:   str
    score:  float
    method: str    # "similarity" | "semantic"
    rank:   int    # position within its group
    index:  int    # original document index in the corpus


@dataclass
class SearchResults:
    query:           str
    similarity_hits: List[Hit] = field(default_factory=list)
    semantic_hits:   List[Hit] = field(default_factory=list)

    def show(self) -> None:
        bar = "─" * 68
        print(f"\n{bar}")
        print(f"  Query : \"{self.query}\"")
        print(bar)

        print("\n  ● Similarity Search  (TF-IDF cosine)")
        if self.similarity_hits:
            for h in self.similarity_hits:
                snippet = textwrap.shorten(h.text, width=60, placeholder="…")
                print(f"    [{h.rank}] score={h.score:.3f}  {snippet}")
        else:
            print("    (no results)")

        print("\n  ● Semantic Search  (dense embeddings)")
        if self.semantic_hits:
            for h in self.semantic_hits:
                snippet = textwrap.shorten(h.text, width=60, placeholder="…")
                print(f"    [{h.rank}] score={h.score:.3f}  {snippet}")
        else:
            print("    (no results)")

        print(f"{bar}\n")

    def all_hits(self) -> List[Hit]:
        return self.similarity_hits + self.semantic_hits


# ── core engine ──────────────────────────────────────────────────────────────

class RAGSearchEngine:
    """
    Parameters
    ----------
    model_name : str
        Sentence-transformers model for semantic search.
    similarity_top_k : int
        Number of TF-IDF results (default 3).
    semantic_top_k : int
        Number of semantic results (default 3).
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_top_k: int = 3,
        semantic_top_k: int = 3,
        show_progress_bar: bool = True,
    ) -> None:
        self._model_name        = model_name
        self._sim_k             = similarity_top_k
        self._sem_k             = semantic_top_k
        self._show_progress     = show_progress_bar
        self._docs: List[str]   = []
        # Stacked embedding matrix (shape: n_docs × embed_dim).
        # Rebuilt incrementally; avoids np.vstack on every search call.
        self._emb_matrix: Optional[np.ndarray] = None
        # Cached TF-IDF vectorizer fitted on the current corpus.
        # Invalidated whenever a new document is added.
        self._tfidf: Optional[TfidfVectorizer]   = None
        self._tfidf_matrix                        = None   # sparse, shape n×vocab
        self._model                               = None   # lazy-loaded

    # ── public API ────────────────────────────────────────────────────────────

    def add(self, text: str) -> None:
        """Store a single string. Its embedding is computed immediately."""
        text = text.strip()
        if not text:
            raise ValueError("Cannot store an empty string.")
        self._docs.append(text)
        new_emb = self._encode(text).reshape(1, -1)
        self._emb_matrix = (
            np.vstack([self._emb_matrix, new_emb])
            if self._emb_matrix is not None
            else new_emb
        )
        self._invalidate_tfidf_cache()

    def add_batch(self, texts: List[str]) -> None:
        """Store multiple strings in one call (batched embedding — faster)."""
        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            return
        self._docs.extend(texts)
        batch_embs = self._get_model().encode(
            texts,
            show_progress_bar=self._show_progress,
            convert_to_numpy=True,
        )
        self._emb_matrix = (
            np.vstack([self._emb_matrix, batch_embs])
            if self._emb_matrix is not None
            else np.array(batch_embs)
        )
        self._invalidate_tfidf_cache()

    def search(self, query: str) -> SearchResults:
        """
        Retrieve documents for a query.

        Returns SearchResults with:
          .similarity_hits  → top-k by TF-IDF cosine similarity
          .semantic_hits    → next-k by embedding cosine similarity
                             (not already returned in similarity_hits)
        """
        query = query.strip()
        if not self._docs:
            print("No documents stored yet. Call .add() first.")
            return SearchResults(query=query)

        sim_hits   = self._tfidf_search(query)
        taken_idxs = {h.index for h in sim_hits}   # true corpus indices
        sem_hits   = self._semantic_search(query, exclude=taken_idxs)

        return SearchResults(
            query=query,
            similarity_hits=sim_hits,
            semantic_hits=sem_hits,
        )

    def clear(self) -> None:
        """Remove all stored documents and reset all caches."""
        self._docs.clear()
        self._emb_matrix = None
        self._invalidate_tfidf_cache()

    def __len__(self) -> int:
        return len(self._docs)

    def __repr__(self) -> str:
        return (
            f"RAGSearchEngine(docs={len(self)}, "
            f"model={self._model_name!r}, "
            f"sim_k={self._sim_k}, sem_k={self._sem_k})"
        )

    # ── private helpers ───────────────────────────────────────────────────────

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required.\n"
                    "Install: pip install sentence-transformers"
                ) from exc
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def _encode(self, text: str) -> np.ndarray:
        return self._get_model().encode(text, convert_to_numpy=True)

    def _invalidate_tfidf_cache(self) -> None:
        self._tfidf        = None
        self._tfidf_matrix = None

    def _ensure_tfidf(self) -> None:
        """Fit TF-IDF on the corpus once; reuse on subsequent queries."""
        if self._tfidf is None:
            self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self._tfidf_matrix = self._tfidf.fit_transform(self._docs)

    def _tfidf_search(self, query: str) -> List[Hit]:
        """
        TF-IDF (unigram + bigram) cosine similarity.
        Vectorizer is fitted once per corpus state and cached.
        Strengths: exact keywords, named entities, product codes.
        """
        self._ensure_tfidf()
        q_vec  = self._tfidf.transform([query])
        scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]

        ranked = np.argsort(scores)[::-1]
        return [
            Hit(text=self._docs[i], score=float(scores[i]),
                method="similarity", rank=r, index=int(i))
            for r, i in enumerate(ranked[: self._sim_k], start=1)
        ]

    def _semantic_search(self, query: str, exclude: Set[int]) -> List[Hit]:
        """
        Dense embedding cosine similarity against the pre-stacked matrix.
        Strengths: paraphrases, synonyms, concept-level matches.
        Skips indices already returned by _tfidf_search.
        """
        q_emb  = self._encode(query).reshape(1, -1)
        scores = cosine_similarity(q_emb, self._emb_matrix)[0]

        results, rank = [], 1
        for idx in np.argsort(scores)[::-1]:
            if idx in exclude:
                continue
            results.append(Hit(
                text=self._docs[idx], score=float(scores[idx]),
                method="semantic", rank=rank, index=int(idx),
            ))
            rank += 1
            if rank > self._sem_k:
                break
        return results


# ── demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    engine = RAGSearchEngine()
    for doc in [...]:
        engine.add(doc)

    
    
