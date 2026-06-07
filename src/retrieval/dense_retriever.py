"""
src/retrieval/dense_retriever.py

Dense vector retrieval via ChromaDB.
Uses L2-normalised embeddings + cosine similarity (stored as "cosine" metric).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import chromadb

from src.ingestion.embedder import Embedder

logger = logging.getLogger(__name__)


@dataclass
class DenseResult:
    chunk_id: str
    text: str
    score: float          # cosine similarity ∈ [0, 1]
    metadata: dict[str, Any]


class DenseRetriever:
    """
    Retrieve semantically similar chunks using ChromaDB dense search.

    Scores are converted from ChromaDB's distance (lower = better) to
    similarity (higher = better): similarity = 1 - distance.
    """

    def __init__(
        self,
        embedder: Embedder,
        chroma_client: chromadb.ClientAPI,
        collection_name: str,
    ):
        self.embedder = embedder
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[DenseResult]:
        """
        Semantic nearest-neighbour search.

        Parameters
        ----------
        query           : User query string.
        top_k           : Number of results to retrieve.
        filter_metadata : Optional ChromaDB where-clause for metadata filtering.

        Returns
        -------
        List of DenseResult sorted by similarity descending.
        """
        query_embedding = self.embedder.embed_query(query)

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": min(top_k, self._collection_size()),
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            kwargs["where"] = filter_metadata

        response = self.collection.query(**kwargs)

        results: list[DenseResult] = []
        ids = response.get("ids", [[]])[0]
        docs = response.get("documents", [[]])[0]
        metas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]

        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # ChromaDB cosine distance ∈ [0, 2]; convert to similarity ∈ [-1, 1]
            # For normalised vectors: similarity = 1 - distance
            similarity = float(1.0 - dist)
            results.append(
                DenseResult(
                    chunk_id=chunk_id,
                    text=text,
                    score=max(0.0, similarity),
                    metadata=meta or {},
                )
            )

        logger.debug("Dense search returned %d results for query: %r", len(results), query[:60])
        return results

    def get_normalised_scores(self, query: str, top_k: int = 20) -> dict[str, float]:
        """
        Return chunk_id → normalised dense score (0–1).
        Used by the hybrid fusion stage.
        """
        results = self.search(query, top_k=top_k)
        if not results:
            return {}

        max_score = max(r.score for r in results) or 1.0
        return {r.chunk_id: r.score / max_score for r in results}

    def _collection_size(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 100  # safe fallback
