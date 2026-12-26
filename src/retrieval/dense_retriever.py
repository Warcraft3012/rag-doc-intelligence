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
        collection: chromadb.Collection,
    ):
        self.embedder = embedder
        self.collection = collection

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
        size = self.collection.count()
        if size == 0:
            return []
        query_embedding = self.embedder.embed_query(query)

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": min(top_k, size),
            "include": ["documents", "metadatas", "distances"],
        }
        if filter_metadata:
            kwargs["where"] = filter_metadata

        response = self.collection.query(**kwargs)

        results: list[DenseResult] = []
        ids = response.get("ids", [[]])[0]
        docs = (response["documents"] or [[]])[0]
        metas = (response["metadatas"] or [[]])[0]
        distances = (response["distances"] or [[]])[0]

        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances, strict=True):
            # ChromaDB cosine distance ∈ [0, 2]; convert to similarity ∈ [-1, 1]
            # For normalised vectors: similarity = 1 - distance
            similarity = float(1.0 - dist)
            results.append(
                DenseResult(
                    chunk_id=chunk_id,
                    text=text,
                    score=max(0.0, similarity),
                    metadata=dict(meta or {}),
                )
            )

        logger.debug("Dense search returned %d results for query: %r", len(results), query[:60])
        return results

