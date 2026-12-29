"""
tests/test_retrieval.py

Unit tests for retrieval components: BM25, RRF fusion, hybrid pipeline.
"""

from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest

from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.bm25_index import BM25Index
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import RankedResult


@pytest.fixture
def populated_bm25():
    index = BM25Index()
    ids = ["doc1_chunk0", "doc2_chunk0", "doc3_chunk0", "doc4_chunk0"]
    texts = [
        "Python walrus operator assignment expression PEP 572",
        "Type hints annotations typing module PEP 484",
        "Dataclass decorator data classes automatic methods PEP 557",
        "Async await coroutine native python asynchronous PEP 492",
    ]
    metadatas = [{"title": f"PEP {n}"} for n in [572, 484, 557, 492]]
    index.build(ids, texts, metadatas)
    return index


class TestBM25Index:

    def test_build_sets_corpus_size(self, populated_bm25):
        assert populated_bm25.corpus_size == 4
        assert populated_bm25.is_built

    def test_search_returns_relevant_result(self, populated_bm25):
        results = populated_bm25.search("walrus operator assignment", top_k=2)
        assert len(results) > 0
        assert results[0].chunk_id == "doc1_chunk0"

    def test_search_ranking_order(self, populated_bm25):
        results = populated_bm25.search("async await coroutine", top_k=4)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True), "Results must be descending by score"

    def test_exact_keyword_match_scores_high(self, populated_bm25):
        results = populated_bm25.search("PEP 484 type hints", top_k=4)
        top_chunk = results[0].chunk_id
        assert top_chunk == "doc2_chunk0"

    def test_search_top_k_respected(self, populated_bm25):
        results = populated_bm25.search("python", top_k=2)
        assert len(results) <= 2

    def test_unrelated_query_returns_empty_or_low_scores(self, populated_bm25):
        results = populated_bm25.search("xyzzy nonsense term", top_k=5)
        # All scores should be 0 or the list is empty
        for r in results:
            assert r.score >= 0.0

    def test_empty_query_returns_empty(self, populated_bm25):
        results = populated_bm25.search("", top_k=5)
        assert results == []

    def test_rebuild_updates_index(self):
        index = BM25Index()
        index.build(["c1"], ["old content"], [{}])
        assert index.corpus_size == 1

        index.build(["c1", "c2", "c3"], ["new doc one", "new doc two", "new doc three"], [{}, {}, {}])
        assert index.corpus_size == 3

    def test_raises_if_not_built(self):
        index = BM25Index()
        with pytest.raises(RuntimeError, match="not been built"):
            index.search("anything", top_k=5)

    def test_tokenizer_handles_technical_terms(self, populated_bm25):
        """Technical terms like PEP-572 should tokenize correctly."""
        results = populated_bm25.search("PEP-572", top_k=4)
        assert len(results) > 0


    def test_single_digits_are_searchable(self):
        index = BM25Index()
        texts = ["PEP 8 style guide", "PEP 20 zen", "PEP 257 docstrings", "PEP 484 hints"]
        index.build(["a", "b", "c", "d"], texts, [{}] * 4)
        assert index.search("PEP 8")[0].chunk_id == "a"

    def test_search_inside_one_document(self):
        index = BM25Index()
        index.build(["a", "b", "c"], ["red fox", "red hen", "blue"], [{"doc_id": d} for d in "abc"])
        assert [r.chunk_id for r in index.search("red", doc_id="b")] == ["b"]

    def test_building_with_nothing_empties_the_index(self, populated_bm25):
        populated_bm25.build([], [], [])
        assert not populated_bm25.is_built


class FakeEmbedder:
    """Bag-of-letters vectors: enough to index and search without downloading a model."""

    def embed_texts(self, texts):
        vectors = np.array([[t.lower().count(c) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def embed_query(self, query):
        return self.embed_texts([query])[0]


class FakeReranker:
    def rerank(self, query, candidates, top_k):
        self.seen = len(candidates)
        ranked = sorted(candidates, key=lambda c: "walrus" in c["text"], reverse=True)[:top_k]
        return [
            RankedResult(c["chunk_id"], c["text"], float("walrus" in c["text"]), c["score"], c["metadata"])
            for c in ranked
        ]


@pytest.fixture
def pipeline(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path))
    return IngestionPipeline(FakeEmbedder(), client, "test-docs")


def make_doc(doc_id, text):
    return {"doc_id": doc_id, "text": text, "metadata": {"title": doc_id.upper(), "source": "x"}}


class TestHybridRetrieval:

    def retriever(self, pipeline, **kw):
        dense = DenseRetriever(pipeline.embedder, pipeline.collection)
        return HybridRetriever(pipeline.bm25_index, dense, **kw)

    def test_empty_index_returns_nothing(self, pipeline):
        results, _ = self.retriever(pipeline).retrieve("anything")
        assert results == []

    def test_finds_reranks_and_filters(self, pipeline):
        docs = {"one": "the walrus operator", "two": "type hints everywhere", "three": "data classes"}
        pipeline.ingest_documents([make_doc(k, v) for k, v in docs.items()])
        reranker = FakeReranker()
        retriever = self.retriever(pipeline, reranker=reranker, rerank_k=2)

        best = retriever.retrieve("walrus operator", top_k=1)[0][0]
        assert best.metadata["doc_id"] == "one"
        assert best.to_citation()["excerpt"] == "the walrus operator"  # title is not repeated
        assert reranker.seen == 2

        filtered, _ = retriever.retrieve("walrus operator", doc_id="two")
        assert {r.metadata["doc_id"] for r in filtered} == {"two"}

    def test_title_makes_a_chunk_findable(self, pipeline):
        docs = [make_doc("pep_8", "Use four spaces."), make_doc("pep_9", "Use tabs."), make_doc("x", "No.")]
        pipeline.ingest_documents(docs)
        assert pipeline.bm25_index.search("PEP_8")[0].metadata["doc_id"] == "pep_8"

    def test_reingesting_replaces_and_a_bad_update_keeps_the_old(self, pipeline):
        pipeline.ingest_documents([make_doc("a", "old text " * 200)])
        result = pipeline.ingest_documents([make_doc("a", "new text")])
        assert result.total_chunks == pipeline.collection.count() == 1

        result = pipeline.ingest_documents([make_doc("a", "   ")])
        assert result.doc_ids == [] and "no readable text" in result.errors[0]
        assert pipeline.collection.count() == 1

    def test_failed_save_keeps_the_old_version(self, pipeline, monkeypatch):
        pipeline.ingest_documents([make_doc("a", "old text")])
        with monkeypatch.context() as m:
            m.setattr(type(pipeline.collection), "upsert", MagicMock(side_effect=RuntimeError("disk full")))
            assert pipeline.ingest_documents([make_doc("a", "new text")]).errors
        assert "old text" in pipeline.collection.get()["documents"][0]
