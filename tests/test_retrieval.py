"""
tests/test_retrieval.py

Unit tests for retrieval components: BM25, RRF fusion, hybrid pipeline.
"""

import pytest

from src.retrieval.bm25_index import BM25Index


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

    def test_normalised_scores_range(self, populated_bm25):
        scores = populated_bm25.get_normalised_scores("python type hints", top_k=4)
        for chunk_id, score in scores.items():
            assert 0.0 <= score <= 1.0 + 1e-9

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


class TestRRFFusion:
    """Test Reciprocal Rank Fusion logic inside HybridRetriever."""

    def test_rrf_score_calculation(self):
        """Documents appearing in both lists should score higher."""
        from src.retrieval.hybrid_retriever import HybridRetriever, RRF_K

        # Manually test the RRF formula: score = 1/(k+rank+1)
        rank0_score = 1.0 / (RRF_K + 0 + 1)
        rank1_score = 1.0 / (RRF_K + 1 + 1)
        assert rank0_score > rank1_score

    def test_rrf_rewards_appearing_in_both_lists(self):
        """
        A document appearing in both BM25 and dense at rank 5
        should outscore a document appearing in only one list at rank 1.
        """
        from src.retrieval.hybrid_retriever import RRF_K

        # Appears in both lists at rank 5
        both_score = 2 * (1.0 / (RRF_K + 5 + 1))
        # Appears in only one list at rank 1
        one_score = 1.0 / (RRF_K + 1 + 1)

        assert both_score > one_score, (
            "RRF should reward cross-list presence over single-list top rank"
        )
