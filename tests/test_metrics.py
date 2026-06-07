"""
tests/test_metrics.py

Unit tests for retrieval evaluation metrics.
All tests use hand-crafted examples with known correct answers.
"""

import math
import pytest

from src.evaluation.metrics import (
    precision_at_k,
    ndcg_at_k,
    mean_reciprocal_rank,
    aggregate_retrieval_metrics,
)


class TestPrecisionAtK:

    def test_perfect_retrieval(self):
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert precision_at_k(retrieved, relevant, k=3) == 1.0

    def test_zero_precision(self):
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert precision_at_k(retrieved, relevant, k=3) == 0.0

    def test_partial_precision(self):
        retrieved = ["a", "x", "b", "y"]
        relevant = {"a", "b"}
        # Top-3: a (hit), x (miss), b (hit) → 2/3
        assert abs(precision_at_k(retrieved, relevant, k=3) - 2 / 3) < 1e-9

    def test_k_larger_than_retrieved(self):
        retrieved = ["a", "b"]
        relevant = {"a", "b"}
        # Only 2 results but k=5; evaluates on top-5 (padding with misses)
        # P@5 = 2/5
        assert abs(precision_at_k(retrieved, relevant, k=5) - 2 / 5) < 1e-9

    def test_k_zero_returns_zero(self):
        assert precision_at_k(["a"], {"a"}, k=0) == 0.0

    def test_single_relevant_at_top(self):
        retrieved = ["a", "x", "y"]
        relevant = {"a"}
        assert abs(precision_at_k(retrieved, relevant, k=3) - 1 / 3) < 1e-9


class TestNDCGAtK:

    def test_perfect_ndcg(self):
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert abs(ndcg_at_k(retrieved, relevant, k=3) - 1.0) < 1e-9

    def test_zero_ndcg(self):
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert ndcg_at_k(retrieved, relevant, k=3) == 0.0

    def test_rank_sensitivity(self):
        """NDCG should be higher when relevant docs are ranked first."""
        relevant = {"a", "b"}
        retrieved_good = ["a", "b", "x"]   # both at top
        retrieved_bad = ["x", "a", "b"]    # relevant at positions 2, 3

        ndcg_good = ndcg_at_k(retrieved_good, relevant, k=3)
        ndcg_bad = ndcg_at_k(retrieved_bad, relevant, k=3)
        assert ndcg_good > ndcg_bad

    def test_single_relevant(self):
        retrieved = ["a", "x", "y"]
        relevant = {"a"}
        # DCG = 1/log2(2) = 1.0; IDCG = 1.0 → NDCG = 1.0
        assert abs(ndcg_at_k(retrieved, relevant, k=3) - 1.0) < 1e-9

    def test_relevant_at_second_position(self):
        retrieved = ["x", "a"]
        relevant = {"a"}
        # DCG = 1/log2(3); IDCG = 1/log2(2)
        expected = (1 / math.log2(3)) / (1 / math.log2(2))
        assert abs(ndcg_at_k(retrieved, relevant, k=2) - expected) < 1e-9

    def test_empty_relevant_returns_zero(self):
        assert ndcg_at_k(["a", "b"], set(), k=2) == 0.0


class TestMRR:

    def test_first_hit_at_rank_1(self):
        retrieved = [["a", "b", "c"]]
        relevant = [{"a"}]
        assert mean_reciprocal_rank(retrieved, relevant) == 1.0

    def test_first_hit_at_rank_2(self):
        retrieved = [["x", "a", "c"]]
        relevant = [{"a"}]
        assert abs(mean_reciprocal_rank(retrieved, relevant) - 0.5) < 1e-9

    def test_no_hit(self):
        retrieved = [["x", "y", "z"]]
        relevant = [{"a"}]
        assert mean_reciprocal_rank(retrieved, relevant) == 0.0

    def test_averaged_across_queries(self):
        retrieved = [["a"], ["x", "b"]]
        relevant = [{"a"}, {"b"}]
        # MRR = (1/1 + 1/2) / 2 = 0.75
        assert abs(mean_reciprocal_rank(retrieved, relevant) - 0.75) < 1e-9


class TestAggregateMetrics:

    def test_aggregate_shape(self):
        retrieved = [["a", "b", "c", "d", "e"]] * 3
        relevant = [{"a", "b"}] * 3
        metrics = aggregate_retrieval_metrics(retrieved, relevant, k_values=[1, 3, 5])
        assert set(metrics.precision_at_k.keys()) == {1, 3, 5}
        assert set(metrics.ndcg_at_k.keys()) == {1, 3, 5}
        assert 0.0 <= metrics.mrr <= 1.0

    def test_perfect_system(self):
        retrieved = [["a", "b"]] * 5
        relevant = [{"a", "b"}] * 5
        metrics = aggregate_retrieval_metrics(retrieved, relevant, k_values=[1, 2])
        assert metrics.precision_at_k[1] == 1.0
        assert metrics.precision_at_k[2] == 1.0
        assert abs(metrics.ndcg_at_k[2] - 1.0) < 1e-9
        assert metrics.mrr == 1.0

    def test_empty_queries_returns_empty_metrics(self):
        metrics = aggregate_retrieval_metrics([], [], k_values=[5])
        assert metrics.num_queries == 0
