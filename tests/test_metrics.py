"""
tests/test_metrics.py

Hand-made examples with known answers.
"""

from src.evaluation.metrics import evidence_rank, hit_rate_at_k, mean_reciprocal_rank

EVIDENCE = "The walrus operator assigns a value inside an expression."


def test_evidence_found_at_its_position():
    assert evidence_rank(["Nothing here at all, sorry.", f"Intro. {EVIDENCE}"], EVIDENCE) == 2


def test_evidence_cut_in_two_by_chunking_still_counts():
    halves = ["The walrus operator assigns a value inside", "assigns a value inside an expression."]
    assert evidence_rank(halves, EVIDENCE) == 2


def test_punctuation_and_line_breaks_do_not_matter():
    assert evidence_rank([EVIDENCE.replace(" ", "\n").upper()], EVIDENCE) == 1


def test_shared_words_are_not_evidence():
    assert evidence_rank(["An operator inside a value assigns the walrus expression."], EVIDENCE) is None


def test_rates():
    ranks = [1, 3, None, 2]
    assert hit_rate_at_k(ranks, 1) == 0.25
    assert hit_rate_at_k(ranks, 3) == 0.75
    assert mean_reciprocal_rank(ranks) == (1 + 1 / 3 + 1 / 2) / 4
    assert hit_rate_at_k([], 5) == mean_reciprocal_rank([]) == 0.0
