"""
tests/test_checker.py
"""

from types import SimpleNamespace

import numpy as np

from src.generation.checker import AnswerChecker, split_passage, split_sentences


def test_only_claims_are_checked():
    answer = """## Summary
Data classes add methods for you [1]. They use `@dataclass`, e.g. this stays whole [1, 2].

Main points:
- **Fields** are typed. [3]
2. Order is optional.

```python
x = 1. Not a sentence at all.
```
Yes."""
    assert split_sentences(answer) == [
        "Data classes add methods for you.",
        "They use `@dataclass`, e.g. this stays whole.",
        "Fields are typed.",
        "Order is optional.",
    ]


def test_citation_ends_a_sentence_that_starts_with_code():
    answer = "It is a coroutine [1]. await suspends it. [2] async [3] defines it."
    assert split_sentences(answer) == [
        "It is a coroutine.", "await suspends it.", "async defines it."
    ]


def test_unfinished_code_block_is_ignored():
    assert split_sentences("```python\nThis is still inside code.") == []


def test_passage_is_read_in_overlapping_pairs():
    assert split_passage("One is\nfirst. Two.\n\nThree") == ["One is first. Two.", "Two. Three"]
    assert split_passage("Just one") == ["Just one"]
    assert split_passage("") == [""]


def test_best_passage_decides():
    checker = AnswerChecker.__new__(AnswerChecker)  # without loading the model
    checker.min_support = 0.5
    checker.embedder = SimpleNamespace(
        embed_texts=lambda texts: np.eye(2)[: len(texts)], embed_query=lambda q: np.array([1, 0])
    )
    checker._support = lambda s, p: np.array([0.1, 0.9] if "good" in s else [0.3, 0.2])
    good, bad = checker.check("This is good. This is bad.", ["a", "b"])
    assert (good.supported, good.source) == (True, 2)
    assert (bad.supported, bad.source) == (False, 1)
