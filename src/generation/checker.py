"""
src/generation/checker.py

Checks an answer sentence by sentence: does any of the passages it was written
from actually say this?
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

from src.ingestion.embedder import Embedder

logger = logging.getLogger(__name__)


PIECES_READ = 3  # most similar pieces per sentence: as accurate as reading all, and 7x faster


@dataclass
class SentenceCheck:
    text: str
    supported: bool
    score: float     # 0 to 1, from the best matching passage
    source: int      # number of that passage, from 1


def split_sentences(answer: str) -> list[str]:
    """The sentences that claim something: no code blocks, headings or lead-ins."""
    answer = re.sub(r"```.*?(```|\Z)", "\n", answer, flags=re.S)
    cited = r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])+"  # like [1] or [1, 2]
    answer = re.sub(rf"{cited}([.!?])|(?<=[.!?]){cited}", r"\1\n", answer)  # ends a sentence
    answer = re.sub(cited, "", answer)
    sentences = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*•>]|\d+[.)])\s+", "", line).replace("**", "").strip()
        if line.startswith(("#", "|")) or line.endswith(":"):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z`\"'(])", line):
            if len(sentence.split()) >= 3:
                sentences.append(sentence)
    return sentences


def split_passage(passage: str) -> list[str]:
    """Overlapping pairs of sentences: the model judges short texts far better than long ones."""
    parts = [" ".join(p.split()) for p in re.split(r"(?<=[.!?:])\s+|\n\s*\n", passage)]
    parts = [p for p in parts if p]
    return [" ".join(parts[i : i + 2]) for i in range(max(1, len(parts) - 1))]


class AnswerChecker:
    def __init__(self, embedder: Embedder, model_name: str, min_support: float):
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig, AutoTokenizer

        logger.info("Loading answer checker: %s", model_name)
        self.embedder = embedder
        self.min_support = min_support
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._session = onnxruntime.InferenceSession(
            # Not the int8 file: it missed 22% of altered sentences, this one 3%
            hf_hub_download(model_name, "onnx/model.onnx"), providers=["CPUExecutionProvider"]
        )
        labels = AutoConfig.from_pretrained(model_name).label2id
        self._entailment = {name.lower(): i for name, i in labels.items()}["entailment"]
        self._inputs = {i.name for i in self._session.get_inputs()}

    def check(self, answer: str, passages: list[str]) -> list[SentenceCheck]:
        pieces = [(n, piece) for n, p in enumerate(passages, 1) for piece in split_passage(p)]
        sentences = split_sentences(answer)
        if not sentences:
            return []
        vectors = self.embedder.embed_texts([piece for _, piece in pieces])
        checks = []
        for sentence in sentences:
            similarity = vectors @ self.embedder.embed_query(sentence)
            closest = [pieces[i] for i in np.argsort(-similarity)[:PIECES_READ]]
            scores = self._support(sentence, [piece for _, piece in closest])
            best = int(np.argmax(scores))
            score = round(float(scores[best]), 3)
            checks.append(
                SentenceCheck(sentence, score >= self.min_support, score, closest[best][0])
            )
        return checks

    def _support(self, sentence: str, texts: list[str]) -> np.ndarray:
        """How strongly each text supports the sentence, 0 to 1."""
        inputs = self._tokenizer(
            texts, [sentence] * len(texts),
            padding=True, truncation="only_first", max_length=512, return_tensors="np",
        )
        logits = self._session.run(
            None, {k: v.astype(np.int64) for k, v in inputs.items() if k in self._inputs}
        )[0]
        odds = np.exp(logits - logits.max(axis=1, keepdims=True))
        return np.asarray((odds / odds.sum(axis=1, keepdims=True))[:, self._entailment])
