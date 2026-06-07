"""
src/ingestion/chunker.py

Production chunking pipeline:
  1. Recursive character splitting respects code blocks and paragraphs.
  2. A second pass merges orphan chunks (< min_chunk_size) with neighbours.
  3. Metadata is preserved and enriched per chunk.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a single text chunk with full provenance metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.text)


class DocumentChunker:
    """
    Splits documents into semantically coherent chunks.

    Strategy
    --------
    - Primary splitter: RecursiveCharacterTextSplitter with a hierarchy of
      separators tuned for technical docs (code fences > paragraphs > sentences).
    - Second pass: merge orphan chunks shorter than `min_chunk_size` to prevent
      embedding near-empty vectors that pollute retrieval results.
    """

    # Separator hierarchy: try to cut at these boundaries in order
    _SEPARATORS = [
        "\n\n\n",   # section break
        "\n\n",     # paragraph
        "\n",       # line
        ". ",       # sentence
        " ",        # word (last resort)
        "",
    ]

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 80,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self._SEPARATORS,
            length_function=len,
            is_separator_regex=False,
        )

    def chunk_document(
        self,
        text: str,
        doc_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """
        Chunk a single document.

        Parameters
        ----------
        text     : Raw document text.
        doc_id   : Unique identifier for the source document.
        metadata : Arbitrary metadata propagated to every chunk.

        Returns
        -------
        List of Chunk objects with enriched metadata.
        """
        metadata = metadata or {}
        text = self._preprocess(text)

        raw_chunks = self._splitter.split_text(text)
        raw_chunks = self._merge_orphans(raw_chunks)

        chunks: list[Chunk] = []
        for idx, chunk_text in enumerate(raw_chunks):
            chunk_id = f"{doc_id}__chunk_{idx:04d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=chunk_text.strip(),
                    metadata={
                        **metadata,
                        "doc_id": doc_id,
                        "chunk_index": idx,
                        "chunk_total": len(raw_chunks),
                        "char_count": len(chunk_text),
                    },
                )
            )

        logger.debug(
            "Chunked doc_id=%s into %d chunks (avg_len=%.0f chars)",
            doc_id,
            len(chunks),
            sum(len(c) for c in chunks) / max(len(chunks), 1),
        )
        return chunks

    def chunk_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> list[Chunk]:
        """
        Batch-chunk multiple documents.

        Each document dict must have keys: ``text``, ``doc_id``.
        Optional key: ``metadata``.
        """
        all_chunks: list[Chunk] = []
        for doc in documents:
            chunks = self.chunk_document(
                text=doc["text"],
                doc_id=doc["doc_id"],
                metadata=doc.get("metadata", {}),
            )
            all_chunks.extend(chunks)

        logger.info(
            "Chunked %d documents → %d total chunks", len(documents), len(all_chunks)
        )
        return all_chunks

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _preprocess(text: str) -> str:
        """Normalise whitespace while preserving code block structure."""
        # Collapse 3+ consecutive blank lines → 2 (preserve section breaks)
        text = re.sub(r"\n{3,}", "\n\n\n", text)
        # Strip trailing whitespace from each line
        text = "\n".join(line.rstrip() for line in text.splitlines())
        return text.strip()

    def _merge_orphans(self, chunks: list[str]) -> list[str]:
        """
        Merge chunks shorter than min_chunk_size with their right neighbour.
        Prevents tiny fragments (e.g. lone headings) from becoming isolated vectors.
        """
        if not chunks:
            return chunks

        merged: list[str] = []
        buffer = ""

        for chunk in chunks:
            if len(chunk) < self.min_chunk_size:
                buffer = (buffer + "\n\n" + chunk).strip() if buffer else chunk
            else:
                if buffer:
                    # Prepend orphan to this chunk
                    chunk = (buffer + "\n\n" + chunk).strip()
                    buffer = ""
                merged.append(chunk)

        if buffer:
            if merged:
                merged[-1] = (merged[-1] + "\n\n" + buffer).strip()
            else:
                merged.append(buffer)

        return merged
