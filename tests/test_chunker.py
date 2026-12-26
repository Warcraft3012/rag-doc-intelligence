"""
tests/test_chunker.py

Unit tests for DocumentChunker.
"""

import pytest

from src.ingestion.chunker import Chunk, DocumentChunker


@pytest.fixture
def chunker():
    return DocumentChunker(chunk_size=200, chunk_overlap=20, min_chunk_size=40)


class TestDocumentChunker:

    def test_basic_chunking_returns_chunks(self, chunker):
        text = "Hello world. " * 100
        chunks = chunker.chunk_document(text, doc_id="test_doc")
        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_ids_are_unique(self, chunker):
        text = "Some content. " * 200
        chunks = chunker.chunk_document(text, doc_id="doc_abc")
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_chunk_id_contains_doc_id(self, chunker):
        chunks = chunker.chunk_document("A" * 500, doc_id="my_doc")
        assert all("my_doc" in c.chunk_id for c in chunks)

    def test_metadata_propagated(self, chunker):
        meta = {"source": "test.txt", "title": "Test Doc"}
        chunks = chunker.chunk_document("Content. " * 100, doc_id="d1", metadata=meta)
        for chunk in chunks:
            assert chunk.metadata["source"] == "test.txt"
            assert chunk.metadata["title"] == "Test Doc"
            assert chunk.metadata["doc_id"] == "d1"

    def test_chunk_index_metadata(self, chunker):
        chunks = chunker.chunk_document("Word " * 500, doc_id="d2")
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i
            assert chunk.metadata["chunk_total"] == len(chunks)

    def test_short_doc_produces_single_chunk(self, chunker):
        text = "Short document."
        chunks = chunker.chunk_document(text, doc_id="short")
        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_empty_text_returns_empty(self, chunker):
        chunks = chunker.chunk_document("", doc_id="empty")
        assert chunks == []

    def test_orphan_merging(self, chunker):
        """Chunks below min_chunk_size should be merged with neighbours."""
        # Create text with a tiny leading fragment
        text = "Tiny.\n\n" + ("Normal sized content here. " * 20)
        chunks = chunker.chunk_document(text, doc_id="orphan_test")
        # No chunk should be below min_chunk_size (except possibly the last)
        for chunk in chunks[:-1]:
            assert len(chunk.text) >= chunker.min_chunk_size

    def test_batch_chunk_documents(self, chunker):
        docs = [
            {"text": "Document one. " * 50, "doc_id": "doc1"},
            {"text": "Document two. " * 50, "doc_id": "doc2"},
        ]
        chunks = chunker.chunk_documents(docs)
        doc_ids_in_chunks = {c.metadata["doc_id"] for c in chunks}
        assert "doc1" in doc_ids_in_chunks
        assert "doc2" in doc_ids_in_chunks

    def test_whitespace_normalisation(self, chunker):
        text = "Hello   world.\n\n\n\n\nNext paragraph."
        chunks = chunker.chunk_document(text, doc_id="ws")
        full = " ".join(c.text for c in chunks)
        # Should not have 4+ consecutive newlines
        assert "\n\n\n\n" not in full

    def test_chunk_size_respected(self, chunker):
        text = "Word " * 1000
        chunks = chunker.chunk_document(text, doc_id="size_test")
        # Allow slight overflow due to overlap but no chunk should be 3x size
        for chunk in chunks:
            assert len(chunk.text) <= chunker.chunk_size * 2
