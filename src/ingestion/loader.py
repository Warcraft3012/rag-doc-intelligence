"""
src/ingestion/loader.py

Unified document loader supporting:
  - Plain text / Markdown files
  - PDFs (via pypdf)
  - Remote URLs (raw text fetch)
  - Directories (recursive, mixed types)

Returns a normalised list of dicts: {text, doc_id, metadata}
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

# ── Type alias ────────────────────────────────────────────────────────────────
RawDocument = dict[str, Any]  # keys: text, doc_id, metadata


class DocumentLoader:
    """Load documents from multiple sources into a unified format."""

    def __init__(self, request_timeout: float = 30.0):
        self._timeout = request_timeout

    # ── Public interface ──────────────────────────────────────────────────────

    def load_file(self, path: str | Path) -> RawDocument:
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return self._load_pdf(path)
        elif suffix in {".txt", ".md", ".rst", ""}:
            return self._load_text_file(path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

    def load_directory(
        self,
        directory: str | Path,
        glob: str = "**/*",
        extensions: set[str] | None = None,
    ) -> list[RawDocument]:
        directory = Path(directory)
        extensions = extensions or {".pdf", ".txt", ".md", ".rst"}

        docs: list[RawDocument] = []
        for filepath in directory.glob(glob):
            if filepath.is_file() and filepath.suffix.lower() in extensions:
                try:
                    doc = self.load_file(filepath)
                    docs.append(doc)
                except Exception as exc:
                    logger.warning("Failed to load %s: %s", filepath, exc)

        logger.info("Loaded %d documents from %s", len(docs), directory)
        return docs

    def load_url(self, url: str, doc_id: str | None = None) -> RawDocument:
        """Fetch raw text from a URL. Strips HTML tags."""
        parsed = urlparse(url)
        doc_id = doc_id or parsed.path.strip("/").replace("/", "_") or "url_doc"

        response = httpx.get(url, timeout=self._timeout, follow_redirects=True)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "")
        text = response.text

        if "html" in content_type:
            text = self._strip_html(text)

        return {
            "text": text,
            "doc_id": doc_id,
            "metadata": {
                "source": url,
                "doc_type": "url",
                "title": doc_id,
            },
        }

    def load_urls(self, urls: list[str]) -> list[RawDocument]:
        docs: list[RawDocument] = []
        for url in urls:
            try:
                docs.append(self.load_url(url))
            except Exception as exc:
                logger.warning("Failed to fetch %s: %s", url, exc)
        return docs

    def load_text(
        self, text: str, doc_id: str, metadata: dict[str, Any] | None = None
    ) -> RawDocument:
        """Wrap a raw string as a document (useful for tests and API uploads)."""
        return {
            "text": text,
            "doc_id": doc_id,
            "metadata": metadata or {"source": "inline", "doc_type": "text"},
        }

    # ── Private helpers ───────────────────────────────────────────────────────

    def _load_text_file(self, path: Path) -> RawDocument:
        text = path.read_text(encoding="utf-8", errors="replace")
        return {
            "text": text,
            "doc_id": path.stem,
            "metadata": {
                "source": str(path),
                "doc_type": "text",
                "filename": path.name,
                "title": path.stem.replace("_", " ").title(),
            },
        }

    def _load_pdf(self, path: Path) -> RawDocument:
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("Install pypdf: pip install pypdf")

        reader = PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages.append(page_text)

        full_text = "\n\n".join(pages)
        return {
            "text": full_text,
            "doc_id": path.stem,
            "metadata": {
                "source": str(path),
                "doc_type": "pdf",
                "filename": path.name,
                "title": path.stem.replace("_", " ").title(),
                "page_count": len(pages),
            },
        }

    @staticmethod
    def _strip_html(html: str) -> str:
        """Minimal HTML → plain text conversion without external deps."""
        # Remove script and style blocks
        html = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.DOTALL | re.IGNORECASE)
        # Remove HTML tags
        html = re.sub(r"<[^>]+>", " ", html)
        # Decode common HTML entities
        replacements = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&nbsp;": " ", "&#39;": "'", "&quot;": '"'}
        for entity, char in replacements.items():
            html = html.replace(entity, char)
        # Collapse whitespace
        html = re.sub(r" {2,}", " ", html)
        html = re.sub(r"\n{3,}", "\n\n", html)
        return html.strip()
