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

import html
import ipaddress
import logging
import re
import socket
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ── Type alias ────────────────────────────────────────────────────────────────
RawDocument = dict[str, Any]  # keys: text, doc_id, metadata

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".rst"}
MAX_REDIRECTS = 5


def html_to_text(page: str) -> str:
    """Readable text of an HTML page: main content only, code indentation kept."""
    page = re.sub(r"<(script|style|nav|header|footer|svg)\b.*?</\1>", "", page, flags=re.S | re.I)
    main = re.search(r"<(main|article)\b.*</\1>", page, flags=re.S | re.I)
    page = main[0] if main else re.sub(r"<head\b.*?</head>", "", page, flags=re.S | re.I)
    page = re.sub(r"</?(p|div|section|h[1-6]|li|[uod]l|d[dt]|t[rdh]|table|pre|br|blockquote)\b[^>]*>", "\n", page, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "", page))
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def html_title(page: str) -> str | None:
    """Page title without the site name, e.g. 'PEP 8 – Style Guide | peps.python.org'."""
    match = re.search(r"<title[^>]*>(.*?)</title>", page, flags=re.S | re.I)
    return (html.unescape(match[1]).rsplit(" | ", 1)[0].strip() or None) if match else None


def _public_ip(host: str) -> str:
    """Resolve a host, refusing anything that is not on the public internet."""
    # shortcut: IPv4 only, add AF_INET6 (and its private ranges) if an IPv6-only site matters
    addresses = {str(a[4][0]) for a in socket.getaddrinfo(host, None, socket.AF_INET)}
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global or ip.is_multicast:
            raise ValueError("this address is not on the public internet")
    return min(addresses)


class DocumentLoader:
    """Load documents from multiple sources into a unified format."""

    def __init__(self, request_timeout: float = 30.0, max_bytes: int = 20 * 1024 * 1024):
        self._timeout = request_timeout
        self._max_bytes = max_bytes

    # ── Public interface ──────────────────────────────────────────────────────

    def load_file(self, path: str | Path) -> RawDocument:
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return self._load_pdf(path)
        elif suffix in SUPPORTED_EXTENSIONS:
            return self._load_text_file(path)
        else:
            raise ValueError(f"unsupported file type {suffix or '(none)'}")

    def load_directory(
        self,
        directory: str | Path,
        glob: str = "**/*",
        extensions: set[str] | None = None,
    ) -> list[RawDocument]:
        directory = Path(directory)
        extensions = extensions or SUPPORTED_EXTENSIONS

        docs: list[RawDocument] = []
        for filepath in sorted(directory.glob(glob)):
            if filepath.is_file() and filepath.suffix.lower() in extensions:
                try:
                    doc = self.load_file(filepath)
                    docs.append(doc)
                except Exception as exc:
                    logger.warning("Failed to load %s: %s", filepath, exc)

        logger.info("Loaded %d documents from %s", len(docs), directory)
        return docs

    def load_url(self, url: str) -> RawDocument:
        """Fetch a public web page or text file."""
        final_url, content_type, body = self._fetch(url)
        text = body.decode("utf-8", errors="replace")
        title = None
        if "html" in content_type:
            title, text = html_title(text), html_to_text(text)
        elif not content_type.startswith("text/"):
            raise ValueError(f"not a web page or text file ({content_type or 'unknown type'})")

        doc_id = re.sub(r"[^\w.-]+", "_", f"{final_url.host}{final_url.raw_path.decode()}").strip("_")
        return {
            "text": text,
            "doc_id": doc_id,
            "metadata": {"source": url, "doc_type": "url", "title": title or doc_id},
        }

    def load_urls(self, urls: list[str]) -> tuple[list[RawDocument], list[str]]:
        """Returns the loaded documents and one readable error per URL that failed."""
        docs: list[RawDocument] = []
        errors: list[str] = []
        for url in urls:
            try:
                docs.append(self.load_url(url))
            except httpx.HTTPStatusError as exc:
                errors.append(f"{url}: the site answered {exc.response.status_code}")
            except (httpx.HTTPError, httpx.InvalidURL, OSError):
                errors.append(f"{url}: could not be reached")
            except ValueError as exc:
                errors.append(f"{url}: {exc}")
        return docs, errors

    def _fetch(self, url: str) -> tuple[httpx.URL, str, bytes]:
        """
        GET a URL chosen by a visitor without letting it reach our own network.

        Every hop is checked, and the request goes to the exact address that was
        checked, so a redirect or a changed DNS answer cannot get around it.
        """
        target = httpx.URL(url)
        with httpx.Client(timeout=self._timeout, trust_env=False) as client:
            for _ in range(MAX_REDIRECTS + 1):
                if target.scheme not in ("http", "https") or not target.host:
                    raise ValueError("only http and https addresses are allowed")
                request = client.build_request(
                    "GET",
                    target.copy_with(host=_public_ip(target.host)),
                    headers={"Host": target.netloc.decode()},
                    extensions={"sni_hostname": target.host},
                )
                response = client.send(request, stream=True)
                try:
                    if response.has_redirect_location:
                        target = target.join(response.headers["location"])
                        continue
                    response.raise_for_status()
                    body = b""
                    for part in response.iter_bytes():
                        body += part
                        if len(body) > self._max_bytes:
                            raise ValueError("the page is too large")
                    return target, response.headers.get("content-type", ""), body
                finally:
                    response.close()
        raise ValueError("too many redirects")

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
        heading = re.match(r"\s*# (.+)", text)
        return {
            "text": text,
            "doc_id": path.stem,
            "metadata": {
                "source": str(path),
                "doc_type": "text",
                "filename": path.name,
                "title": heading[1].strip() if heading else path.stem.replace("_", " "),
            },
        }

    def _load_pdf(self, path: Path) -> RawDocument:
        from pypdf import PdfReader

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
                "title": path.stem.replace("_", " "),
                "page_count": len(pages),
            },
        }
