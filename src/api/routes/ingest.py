"""
src/api/routes/ingest.py
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from src.api.schemas import IngestResponse, IngestURLsRequest
from src.ingestion.loader import RawDocument
from src.ingestion.pipeline import IngestionResult

router = APIRouter()
logger = logging.getLogger(__name__)


def _respond(result: IngestionResult) -> IngestResponse:
    if not result.doc_ids:
        raise HTTPException(400, "Nothing was added. " + "; ".join(result.errors))
    return IngestResponse(
        doc_ids=result.doc_ids,
        total_chunks=result.total_chunks,
        elapsed_seconds=round(result.elapsed_seconds, 2),
        errors=result.errors,
        message=f"Added {len(result.doc_ids)} documents ({result.total_chunks} chunks)",
    )


@router.post("/urls", response_model=IngestResponse)
def ingest_urls(request: Request, body: IngestURLsRequest) -> IngestResponse:
    """Add public web pages."""
    return _respond(request.app.state.ingestion_pipeline.ingest_urls(body.urls))


@router.post("/files", response_model=IngestResponse)
def ingest_files(request: Request, files: list[UploadFile] = File(...)) -> IngestResponse:
    """Upload PDF, TXT, MD or RST files as multipart/form-data."""
    pipeline = request.app.state.ingestion_pipeline
    limit_mb = request.app.state.settings.max_upload_mb
    docs: list[RawDocument] = []
    errors: list[str] = []

    with tempfile.TemporaryDirectory() as folder:
        for i, upload in enumerate(files):
            name = Path(upload.filename or "file").name
            if (upload.size or 0) > limit_mb * 1024 * 1024:
                errors.append(f"{name}: larger than {limit_mb} MB")
                continue
            path = Path(folder) / f"{i}{Path(name).suffix.lower()}"
            try:
                path.write_bytes(upload.file.read())
                doc = pipeline.loader.load_file(path)
            except ValueError as exc:
                errors.append(f"{name}: {exc}")
                continue
            except Exception:
                logger.exception("Could not read %s", name)
                errors.append(f"{name}: could not be read")
                continue
            # The text is part of the id, so two different files called report.pdf are both kept
            doc["doc_id"] = f"{Path(name).stem}-{hashlib.sha256(doc['text'].encode()).hexdigest()[:8]}"
            doc["metadata"].update(filename=name, source=name)
            if doc["metadata"]["title"] == path.stem:  # no title inside the file
                doc["metadata"]["title"] = Path(name).stem
            docs.append(doc)

    result = pipeline.ingest_documents(docs)
    result.errors.extend(errors)
    return _respond(result)
