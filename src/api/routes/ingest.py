"""
src/api/routes/ingest.py
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request, HTTPException, UploadFile, File
from typing import List

from src.api.schemas import IngestURLsRequest, IngestResponse
from src.ingestion.loader import DocumentLoader

router = APIRouter()
logger = logging.getLogger(__name__)
_loader = DocumentLoader()


@router.post("/urls", response_model=IngestResponse)
async def ingest_urls(request: Request, body: IngestURLsRequest) -> IngestResponse:
    """Ingest documents from a list of URLs."""
    pipeline = request.app.state.ingestion_pipeline
    bm25_index = request.app.state.bm25_index

    try:
        raw_docs = _loader.load_urls(body.urls)
        result = pipeline.ingest_documents(raw_docs)

        # Rebuild BM25 index with updated corpus
        ids, documents, metadatas = pipeline.get_all_chunks_for_bm25()
        bm25_index.build(ids, documents, metadatas)
        logger.info("BM25 index rebuilt: %d chunks", len(ids))

        return IngestResponse(
            doc_ids=result.doc_ids,
            total_chunks=result.total_chunks,
            elapsed_seconds=round(result.elapsed_seconds, 2),
            errors=result.errors,
            message=f"Successfully ingested {len(result.doc_ids)} documents ({result.total_chunks} chunks)",
        )
    except Exception as exc:
        logger.exception("URL ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/files", response_model=IngestResponse)
async def ingest_files(
    request: Request,
    files: List[UploadFile] = File(...),
) -> IngestResponse:
    """
    Upload and ingest PDF or TXT files.
    Accepts multipart/form-data with one or more files.
    """
    import tempfile
    import os

    pipeline = request.app.state.ingestion_pipeline
    bm25_index = request.app.state.bm25_index

    raw_docs = []
    errors = []

    for upload in files:
        suffix = "." + (upload.filename or "file").rsplit(".", 1)[-1].lower()
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                content = await upload.read()
                tmp.write(content)
                tmp_path = tmp.name

            doc = _loader.load_file(tmp_path)
            # Use original filename as doc_id
            doc["doc_id"] = upload.filename.rsplit(".", 1)[0]
            doc["metadata"]["filename"] = upload.filename
            doc["metadata"]["title"] = upload.filename.rsplit(".", 1)[0]
            raw_docs.append(doc)
        except Exception as exc:
            errors.append(f"{upload.filename}: {exc}")
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    if not raw_docs:
        raise HTTPException(status_code=400, detail=f"No documents loaded. Errors: {errors}")

    result = pipeline.ingest_documents(raw_docs)
    result.errors.extend(errors)

    # Rebuild BM25 index
    ids, documents, metadatas = pipeline.get_all_chunks_for_bm25()
    bm25_index.build(ids, documents, metadatas)

    return IngestResponse(
        doc_ids=result.doc_ids,
        total_chunks=result.total_chunks,
        elapsed_seconds=round(result.elapsed_seconds, 2),
        errors=result.errors,
        message=f"Ingested {len(result.doc_ids)} files ({result.total_chunks} chunks)",
    )
