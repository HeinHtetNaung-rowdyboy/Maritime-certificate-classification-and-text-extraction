"""SQLite-backed asynchronous batch API for maritime certificates.

Endpoints mirror the frontend's CV flow under /api/v1/certificates.
A single in-process worker consumes persisted jobs. For production scale,
replace the worker with an external queue and enforce authentication.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from fastapi import APIRouter, File, HTTPException, UploadFile

logger = logging.getLogger("uvicorn.error")
router = APIRouter(prefix=os.getenv("CERT_BATCH_ROUTE_PREFIX", "/api/v1/certificates"), tags=["Asynchronous certificate batches"])

# Resolve relative storage against the repository root, not the shell's CWD.
ROOT = Path(__file__).resolve().parent.parent
STORE = Path(os.getenv("CERT_BATCH_STORAGE", str(ROOT / "data" / "certificate_jobs"))).resolve()
DB = STORE / "jobs.sqlite3"
MAX_BATCH_FILES = int(os.getenv("MAX_BATCH_FILES", "100"))
MAX_FILE_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
MAX_BATCH_BYTES = int(os.getenv("MAX_ASYNC_BATCH_MB", "200")) * 1024 * 1024
_stop = threading.Event()
_worker: threading.Thread | None = None
_processor: Callable[[str, bytes], dict] | None = None


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect():
    conn = sqlite3.connect(DB, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_store() -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / "uploads").mkdir(parents=True, exist_ok=True)
    with _connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS batches (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            batch_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            upload_path TEXT NOT NULL,
            status TEXT NOT NULL,
            result_json TEXT,
            error TEXT,
            error_code TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(batch_id) REFERENCES batches(id)
        );
        CREATE INDEX IF NOT EXISTS idx_documents_batch ON documents(batch_id);
        CREATE INDEX IF NOT EXISTS idx_documents_queue ON documents(status, created_at);
        """)
        # Any job abandoned by a prior process is queued for retry on restart.
        db.execute("UPDATE documents SET status='QUEUED', updated_at=? WHERE status='PROCESSING'", (_utc(),))
        db.commit()


def _document_view(row: sqlite3.Row) -> dict:
    completed = row["status"] == "COMPLETED"
    return {
        "document_id": row["id"],
        "filename": row["filename"],
        "status": row["status"],
        "result_id": row["id"] if completed else None,
        "error": row["error"],
        "error_code": row["error_code"],
        "retryable": False,
    }


def _batch_status(statuses: list[str]) -> str:
    if all(status == "QUEUED" for status in statuses):
        return "QUEUED"
    if "PROCESSING" in statuses or "QUEUED" in statuses:
        return "PROCESSING"
    return "FINISHED_WITH_ERRORS" if "FAILED" in statuses else "COMPLETED"


def batch_view(batch_id: str) -> dict | None:
    with _connect() as db:
        batch = db.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
        if batch is None:
            return None
        rows = db.execute(
            "SELECT * FROM documents WHERE batch_id=? ORDER BY created_at, rowid", (batch_id,)
        ).fetchall()
    documents = [_document_view(row) for row in rows]
    statuses = [item["status"] for item in documents]
    status = _batch_status(statuses)
    return {
        "batch_id": batch_id,
        "status": status,
        "total_documents": len(documents),
        "completed_documents": statuses.count("COMPLETED"),
        "failed_documents": statuses.count("FAILED"),
        "documents": documents,
    }


def _claim_job() -> dict | None:
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT * FROM documents WHERE status='QUEUED' ORDER BY created_at, rowid LIMIT 1"
        ).fetchone()
        if row:
            db.execute("UPDATE documents SET status='PROCESSING', updated_at=? WHERE id=?", (_utc(), row["id"]))
        db.commit()
    return dict(row) if row else None


def _finish_job(job: dict, result: dict) -> None:
    success = bool(result.get("success"))
    status = "COMPLETED" if success else "FAILED"
    error = None if success else str(result.get("error") or "Document processing failed")[:500]
    with _connect() as db:
        db.execute(
            "UPDATE documents SET status=?, result_json=?, error=?, error_code=?, updated_at=? WHERE id=?",
            (status, json.dumps(result, ensure_ascii=False), error,
             None if success else "PROCESSING_FAILED", _utc(), job["id"]),
        )
        db.commit()
    try:
        Path(job["upload_path"]).unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove processed upload %s", job["id"])


def run_next_job() -> bool:
    """Process at most one job; also exposed for deterministic tests."""
    job = _claim_job()
    if not job:
        return False
    try:
        assert _processor is not None, "Batch processor not configured"
        raw = Path(job["upload_path"]).read_bytes()
        result = _processor(job["filename"], raw)
        if not isinstance(result, dict):
            raise TypeError("Processor did not return a dictionary")
    except Exception as exc:
        logger.exception("Async certificate processing failed for document_id=%s", job["id"])
        result = {"filename": job["filename"], "success": False,
                  "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    _finish_job(job, result)
    return True


def _worker_loop() -> None:
    while not _stop.is_set():
        try:
            if not run_next_job():
                _stop.wait(0.5)
        except Exception:
            logger.exception("Async batch worker unexpected failure")
            _stop.wait(1.0)


def start_worker(processor: Callable[[str, bytes], dict]) -> None:
    global _worker, _processor
    init_store()
    _processor = processor
    _stop.clear()
    _worker = threading.Thread(target=_worker_loop, name="certificate-batch-worker", daemon=True)
    _worker.start()


def stop_worker() -> None:
    _stop.set()
    if _worker is not None:
        _worker.join(timeout=2.0)


@router.post("/batches", status_code=202)
async def create_batch(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, detail={"error_code": "NO_FILES", "detail": "Upload PDFs using 'files'"})
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(413, detail={"error_code": "TOO_MANY_FILES"})
    # Verify and persist every upload before making the batch visible to workers.
    batch_id = str(uuid.uuid4())
    staged: list[tuple[str, str, str]] = []
    total = 0
    try:
        for item in files:
            filename = (item.filename or "").replace("\\", "/").split("/")[-1]
            if Path(filename).suffix.lower() != ".pdf":
                raise HTTPException(400, detail={"error_code": "INVALID_FILE_TYPE", "filename": filename})
            content = await item.read(MAX_FILE_BYTES + 1)
            if len(content) > MAX_FILE_BYTES:
                raise HTTPException(413, detail={"error_code": "FILE_TOO_LARGE", "filename": filename})
            total += len(content)
            if total > MAX_BATCH_BYTES:
                raise HTTPException(413, detail={"error_code": "BATCH_TOO_LARGE"})
            if not content.startswith(b"%PDF-"):
                raise HTTPException(400, detail={"error_code": "INVALID_PDF", "filename": filename})
            document_id = str(uuid.uuid4())
            upload_path = STORE / "uploads" / f"{document_id}.pdf"
            upload_path.write_bytes(content)
            staged.append((document_id, filename, str(upload_path)))
        now = _utc()
        with _connect() as db:
            db.execute("INSERT INTO batches (id, created_at) VALUES (?, ?)", (batch_id, now))
            db.executemany(
                "INSERT INTO documents (id,batch_id,filename,upload_path,status,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?)",
                [(doc_id, batch_id, filename, path, "QUEUED", now, now) for doc_id, filename, path in staged],
            )
            db.commit()
    except Exception:
        for _, _, path in staged:
            Path(path).unlink(missing_ok=True)
        raise
    # A worker may already have claimed a file by the time the response is sent.
    return {
        "success": True,
        "batchId": batch_id,
        "status": "QUEUED",
        "totalFiles": len(staged),
        "message": "Certificates accepted for processing",
        "files": [
            {"fileId": doc_id, "filename": filename, "status": "QUEUED"}
            for doc_id, filename, _ in staged
        ],
    }


@router.get("/batches/{batch_id}")
def get_batch(batch_id: str):
    view = batch_view(batch_id)
    if view is None:
        raise HTTPException(404, detail={"error_code": "BATCH_NOT_FOUND"})
    return view


def _normalize_certificate(record: dict, filename: str) -> dict:
    """Convert stored certificates (including legacy snake_case rows) to React fields.

    Old batches remain readable after changing the API formatter. Filename is
    taken from the uploaded-document database row, not untrusted result JSON.
    """
    return {
        "filename": filename,
        "typeName": record.get("typeName"),
        "qualificationName": record.get("qualificationName") or record.get("certificate_name"),
        "expiration": record.get("expiration"),
        "category": record.get("category"),
        "traningDate": record.get("traningDate") if "traningDate" in record else record.get("start_date"),
        "expireDate": record.get("expireDate") if "expireDate" in record else record.get("end_date"),
        "licenseNumber": record.get("licenseNumber") if "licenseNumber" in record else record.get("license_number"),
    }


def _read_certificates(row: sqlite3.Row) -> list[dict]:
    """Get normalized certificate records for one persisted PDF result."""
    try:
        raw = json.loads(row["result_json"] or "{}")
    except (TypeError, ValueError) as exc:
        raise ValueError("Stored extraction result is invalid JSON") from exc
    if not isinstance(raw, dict):
        raise ValueError("Stored extraction result is not an object")
    records = raw.get("data") or []
    if not isinstance(records, list):
        raise ValueError("Stored certificate data is not an array")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Stored certificate data contains a non-object")
    return [_normalize_certificate(rec, row["filename"]) for rec in records]


@router.get("/batches/{batch_id}/results")
def get_batch_results(batch_id: str):
    """Return progress and certificates from a single snapshot, in upload order."""
    with _connect() as db:
        rows = db.execute(
            "SELECT * FROM documents WHERE batch_id=? ORDER BY created_at, rowid",
            (batch_id,),
        ).fetchall()
    if not rows:
        raise HTTPException(404, detail={"error_code": "BATCH_NOT_FOUND"})

    certificates = []
    errors = []
    statuses = []
    for row in rows:
        status = row["status"]
        error = row["error"]
        if status == "COMPLETED":
            try:
                certificates.extend(
                    {"fileId": row["id"], **record} for record in _read_certificates(row)
                )
            except ValueError as exc:
                logger.error("Unreadable stored result for document_id=%s: %s", row["id"], exc)
                status = "FAILED"
                error = "Stored result unavailable"
        if status == "FAILED":
            errors.append({
                "fileId": row["id"], "filename": row["filename"],
                "error": error or "Document processing failed",
            })
        statuses.append(status)

    total = len(rows)
    completed = statuses.count("COMPLETED")
    finished = completed + len(errors)
    response = {
        "success": not errors,
        "batchId": batch_id,
        "status": _batch_status(statuses),
        "summary": {
            "total": total,
            "queued": statuses.count("QUEUED"),
            "processing": statuses.count("PROCESSING"),
            "completed": completed,
            "failed": len(errors),
            "progress": finished * 100 // total,
        },
        "data": certificates,
    }
    if errors:
        response["errors"] = errors
    return response


@router.get("/results/{result_id}")
def get_result(result_id: str):
    with _connect() as db:
        row = db.execute("SELECT * FROM documents WHERE id=?", (result_id,)).fetchone()
    if row is None:
        raise HTTPException(404, detail={"error_code": "RESULT_NOT_FOUND"})
    if row["status"] != "COMPLETED":
        raise HTTPException(409, detail={"error_code": "RESULT_UNAVAILABLE", "status": row["status"]})
    try:
        records = _read_certificates(row)
        raw = json.loads(row["result_json"])
    except (TypeError, ValueError) as exc:
        logger.error("Unreadable stored result for document_id=%s: %s", row["id"], exc)
        raise HTTPException(500, detail={"error_code": "RESULT_CORRUPT"}) from exc
    return {
        "batch_id": row["batch_id"],
        "document_id": row["id"],
        "status": "COMPLETED",
        "pages_processed": (raw.get("processing") or {}).get("page_count"),
        "extractedData": {
            "filename": row["filename"],
            "success": True,
            "data": [{k: v for k, v in record.items() if k != "filename"} for record in records],
        },
    }
