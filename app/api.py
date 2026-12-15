"""Unified maritime certificate uploads.

POST /api/v1/certificates/process
Multipart: file (single), files (repeated). No frontend AI/Spring flags.
Responds directly to the frontend; never forwards to Spring Boot.
Returns simplified JSON: list of PDF result objects for single or multiple uploads.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import io
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import fitz
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from app.config import settings
from app.pipeline import process_document
from app.integration.certificate_metadata import get_certificate_metadata

logger = logging.getLogger("uvicorn.error")
DOC_EXTS = {".pdf", ".jpg", ".jpeg", ".png", ".webp"}
UPLOAD_EXTS = DOC_EXTS | {".zip"}
MAX_FILES = int(os.getenv("MAX_BATCH_FILES", "100"))
MAX_ZIP_UNCOMPRESSED_MB = int(os.getenv("MAX_ZIP_UNCOMPRESSED_MB", "200"))
MAX_ZIP_ENTRIES = int(os.getenv("MAX_ZIP_ENTRIES", "250"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        from app.ocr.pdf_parser import warmup
        await run_in_threadpool(warmup)
    except Exception as exc:
        logger.warning("OCR warm-up skipped: %s: %s", type(exc).__name__, exc)
    # Runs one OCR/Qwen batch job at a time; completed results are persisted.
    from app.async_batches import start_worker, stop_worker
    start_worker(_process_one_for_batch)
    try:
        yield
    finally:
        stop_worker()


app = FastAPI(
    lifespan=lifespan,
    title="Maritime Certificate AI - Unified Upload",
    version="3.0.0",
)

origins = [
    value.strip()
    for value in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if value.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "ocr_backend": settings()["backend"]}


def _assert_file_type(name: str, content: bytes) -> None:
    suffix = Path(name).suffix.lower()
    if suffix not in DOC_EXTS:
        raise ValueError(f"Unsupported document type: {suffix or '(missing extension)'}")
    if suffix == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF signature")
    else:
        try:
            with Image.open(io.BytesIO(content)) as img:
                img.verify()
                expected = {
                    ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"
                }[suffix]
                if img.format != expected:
                    raise ValueError(f"Image content does not match {suffix} extension")
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError("Invalid or unsupported image") from exc


def _image_to_pdf(content: bytes, path: Path) -> None:
    with Image.open(io.BytesIO(content)) as img:
        img.load()
        if img.width * img.height > 40_000_000:
            raise ValueError("Image resolution exceeds 40 megapixels")
        rgb = img.convert("RGB")
        out = io.BytesIO()
        rgb.save(out, format="PNG")
        width, height = rgb.size
    doc = fitz.open()
    try:
        page = doc.new_page(width=width, height=height)
        page.insert_image(page.rect, stream=out.getvalue())
        doc.save(str(path))
    finally:
        doc.close()


def _process_one(name: str, content: bytes) -> dict:
    start = perf_counter()
    item = {"filename": name, "success": False}
    try:
        _assert_file_type(name, content)
        with TemporaryDirectory(prefix="maritime_doc_") as tmp:
            pdf_path = Path(tmp) / "document.pdf"
            if Path(name).suffix.lower() == ".pdf":
                pdf_path.write_bytes(content)
            else:
                _image_to_pdf(content, pdf_path)
            result = process_document(pdf_path, True)  # Enable existing quality-gated AI fallback
            logger.info("TIMINGS %s: %s", name, result.get("processing", {}).get("timings", {}))
            logger.info("OCR ATTEMPTS %s: %s", name, result.get("processing", {}).get("ocr_attempts", []))
        item.update(result)
        item["filename"] = name
    except Exception as exc:
        logger.exception("Document processing failed for %s", name)
        item.update({"success": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
    item.setdefault("processing", {})
    timings = item["processing"].setdefault("timings", {})
    timings["document_elapsed_s"] = round(perf_counter() - start, 3)
    return item


def _unpack_zip(blob: bytes, archive_name: str, max_each: int) -> list[tuple[str, bytes]]:
    docs: list[tuple[str, bytes]] = []
    total_bytes = 0
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            entries = zf.infolist()
            if len(entries) > MAX_ZIP_ENTRIES:
                raise ValueError("ZIP contains too many entries")
            for info in entries:
                if info.is_dir():
                    continue
                path = Path(info.filename.replace("\\", "/"))
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Unsafe ZIP member path")
                if Path(info.filename).suffix.lower() not in DOC_EXTS:
                    continue
                if info.flag_bits & 0x1:
                    raise ValueError("Encrypted ZIP members are not supported")
                if info.file_size > max_each:
                    raise ValueError(f"ZIP member exceeds per-file size limit: {info.filename}")
                total_bytes += info.file_size
                if total_bytes > MAX_ZIP_UNCOMPRESSED_MB * 1024 * 1024:
                    raise ValueError("ZIP exceeds total uncompressed size limit")
                if len(docs) >= MAX_FILES:
                    raise ValueError("Too many documents in upload")
                with zf.open(info) as member:
                    data = member.read(max_each + 1)
                if len(data) > max_each:
                    raise ValueError("ZIP member exceeds per-file size limit")
                docs.append((f"{archive_name}/{info.filename}", data))
    except (zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        raise ValueError("Invalid ZIP archive") from exc
    if not docs:
        raise ValueError("ZIP contains no supported PDF or image documents")
    return docs


# Known component identifiers from the All-in-One extractor.
# These resolve the component's official name, NOT its metadata via code.
AIO_COMPONENT_NAMES = {
    "SSA": "Ship Security Awareness",
    "BST": "기초안전/Basic Safety Training",
}


def _certificate_record(certificate_name: str | None, values: dict) -> dict:
    """Return one certificate with the seven frontend fields in order."""
    try:
        # Name-only lookup: do not pass certificate_code as a keyword argument.
        metadata = get_certificate_metadata(certificate_name) or {}
    except (OSError, ValueError, TypeError) as exc:
        logger.error("Certificate master lookup failed for %r: %s", certificate_name, exc)
        metadata = {}
    return {
        "typeName": metadata.get("typeName"),
        "qualificationName": certificate_name,
        "expiration": metadata.get("expiration"),
        "category": metadata.get("category"),
        "traningDate": values.get("start_date"),
        "expireDate": values.get("end_date"),
        "licenseNumber": values.get("license_number"),
    }


def _frontend_payload(name: str, item: dict) -> dict:
    """One document with a data array; optionally verified All-in-One components."""
    success = bool(item.get("success"))
    values = item.get("data") or {}
    records: list[dict] = []
    if success and isinstance(values, dict):
        certificate_name = values.get("certificate_name")
        if certificate_name:
            records.append(_certificate_record(certificate_name, values))

        if isinstance(certificate_name, str) and certificate_name.strip().casefold() == "all in one":
            seen: set[str] = set()
            for component in values.get("components") or []:
                if not isinstance(component, dict) or component.get("verified") is not True:
                    continue
                component_name = component.get("certificate_name")
                if not component_name:
                    component_name = AIO_COMPONENT_NAMES.get(component.get("certificate_code"))
                if not isinstance(component_name, str) or not component_name.strip():
                    continue
                norm = component_name.strip().casefold()
                if norm == "all in one" or norm in seen:
                    continue
                seen.add(norm)
                records.append(_certificate_record(component_name, component))

    payload = {"filename": name, "success": success, "data": records}
    if not success:
        payload["error"] = item.get("error") or "Certificate processing failed"
    return payload


@app.post("/api/v1/certificates/process")
async def process_uploads(
    file: list[UploadFile] | None = File(default=None),
    files: list[UploadFile] | None = File(default=None),
):
    # Accept one or multiple uploads under either "file" or "files".
    uploads = (file or []) + (files or [])

    logger.info(
        "Received %d files: %s",
        len(uploads),
        [upload.filename for upload in uploads],
    )

    if not uploads:
        raise HTTPException(
            status_code=400,
            detail="No files received. Use 'file' or 'files' as the multipart form-data key.",
        )
    if len(uploads) > MAX_FILES:
        raise HTTPException(status_code=413, detail="Too many uploaded files")

    max_each = int(settings()["max_upload_mb"]) * 1024 * 1024
    docs: list[tuple[str, bytes]] = []
    upload_errors: list[dict] = []
    for upload in uploads:
        name = Path(upload.filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in UPLOAD_EXTS:
            upload_errors.append({"filename": name, "success": False, "error": "Unsupported upload extension"})
            continue
        cap = (
            MAX_ZIP_UNCOMPRESSED_MB if suffix == ".zip"
            else int(settings()["max_upload_mb"])
        ) * 1024 * 1024
        blob = await upload.read(cap + 1)
        if len(blob) > cap:
            upload_errors.append({"filename": name, "success": False, "error": "Upload exceeds size limit"})
            continue
        if suffix == ".zip":
            try:
                members = _unpack_zip(blob, name, max_each)
                if len(docs) + len(members) > MAX_FILES:
                    raise ValueError("Too many documents in upload")
                docs.extend(members)
            except ValueError as exc:
                upload_errors.append({"filename": name, "success": False, "error": str(exc)})
        else:
            docs.append((name, blob))
        if len(docs) > MAX_FILES:
            raise HTTPException(status_code=413, detail="Too many documents")

    results = list(upload_errors)
    for name, blob in docs:
        item = await run_in_threadpool(_process_one, name, blob)
        results.append(item)

    simplified_results = [
        _frontend_payload(item.get("filename", ""), item) for item in results
    ]
    return simplified_results


def _process_one_for_batch(name: str, content: bytes) -> dict:
    """Convert the existing pipeline response to the frontend certificate schema."""
    original = _process_one(name, content)
    payload = _frontend_payload(name, original)
    payload["processing"] = original.get("processing", {})
    return payload


# Preserve the synchronous endpoint; add the asynchronous batch endpoints.
from app.async_batches import router as certificate_batch_router
app.include_router(certificate_batch_router)
