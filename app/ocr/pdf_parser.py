"""Extract PDF text with PyMuPDF and configurable OCR for scanned pages.

Optional local diagnostics (disabled by default):
    PowerShell: $env:DEBUG_PASSPORT_OCR = "true"

When enabled, logs OCR lines involving dates and saves rendered OCR page images
under debug_ocr/. These artifacts can contain sensitive document information.
"""

import logging
import os
import re
import time
from functools import lru_cache
from pathlib import Path

import pymupdf as fitz

from app.config import settings

logger = logging.getLogger("uvicorn.error")

_DATE_LINE_PATTERN = re.compile(
    r"\b(?:issue|expiry|expiration|expir|valid|"
    r"\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+\d{4})\b",
    re.IGNORECASE,
)


def _debug_ocr_enabled() -> bool:
    return os.getenv("DEBUG_PASSPORT_OCR", "false").strip().lower() in (
        "true", "1", "yes", "on"
    )


def _log_ocr_date_lines(ocr_text: str, page_number: int, engine: str) -> None:
    """Log potentially relevant OCR lines, only in explicitly enabled local debug mode."""
    lines = ocr_text.splitlines()
    date_lines = [
        (index + 1, line.strip())
        for index, line in enumerate(lines)
        if _DATE_LINE_PATTERN.search(line)
    ]
    logger.info(
        "OCR diagnosis: page=%s engine=%s total_lines=%s date_lines=%s",
        page_number,
        engine,
        len(lines),
        date_lines,
    )


# --------------------------------------------------
# PaddleOCR initialization
# --------------------------------------------------

@lru_cache(maxsize=4)
def _make_paddle(language: str):
    """Initialize and cache PaddleOCR (oneDNN disabled for CPU compatibility)."""
    from paddleocr import PaddleOCR

    cfg = settings()
    kwargs = dict(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
        text_det_limit_type="max",
        text_det_limit_side_len=cfg["paddle_det_side"],
    )

    # Explicit model names make PaddleOCR ignore `lang`.
    if cfg["paddle_det_model"]:
        kwargs["text_detection_model_name"] = cfg["paddle_det_model"]
    if cfg["paddle_rec_model"]:
        kwargs["text_recognition_model_name"] = cfg["paddle_rec_model"]
    if not (cfg["paddle_det_model"] or cfg["paddle_rec_model"]):
        kwargs["lang"] = language
    if cfg["paddle_cpu_threads"] > 0:
        kwargs["cpu_threads"] = cfg["paddle_cpu_threads"]

    return PaddleOCR(**kwargs)


def warmup():
    """Load the PaddleOCR model once at startup so the first request is not slow."""
    conf = settings()
    if "paddleocr" in conf["ocr_cascade"] or conf["ocr_engine"] == "paddleocr":
        from PIL import Image
        _paddle_ocr(Image.new("RGB", (320, 120), "white"), conf["paddleocr_lang"])


# --------------------------------------------------
# PaddleOCR text extraction
# --------------------------------------------------

def _paddle_ocr(image, lang: str) -> str:
    """Recognize text using PaddleOCR 3.x's `rec_texts` result field."""
    import numpy as np

    ocr = _make_paddle(lang)
    image_array = np.asarray(image.convert("RGB"))
    results = ocr.predict(image_array)
    lines = []

    for item in results:
        if hasattr(item, "json"):
            data = item.json
            if callable(data):
                data = data()
        else:
            data = item

        if isinstance(data, dict):
            data = data.get("res", data)
            for text in data.get("rec_texts", []):
                if text:
                    lines.append(str(text))

    return "\n".join(lines).strip()


# --------------------------------------------------
# Tesseract fallback
# --------------------------------------------------

def _tesseract_ocr(image, lang: str) -> str:
    """Extract text using Tesseract OCR."""
    import pytesseract
    return pytesseract.image_to_string(image, lang=lang).strip()


# --------------------------------------------------
# OCR engine selection
# --------------------------------------------------

def ocr_image(image, conf: dict):
    """Use configured OCR engine, falling back only on empty/error results."""
    selected = conf.get("ocr_engine", "tesseract").lower()
    fallback = conf.get("ocr_fallback", "tesseract").lower()
    engines = [selected]
    if fallback not in (selected, "none", ""):
        engines.append(fallback)

    failures = []
    for engine in engines:
        try:
            if engine == "paddleocr":
                result = _paddle_ocr(image, conf.get("paddleocr_lang", "en"))
            elif engine == "tesseract":
                result = _tesseract_ocr(image, conf.get("tesseract_lang", "eng"))
            else:
                raise ValueError("Unknown OCR_ENGINE: " + engine)

            if result.strip():
                return result.strip(), engine
            failures.append(f"{engine}: returned no text")
        except Exception as exc:
            failures.append(f"{engine}: {type(exc).__name__}: {exc}")

    raise RuntimeError("OCR failed: " + "; ".join(failures))


# --------------------------------------------------
# PDF processing
# --------------------------------------------------

def parse_pdf(path: Path, engine: str | None = None) -> dict:
    """Read embedded PDF text and OCR scanned/sparse pages as necessary."""
    conf = settings()

    # Cascade mode: run exactly one engine, no hidden fallback.
    if engine:
        conf = {**conf, "ocr_engine": engine, "ocr_fallback": "none"}

    zoom = (
        conf["paddle_zoom"]
        if conf["ocr_engine"] == "paddleocr"
        else conf["tesseract_zoom"]
    )
    debug_enabled = _debug_ocr_enabled()
    pages = []
    engines_used = set()
    ocr_seconds = 0.0
    last_failure = None
    ocr_attempted = 0
    ocr_succeeded = 0

    with fitz.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Encrypted PDF is not supported in local mode")
        if len(pdf) > conf["max_pages"]:
            raise ValueError(f"PDF exceeds maximum {conf['max_pages']} pages")

        for i, page in enumerate(pdf):
            content = page.get_text("text", sort=True).strip()

            # Preserve original behavior: scanned PDFs may carry an unusable text layer.
            requires_ocr = (
                len(content) < conf["ocr_min_text"]
                or bool(page.get_images(full=True))
            )

            if requires_ocr:
                from PIL import Image
                from app.ocr.regions import page_clip, render

                clip = (
                    page_clip(page, conf["crop_max_area"], conf["crop_max_outside"])
                    if conf["autocrop"]
                    else None
                )
                pix = render(page, zoom, conf["ocr_crop_px"], clip)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

                if debug_enabled:
                    # Avoid overwriting images between independent attempts or requests.
                    # The source name may be a temporary `document.pdf`; diagnostics
                    # are intended for one local debug request at a time.
                    debug_dir = Path("debug_ocr")
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    debug_image = debug_dir / f"page_{i + 1}_{conf['ocr_engine']}_ocr.png"
                    try:
                        image.save(debug_image)
                        logger.info(
                            "OCR rendered image saved: %s (dimensions=%sx%s)",
                            debug_image,
                            image.width,
                            image.height,
                        )
                    except OSError as exc:
                        logger.warning("Could not save OCR debug image: %s", exc)

                started = time.perf_counter()
                ocr_attempted += 1
                try:
                    ocr_text, used = ocr_image(image, conf)
                    ocr_seconds += time.perf_counter() - started

                    if debug_enabled:
                        _log_ocr_date_lines(ocr_text, i + 1, used)

                    if ocr_text:
                        ocr_succeeded += 1
                        content = (content + "\n" + ocr_text).strip()
                        engines_used.add(used)

                except RuntimeError as exc:
                    ocr_seconds += time.perf_counter() - started
                    last_failure = exc
                    if debug_enabled:
                        logger.warning("OCR failed for page %s: %s", i + 1, exc)
            elif debug_enabled:
                logger.info(
                    "OCR skipped: page=%s embedded_text_chars=%s (no OCR image saved)",
                    i + 1,
                    len(content),
                )
                _log_ocr_date_lines(content, i + 1, "embedded_text")

            pages.append({"page": i + 1, "text": content})

    if ocr_attempted and not ocr_succeeded and last_failure is not None:
        raise last_failure

    return {
        "text": "\n\n".join(item["text"] for item in pages),
        "pages": pages,
        "engine": "local",
        "ocr_engines_used": sorted(engines_used),
        "ocr_seconds": round(ocr_seconds, 2),
    }
