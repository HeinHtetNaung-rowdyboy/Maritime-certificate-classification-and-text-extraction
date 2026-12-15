"""Diagnose SID PDF OCR and classification per configured local OCR engine.

Run from the project root:
    python test_sid_pipeline.py

Only run against documents you are authorized to inspect. Diagnostic lines may
contain identity-document details; redact before sharing and avoid committing logs.
"""

from pathlib import Path
import re

from app.config import settings
from app.ocr.pdf_parser import parse_pdf
from app.classification.classifier import classify
from app.classification.rules import sid_evidence


pdf_path = Path("data/samples/sid/SID.pdf")

if not pdf_path.exists():
    raise FileNotFoundError(f"PDF not found: {pdf_path.resolve()}")

cfg = settings()

print("=" * 60)
print("SID PDF CLASSIFICATION TEST")
print("=" * 60)
print("PDF:", pdf_path)
print("OCR backend:", cfg["backend"])
print("OCR cascade:", cfg["ocr_cascade"])

engines = cfg["ocr_cascade"] or [None]

for engine in engines:
    print("\n" + "-" * 60)
    print("OCR ENGINE:", engine)

    try:
        parsed = parse_pdf(pdf_path, engine)
        text = parsed.get("text", "") or ""

        print("OCR text length:", len(text))
        print("SID evidence:", sid_evidence(text))
        print("Classification:", classify(text))

        if engine == "paddleocr":
            print("\n========== SID OCR DIAGNOSTICS ==========")
            print("OCR lines:")

            # repr() displays hidden characters/newlines. Review locally,
            # as OCR lines can include private identity-document details.
            for index, line in enumerate(text.splitlines()[:20]):
                if re.search(
                    r"\bSID\b|myanmar|nationality|"
                    r"document|date|expiry|issue",
                    line,
                    re.I,
                ):
                    print(index, repr(line))

            print("SID evidence:", sid_evidence(text))
            print("========================================")

    except Exception as exc:
        print("ERROR:", type(exc).__name__, str(exc))

print("\nTEST COMPLETED")
