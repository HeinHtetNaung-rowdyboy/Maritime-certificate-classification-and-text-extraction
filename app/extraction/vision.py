"""Qwen2.5-VL vision extraction via local Ollama with PDF rasterization.

Compatible with app.pipeline.process_document():
    render_pages(path) -> list[bytes]
    extract_vision(path, text, certificate_name, images=None) -> dict

Set DEBUG_PASSPORT_VISION=true to save exactly the image pages passed to Ollama
under DEBUG_VISION_DIR (default: debug_vision). These images contain personal
information; do not commit them to source control.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pymupdf as fitz

from app.config import settings
from app.extraction.date_parser import parse_date
from app.llm.client import json_chat

logger = logging.getLogger("uvicorn.error")

FIELD_NAMES = [
    "training_date",
    "issue_date",
    "examination_date",
    "expire_date",
    "license_number",
]

CERTIFICATE_EXTRACTION_RULES = """
Certificate-specific extraction rules:

1. COVID Vaccine
   - Find the vaccination table.
   - Locate the row labeled "2nd Dose" or "Second Dose".
   - Extract the date under the "Vaccination Date" column.
   - Do not use Appointment Date, 1st Dose, or Booster Date.
   - Return the second-dose vaccination date as training_date.
   - If the 2nd Dose vaccination date is not visible or is ambiguous,
     return null for training_date.

2. 선원수첩/Seaman Book (MM)
   - Locate "Book No.", "Book Number", or "Seaman Book No.".
   - Extract the exact value as license_number.
   - Do not confuse Book No. with Passport No., SID No., or SIRB
     references printed elsewhere.
   - If Book No. is missing or unclear, return null for license_number.

3. 여권/Passport
   PASSPORT NUMBER:
   - Extract the CURRENT passport number from the identity page,
     beside "Passport No.", "Passport Number", or "Document No.".
   - Cross-check the machine-readable zone (MRZ) if visible.
   - Ignore previous passport numbers in endorsements or observations,
     such as "issued in replacement of passport No. ...".
   - Return the current number as license_number; if unclear return null.

   DATE OF ISSUE:
   - Locate "Date of Issue", "Issue Date", or "Date de délivrance".
   - Read the date physically beside or below its label.
   - Example: 22 AUG 2024 -> issue_date = "2024-08-22".
   - Never use the Date of Birth as issue_date.

   DATE OF EXPIRY:
   - Locate "Date of Expiry", "Expiry Date", "Expiration Date",
     "Date of Expiration", or "Date d'expiration".
   - Inspect the value printed directly below or beside this label.
   - The label and value may be on different lines or in adjacent columns.
   - Example: 21 AUG 2029 -> expire_date = "2029-08-21".
   - Verify that the date belongs to the expiry label, not the
     birth date, issue date, a visa, or an old passport endorsement.
   - Do not calculate the expiry date from issue_date or MRZ alone.
   - Use the original image even if OCR omits or scrambles the date.
   - If the expiry date is missing, obscured, or ambiguous, return null.

   PASSPORT LAYOUT:
   - Passport fields may have English and French (or other) labels.
   - Interpret spatial alignment in the image; do not assume the OCR
     text is in the correct reading order.
   - Inspect all attached document page images before returning null.


4. HR Certificate
   - Extract Seafarer's Book No. or Certificate No. as license_number.
   - Locate the COURSE COMPLETED table and its COURSE PERIOD / PERIOD column.
   - For this HR Course Period, a YY.MM.DD date range is used.
   - Example: 26.01.27 ~ 26.01.27 means
     27 January 2026 to 27 January 2026.
   - Extract the FIRST date of the Course Period as
     training_date = "2026-01-27".
   - Extract the SEPARATE VALIDITY column, e.g.
     "2027.01.26 until", as expire_date = "2027-01-26".
   - Never use the VALIDITY date as training_date.
   - Never use Date of Birth as training_date.
   - Never use the end of the Course Period as expire_date unless
     the separate VALIDITY field explicitly confirms that date.
   - If the Course Period date format or association is unclear,
     return null for training_date rather than guessing.

5. Yellow Book (International Certificate of Vaccination or Prophylaxis)
   - Extract a clearly labeled CDC No. as license_number; otherwise use a
     clearly labeled Passport / Travel Document number.
   - Focus specifically on CHOLERA vaccination rows, including ORAL CHOLERA,
     CHOLERA VACCINE and CHOLERA 0.5ml. Do not use Yellow Fever dates.
   - Find ALL Cholera vaccination administration dates, including diagonal
     stamps, handwritten or rotated dates. Use image layout, not only OCR order.
   - If two or more Cholera doses are present, select the LATEST actual
     vaccination date; return it as training_date (YYYY-MM-DD).
   - If the selected Cholera dose has a printed VALID UPTO / Valid Until date,
     return that exact date as expire_date.
   - Otherwise, if the selected Cholera entry explicitly says '2 yrs Valid',
     calculate 2 calendar years from training_date MINUS ONE DAY, inclusive.
     Example: 27 NOV 2026 -> 26 NOV 2028.
   - Never borrow the expiry of a different vaccination entry.
   - Never select Date of Birth, the earliest date by default, or the booklet
     issue date as training_date.
   - If the correct Cholera dose cannot be visually associated with a date,
     return null for training_date and expire_date instead of guessing.
   - If no Cholera vaccination exists, return null for Cholera-specific fields
     rather than using a Yellow Fever date as a fallback.

6. Medical Book
   - Extract Medical Book No. / Medical Record No. / Certificate No.
     as license_number when explicitly labeled.
   - Extract Date of Issue as issue_date.
   - Extract Date of Expiry as expire_date.
   - Preserve the correct association between labeled dates and values.

7. Medical Test
   - Examine the first TWO pages of the Medical Test PDF.
   - Extract C.D.C No. or CDC No. as license_number.
   - start_date comes ONLY from Date of Exam or Date of Examination.
   - Return that value as examination_date.
   - Locate Date of Exam and read the value physically beside it.
   - Never use Date of Birth or DOB as examination_date.
   - Extract Valid up To / Valid Until as expire_date; it may be on page 2.
   - Use visible table layout, not the OCR text ordering, to associate dates.
   - If unclear, return null instead of selecting a different date.

8. Medical Certificate
   - Extract Medical Certificate No. / Certificate No. as license_number.
   - start_date comes ONLY from the labeled Date of Examination.
   - Return Date of Examination as examination_date.
   - Date of Birth / DOB must NEVER be returned as examination_date.
   - A typical Medical Certificate contains a two-column date table:
       Date of examination | Date of expiry
       06-Mar-2026        | 05-Mar-2028
   - Read each value directly below its corresponding column header.
   - Return the labeled Date of Expiry as expire_date.
   - Do not use Date of Issue as examination_date.
   - Do not select the first or earliest date in the document.
   - If Date of Examination is unclear, return null for examination_date
     rather than substituting Date of Birth.

9. Comoros (KM) Certificate Of Endorsement (standard and GMDSS)
   - Apply to BOTH (KM)Certificate Of Endorsement and
     (KM) Certificate Of Endorsement (GMDSS).
   - Keep the classified certificate_name unchanged: GMDSS remains GMDSS.
   - Locate "Date of issue" and return its date as issue_date.
   - French and English month names may appear together.
   - Example: "Date of issue : 29 SEPTEMBRE 2025" means
     issue_date = "2025-09-29".
   - Locate "indicated until" (or an explicitly labeled expiry date).
   - Example: "indicated until 07 DECEMBER 2028" means
     expire_date = "2028-12-07".
   - Read the document's own endorsement / certificate number as license_number.
   - For GMDSS, prefer a clearly labeled GMDSS / radio operator endorsement
     number when multiple unrelated certificate numbers appear.
   - Example: "2DK002611" means license_number = "2DK002611".
   - Do not use Date of Birth, an unrelated STCW date, or issue_date as expiry.
   - Do not calculate validity from the issue date.
   - If a field is obscured or ambiguous, return null for that field.

10. Gambia (GM) Certificate Of Endorsement (standard and GMDSS)
   - Apply to BOTH (GM) Certificate Of Endorsement and
     (GM) Certificate Of Endorsement (GMDSS).
   - The issuer should be the Gambia International Ship Registry or
     another clearly identified Gambia issuing authority.
   - Keep the certificate subtype unchanged: standard and GMDSS are distinct.
   - GMDSS typically lists Radiocommunications / Operational and
     capacity GMDSS Radio Operator.
   - Standard endorsement may list Navigation / Management and Chief Mate.
   - Read the document's explicitly labeled Date of Issue / Issue Date
     into issue_date, never Date of Birth.
   - Read the explicitly labeled Date of Expiry, Valid Until, or
     'indicated until' into expire_date, including when on another page.
   - Read this endorsement's own Endorsement No. / Certificate No.
     into license_number; do not borrow passport or referenced license numbers.
    - The endorsement number may appear immediately before the label "ISSUED TO".
    - If OCR joins the endorsement number and label, separate them.
    - Example: "2DK002611ISSUEDTO" must return license_number = "2DK002611".
    - Never include "ISSUED TO" as part of license_number.
    - Do not invent a number if it cannot be read clearly.
    - Preserve the actual endorsement number except insignificant OCR whitespace.
   - Read physical label-to-value layout; do not assume OCR line order.
   - Do NOT calculate expiry from issue date or use an unrelated date.
   - If a field is missing or ambiguous, return null.

11. Marshall Islands (MH) Certificate Of Endorsement (standard and GMDSS)
    - Applies only when the issuing authority is Marshall Islands.
    - Standard CoE: Navigation, Management, Chief Mate capacity.
    - GMDSS CoE: Radiocommunications, Operational, and
      'General Operator - GMDSS' (or 'GMDSS Radio Operator') capacity.
    - Select GMDSS only if the capacity is General Operator - GMDSS
      or GMDSS Radio Operator. Chief Mate / Management is STANDARD MH.
    - Do not treat the word Radiocommunications alone as GMDSS evidence.
    - If the preliminary subtype contradicts the visible capacity, flag the
      mismatch by using only the fields visible in the actual document.
    - Extract explicitly printed Date of Issue as issue_date (start_date).
    - Extract explicitly printed Date of Expiry, Valid Until or
      'indicated until' as expire_date (end_date).
    - For MH certificates with TWO 'Certificate No.' fields, license_number
      is the TOP Certificate No. within 'certifies Certificate No. ... issued to'.
    - The BOTTOM Certificate No. beside 'Issued on' is NOT license_number.
    - Example of layout ONLY: top 2DK002821; bottom 1393116.
      Return 2DK002821, NEVER 1393116 in that example.
    - This applies to MH standard AND MH GMDSS endorsements.
    - Extract 'Issued on' as issue_date and 'indicated until' as expire_date.
    - Never use Republic of the Marshall Islands as license_number.
    - Use the visible spatial arrangement; do not trust OCR order alone.
    - If the number is missing, return null; do not select issuer/header text.
    - If OCR appends ISSUEDTO to a number, remove the label, not the number.
    - Never use Date of Birth as a certificate date and never calculate expiry.
    - Missing or ambiguous fields must be returned as null.

General rules:
   - Extract only information visible in the document images.
   - Never invent dates or document numbers.
   - Do not use Date of Birth as a certificate date.
   - Do not calculate or infer expiration dates EXCEPT the explicitly stated
     Yellow Book Cholera '2 yrs Valid' inclusive business rule.
   - Preserve the original certificate number text.
   - Convert clearly readable dates to YYYY-MM-DD.
   - Return null for values that are missing, unreadable, or ambiguous.
   - Return only the requested JSON fields.
"""


def _debug_enabled() -> bool:
    return os.getenv("DEBUG_PASSPORT_VISION", "false").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _save_debug_images(images: list[bytes]) -> None:
    """Save the actual PNG bytes passed to the model, only when enabled."""
    if not _debug_enabled():
        return

    debug_dir = Path(os.getenv("DEBUG_VISION_DIR", "debug_vision"))
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        for index, image in enumerate(images, start=1):
            filename = debug_dir / f"vision_page_{index}.png"
            filename.write_bytes(image)
            logger.info("Vision diagnostic image saved: %s", filename)
    except OSError as exc:
        # Diagnostics should never prevent normal inference.
        logger.warning("Unable to save vision diagnostic image: %s", exc)


def render_pages(path: Path, certificate_name: str = "") -> list[bytes]:
    """Render up to vision_max_pages as PNGs with the project's settings."""
    cfg = settings()
    images: list[bytes] = []

    with fitz.open(path) as pdf:
        if len(pdf) > cfg["max_pages"]:
            raise ValueError("Too many pages")

        from app.ocr.regions import page_clip, render

        page_limit = 2 if (certificate_name == "Medical Test" or
                           certificate_name in {
                               "(MH) Certificate Of Endorsement",
                               "(MH) Certificate Of Endorsement (GMDSS)",
                           }) else cfg["vision_max_pages"]
        for index in range(min(len(pdf), page_limit)):
            page = pdf[index]
            clip = (
                page_clip(page, cfg["crop_max_area"], cfg["crop_max_outside"])
                if cfg["autocrop"]
                else None
            )
            pix = render(page, cfg["vision_zoom"], cfg["vision_crop_px"], clip)
            images.append(pix.tobytes("png"))

    return images


def extract_vision(
    path: Path,
    text: str,
    certificate_name: str,
    images=None,
) -> dict:
    """Extract five structured fields, keeping the existing pipeline contract."""
    images = images if images is not None else render_pages(path, certificate_name)

    if not images:
        raise ValueError("No document page images available to vision extractor")

    # Save exactly what the model sees, including when the pipeline rendered
    # the pages earlier and passed them via the `images` argument.
    _save_debug_images(images)

    prompt = (
        f"Preliminary document classification: {certificate_name}.\n"
        "Use the visible document title; a passport number alone does not make a document a Passport.\n"
        "Examine the attached maritime document images carefully.\n"
        "Treat the actual image as the primary evidence and the OCR text\n"
        "as supporting context, since OCR reading order may be incorrect.\n"
        "Use visual alignment of labels and values, including bilingual labels.\n"
        "Extract ONLY explicitly visible values.\n\n"
        "Return a valid JSON object with exactly these keys:\n"
        "training_date, issue_date, examination_date, expire_date, license_number.\n\n"
        "Dates must be YYYY-MM-DD when unambiguous; otherwise use null.\n"
        "Recognize JAN, FEB, MAR, APR, MAY, JUN, JUL, AUG, SEP, OCT, NOV, DEC.\n"
        "Before returning null for the relevant date fields, carefully inspect\n"
        "every visible page for its labeled value, including rotated stamps.\n"
        "Do not use Date of Birth as issue, training, or examination date.\n"
        "Do not infer expiry except for Yellow Book Cholera '2 yrs Valid': "
        "two calendar years from the selected dose, minus one day. "
        "Never invent a license number.\n\n"
        "For a multi-certificate booklet, report document-level dates only\n"
        "when consistent. If different expiry dates are present without a\n"
        "clear document-level expiry, return null.\n\n"
        f"{CERTIFICATE_EXTRACTION_RULES}\n\n"
        "Original OCR context (may contain mistakes):\n"
        + (text or "")[:9000]
    )

    obj = json_chat(
        "You are a maritime document transcription worker. "
        "Return only valid JSON with the five requested fields; "
        "use null for values that cannot be read reliably.",
        prompt,
        images,
    )

    if not isinstance(obj, dict):
        raise ValueError("Vision extractor returned non-object")

    output = {}
    for key in FIELD_NAMES:
        value = obj.get(key)
        if not isinstance(value, str) or not value.strip():
            output[key] = None
        elif key.endswith("_date"):
            # Only accept dates our shared validator/parser can normalize.
            # An unclear date is not silently converted to an invented one.
            output[key] = parse_date(value.strip())
        else:
            output[key] = value.strip()

    if "passport" in (certificate_name or "").casefold():
        logger.info(
            "Vision Passport result: issue_present=%s, expiry_present=%s, "
            "number_present=%s, image_count=%s",
            bool(output["issue_date"]),
            bool(output["expire_date"]),
            bool(output["license_number"]),
            len(images),
        )

    return output
