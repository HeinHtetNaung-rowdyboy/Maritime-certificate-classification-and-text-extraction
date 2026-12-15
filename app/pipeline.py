"""Maritime certificate pipeline with per-document, per-stage timings."""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

logger = logging.getLogger("uvicorn.error")

from app.config import settings
from app.ocr.pdf_parser import parse_pdf as local_parse
from app.ocr.landingai import parse_pdf as cloud_parse, extract_fields as cloud_extract
from app.classification.classifier import classify
from app.extraction.extractor import extract_fields
from app.extraction.date_parser import parse_date, first_date, DATE_PATTERN
from app.validation.validator import validate_and_normalize
from app.validation.gate import check as gate_check, find_certificate


def _attempt(path: Path, engine, mode: str, earlier_cls=None) -> dict:
    """One OCR attempt: parse, classify, extract/validate, and quality gate."""
    started = time.perf_counter()
    stages = {"ocr_s": 0.0, "classification_s": 0.0, "rules_validation_s": 0.0}

    try:
        t = time.perf_counter()
        try:
            parsed = cloud_parse(path) if mode == "landingai" else local_parse(path, engine)
        finally:
            stages["ocr_s"] += time.perf_counter() - t

        t = time.perf_counter()
        try:
            classification = classify(parsed["text"])
            disagreement = False
            if earlier_cls:
                confident = (
                    classification["certificate_name"] != "Unknown"
                    and not classification["requires_review"]
                )
                if not confident:
                    classification = earlier_cls
                elif classification["certificate_name"] != earlier_cls["certificate_name"]:
                    disagreement = True
        finally:
            stages["classification_s"] += time.perf_counter() - t

        t = time.perf_counter()
        try:
            fields = extract_fields(parsed["text"], classification["certificate_name"])
            data, validation_warnings = validate_and_normalize(classification, fields)
            ok, reasons = gate_check(classification, data, parsed["text"], engine)
            if disagreement:
                ok, reasons = False, reasons + ["OCR engines disagree on certificate type"]
        finally:
            stages["rules_validation_s"] += time.perf_counter() - t

        return {
            "engine": engine or parsed["engine"],
            "parsed": parsed,
            "classification": classification,
            "fields": fields,
            "disagreement": disagreement,
            "ok": ok,
            "reasons": reasons,
            "seconds": round(time.perf_counter() - started, 3),
            "stages": stages,
        }
    except Exception as exc:
        # Attach timing even when an OCR engine throws, so failed fallback calls count.
        exc._maritime_stages = stages
        exc._maritime_elapsed = time.perf_counter() - started
        raise


def _score(attempt: dict) -> int:
    return len(attempt["reasons"]) + (
        10 if attempt["classification"]["certificate_name"] == "Unknown" else 0
    )


def _same(key, a, b) -> bool:
    if key.endswith("_date"):
        return parse_date(a) == parse_date(b)
    return str(a).strip().casefold() == str(b).strip().casefold()


def _medical_certificate_dob_dates(text: str) -> set[str]:
    """Find only dates explicitly associated with a Date of Birth / DOB label.

    Used as a negative check; never searches for the oldest date on the page.
    """
    dob_label = re.compile(r"\b(?:date\s+of\s+birth|birth\s+date|DOB)\b", re.I)
    other_label = re.compile(
        r"\b(?:date\s+of\s+exam(?:ination)?|examination\s+date|"
        r"date\s+of\s+expiry|expiry\s+date|date\s+of\s+issue)\b", re.I,
    )
    lines = (text or "").splitlines()
    found: set[str] = set()
    for index, line in enumerate(lines):
        match = dob_label.search(line)
        if not match:
            continue
        fragment = line[match.end():]
        bound = other_label.search(fragment)
        if bound:
            fragment = fragment[:bound.start()]
        else:
            for following in lines[index + 1:index + 3]:
                if other_label.search(following):
                    break
                fragment += " " + following
        for date_match in DATE_PATTERN.finditer(fragment):
            value = first_date(date_match.group(0))
            if value:
                found.add(value)
    return found


def _protect_medical_examination(fields: dict, text: str, warnings: list[str]) -> None:
    """Reject an exam date only if it matches an OCR-labeled birth date."""
    exam = parse_date(fields.get("examination_date"))
    birth_dates = _medical_certificate_dob_dates(text)
    if exam and exam in birth_dates:
        logger.warning("Medical Certificate examination_date matched labeled DOB; rejecting")
        fields["examination_date"] = None
        warnings.append("Medical Certificate examination date matches Date of Birth; manual review required")


MH_STANDARD_NAME = "(MH) Certificate Of Endorsement"
MH_GMDSS_NAME = "(MH) Certificate Of Endorsement (GMDSS)"
MH_NAMES = {MH_STANDARD_NAME, MH_GMDSS_NAME}


def _verified_mh_subtype(text: str) -> str | None:
    """Only decide MH subtype with issuing country + distinctive capacity."""
    from app.classification.rules import detect_endorsement_issuer
    if detect_endorsement_issuer(text or "") != "MH":
        return None
    is_gmdss = bool(re.search(
        r"\bgeneral\s+operator\s*[-–—]?\s*gmdss\b|"
        r"\bgmdss\s+radio\s+operator\b", text or "", re.I
    ))
    is_standard = bool(re.search(r"\bchief\s+mate\b", text or "", re.I)) and bool(
        re.search(r"\bmanagement\b", text or "", re.I)
    ) and bool(re.search(r"\bnavigation\b|cargo\s+handling", text or "", re.I))
    if is_gmdss == is_standard:
        return None  # Contradictory or insufficient evidence.
    return MH_GMDSS_NAME if is_gmdss else MH_STANDARD_NAME


def process_document(path: Path, use_ollama: bool | None = None) -> dict:
    """Process one PDF. Images are converted to PDFs by the upload API."""
    total_started = time.perf_counter()
    cfg = settings()
    mode = cfg["backend"]
    if mode not in ("local", "landingai", "hybrid"):
        raise ValueError("Invalid OCR_BACKEND")

    warnings = []
    timings = {
        "ocr_s": 0.0,
        "classification_s": 0.0,
        "rules_validation_s": 0.0,
        "vision_render_s": 0.0,
        "llm_classifier_s": 0.0,
        "vision_inference_s": 0.0,
        "ai_reviewer_s": 0.0,
        "cloud_extraction_s": 0.0,
    }

    def add_stages(stages: dict):
        for key in ("ocr_s", "classification_s", "rules_validation_s"):
            timings[key] += stages.get(key, 0.0)

    engines = (
        cfg["ocr_cascade"] if mode != "landingai" and cfg["ocr_cascade"] else [None]
    )
    attempts, chosen, earlier_cls, any_disagreement = [], None, None, False
    for engine in engines:
        try:
            att = _attempt(path, engine, mode, earlier_cls)
        except ValueError:
            raise
        except Exception as exc:
            add_stages(getattr(exc, "_maritime_stages", {}))
            attempts.append({
                "engine": engine,
                "passed": False,
                "reasons": [],
                "seconds": round(getattr(exc, "_maritime_elapsed", 0.0), 3),
                "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            })
            continue

        add_stages(att["stages"])
        any_disagreement = any_disagreement or att["disagreement"]
        c = att["classification"]
        if c["certificate_name"] != "Unknown" and not c["requires_review"]:
            earlier_cls = c
        attempts.append({
            "engine": att["engine"],
            "passed": att["ok"],
            "reasons": att["reasons"],
            "seconds": att["seconds"],
            "error": None,
        })
        if chosen is None or _score(att) <= _score(chosen):
            chosen = att
        if att["ok"]:
            break

    if chosen is None:
        raise RuntimeError(
            "OCR failed in every engine: "
            + "; ".join(f"{a['engine']}: {a['error']}" for a in attempts)
        )
    for att in attempts:
        if att.get("error"):
            warnings.append(f"OCR engine {att['engine']} failed: {att['error']}")

    parsed, classification, fields, gate_ok = (
        chosen["parsed"], chosen["classification"], chosen["fields"], chosen["ok"]
    )
    used_engine = chosen["engine"]

    if mode == "hybrid" and classification["requires_review"] and cfg["landingai_key"]:
        try:
            att = _attempt(path, None, "landingai")
            add_stages(att["stages"])
            parsed, classification, fields, gate_ok = (
                att["parsed"], att["classification"], att["fields"], att["ok"]
            )
            used_engine = None
        except Exception as exc:
            add_stages(getattr(exc, "_maritime_stages", {}))
            warnings.append("Cloud fallback failed: " + type(exc).__name__)

    if classification["certificate_name"] == "Medical Test":
        # Re-OCR just the first two pages with PaddleOCR, while preserving
        # full-document classification and all other certificate processing.
        # This also prevents dates from unrelated later pages being selected.
        try:
            import tempfile
            import pymupdf as fitz
            with fitz.open(path) as src:
                page_count = len(src)
                if page_count == 0:
                    raise ValueError("Medical Test PDF has no pages")
                with tempfile.TemporaryDirectory(prefix="medical_test_pages_") as tmp:
                    subset_path = Path(tmp) / "medical_test_first_two.pdf"
                    with fitz.open() as subset:
                        subset.insert_pdf(src, from_page=0, to_page=min(1, page_count - 1))
                        subset.save(subset_path)
                    t = time.perf_counter()
                    first_two_parsed = local_parse(subset_path, "paddleocr")
                    timings["ocr_s"] += time.perf_counter() - t
            # Keep this text for vision too; it is specifically the requested pages.
            parsed = {**parsed, "text": first_two_parsed["text"]}
            fields = extract_fields(parsed["text"], "Medical Test")
            logger.info(
                "Medical Test first-two-page OCR: examination=%r, expiry=%r, CDC=%r",
                fields.get("examination_date"), fields.get("expire_date"),
                fields.get("license_number"),
            )
            initial_data, _ = validate_and_normalize(classification, fields)
            gate_ok, _ = gate_check(classification, initial_data, parsed["text"], "paddleocr")
        except Exception as exc:
            warnings.append("Medical Test first-two-page OCR failed: " + str(exc)[:200])
            logger.warning("Medical Test first-two-page OCR failed: %s", exc)

    if cfg["use_ai_extraction"] and parsed["engine"] == "landingai":
        t = time.perf_counter()
        try:
            supplements = cloud_extract(parsed["text"])
            for key in fields:
                if not fields[key] and supplements.get(key):
                    fields[key] = supplements[key]
        except Exception as exc:
            warnings.append("Cloud extraction failed: " + type(exc).__name__)
        finally:
            timings["cloud_extraction_s"] += time.perf_counter() - t

    ai_enabled = cfg["use_ollama"] if use_ollama is None else use_ollama
    is_passport = "passport" in classification["certificate_name"].casefold()
    passport_missing_fields = is_passport and any(
        not fields.get(key)
        for key in ("issue_date", "expire_date", "license_number")
    )
    is_medical_certificate = classification["certificate_name"] == "Medical Certificate"
    medical_missing_exam = (is_medical_certificate or classification["certificate_name"] == "Medical Test") and not fields.get("examination_date")
    is_hr_certificate = classification["certificate_name"] == "HR Certificate"
    hr_missing_course = is_hr_certificate and (
        not fields.get("training_date")
        or parse_date(fields.get("training_date")) == parse_date(fields.get("expire_date"))
    )
    is_mh_endorsement = classification["certificate_name"] in (
        "(MH) Certificate Of Endorsement",
        "(MH) Certificate Of Endorsement (GMDSS)",
    )
    mh_missing_fields = is_mh_endorsement and any(
        not fields.get(key) for key in ("issue_date", "expire_date", "license_number")
    )
    is_gm_endorsement = classification["certificate_name"] in (
        "(GM) Certificate Of Endorsement",
        "(GM) Certificate Of Endorsement (GMDSS)",
    )
    gm_missing_fields = is_gm_endorsement and any(
        not fields.get(key) for key in ("issue_date", "expire_date", "license_number")
    )
    run_ai = ai_enabled and (
        not gate_ok or passport_missing_fields or medical_missing_exam
        or hr_missing_course or gm_missing_fields or mh_missing_fields
    )

    logger.info(
        "Extraction diagnosis: certificate=%s, "
        "issue_present=%s, exam_present=%s, expiry_present=%s, "
        "gate_ok=%s, ai_enabled=%s, run_ai=%s",
        classification["certificate_name"],
        bool(fields.get("issue_date")),
        bool(fields.get("examination_date")),
        bool(fields.get("expire_date")),
        gate_ok,
        ai_enabled,
        run_ai,
    )
    reviewer = {"status": "NOT_RUN", "issues": []}
    conflicts, imgs = [], None

    if run_ai:
        from app.extraction.vision import extract_vision, render_pages
        try:
            t = time.perf_counter()
            try:
                imgs = render_pages(path, classification["certificate_name"])
            finally:
                timings["vision_render_s"] += time.perf_counter() - t

            if cfg["use_llm_classifier"] and classification["requires_review"]:
                from app.classification.llm_classifier import llm_classify
                t = time.perf_counter()
                try:
                    proposal = llm_classify(parsed["text"], imgs)
                    if proposal["certificate_name"] != "Unknown":
                        classification = proposal
                finally:
                    timings["llm_classifier_s"] += time.perf_counter() - t

            # Do not let an AI proposal override a definitive MH capacity.
            verified_mh = _verified_mh_subtype(parsed["text"])
            if verified_mh and classification["certificate_name"] in MH_NAMES and classification["certificate_name"] != verified_mh:
                logger.warning("MH subtype corrected after classifier: %s -> %s", classification["certificate_name"], verified_mh)
                classification = {**classification, "certificate_name": verified_mh}
                fields = extract_fields(parsed["text"], verified_mh)
                warnings.append("MH subtype corrected using OCR issuer and capacity evidence")

            t = time.perf_counter()
            try:
                prediction = extract_vision(
                    path, parsed["text"], classification["certificate_name"], imgs
                )
                logger.info(
                    "Qwen vision: issue=%r, examination=%r, expiry=%r",
                    prediction.get("issue_date"),
                    prediction.get("examination_date"),
                    prediction.get("expire_date"),
                )
            finally:
                timings["vision_inference_s"] += time.perf_counter() - t

            for key, value in prediction.items():
                if not value:
                    continue
                if not fields.get(key):
                    fields[key] = value
                elif not _same(key, fields[key], value):
                    conflicts.append(key)
        except Exception as exc:
            warnings.append(
                "Ollama extraction failed; fallback to OCR rules: "
                + f"{type(exc).__name__}: {str(exc)[:200]}"
            )

    # Final MH subtype and number safeguard, including paths where Qwen did not run.
    verified_mh = _verified_mh_subtype(parsed["text"])
    if classification["certificate_name"] in MH_NAMES:
        if verified_mh and classification["certificate_name"] != verified_mh:
            logger.warning("MH final subtype corrected: %s -> %s", classification["certificate_name"], verified_mh)
            classification = {**classification, "certificate_name": verified_mh}
            # Re-extract using the correct subtype; only fill missing fields.
            refreshed = extract_fields(parsed["text"], verified_mh)
            for key, value in refreshed.items():
                if value and not fields.get(key):
                    fields[key] = value
            warnings.append("MH subtype corrected from explicit capacity table")
        elif not verified_mh:
            warnings.append("MH subtype not verified from OCR capacity; manual review recommended")
        from app.extraction.extractor import (
            extract_mh_issued_certificate_number,
            clean_mh_endorsement_number,
        )
        previous = fields.get("license_number")
        verified_top = extract_mh_issued_certificate_number(parsed["text"])
        if verified_top:
            fields["license_number"] = verified_top
            if previous and previous != verified_top:
                logger.info("MH top number corrected: %r -> %r", previous, verified_top)
        else:
            # Do not discard a possible Qwen image reading solely because
            # flattened OCR failed to retain the header's spatial association.
            candidate = clean_mh_endorsement_number(previous)
            # Only retain the observed top-number *format*, not generic numeric
            # values that could belong to the footer or to another certificate.
            if candidate and re.fullmatch(r"\d[A-Z]{2}\d{6}", candidate):
                fields["license_number"] = candidate
                warnings.append(
                    "MH top certificate number not verified by OCR layout; "
                    "retained plausible image/OCR candidate for manual review"
                )
            else:
                fields["license_number"] = None
                warnings.append(
                    "MH top certificate number not verifiable in OCR; manual review required"
                )


    if classification["certificate_name"] in (
        "(GM) Certificate Of Endorsement",
        "(GM) Certificate Of Endorsement (GMDSS)",
    ):
        from app.extraction.extractor import clean_gm_endorsement_number

        original_number = fields.get("license_number")
        fields["license_number"] = clean_gm_endorsement_number(original_number)
        if original_number and not fields["license_number"]:
            warnings.append(
                "GM endorsement number is not in the verified format; manual review required"
            )
        logger.info("GM endorsement cleaned number=%r", fields["license_number"])

    if classification["certificate_name"] in ("Medical Certificate", "Medical Test"):
        _protect_medical_examination(fields, parsed["text"], warnings)
        logger.info(
            "Medical Certificate before validation: issue=%r, exam=%r, expiry=%r",
            fields.get("issue_date"), fields.get("examination_date"),
            fields.get("expire_date"),
        )

    if classification["certificate_name"] == "HR Certificate":
        # Reject a copied validity value; it is not proof of course attendance.
        if (fields.get("training_date") and fields.get("expire_date")
                and parse_date(fields["training_date"]) == parse_date(fields["expire_date"])):
            fields["training_date"] = None
            warnings.append("HR Course Period start equals validity; start requires review")
        logger.info(
            "HR extraction before validation: course=%r, validity=%r",
            fields.get("training_date"), fields.get("expire_date"),
        )

    for key in conflicts:
        warnings.append(f"AI and rules disagree on {key}; kept the rule value, needs human review")

    t = time.perf_counter()
    try:
        data, validation_warnings = validate_and_normalize(classification, fields)
        logger.info(
            "Expiry before validation=%s, "
            "end_date after validation=%s, warnings=%s",
            fields.get("expire_date"),
            data.get("end_date"),
            validation_warnings,
        )
        warnings.extend(validation_warnings)
        if classification["certificate_name"] in ("Medical Certificate", "Medical Test"):
            # Both medical types MUST use examination_date, never DOB/issue.
            # Never let the validator's generic issue/training-date fallback use DOB.
            examination_start = parse_date(fields.get("examination_date"))
            old_start = data.get("start_date")
            data["start_date"] = examination_start
            data["end_date"] = parse_date(fields.get("expire_date"))
            if old_start != examination_start:
                logger.warning(
                    "Medical Certificate start date mapping corrected: %r -> %r",
                    old_start, examination_start,
                )
                warnings.append(
                    "Medical Certificate start_date restricted to Date of Examination"
                )
            logger.info(
                "Medical Certificate final dates: examination=%r, start=%r, expiry=%r, end=%r",
                fields.get("examination_date"), data.get("start_date"),
                fields.get("expire_date"), data.get("end_date"),
            )
        if classification["certificate_name"] == "HR Certificate":
            # HR uses the Course Period start and the separate Validity date.
            # Do not allow validator fallbacks to use the expiry as the start.
            data["start_date"] = parse_date(fields.get("training_date"))
            data["end_date"] = parse_date(fields.get("expire_date"))
            logger.info(
                "HR final dates: start=%r, end=%r",
                data["start_date"], data["end_date"],
            )
        if classification["certificate_name"] in (
            "(KM)Certificate Of Endorsement",
            "(KM) Certificate Of Endorsement (GMDSS)",
        ):
            # Standard and GMDSS KM endorsements: Date of issue -> start_date;
            # "indicated until" / documented expiry -> end_date.
            # Never derive the expiry from the issue date.
            data["start_date"] = parse_date(fields.get("issue_date"))
            data["end_date"] = parse_date(fields.get("expire_date"))
            logger.info(
                "KM endorsement %s final dates: issue=%r, start=%r, expiry=%r, end=%r",
                classification["certificate_name"], fields.get("issue_date"), data["start_date"],
                fields.get("expire_date"), data["end_date"],
            )
        if classification["certificate_name"] in (
            "(GM) Certificate Of Endorsement",
            "(GM) Certificate Of Endorsement (GMDSS)",
        ):
            # GM endorsement: explicit Date of Issue / Valid Until only.
            # Do not allow fallback calculations from the generic validator.
            data["start_date"] = parse_date(fields.get("issue_date"))
            data["end_date"] = parse_date(fields.get("expire_date"))
            logger.info(
                "GM endorsement %s final fields: number=%r, issue=%r, expiry=%r",
                classification["certificate_name"], fields.get("license_number"),
                data["start_date"], data["end_date"],
            )
        if classification["certificate_name"] in (
            "(MH) Certificate Of Endorsement",
            "(MH) Certificate Of Endorsement (GMDSS)",
        ):
            # MH dates must be printed in the certificate, never calculated.
            data["start_date"] = parse_date(fields.get("issue_date"))
            data["end_date"] = parse_date(fields.get("expire_date"))
            logger.info(
                "MH endorsement %s: number=%r, start=%r, end=%r",
                classification["certificate_name"], fields.get("license_number"),
                data["start_date"], data["end_date"],
            )
        final_ok, final_reasons = gate_check(classification, data, parsed["text"], used_engine)
        if any_disagreement:
            final_ok, final_reasons = False, final_reasons + [
                "OCR engines disagree on certificate type"
            ]
    finally:
        timings["rules_validation_s"] += time.perf_counter() - t

    if run_ai and cfg["use_ai_reviewer"]:
        t = time.perf_counter()
        try:
            from app.validation.reviewer import review
            reviewer = review(parsed["text"], data, imgs)
        except Exception as exc:
            reviewer = {
                "status": "FAIL",
                "issues": ["AI review unavailable: " + type(exc).__name__],
            }
        finally:
            timings["ai_reviewer_s"] += time.perf_counter() - t

    if classification["certificate_name"] in ("Medical Certificate", "Medical Test") and not data.get("start_date"):
        warnings.append("Missing verified Medical Certificate Date of Examination")
        final_ok = False
        final_reasons = list(final_reasons) + ["Date of Examination missing or ambiguous"]

    if classification["certificate_name"] in MH_NAMES and not data.get("license_number"):
        final_ok = False
        final_reasons = list(final_reasons) + ["MH endorsement certificate number missing or invalid"]
    if classification["certificate_name"] in MH_NAMES and not _verified_mh_subtype(parsed["text"]):
        final_ok = False
        final_reasons = list(final_reasons) + ["MH endorsement subtype not verified"]

    if classification["certificate_name"] == "HR Certificate" and not data.get("start_date"):
        final_ok = False
        final_reasons = list(final_reasons) + ["HR Course Period start missing or ambiguous"]

    deterministic_fail = (
        bool(validation_warnings)
        or classification["requires_review"]
        or not final_ok
        or bool(conflicts)
    )
    if reviewer["status"] == "PASS" and deterministic_fail:
        reviewer = {
            "status": "FAIL",
            "issues": reviewer["issues"] + ["Rule validation requires review"],
        }
    needs_review = (
        deterministic_fail
        or reviewer["status"] == "FAIL"
        or (run_ai and cfg["use_ai_reviewer"] and reviewer["status"] != "PASS")
    )

    cert = find_certificate(classification["certificate_name"])
    timings["vision_s"] = (
        timings["vision_render_s"]
        + timings["llm_classifier_s"]
        + timings["vision_inference_s"]
        + timings["ai_reviewer_s"]
    )
    timings["total_s"] = time.perf_counter() - total_started
    # Overhead is not an extra stage: just uninstrumented time within the total.
    instrumented = sum(
        value for key, value in timings.items()
        if key not in ("vision_s", "total_s", "other_s")
    )
    timings["other_s"] = max(0.0, timings["total_s"] - instrumented)
    timings = {key: round(value, 3) for key, value in timings.items()}

    return {
        "success": True,
        "data": data,
        "certificate_id": cert["id"] if cert else None,
        "classification": {
            "confidence": classification["confidence"],
            "matched_aliases": classification["matched_aliases"],
        },
        "validation": reviewer,
        "requires_review": needs_review,
        "review_reasons": final_reasons,
        "warnings": warnings,
        "processing": {
            "engine": parsed["engine"],
            "page_count": len(parsed["pages"]),
            "qwen_enabled": ai_enabled,
            "ai_used": run_ai,
            "ocr_engines_used": parsed.get("ocr_engines_used", []),
            "ocr_attempts": attempts,
            "timings": timings,
        },
    }
