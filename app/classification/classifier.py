"""Maritime certificate classification using documentary evidence.

Supports Yellow Book OCR title variants, All-in-One STCW multi-component
bundles, and Passport MRZ evidence without trusting incidental passport
numbers on unrelated certificates.
"""

import json
import re

from app.config import settings
from app.classification.rules import evidence_for, yellow_book_evidence


ALL_IN_ONE_COMPONENTS = (
    r"rating\s+as\s+able\s+seafarer\s+engine",
    r"rating\s+forming\s+part\s+of\s+an\s+engine[\s-]+room\s+watch",
    r"certificate\s+of\s+proficiency\s+for\s+security\s+training",
    r"(?:proficiency\s+in\s+)?survival\s+craft\s+and\s+rescue\s+boats",
    r"(?:safety\s+familiarization\s+and\s+)?basic\s+(?:safety\s+)?training",
)
PASSPORT_MRZ = re.compile(r"\bP[<\s]?MMR\b", re.I)


def load_certificate_config():
    with settings()["certificate_config"].open(encoding="utf-8") as f:
        return json.load(f)["certificates"]


def _result(item, confidence: float, hits, review: bool):
    return {
        "certificate_name": item["name"],
        "certificate_type": item["certificate_type"],
        "category": item["category"],
        "confidence": round(min(0.99, max(0.0, confidence)), 2),
        "matched_aliases": list(hits),
        "requires_review": bool(review),
    }


def _unknown():
    return {
        "certificate_name": "Unknown", "certificate_type": None,
        "category": None, "confidence": 0.0,
        "matched_aliases": [], "requires_review": True,
    }


def classify(text: str) -> dict:
    definitions = load_certificate_config()
    text = text or ""
    normalized = re.sub(r"\s+", " ", text).casefold()
    scored = []

    component_hits = [p for p in ALL_IN_ONE_COMPONENTS if re.search(p, normalized, re.I)]
    is_multi_component = len(component_hits) >= 2
    has_mrz = bool(PASSPORT_MRZ.search(text))
    yellow_signals = yellow_book_evidence(text)
    yellow_has_title = "certificate_of_vaccination_or_prophylaxis" in yellow_signals
    yellow_has_context = (
        "international_health_regulations" in yellow_signals
        and "vaccination_or_prophylaxis" in yellow_signals
    )
    yellow_strong = yellow_has_title or yellow_has_context

    for item in definitions:
        hits, weight = evidence_for(text, item)
        item_id = item.get("id", "")

        if item_id == "all_in_one" and is_multi_component:
            hits = list(dict.fromkeys(list(hits) + ["multiple distinct STCW certificate headings"]))
            weight = max(float(weight), 2.0)

        # Supplement OCR-noisy Yellow Book evidence even if exact JSON aliases
        # didn't match. No filename-based or generic passport-based boosts.
        if item_id == "yellow_book" and yellow_strong:
            hits = list(dict.fromkeys(list(hits) + yellow_signals))
            weight = max(float(weight), 4.0)

        if not hits:
            continue

        score = float(weight) + 0.08 * len(hits)
        if item_id == "all_in_one" and is_multi_component:
            score += 3.0 + 0.3 * len(component_hits)
        if item_id == "yellow_book" and yellow_strong:
            score += 2.0  # distinct title competes above incidental Passport No.
        if item_id == "passport":
            if is_multi_component:
                score -= 4.0
            if yellow_strong:
                score -= 4.0
            if has_mrz and not (is_multi_component or yellow_strong):
                score += 1.0
        scored.append((score, item, list(hits)))

    if not scored:
        return _unknown()

    scored.sort(key=lambda row: row[0], reverse=True)
    top, item, hits = scored[0]
    runner = scored[1][0] if len(scored) > 1 else 0.0
    margin = top - runner
    ambiguous = bool(runner > 0 and margin / max(abs(top), 0.001) < 0.20)
    confidence = min(0.99, 0.5 + 0.16 * len(hits) + min(max(margin, 0.0), 1) * 0.13)

    if item.get("id") == "passport" and not has_mrz:
        ambiguous = True
    if item.get("id") == "all_in_one" and is_multi_component and not ambiguous:
        confidence = max(confidence, 0.90)
    if item.get("id") == "yellow_book" and yellow_strong and not ambiguous:
        confidence = max(confidence, 0.90)

    return _result(
        item, confidence, hits,
        confidence < settings()["confidence_threshold"] or ambiguous,
    )
