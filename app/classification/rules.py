"""Evidence scoring for maritime certificate classification.

Special cases protect document titles from incidental references (e.g. a
passport number printed in a Yellow Book). Classification is based on PDF
contents, never on filenames.
"""

import re

from app.classification.similarity import normalize


def _contains(text: str, phrase: str) -> bool:
    """Match a normalized phrase at word boundaries."""
    phrase = normalize(phrase).strip()
    if not phrase:
        return False
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.I) is not None


def detect_endorsement_issuer(text: str) -> str | None:
    """Identify issuer from document text (not the filename).

    Returns KM for Comoros, GM for Gambia, MH for Marshall Islands, or None
    if there is no supported issuer or contradictory issuer evidence.
    """
    doc = re.sub(r"\s+", " ", text or "").casefold()
    comoros_patterns = (
        r"\bunion\s+des\s+comores\b",
        r"\bunion\s+of\s+comoros\b",
        r"\bcomoros\s+maritime\s+administration\b",
        r"\bnational\s+agency\s+of\s+maritime\s+affairs\b",
    )
    gambia_patterns = (
        r"\brepublic\s+of\s+the\s+gambia\b",
        r"\bgambia\s+international\s+ship\s+registry\b",
        r"\bthe\s+gambia\s+maritime\s+administration\b",
        r"\bgambia\s+maritime\s+administration\b",
        r"\bgovernment\s+of\s+the\s+gambia\b",
    )
    marshall_patterns = (
        r"\brepublic\s+of\s+the\s+marshall\s+islands\b",
        r"\bmarshall\s+islands\s+maritime\s+(?:administrator|administration)\b",
        r"\bmaritime\s+administrator\s+of\s+the\s+republic\s+of\s+the\s+marshall\s+islands\b",
    )
    mh = any(re.search(pattern, doc) for pattern in marshall_patterns)
    km = any(re.search(pattern, doc) for pattern in comoros_patterns)
    gm = any(re.search(pattern, doc) for pattern in gambia_patterns)
    if sum((bool(km), bool(gm), bool(mh))) != 1:
        return None
    if km:
        return "KM"
    if gm:
        return "GM"
    if mh:
        return "MH"
    return None


def _endorsement_capacity(doc: str) -> tuple[bool, bool, bool]:
    """Return (gmdss_operational, standard_chief_mate, gmdss_mentioned)."""
    gmdss = bool(re.search(r"\bgmdss\s+radio\s+operator\b", doc, re.I))
    operational = bool(re.search(r"\boperational\b", doc, re.I))
    navigation = bool(re.search(
        r"\bnavigation\b|\bcargo\s+handling\s+and\s+stowage\b",
        doc, re.I,
    ))
    management = bool(re.search(r"\bmanagement\b", doc, re.I))
    chief_mate = bool(re.search(r"\bchief\s+mate\b", doc, re.I))
    return gmdss and operational, navigation and management and chief_mate and not gmdss, gmdss


def yellow_book_evidence(doc: str) -> list[str]:
    """Return independent, OCR-tolerant evidence for a Yellow Book.

    Do not classify using weak words such as 'vaccination' or 'passport' alone.
    Normalize common recognition errors in 'international' and 'certificate'.
    """
    text = re.sub(r"\s+", " ", doc or "").casefold()
    international = r"(?:[il]nternationa[lti]|international)"
    certificate = r"certif\s*icate"
    vaccination = r"vaccination\s+or\s+prophylaxis"
    patterns = {
        "international_certificate_of_vaccination": (
            rf"{international}\s+{certificate}\s+of\s+{vaccination}"
        ),
        "certificate_of_vaccination_or_prophylaxis": (
            rf"{certificate}\s+of\s+{vaccination}"
        ),
        "international_health_regulations": (
            rf"{international}\s+health\s+regulations(?:\s+2005)?"
        ),
        "vaccination_or_prophylaxis": vaccination,
    }
    return [name for name, pattern in patterns.items() if re.search(pattern, text, re.I)]


def sid_evidence(doc: str) -> list[str]:
    """Detect Myanmar SID from document contents.

    Supports:
      1. Full Seafarers Identity Document title.
      2. Standalone SID heading near the Myanmar country heading.

    Never uses the filename or license number alone.
    """
    raw = doc or ""

    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in raw.splitlines()
        if line.strip()
    ]

    text = " ".join(lines).casefold()

    # 1. Full document title
    full_titles = (
        r"\bseafarer(?:s|'s)?\s+identity\s+document\b",
        r"\bseafarer(?:s|'s)?\s+identification\s+document\b",
        r"\bseafarer(?:s|'s)?\s+identity\s+card\b",
    )

    if any(re.search(p, text, re.I) for p in full_titles):
        return ["sid_document_title"]

    # 2. Short SID title near the top of the document
    header_lines = lines[:15]

    sid_positions = [
        i for i, line in enumerate(header_lines)
        if re.fullmatch(r"SID", line, re.I)
    ]

    if not sid_positions:
        return []

    # Accept imperfect OCR of the Myanmar country heading.
    for index in sid_positions:
        nearby = " ".join(
            header_lines[max(0, index - 5):index + 3]
        )

        myanmar_heading = bool(
            re.search(
                r"\bunion\s+of\s+myanmar\b",
                nearby,
                re.I,
            )
        )

        if not myanmar_heading:
            continue

        # Reject competing primary document titles.
        competing_title = bool(
            re.search(
                r"\bpassport\b|"
                r"\bseaman(?:'s)?\s+book\b|"
                r"\bcontinuous\s+discharge\b",
                nearby,
                re.I,
            )
        )

        if competing_title:
            continue

        return ["sid_short_title_verified"]

    return []


def evidence_for(doc: str, item: dict):
    """Return (matched_aliases, evidence_weight) for one certificate type."""
    text = normalize(doc or "")
    item_id = item.get("id", "")

    matches = [
        alias for alias in item.get("aliases", []) if _contains(text, alias)
    ]
    positive = [
        token for token in item.get("required_any", []) if _contains(text, token)
    ]
    negatives = [
        token for token in item.get("exclude_if", []) if _contains(text, token)
    ]
    if negatives:
        return [], 0.0

    # Flag-state issuer must be established separately from shared STCW text.
    km_types = {"KM_certificate", "KM_COE_GMDSS"}
    gm_types = {"GM_certificate", "GM_COE_GMDSS"}
    mh_types = {"MH_certificate", "MH_COE_GMDSS"}
    if item_id in km_types | gm_types | mh_types:
        issuer = detect_endorsement_issuer(doc)
        if (item_id in km_types and issuer != "KM") or (
            item_id in gm_types and issuer != "GM"
        ) or (item_id in mh_types and issuer != "MH"):
            return [], 0.0
        if item_id in mh_types:
            general_operator = bool(re.search(
                r"\bgeneral\s+operator\s*[-–—]?\s*gmdss\b", doc, re.I
            ))
            gmdss_operator = general_operator or bool(re.search(
                r"\bgmdss\s+radio\s+operator\b", doc, re.I
            ))
            operational = bool(re.search(r"\boperational\b", doc, re.I))
            if item_id == "MH_COE_GMDSS":
                if not (gmdss_operator and operational):
                    return [], 0.0
                return list(dict.fromkeys(matches + ["verified_mh_gmdss"])), 9.5 + 0.3 * len(matches)
            navigation = bool(re.search(
                r"\bnavigation\b|\bcargo\s+handling\s+and\s+stowage\b", doc, re.I
            ))
            management = bool(re.search(r"\bmanagement\b", doc, re.I))
            chief_mate = bool(re.search(r"\bchief\s+mate\b", doc, re.I))
            if not (navigation and management and chief_mate and not gmdss_operator):
                return [], 0.0
            return list(dict.fromkeys(matches + ["verified_mh_chief_mate"])), 8.5 + 0.3 * len(matches)

        is_gmdss, is_standard, _ = _endorsement_capacity(doc)
        if item_id in {"KM_COE_GMDSS", "GM_COE_GMDSS"}:
            if not is_gmdss:
                return [], 0.0
            if item.get("required_any") and not positive:
                return [], 0.0
            base = 8.0 if item_id == "KM_COE_GMDSS" else 9.0
            return list(dict.fromkeys(matches + ["verified_gmdss_capacity"])), base + 0.3 * len(matches)

        if not is_standard:
            return [], 0.0
        if item.get("required_any") and not positive:
            return [], 0.0
        base = 7.0 if item_id == "KM_certificate" else 8.0
        return list(dict.fromkeys(matches + ["verified_chief_mate_capacity"])), base + 0.3 * len(matches)

    if item_id == "all_in_one":
        if detect_endorsement_issuer(doc) in {"KM", "GM", "MH"}:
            is_gmdss, is_standard, _ = _endorsement_capacity(doc)
            if detect_endorsement_issuer(doc) == "MH":
                is_gmdss = is_gmdss or bool(re.search(
                    r"\bgeneral\s+operator\s*[-–—]?\s*gmdss\b", doc, re.I
                ))
            is_endorsement = bool(re.search(
                r"\b(?:endorsement|gmdss\s+radio\s+operator)\b", doc, re.I
            ))
            if (is_endorsement or (detect_endorsement_issuer(doc) == "MH" and
                    re.search(r"\bthe\s+lawful\s+holder\s+of\s+this\s+certificate\b", doc, re.I))) and (is_gmdss or is_standard):
                return [], 0.0
        distinctive = [alias for alias in matches if len(normalize(alias)) >= 20]
        if len(distinctive) < 2:
            return [], 0.0
        weight = 2.0 + 0.6 * min(len(distinctive), 5)
        if positive:
            weight += 0.4
        return matches, weight

    # Dedicated SID evidence. Only the explicit document title qualifies;
    # not the filename or a stray 'SID number' reference.
    # This branch is before generic required_any: OCR may not preserve every
    # configured keyword even when the primary SID title is clearly present.
    if item_id == "sid":
        signals = sid_evidence(doc)
        if not signals:
            return [], 0.0
        combined = list(dict.fromkeys(matches + signals))
        return combined, 5.0 + 0.3 * len(matches)

    if item.get("required_any") and not positive:
        return [], 0.0

    if item_id == "yellow_book":
        signals = yellow_book_evidence(doc)
        has_title = "certificate_of_vaccination_or_prophylaxis" in signals
        has_context = (
            "international_health_regulations" in signals
            and "vaccination_or_prophylaxis" in signals
        )
        if not (has_title or has_context):
            return [], 0.0
        combined = list(dict.fromkeys(matches + signals))
        weight = 3.5 + (0.5 if has_title else 0.0) + (0.3 if has_context else 0.0)
        return combined, weight

    if item_id == "passport":
        strong_passport = (
            _contains(text, "psmmr")
            or bool(re.search(r"\bP[<\s]?MMR", doc or "", re.I))
            or _contains(text, "passport type")
        )
        weight = (2.0 + 0.3 * len(matches)) if strong_passport else 0.15 * len(matches)
        return matches, weight

    weight = sum(min(len(normalize(alias)), 85) / 85 for alias in matches)
    if positive:
        weight += 0.4
    return matches, weight
