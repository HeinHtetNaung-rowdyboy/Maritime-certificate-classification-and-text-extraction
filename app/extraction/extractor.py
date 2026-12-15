"""Conservative deterministic extractor: absent/unclear fields are null."""

import re

from app.extraction.date_parser import first_date, DATE_PATTERN


# --------------------------------------------------
# DATE LABELS
# --------------------------------------------------

DATE_LABELS = {
    "training_date": [
        r"date\s+of\s+training",
        r"training\s+date",
        r"conducted\s+(?:by|on|at).*?on\s+the\s+date\s+of",
        r"on\s+the\s+date\s+of",
        r"date\s+of\s+completion",
    ],
    "issue_date": [
        r"date\s+of\s+issue",
        r"issued\s+on",
        r"issue\s+date",
    ],
    "examination_date": [
        r"date\s+of\s+examination",
        r"examination\s+date",
        r"exam\s+date",
    ],
    "expire_date": [
        r"date\s+of\s+expiry",
        r"date\s+of\s+expiration",
        r"expir(?:y|ation)\s+date",
        r"valid\s+until",
        r"valid\s+to",
        r"valid\s*up\s*to",
        r"valid\s*upto",
        r"valid\s+until",
        r"date\s+of\s+expir(?:y|ation)",
    ],
}


# --------------------------------------------------
# CERTIFICATE NUMBER PATTERNS
# --------------------------------------------------

NUMBER_PATTERNS = [
    r"(?:certificate\s*(?:number|no\.?|#)|"
    r"license\s*(?:number|no\.?|#)|"
    r"passport\s*(?:number|no\.?|#))"
    r"\s*[:#-]?\s*"
    r"([A-Z0-9][A-Z0-9 /-]{3,35})",
]


# --------------------------------------------------
# COVID VACCINE: FIRST DOSE DATE
# --------------------------------------------------

def extract_covid_first_dose(text: str) -> str | None:
    """
    Extract the vaccination date associated with
    the 2nd Dose / Second Dose row.

    Only use a date when the association is
    sufficiently clear.

    Return normalized YYYY-MM-DD or None.
    """

    dose_pattern = re.compile(
        r"\b(?:2nd|second)\s*dose\b",
        re.IGNORECASE
    )

    next_dose_pattern = re.compile(
        r"\b(?:1st|first|3rd|third)\s*dose\b"
        r"|\bbooster\b"
        r"|\bothers\b",
        re.IGNORECASE
    )

    lines = text.splitlines()

    # First try dates on the same line as 2nd Dose.
    for line in lines:
        if dose_pattern.search(line):
            dates = [
                first_date(match.group(0))
                for match in DATE_PATTERN.finditer(line)
            ]

            dates = [date for date in dates if date]

            if len(set(dates)) == 1:
                return dates[0]

    # Handle OCR output where a dose row is split
    # across multiple adjacent lines.
    for index, line in enumerate(lines):

        match = dose_pattern.search(line)

        if not match:
            continue

        nearby = [line[match.end():]]

        # Inspect a small number of following lines.
        for following in lines[index + 1:index + 4]:

            if next_dose_pattern.search(following):
                break

            nearby.append(following)

        candidate = " ".join(nearby)

        dates = [
            first_date(match.group(0))
            for match in DATE_PATTERN.finditer(candidate)
        ]

        dates = [date for date in dates if date]

        # Avoid guessing when multiple dates appear.
        if len(set(dates)) == 1:
            return dates[0]

    return None


# --------------------------------------------------
# SEAMAN BOOK: BOOK NUMBER
# --------------------------------------------------

def extract_seaman_book_number(text: str) -> str | None:
    """
    Extract Book No. or Book Number from
    a Seaman Book certificate.

    Avoid unrelated Passport No. and SID No.
    """

    pattern = re.compile(
        r"\b(?:"
        r"seaman'?s?\s+book\s*(?:no\.?|number)"
        r"|seafarer'?s?\s+book\s*(?:no\.?|number)"
        r"|book\s*(?:no\.?|number)"
        r")"
        r"\s*[:#-]?\s*"
        r"(?P<number>[A-Z0-9][A-Z0-9/-]{3,29})\b",
        re.IGNORECASE
    )

    for match in pattern.finditer(text):

        number = match.group("number").strip()

        if number.lower() in (
            "date",
            "name",
            "number",
            "passport",
            "issue",
            "expiry",
        ):
            continue

        return number

    return None


# --------------------------------------------------
# PASSPORT: CURRENT PASSPORT NUMBER
# --------------------------------------------------

def extract_passport_number(text: str) -> str | None:
    """
    Return the CURRENT passport number, or None.

    1. Prefer the machine-readable zone (line 2 starts with the number).
    2. Else a "Passport No" label, ignoring numbers that refer to an older
       passport ("issued in replacement of passport No. ...").
    Returning None is deliberate: a missing number is reviewed, a wrong one
    that looks valid is not.
    """

    mrz = re.search(
        r"\b([A-Z]{1,2}\d{6,8})<{0,3}\d?[A-Z]{3}\d{6}\d?[MF<]",
        text
    )

    if mrz:
        return mrz.group(1)

    for match in re.finditer(
        r"passport\s*(?:number|no\.?|#)\s*[:#-]?\s*"
        r"([A-Z]{1,2}\s?\d{6,8})\b",
        text,
        re.IGNORECASE
    ):

        before = text[max(0, match.start() - 80):match.start()].casefold()

        if re.search(
            r"replacement|previous|former|\bold\b|in lieu|cancel",
            before
        ):
            continue

        return re.sub(r"\s+", "", match.group(1)).upper()

    return None


# --------------------------------------------------
# ALL IN ONE: HEADER-ANCHORED DATE TABLE
# --------------------------------------------------

def extract_all_in_one_table_dates(text: str) -> dict:
    """Read a table headed DOB | issue | expiry, without inferring expiry.

    Works when PDF text or OCR preserves the left-to-right order of the
    three values, either in one row or on successive lines. Returns nulls
    rather than guessing when layout/order cannot be established.
    """
    empty = {"issue_date": None, "expire_date": None}
    lines = text.splitlines()
    header = re.compile(r"date\s+of\s+birth", re.IGNORECASE)
    issue_header = re.compile(r"date\s+of\s+issu(?:e|ance)|issue\s+date", re.IGNORECASE)
    expiry_header = re.compile(r"date\s+of\s+expir(?:y|ation)|expir(?:y|ation)\s+date", re.IGNORECASE)

    for i, line in enumerate(lines):
        # Headers can appear on the same line or as adjacent OCR lines.
        head = " ".join(lines[i:i + 4])
        if not (header.search(head) and issue_header.search(head) and expiry_header.search(head)):
            continue

        # Require the expected physical order: DOB, issue, expiry.
        dob_pos = header.search(head).start()
        issue_pos = issue_header.search(head).start()
        expiry_pos = expiry_header.search(head).start()
        if not (dob_pos < issue_pos < expiry_pos):
            continue

        # Look immediately after the expiry header, allowing the
        # certificate number before the first date and OCR line breaks.
        after = head[expiry_header.search(head).end():]
        after += " " + " ".join(lines[i + 4:i + 9])
        dates = [first_date(m.group(0)) for m in DATE_PATTERN.finditer(after)]
        dates = [value for value in dates if value]
        if len(dates) != 3:
            continue
        dob, issue, expiry = dates
        if dob < issue < expiry:
            return {"issue_date": issue, "expire_date": expiry}

    return empty




# --------------------------------------------------
# HR / YELLOW BOOK / MEDICAL: LABEL-ANCHORED EXTRACTION
# --------------------------------------------------

# Keep two-digit-year dates out of generic parsing: for example, 26.01.27
# could be YY.MM.DD or DD.MM.YY. Vision can inspect the document context.
_EXTRA_DATE_PATTERN = re.compile(
    r"(?<!\d)(?:\d{4}[./-]\d{1,2}[./-]\d{1,2}|"
    r"\d{1,2}[./-]\d{1,2}[./-]\d{4}|"
    r"\d{1,2}[\s-]+[A-Za-z]{3,9}[\s,.-]+\d{4})(?!\d)"
)
_DATE_BOUNDARY = re.compile(
    r"date\s+of\s+(?:birth|issue|expiry|expiration|examination|vaccination|training)|"
    r"issue\s+date|expiry\s+date|expiration\s+date|"
    r"course\s+period|valid\s*(?:up\s*to|upto|until|to)|"
    r"validity\s+until|certificate\s*(?:no|number)|"
    r"passport\s*(?:no|number)|date\s+of\s+completion",
    re.IGNORECASE,
)


def _parse_four_digit_year_date(value: str) -> str | None:
    """Normalize explicit 4-digit-year dates; do not guess 2-digit years."""
    from datetime import datetime

    value = re.sub(r"\s+", " ", value.strip().replace(",", ""))
    for fmt in (
        "%Y.%m.%d", "%Y/%m/%d", "%Y-%m-%d",
        "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y",
        "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%B-%Y",
    ):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _labeled_date(text: str, labels: list[str], max_following_lines: int = 2) -> str | None:
    """Use a date only when clearly attached to one of the given labels.

    This intentionally does not search a full page or infer an expiry from an
    issue date. When reading order is ambiguous, return None for vision review.
    """
    lines = text.splitlines()
    label_re = re.compile("|".join(f"(?:{label})" for label in labels), re.IGNORECASE)
    candidates = []
    for i, line in enumerate(lines):
        match = label_re.search(line)
        if not match:
            continue
        nearby = [line[match.end():]]
        for following in lines[i + 1:i + 1 + max_following_lines]:
            if _DATE_BOUNDARY.search(following):
                break
            nearby.append(following)
        fragment = " ".join(nearby)
        # Stop if a second label appears on the same OCR line.
        boundary = _DATE_BOUNDARY.search(fragment)
        if boundary:
            fragment = fragment[:boundary.start()]
        dates = {
            iso for found in _EXTRA_DATE_PATTERN.finditer(fragment)
            if (iso := _parse_four_digit_year_date(found.group(0)))
        }
        if len(dates) == 1:
            candidates.append(next(iter(dates)))
    return candidates[0] if len(set(candidates)) == 1 and candidates else None


def _labeled_number(text: str, labels: list[str]) -> str | None:
    label_re = re.compile("|".join(f"(?:{label})" for label in labels), re.IGNORECASE)
    for line in text.splitlines():
        match = label_re.search(line)
        if not match:
            continue
        # Avoid capturing a following field label as a number.
        tail = line[match.end():].strip(" :#-–.\t")
        found = re.match(r"([A-Z0-9]+(?:[ /-][A-Z0-9]+){0,2})\b", tail, re.IGNORECASE)
        if found:
            value = found.group(1).strip()
            if len(value) >= 3 and value.casefold() not in {
                "date", "issue", "expiry", "number", "name", "valid", "of",
            }:
                return value
    return None


# --------------------------------------------------
# HR CERTIFICATE: COURSE PERIOD (YY.MM.DD)
# --------------------------------------------------

def extract_hr_course_period(text: str) -> str | None:
    """Read an HR Course Period YY.MM.DD range as YYYY-MM-DD.

    The HR Course Period is explicitly interpreted as YY.MM.DD, not DD.MM.YY.
    If multiple contradictory ranges are found, do not guess.
    """
    if not text:
        return None

    pattern = re.compile(
        r"(?<!\d)(\d{2})\.(\d{2})\.(\d{2})"
        r"\s*[~～\-–]\s*"
        r"(\d{2})\.(\d{2})\.(\d{2})(?!\d)"
    )
    from datetime import datetime
    dates = set()
    for match in pattern.finditer(text):
        yy, mm, dd, end_yy, end_mm, end_dd = map(int, match.groups())
        try:
            start = datetime(2000 + yy, mm, dd).date()
            end = datetime(2000 + end_yy, end_mm, end_dd).date()
        except ValueError:
            continue
        if start > end:
            continue
        dates.add(start.isoformat())
    return next(iter(dates)) if len(dates) == 1 else None


def extract_hr_validity_date(text: str) -> str | None:
    """Recognize HR validity `2027.01.26 until` without using it as start."""
    if not text:
        return None
    # The Korean HR validity column often prints the date BEFORE 'until'.
    pattern = re.compile(
        r"(?<!\d)(\d{4}[./-]\d{1,2}[./-]\d{1,2})"
        r"\s*(?:until|valid\s+until)(?!\w)", re.I
    )
    dates = {_parse_four_digit_year_date(m.group(1)) for m in pattern.finditer(text)}
    dates.discard(None)
    return next(iter(dates)) if len(dates) == 1 else None


def extract_special_certificate_fields(text: str, certificate_name: str, output: dict) -> dict:
    """Populate existing pipeline keys for the five additional document types.

    Validator must map training_date or examination_date to start_date for
    certificate-specific types; this function never writes final JSON keys.
    """
    name = (certificate_name or "").casefold().strip()

    if name == "hr certificate":
        output["license_number"] = (
            _labeled_number(text, [
                r"seafarer'?s?\s+book\s*(?:no\.?|number)",
                r"certificate\s*(?:no\.?|number)",
            ]) or output.get("license_number")
        )
        # Do not use validity as a substitute for the Course Period start.
        output["training_date"] = (
            extract_hr_course_period(text)
            or _labeled_date(text, [
                r"course\s+period", r"course\s+start\s+date",
            ])
        )
        output["expire_date"] = (
            extract_hr_validity_date(text)
            or _labeled_date(text, [
                r"validity\s+until", r"valid\s+until", r"valid\s+up\s*to",
            ])
        )
        # Validity is not acceptable as the course-start date.
        if output["training_date"] and output["training_date"] == output["expire_date"]:
            output["training_date"] = None

    elif name == "yellow book":
        # CDC number is a book/document number, not an indication of passport type.
        output["license_number"] = (
            _labeled_number(text, [r"\bCDC\s*(?:no\.?|number)"])
            or _labeled_number(text, [
                r"passport\s*(?:number|no\.?)\s+or\s+travel\s+document\s+number",
                r"travel\s+document\s+number",
            ])
            or output.get("license_number")
        )
        output["training_date"] = _labeled_date(text, [
            r"date\s+of\s+vaccination", r"vaccination\s+date",
            r"date\s+vaccinated",
        ]) or output.get("training_date")
        output["expire_date"] = _labeled_date(text, [
            r"valid\s*up\s*to", r"valid\s+until", r"validity\s+until",
        ]) or output.get("expire_date")
        # Unlabeled, rotated vaccination stamps require layout-aware vision.

    elif name == "medical book":
        output["license_number"] = (
            _labeled_number(text, [
                r"medical\s+(?:book|record)\s*(?:no\.?|number)",
                r"certificate\s*(?:no\.?|number)",
            ]) or output.get("license_number")
        )
        output["issue_date"] = _labeled_date(text, [
            r"date\s+of\s+issue", r"issue\s+date",
        ]) or output.get("issue_date")
        output["expire_date"] = _labeled_date(text, [
            r"date\s+of\s+expiry", r"expiry\s+date",
            r"date\s+of\s+expiration",
        ]) or output.get("expire_date")

    elif name == "medical test":
        # Medical Test uses the examination date, NOT Date of Birth.
        output["license_number"] = (
            _labeled_number(text, [
                r"\bC\.?\s*D\.?\s*C\.?\s*(?:no\.?|number)",
                r"medical\s+(?:test|record)\s*(?:no\.?|number)",
            ]) or output.get("license_number")
        )
        output["examination_date"] = extract_medical_test_dates(text)["examination_date"]
        output["expire_date"] = extract_medical_test_dates(text)["expire_date"]

    elif name == "medical certificate":
        output["license_number"] = (
            _labeled_number(text, [
                r"medical\s+(?:certificate|test|record)\s*(?:no\.?|number)",
                r"certificate\s*(?:no\.?|number)",
            ]) or output.get("license_number")
        )
        output["examination_date"] = _labeled_date(text, [
            r"date\s+of\s+examination", r"examination\s+date",
            r"date\s+of\s+exam(?:ination)?",
        ]) or output.get("examination_date")
        output["expire_date"] = _labeled_date(text, (
            [r"valid\s*up\s*to", r"valid\s+until", r"validity\s+until"]
            if name == "medical test" else
            [r"date\s+of\s+expiry", r"expiry\s+date", r"date\s+of\s+expiration"]
        )) or output.get("expire_date")

    return output


# --------------------------------------------------
# YELLOW BOOK: VACCINATION DATE (NOT DATE OF BIRTH)
# --------------------------------------------------

def extract_yellow_book_vaccination_date(text: str) -> str | None:
    """Extract a vaccination date associated with a vaccine/prophylaxis entry.

    Do not fall back to a date of birth, the earliest date, or an unrelated
    date. Ambiguous OCR reading order returns None for vision review.
    """
    if not text:
        return None

    lines = text.splitlines()
    vaccine_label = re.compile(
        r"\b(?:date\s+of\s+vaccination|"
        r"vaccination\s+date|"
        r"date\s+vaccine\s+given|"
        r"vaccine\s+or\s+prophylaxis)\b",
        re.IGNORECASE,
    )
    dob_label = re.compile(
        r"\b(?:date\s+of\s+birth|birth\s+date|DOB)\b",
        re.IGNORECASE,
    )
    other_date_label = re.compile(
        r"\b(?:date\s+of\s+(?:issue|expiry|expiration)|"
        r"valid\s*(?:up\s*to|upto|until)|"
        r"passport\s*(?:no\.?|number))\b",
        re.IGNORECASE,
    )
    candidates_found = set()
    for index, line in enumerate(lines):
        match = vaccine_label.search(line)
        if not match:
            continue

        remainder = line[match.end():]
        boundary = dob_label.search(remainder) or other_date_label.search(remainder)
        if boundary:
            remainder = remainder[:boundary.start()]
        candidates = [remainder]

        # Search at most three following lines, but stop before other fields.
        # This prevents DOB and validity dates being borrowed from nearby OCR.
        if boundary is None:
            for next_line in lines[index + 1:index + 4]:
                if dob_label.search(next_line) or other_date_label.search(next_line):
                    break
                candidates.append(next_line)

        dates = {
            first_date(m.group(0))
            for m in DATE_PATTERN.finditer(" ".join(candidates))
        }
        dates.discard(None)
        if len(dates) == 1:
            candidates_found.update(dates)

    return next(iter(candidates_found)) if len(candidates_found) == 1 else None


# --------------------------------------------------
# YELLOW BOOK: VALID UPTO / EXPIRY DATE
# --------------------------------------------------

def extract_yellow_book_expiry(text: str) -> str | None:
    """Read only an expiry date associated with VALID UPTO / Valid Until.

    Handles OCR forms like `VALID UPTO :\n05MAR 2028` without inferring
    expiry from vaccination dates or borrowing a DOB.
    """
    if not text:
        return None

    label = re.compile(
        r"\bvalid\s*up\s*t[o0]\b|\bvalid\s+until\b|\bvalidity\s+until\b",
        re.IGNORECASE,
    )
    boundary = re.compile(
        r"\b(?:date\s+of\s+birth|DOB|date\s+of\s+issue|"
        r"date\s+of\s+vaccination|passport\s+number|"
        r"certificate\s+number|next\s+booster)\b",
        re.IGNORECASE,
    )
    compact_month = re.compile(
        r"(?<![A-Za-z0-9])(\d{1,2})\s*"
        r"(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
        r"\s*[,./-]?\s*(\d{4})(?!\d)",
        re.IGNORECASE,
    )

    found_dates = set()
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = label.search(line)
        if not match:
            continue

        tail = line[match.end():]
        stop = boundary.search(tail)
        fragment = tail[:stop.start()] if stop else tail
        if not stop:
            for following in lines[index + 1:index + 4]:
                if boundary.search(following) or label.search(following):
                    break
                fragment += " " + following

        # Expand `05MAR 2028`, `05MAR2028`, and `05 MAR 2028`
        # to an ordinary date string understood by first_date().
        fragment = compact_month.sub(
            lambda m: f"{m.group(1)} {m.group(2).upper()} {m.group(3)}",
            fragment,
        )
        parsed = {
            first_date(m.group(0))
            for m in DATE_PATTERN.finditer(fragment)
        }
        parsed.discard(None)
        if len(parsed) == 1:
            found_dates.update(parsed)

    return next(iter(found_dates)) if len(found_dates) == 1 else None


# --------------------------------------------------
# YELLOW BOOK: LATEST CHOLERA VACCINATION ENTRY
# --------------------------------------------------

from datetime import date, datetime, timedelta

_CHOLERA_LABEL = re.compile(r"\b(?:oral\s+)?cholera(?:\s+vaccine)?\b", re.I)
_CHOLERA_EXPIRY_LABEL = re.compile(
    r"\bvalid\s*up\s*t[o0]\b|\bvalid\s+until\b|\bvalidity\s+until\b",
    re.I,
)
_CHOLERA_TWO_YEARS = re.compile(
    r"\b2\s*(?:yrs?\.?|years?)\s*valid\b|\bvalid\s*(?:for\s*)?2\s*(?:yrs?\.?|years?)\b",
    re.I,
)
_CHOLERA_DATE = re.compile(
    r"(?<![A-Za-z0-9])(?P<day>\d{1,2})\s*"
    r"(?P<month>JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
    r"\s*[,./-]?\s*(?P<year>\d{4})(?!\d)", re.I,
)
_OTHER_VACCINE_LABEL = re.compile(r"\b(?:yellow\s+fever|typhoid|hepatitis|polio)\b", re.I)
_DOB_LABEL = re.compile(r"\b(?:date\s+of\s+birth|birth\s+date|DOB)\b", re.I)


def add_validity_years(start_date: str, years: int = 2) -> str:
    """Inclusive business validity: anniversary minus one day."""
    start = date.fromisoformat(start_date)
    try:
        anniversary = start.replace(year=start.year + years)
    except ValueError:
        # Feb 29 anniversary falls on Feb 28 if target year is not leap.
        anniversary = start.replace(year=start.year + years, month=2, day=28)
    return (anniversary - timedelta(days=1)).isoformat()


def _cholera_date_values(fragment: str) -> set[str]:
    """Parse dates including 05MAR2028 and 27 NOV 2026."""
    values = set()
    # OCR can split digits in a stamp: `2 7 NOV 2026`.
    fragment = re.sub(
        r"(?<!\d)(\d)\s+(\d)(?=\s*(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b)",
        r"\1\2", fragment, flags=re.I,
    )
    for m in _CHOLERA_DATE.finditer(fragment):
        try:
            values.add(datetime.strptime(
                f"{m.group('day')} {m.group('month').upper()} {m.group('year')}",
                "%d %b %Y",
            ).date().isoformat())
        except ValueError:
            pass
    return values


def extract_cholera_fields(text: str) -> dict:
    """Select latest Cholera dose and its OWN associated expiry.

    This is intentionally conservative: OCR text ordering is not guaranteed to
    reflect table positions. Where association cannot be established, returns
    None for the unclear field so image-based vision can review it.

    `2 yrs Valid` -> two calendar years minus one day (business rule).
    """
    empty = {"training_date": None, "expire_date": None}
    if not text:
        return empty
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    anchors = [i for i, line in enumerate(lines) if _CHOLERA_LABEL.search(line)]
    if not anchors:
        return empty

    entries = []
    for anchor in anchors:
        # Dates may be stamped just before or after the Cholera name.
        # Do not cross another named vaccine or a DOB label.
        nearby_dates = []
        for j in range(max(0, anchor - 3), min(len(lines), anchor + 4)):
            line = lines[j]
            if _DOB_LABEL.search(line) or _OTHER_VACCINE_LABEL.search(line):
                continue
            # A date after a different vaccine name belongs to that vaccine,
            # even when it is adjacent to the Cholera row in OCR text.
            if j < anchor and any(
                _OTHER_VACCINE_LABEL.search(lines[k])
                for k in range(max(0, j - 2), j + 1)
            ):
                continue
            if _CHOLERA_EXPIRY_LABEL.search(line):
                continue
            # Another Cholera anchor owns its own nearby date.
            if j != anchor and j in anchors:
                continue
            # Do not borrow dates on lines that are closer to another anchor.
            if any(abs(j - a) < abs(j - anchor) for a in anchors if a != anchor):
                continue
            for value in _cholera_date_values(line):
                if value not in {x[1] for x in nearby_dates}:
                    nearby_dates.append((abs(j - anchor), value))
        if not nearby_dates:
            continue
        min_distance = min(distance for distance, _ in nearby_dates)
        closest = {value for distance, value in nearby_dates if distance == min_distance}
        if len(closest) != 1:
            continue
        vaccination = next(iter(closest))
        expiry = None
        # Limit expiry and validity to this vaccination entry. A new Cholera
        # row or vaccine label marks a boundary.
        stop = min([a for a in anchors if a > anchor] or [len(lines)])
        stop = min(stop, anchor + 9)
        entry_lines = []
        for j in range(anchor, stop):
            if j > anchor and (_OTHER_VACCINE_LABEL.search(lines[j]) or _DOB_LABEL.search(lines[j])):
                break
            entry_lines.append(lines[j])
        entry_text = " ".join(entry_lines)
        for offset, line in enumerate(entry_lines):
            match = _CHOLERA_EXPIRY_LABEL.search(line)
            if not match:
                continue
            next_lines = entry_lines[offset + 1:offset + 3]
            fragment = " ".join([line[match.end():], *next_lines])
            dates = _cholera_date_values(fragment)
            if len(dates) == 1:
                expiry = next(iter(dates))
            break
        if expiry is None and _CHOLERA_TWO_YEARS.search(entry_text):
            expiry = add_validity_years(vaccination, 2)
        # Expiry cannot precede the vaccination date.
        if expiry is not None and expiry < vaccination:
            expiry = None
        entries.append({"training_date": vaccination, "expire_date": expiry})

    if not entries:
        return empty
    selected = max(entries, key=lambda entry: entry["training_date"])
    # Conflicting duplicate readings of the same dose are ambiguous.
    same_day_expiries = {
        entry["expire_date"] for entry in entries
        if entry["training_date"] == selected["training_date"]
    }
    if len(same_day_expiries) > 1:
        selected = {**selected, "expire_date": None}
    return selected


# --------------------------------------------------
# MEDICAL CERTIFICATE: EXAMINATION / EXPIRY DATE TABLE
# --------------------------------------------------

def extract_medical_certificate_dates(text: str) -> dict:
    """Return dates tied to Medical Certificate headers, never Date of Birth.

    Supports OCR that reads a two-column table as both headings followed by
    both date values, or as separate header/value lines. If ambiguous, null.
    """
    result = {"examination_date": None, "expire_date": None}
    if not text:
        return result

    lines = text.splitlines()
    exam_label = re.compile(
        r"\bdate\s+of\s+examination\b|\bexamination\s+date\b",
        re.IGNORECASE,
    )
    expiry_label = re.compile(
        r"\bdate\s+of\s+expir(?:y|ation)\b|\bexpir(?:y|ation)\s+date\b",
        re.IGNORECASE,
    )
    dob_label = re.compile(r"\bdate\s+of\s+birth\b|\bbirth\s+date\b|\bDOB\b", re.I)
    other_label = re.compile(
        r"\bdate\s+of\s+(?:issue|birth|training|vaccination)\b|"
        r"\b(?:passport|certificate)\s+(?:no\.?|number)\b", re.I,
    )

    # Track a DOB explicitly labeled elsewhere in the document.
    dob = _labeled_date(text, [r"date\s+of\s+birth", r"birth\s+date"], 1)

    # First identify the two-column table; columns must appear in this order.
    # OCR may put both labels on one line or split them over adjacent lines.
    for i in range(len(lines)):
        head = " ".join(lines[i:i + 3])
        exam = exam_label.search(head)
        expiry = expiry_label.search(head)
        if not (exam and expiry) or exam.start() >= expiry.start():
            continue
        if dob_label.search(head):
            continue

        # Collect only dates after the LAST header, without passing a new field
        # label or another table. With a single-line header, use the same line's
        # remaining text and up to four subsequent OCR lines.
        last_header_line = i
        for j in range(i, min(i + 3, len(lines))):
            if expiry_label.search(lines[j]):
                last_header_line = j
                break
        expiry_match = expiry_label.search(lines[last_header_line])
        if not expiry_match:
            continue
        fragments = [lines[last_header_line][expiry_match.end():]]
        for follow in lines[last_header_line + 1:last_header_line + 5]:
            if (dob_label.search(follow) or other_label.search(follow)
                    or exam_label.search(follow) or expiry_label.search(follow)):
                break
            fragments.append(follow)

        dates = []
        for fragment in fragments:
            for m in _EXTRA_DATE_PATTERN.finditer(fragment):
                value = _parse_four_digit_year_date(m.group(0))
                if value and value not in dates:
                    dates.append(value)
        # Require exactly the two values of the table in header order.
        if len(dates) == 2 and dates[0] < dates[1]:
            if dob and dates[0] == dob:
                # The table reading may have slipped into the DOB row.
                result["expire_date"] = dates[1] if dates[1] != dob else None
                return result
            return {"examination_date": dates[0], "expire_date": dates[1]}

    # Fallback to individual labels, but reject a value matching an explicitly
    # labeled DOB. Never choose the first/earliest date in the document.
    dob = _labeled_date(text, [r"date\s+of\s+birth", r"birth\s+date"], 1)
    exam_date = _labeled_date(
        text, [r"date\s+of\s+examination", r"examination\s+date"], 1
    )
    expiry_date = _labeled_date(
        text, [r"date\s+of\s+expir(?:y|ation)", r"expir(?:y|ation)\s+date"], 1
    )
    if exam_date and exam_date != dob and (not expiry_date or exam_date < expiry_date):
        result["examination_date"] = exam_date
    if expiry_date and expiry_date != dob:
        result["expire_date"] = expiry_date
    return result


# --------------------------------------------------
# MEDICAL TEST: EXAMINATION AND VALID-UP-TO FIELDS
# --------------------------------------------------

def extract_medical_test_dates(text: str) -> dict:
    """Read Medical Test dates only from their own labels.

    OCR may return `Date of Exam 06 MAR 2026` or split the label and
    value onto adjacent lines. A DOB is never an examination date.
    Uncertain mappings remain None for the image-based vision pass.
    """
    result = {"examination_date": None, "expire_date": None}
    if not text:
        return result

    exam_label = re.compile(
        r"\bdate\s+of\s+exam(?:ination)?\b|\bexamination\s+date\b", re.I
    )
    expiry_label = re.compile(
        r"\bvalid\s*up\s*t[o0]\b|\bvalid\s+until\b|"
        r"\bdate\s+of\s+expir(?:y|ation)\b", re.I
    )
    dob_label = re.compile(r"\bdate\s+of\s+birth\b|\bbirth\s+date\b|\bDOB\b", re.I)
    other_label = re.compile(
        r"\b(?:date\s+of\s+(?:exam(?:ination)?|birth|issue|expir(?:y|ation))|"
        r"examination\s+date|valid\s*up\s*t[o0]|valid\s+until|"
        r"C\.?\s*D\.?\s*C\.?\s*no\.?|passport\s+no\.?)\b", re.I
    )
    lines = text.splitlines()

    def associated_date(label_pattern):
        found = set()
        for index, line in enumerate(lines):
            label_match = label_pattern.search(line)
            if not label_match:
                continue
            tail = line[label_match.end():]
            next_label = other_label.search(tail)
            fragment = tail[:next_label.start()] if next_label else tail
            if not next_label:
                # Only one adjacent OCR line, not a whole page/column.
                for following in lines[index + 1:index + 2]:
                    if other_label.search(following):
                        break
                    fragment += " " + following
            for date_match in _EXTRA_DATE_PATTERN.finditer(fragment):
                value = _parse_four_digit_year_date(date_match.group(0))
                if value:
                    found.add(value)
        return next(iter(found)) if len(found) == 1 else None

    exam = associated_date(exam_label)
    expiry = associated_date(expiry_label)
    dob = associated_date(dob_label)
    if exam and exam != dob and (not expiry or exam < expiry):
        result["examination_date"] = exam
    if expiry and expiry != dob:
        result["expire_date"] = expiry
    return result


# --------------------------------------------------
# COMOROS (KM): CERTIFICATE OF ENDORSEMENT
# --------------------------------------------------

def extract_km_endorsement_fields(text: str) -> dict:
    """Extract dates and number from a standard or GMDSS KM endorsement.

    The phrase `indicated until` denotes expiry, not issue. French month
    names such as SEPTEMBRE and DECEMBRE are normalized explicitly.
    Ambiguous evidence is left as None rather than borrowing unrelated dates.
    """
    from datetime import datetime

    result = {"issue_date": None, "expire_date": None, "license_number": None}
    if not text:
        return result

    french_months = {
        "JANVIER": "JANUARY", "FEVRIER": "FEBRUARY", "FÉVRIER": "FEBRUARY",
        "MARS": "MARCH", "AVRIL": "APRIL", "MAI": "MAY", "JUIN": "JUNE",
        "JUILLET": "JULY", "AOUT": "AUGUST", "AOÛT": "AUGUST",
        "SEPTEMBRE": "SEPTEMBER", "OCTOBRE": "OCTOBER",
        "NOVEMBRE": "NOVEMBER", "DECEMBRE": "DECEMBER", "DÉCEMBRE": "DECEMBER",
    }
    months = '|'.join(sorted(map(re.escape, french_months), key=len, reverse=True))
    normalized = re.sub(
        rf"\b(?:{months})\b",
        lambda m: french_months[m.group(0).upper()],
        text, flags=re.IGNORECASE,
    )
    date_pattern = re.compile(
        r"(?<!\d)(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{4})(?!\d)", re.I
    )
    def dates(fragment: str) -> set[str]:
        values = set()
        for match in date_pattern.finditer(fragment):
            for fmt in ("%d %B %Y", "%d %b %Y"):
                try:
                    values.add(datetime.strptime(match.group(0).upper(), fmt).date().isoformat())
                    break
                except ValueError:
                    continue
        return values

    issue_label = re.compile(r"\b(?:date\s+(?:of\s+issue|d['’]emission|de\s+delivrance)|issued\s+on)\b", re.I)
    expiry_label = re.compile(
        r"\b(?:indicated\s+until|valid\s+until|valid\s+up\s*to|"
        r"date\s+of\s+expir(?:y|ation)|expiry\s+date)\b", re.I
    )
    other_label = re.compile(
        r"\b(?:date\s+of\s+birth|birth\s+date|dob|date\s+of\s+issue|"
        r"indicated\s+until|valid\s+until|valid\s+up\s*to|"
        r"date\s+of\s+expir(?:y|ation)|expiry\s+date|"
        r"endorsement\s*(?:no\.?|number)|certificate\s*(?:no\.?|number))\b", re.I
    )
    lines = normalized.splitlines()
    def associated(label: re.Pattern) -> str | None:
        found = set()
        for i, line in enumerate(lines):
            match = label.search(line)
            if not match:
                continue
            tail = line[match.end():]
            boundary = other_label.search(tail)
            fragment = tail[:boundary.start()] if boundary else tail
            if not boundary and i + 1 < len(lines):
                following = lines[i + 1]
                if not other_label.search(following):
                    fragment += ' ' + following
            values = dates(fragment)
            if len(values) == 1:
                found.update(values)
        return next(iter(found)) if len(found) == 1 else None

    result['issue_date'] = associated(issue_label)
    result['expire_date'] = associated(expiry_label)
    if (result['issue_date'] and result['expire_date']
            and result['expire_date'] <= result['issue_date']):
        result['expire_date'] = None

    # Prefer a number explicitly labeled 'Endorsement No.' or 'Certificate No.'.
    explicit = re.findall(
        r"\b(?:endorsement|certificate)\s*(?:no\.?|number|#)\s*[:#-]?\s*"
        r"([0-9][A-Z]{2}\s*[0-9]{6})\b", text, re.I
    )
    # Typical Comoros KM endorsement number (e.g. 2DK002611).
    standalone = re.findall(r"(?<![A-Z0-9])([0-9][A-Z]{2}\s*[0-9]{6})(?![A-Z0-9])", text, re.I)
    candidates = explicit or standalone
    distinct = {re.sub(r"\s+", "", number).upper() for number in candidates}
    result['license_number'] = next(iter(distinct)) if len(distinct) == 1 else None
    return result


# --------------------------------------------------
# GAMBIA (GM): CERTIFICATE OF ENDORSEMENT
# --------------------------------------------------

def clean_gm_endorsement_number(value: str | None) -> str | None:
    """Remove trailing OCR field labels from a GM endorsement number.

    Accepts the verified number format: one digit, two letters, six digits.
    Returns None rather than accepting an unverified format.
    """
    if not value:
        return None

    value = re.sub(r"\s+", "", str(value).upper())

    # OCR sometimes joins the number with the following ISSUED TO label.
    value = re.sub(r"ISSUEDTO.*$", "", value, flags=re.IGNORECASE)

    match = re.fullmatch(r"\d[A-Z]{2}\d{6}", value)
    return match.group(0) if match else None


def extract_gm_endorsement_fields(text: str) -> dict:
    """Extract GM standard/GMDSS endorsement fields without inferring dates.

    Reuse the KM date-label parser for explicitly printed issue/validity dates;
    GM endorsement numbers may not follow the Comoros 2DK002611 format.
    OCR ambiguity deliberately returns None for the affected field.
    """
    result = extract_km_endorsement_fields(text)
    if not text:
        return result

    # Other explicit English labels sometimes used on endorsements.
    # Date of Birth is never a valid issue or expiry date source.
    if not result["issue_date"]:
        result["issue_date"] = _labeled_date(text, [
            r"date\s+of\s+issuance", r"issue\s+date",
        ], max_following_lines=1)
    if not result["expire_date"]:
        result["expire_date"] = _labeled_date(text, [
            r"date\s+of\s+expiry", r"date\s+of\s+expiration",
            r"expiry\s+date", r"expiration\s+date",
            r"valid\s+until", r"valid\s+up\s*to",
        ], max_following_lines=1)

    # Prefer a number attached to a specific endorsement/certificate label.
    # Avoid borrowing Passport No., DOB, or the number of a referenced license.
    labels = re.compile(
        r"\b(?:endorsement|certificate)\s*"
        r"(?:number|no\.?|#)\s*[:#-]?\s*", re.I
    )
    bad_labels = re.compile(
        r"\b(?:passport|birth|date|issued|expiry|validity|"
        r"recognition|original|license|number|no)\b", re.I
    )
    candidates = set()
    lines = (text or "").splitlines()
    for idx, line in enumerate(lines):
        match = labels.search(line)
        if not match:
            continue
        tail = line[match.end():].strip()
        if not tail and idx + 1 < len(lines):
            tail = lines[idx + 1].strip()
        token = re.match(r"([A-Z0-9][A-Z0-9/\- ]{3,28})", tail, re.I)
        if not token:
            continue
        number = re.sub(r"\s+", "", token.group(1)).strip("-/").upper()
        # Require numbers, not a heading or another textual label.
        if (5 <= len(number) <= 24 and re.search(r"\d", number)
                and not bad_labels.search(number)
                and not re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", number)):
            candidates.add(number)
    if len(candidates) == 1:
        result["license_number"] = next(iter(candidates))
    elif len(candidates) > 1:
        result["license_number"] = None

    if (result["issue_date"] and result["expire_date"]
            and result["expire_date"] <= result["issue_date"]):
        result["expire_date"] = None
    result["license_number"] = clean_gm_endorsement_number(
        result.get("license_number")
    )
    return result


# --------------------------------------------------
# MH: REJECT ISSUER-TEXT AS A CERTIFICATE NUMBER
# --------------------------------------------------

def clean_mh_endorsement_number(value: str | None) -> str | None:
    """Keep a clearly numeric/alphanumeric MH certificate ID, never issuer text.

    No fixed MH number pattern is presumed. Unclear values become None.
    """
    if not value:
        return None
    raw = str(value).strip().upper()
    raw = re.split(r"ISSUED\s*TO|ISSUEDTO|DATE\s+OF|VALID\s+UNTIL", raw, maxsplit=1)[0]
    raw = re.sub(r"\s+", "", raw).strip(" :#-/")
    invalid = ("REPUBLICOFTHEMARSHALLISLANDS", "MARSHALLISLANDS",
               "CERTIFICATEOFENDORSEMENT", "MARITIMEADMINISTRATOR")
    if any(v in raw for v in invalid):
        return None
    if not (5 <= len(raw) <= 28 and re.fullmatch(r"[A-Z0-9/-]+", raw)
            and re.search(r"\d", raw)):
        return None
    return raw


# --------------------------------------------------
# MH: TOP REFERENCED CERTIFICATE NUMBER (USER-REQUESTED FIELD)
# --------------------------------------------------

def extract_mh_issued_certificate_number(text: str) -> str | None:
    """Find the TOP recognized Certificate No., not the bottom 'Issued on' No.

    Prefer top declaration context, tolerate OCR line breaks and interleaved
    name text. Never hardcode an example certificate number.
    """
    if not text:
        return None

    normalized = re.sub(r"\s+", " ", text).strip()
    label_re = re.compile(
        r"\b(?:certificate|endorsement)\s*(?:no\.?|number|#)\s*[:#-]?\s*",
        re.I,
    )
    # Format observed in the top recognition certificate number; allow
    # spaces/hyphens that OCR may insert inside the number.
    top_number_re = re.compile(
        r"(?<![A-Z0-9])\d\s*[A-Z]\s*[A-Z]\s*\d{6}(?![A-Z0-9])",
        re.I,
    )
    candidates = set()

    for match in label_re.finditer(normalized):
        before = normalized[max(0, match.start() - 160):match.start()]
        after = normalized[match.end():match.end() + 180]
        # Avoid a footer 'Certificate No. 1393116 Issued on ...'.
        if re.match(r"\s*\d{5,12}\s+issued\s+on\b", after, re.I):
            continue
        # Only the header's certificate-number label qualifies.
        has_header_context = bool(re.search(r"\bcertif(?:y|ies)\b", before, re.I))
        has_issued_to = bool(re.search(r"\bissued\s+to\b", after, re.I))
        if not (has_header_context or has_issued_to):
            continue
        # Restrict the search to the same label region, not a later footer.
        other_label = label_re.search(after)
        if other_label:
            after = after[:other_label.start()]
        issued_on = re.search(r"\bissued\s+on\b", after, re.I)
        if issued_on:
            after = after[:issued_on.start()]
        found = top_number_re.findall(after)
        for number in found:
            cleaned = clean_mh_endorsement_number(number)
            if cleaned:
                candidates.add(cleaned)

    return next(iter(candidates)) if len(candidates) == 1 else None


# --------------------------------------------------
# MARSHALL ISLANDS (MH): CERTIFICATE OF ENDORSEMENT
# --------------------------------------------------

def extract_mh_endorsement_fields(text: str) -> dict:
    """Extract printed MH certificate number, issue date and expiry date.

    Shared date formats are compatible with KM/GM. Number recognition is
    label-anchored, without imposing the GM-specific 2DK number format.
    """
    result = extract_km_endorsement_fields(text)
    if not text:
        return result
    if result["issue_date"] is None:
        result["issue_date"] = _labeled_date(
            text, [r"date\s+of\s+issuance", r"issue\s+date"], 1
        )
    if result["expire_date"] is None:
        result["expire_date"] = _labeled_date(
            text, [r"date\s+of\s+expiry", r"date\s+of\s+expiration",
                   r"valid\s+until", r"valid\s+to"], 1
        )
    # Top certificate number is the requested license_number. The bottom
    # Certificate No. next to 'Issued on' is deliberately NOT selected.
    result["license_number"] = extract_mh_issued_certificate_number(text)
    if result["issue_date"] and result["expire_date"] and result["expire_date"] <= result["issue_date"]:
        result["expire_date"] = None
    return result


# --------------------------------------------------
# GENERIC FIELD EXTRACTION
# --------------------------------------------------

def extract_fields(
    text: str,
    certificate_name: str = ""
) -> dict:
    """
    Extract date and certificate-number fields.

    Also apply certificate-specific extraction for:
      - COVID Vaccine
      - Seaman Book (MM)
      - PSSR
      - All in One
    """

    output = {
        key: None
        for key in (*DATE_LABELS, "license_number")
    }

    # ----------------------------------------------
    # 1. Generic date extraction
    # ----------------------------------------------

    for field, labels in DATE_LABELS.items():

        for label in labels:

            for match in re.finditer(
                label,
                text,
                flags=re.IGNORECASE
            ):

                nearby = text[
                    match.end():match.end() + 110
                ].split("\n", 2)[:2]

                candidate = " ".join(nearby)

                # Avoid borrowing a date from a
                # neighboring labeled field.
                candidate = re.split(
                    r"\b(?:"
                    r"date of birth|"
                    r"date of issue|"
                    r"date of expiry|"
                    r"certificate no|"
                    r"passport no"
                    r")\b",
                    candidate,
                    flags=re.IGNORECASE
                )[0]

                date = first_date(candidate)

                if date:
                    output[field] = date
                    break

            if output[field]:
                break

    # ----------------------------------------------
    # 2. PSSR-specific training date
    # ----------------------------------------------

    if (
        certificate_name == "PSSR"
        and not output["training_date"]
    ):

        match = re.search(
            r"on\s+the\s+date\s+of\s*\(?\s*"
            r"(" + DATE_PATTERN.pattern + r")",
            text,
            re.IGNORECASE
        )

        if match:
            output["training_date"] = first_date(
                match.group(0)
            )

    # ----------------------------------------------
    # 3. Generic certificate/license number
    # ----------------------------------------------

    for pattern in NUMBER_PATTERNS:

        for match in re.finditer(
            pattern,
            text,
            re.IGNORECASE
        ):

            number = match.group(1).strip(" -:/")

            number = re.split(
                r"\s{3,}|\n|"
                r"\b(?:date|sirb|s[il]rb|birth)\b",
                number,
                flags=re.IGNORECASE
            )[0].strip()

            if (
                number
                and not number.lower().startswith(
                    ("date", "no ")
                )
            ):

                output["license_number"] = number
                break

        if output["license_number"]:
            break

    # ----------------------------------------------
    # 4. PSSR-specific certificate number
    # ----------------------------------------------

    if (
        certificate_name == "PSSR"
        and not output["license_number"]
    ):

        match = re.search(
            r"\bMES\s*/\s*HSB\s*"
            r"\d{1,3}\s*[-–]\s*"
            r"\d{1,4}\s*/\s*20\d{2}\b",
            text,
            re.IGNORECASE
        )

        if match:
            output["license_number"] = re.sub(
                r"\s+",
                " ",
                match.group(0).strip()
            )

    # ----------------------------------------------
    # 5. All in One: header-anchored table dates
    # ----------------------------------------------

    if certificate_name == "All in One":
        table_dates = extract_all_in_one_table_dates(text)
        if table_dates["issue_date"]:
            output["issue_date"] = table_dates["issue_date"]
        if table_dates["expire_date"]:
            output["expire_date"] = table_dates["expire_date"]

    # ----------------------------------------------
    # KM Certificates of Endorsement (standard and GMDSS)
    # ----------------------------------------------
    km_certificate_names = {
        "(km)certificate of endorsement",
        "(km) certificate of endorsement",
        "(km)certificate of endorsement (gmdss)",
        "(km) certificate of endorsement (gmdss)",
    }
    if (certificate_name or "").strip().casefold() in km_certificate_names:
        # Both KM endorsement types use the same evidence-based field extraction.
        # Ignore generic nearby-date guesses; never borrow DOB or infer expiry.
        km = extract_km_endorsement_fields(text)
        output["issue_date"] = km["issue_date"]
        output["expire_date"] = km["expire_date"]
        output["license_number"] = km["license_number"]

    # ----------------------------------------------
    # GM Certificates of Endorsement (standard and GMDSS)
    # ----------------------------------------------
    gm_certificate_names = {
        "(gm)certificate of endorsement",
        "(gm) certificate of endorsement",
        "(gm)certificate of endorsement (gmdss)",
        "(gm) certificate of endorsement (gmdss)",
    }
    if (certificate_name or "").strip().casefold() in gm_certificate_names:
        # Use actual printed issue/expiry dates, never DOB or inferred validity.
        gm = extract_gm_endorsement_fields(text)
        output["issue_date"] = gm["issue_date"]
        output["expire_date"] = gm["expire_date"]
        output["license_number"] = clean_gm_endorsement_number(
            gm.get("license_number")
        )

    # ----------------------------------------------
    # Marshall Islands (MH) endorsement: standard and GMDSS
    # ----------------------------------------------
    if (certificate_name or "").strip().casefold() in {
        "(mh) certificate of endorsement",
        "(mh)certificate of endorsement",
        "(mh) certificate of endorsement (gmdss)",
        "(mh)certificate of endorsement (gmdss)",
    }:
        mh = extract_mh_endorsement_fields(text)
        output["issue_date"] = mh["issue_date"]
        output["expire_date"] = mh["expire_date"]
        output["license_number"] = mh["license_number"]

    # ----------------------------------------------
    # 6. COVID Vaccine-specific second dose
    # ----------------------------------------------

    if certificate_name == "COVID Vaccine":

        second_dose_date = extract_covid_first_dose(
            text
        )

        # This is a business-rule mapping:
        # second-dose vaccination date -> training_date
        # -> start_date in validator.py.
        #
        # Do not substitute a first-dose or booster
        # date if the second-dose date is unclear.
        output["training_date"] = second_dose_date

    # ----------------------------------------------
    # 7. Seaman Book-specific Book No.
    # ----------------------------------------------

    if certificate_name in (
        "선원수첩/Seaman Book (MM)",
        "Seaman Book (MM)",
        "Seaman Book",
    ):

        book_number = extract_seaman_book_number(
            text
        )

        if book_number:
            output["license_number"] = book_number

    # ----------------------------------------------
    # 8. Passport-specific current passport number
    # ----------------------------------------------

    if "passport" in certificate_name.casefold():
        output["license_number"] = extract_passport_number(text)

    if certificate_name in (
        "HR Certificate", "Yellow Book", "Medical Book",
        "Medical Test", "Medical Certificate",
    ):
        # For these types, generic nearby-date guesses can point to another
        # column. Require a label-anchored date for the mapped fields.
        if certificate_name in ("HR Certificate", "Yellow Book"):
            output["training_date"] = None
        if certificate_name in ("Medical Test", "Medical Certificate"):
            output["examination_date"] = None
        if certificate_name == "Medical Book":
            output["issue_date"] = None
        output["expire_date"] = None
        output["license_number"] = None
        output = extract_special_certificate_fields(text, certificate_name, output)

        # Override generic/loose Yellow Book dates with vaccination-specific
        # evidence. A missing association is safer than returning Date of Birth.
        if certificate_name == "Yellow Book":
            output["training_date"] = extract_yellow_book_vaccination_date(text)
            # Prefer a date explicitly tied to VALID UPTO; keep a previously
            # label-anchored value if the extra matcher finds nothing.
            expiry = extract_yellow_book_expiry(text)
            if expiry:
                output["expire_date"] = expiry

            # Cholera-specific business policy: select the latest associated
            # Cholera vaccination; avoid dates/expiry from Yellow Fever.
            cholera = extract_cholera_fields(text)
            # Cholera-only policy: no fallback to Yellow Fever or to an
            # unlabeled date when the Cholera entry cannot be identified.
            output["training_date"] = cholera["training_date"]
            output["expire_date"] = cholera["expire_date"]

        # For Medical Test, do not borrow DOB from generic extraction.
        if certificate_name == "Medical Test":
            medical_test_dates = extract_medical_test_dates(text)
            output["examination_date"] = medical_test_dates["examination_date"]
            output["expire_date"] = medical_test_dates["expire_date"]

        # Medical Certificate start_date must come ONLY from examination_date.
        # A missing association remains null instead of borrowing DOB.
        if certificate_name == "Medical Certificate":
            medical_dates = extract_medical_certificate_dates(text)
            output["examination_date"] = medical_dates["examination_date"]
            if medical_dates["expire_date"]:
                output["expire_date"] = medical_dates["expire_date"]

    return output
