import json
import re
from pathlib import Path

MASTER_PATH = Path("data/certificate_master.json")


def normalize_name(name):
    return re.sub(
        r"\s+", " ",
        (name or "").strip().casefold()
    )


def get_certificate_metadata(certificate_name):
    if not MASTER_PATH.exists():
        return None

    with MASTER_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    records = payload.get("data", [])

    matches = [
        item for item in records
        if normalize_name(item.get("name"))
        == normalize_name(certificate_name)
    ]

    if len(matches) != 1:
        return None

    item = matches[0]

    return {
        "typeName": item.get("typeName"),
        "expiration": item.get("expiration"),
        "category": item.get("category")
    }