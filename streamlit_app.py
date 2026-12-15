"""Streamlit frontend for Maritime AI FastAPI array-based certificate responses."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Maritime AI", page_icon="🚢", layout="wide")
st.title("🚢 Maritime AI — Certificate Auto-Fill")
st.caption(
    "Upload one or more maritime documents. FastAPI extracts certificate details "
    "and returns an array of certificate records per document."
)

API_PATH = "/api/v1/certificates/process"
ALLOWED_SUFFIXES = ["pdf", "jpg", "jpeg", "png", "webp", "zip"]
DISPLAY_FIELDS = [
    "typeName",
    "certificate_name",
    "expiration",
    "category",
    "start_date",
    "end_date",
    "license_number",
]

url = st.sidebar.text_input(
    "FastAPI base URL",
    value=os.getenv("FASTAPI_URL", "http://127.0.0.1:8000"),
).strip()
st.sidebar.caption("Files are processed directly by FastAPI; Spring Boot is not required.")

try:
    health_response = httpx.get(url.rstrip("/") + "/health", timeout=3, trust_env=False)
    health_response.raise_for_status()
    health = health_response.json()
    st.sidebar.success(f"API connected: {health.get('status', 'unknown')}")
except (httpx.HTTPError, ValueError):
    st.sidebar.warning("FastAPI is not reachable. Start it before uploading.")


def normalize_api_response(payload: object) -> list[dict]:
    """Normalize FastAPI's single-object or multi-object result to a list."""
    if isinstance(payload, dict):
        documents = [payload]
    elif isinstance(payload, list):
        documents = payload
    else:
        raise ValueError("Unexpected API response: expected an object or an array")

    if any(not isinstance(document, dict) for document in documents):
        raise ValueError("Unexpected API response: document items must be objects")
    return documents


def normalize_certificates(data: object) -> list[dict]:
    """Accept the new data array and tolerate legacy single-object responses."""
    if data is None:
        return []
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list) and all(isinstance(entry, dict) for entry in data):
        return data
    raise ValueError("Unexpected document data: expected an array of certificates")


uploads = st.file_uploader(
    "Choose maritime certificate PDFs, images or a ZIP archive",
    type=ALLOWED_SUFFIXES,
    accept_multiple_files=True,
)

if st.button("Extract certificates", type="primary", disabled=not uploads):
    # httpx needs a list of tuples to send repeated 'files' multipart keys.
    multipart_files = [
        (
            "files",
            (
                uploaded.name,
                uploaded.getvalue(),
                {
                    ".pdf": "application/pdf",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".png": "image/png",
                    ".webp": "image/webp",
                    ".zip": "application/zip",
                }.get(Path(uploaded.name).suffix.lower(), "application/octet-stream"),
            ),
        )
        for uploaded in uploads
    ]

    with st.spinner("Analyzing uploaded documents..."):
        try:
            with httpx.Client(timeout=600, trust_env=False) as client:
                response = client.post(
                    url.rstrip("/") + API_PATH,
                    files=multipart_files,
                )
            response.raise_for_status()
            payload = response.json()
            st.session_state["maritime_raw_response"] = payload
            st.session_state["maritime_results"] = normalize_api_response(payload)
        except (httpx.HTTPError, ValueError) as exc:
            st.session_state.pop("maritime_raw_response", None)
            st.session_state.pop("maritime_results", None)
            st.error(f"Request failed: {exc}")


if "maritime_results" in st.session_state:
    documents = st.session_state["maritime_results"]
    successes = sum(bool(doc.get("success")) for doc in documents)
    failures = len(documents) - successes
    total_certs = 0
    for doc in documents:
        try:
            total_certs += len(normalize_certificates(doc.get("data")))
        except ValueError:
            pass

    st.subheader("Processing summary")
    summary_cols = st.columns(3)
    summary_cols[0].metric("Documents", len(documents))
    summary_cols[1].metric("Certificates", total_certs)
    summary_cols[2].metric("Failed documents", failures)

    if failures:
        st.warning(f"{failures} document(s) failed. Review the errors below.")
    elif successes:
        st.success("Processing completed. Verify all extracted values against the originals.")

    for doc_idx, document in enumerate(documents, start=1):
        filename = str(document.get("filename") or f"Document {doc_idx}")
        with st.expander(f"{doc_idx}. {filename}", expanded=True):
            if not document.get("success"):
                st.error(str(document.get("error") or "Certificate processing failed"))
                continue

            try:
                certificates = normalize_certificates(document.get("data"))
            except ValueError as exc:
                st.error(str(exc))
                continue

            if not certificates:
                st.info("No certificate records were returned for this document.")
                continue

            rows = [
                {field: entry.get(field) for field in DISPLAY_FIELDS}
                for entry in certificates
            ]
            st.dataframe(rows, hide_index=True, use_container_width=True)

            for certificate_idx, entry in enumerate(certificates, start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**Certificate {certificate_idx}: "
                        f"{entry.get('certificate_name') or 'Unknown'}**"
                    )
                    c1, c2, c3 = st.columns(3)
                    c1.metric("License number", entry.get("license_number") or "Not found")
                    c2.metric("Start date", entry.get("start_date") or "Not found")
                    c3.metric("End date", entry.get("end_date") or "Not found")

    st.subheader("Complete JSON response")
    with st.expander("Show JSON", expanded=True):
        st.json(st.session_state["maritime_raw_response"])

    st.download_button(
        "Download JSON",
        data=json.dumps(
            st.session_state["maritime_raw_response"],
            ensure_ascii=False,
            indent=2,
        ),
        file_name="maritime_certificates.json",
        mime="application/json",
    )
    st.warning(
        "OCR/AI can make mistakes. Confirm certificate type, license number and dates "
        "against the uploaded documents."
    )
