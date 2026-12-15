"""Vision-assisted document classification with conservative review rules."""
from app.classification.classifier import load_certificate_config
from app.llm.client import json_chat


def llm_classify(text: str, images=None) -> dict:
    definitions = load_certificate_config()
    names = [item['name'] for item in definitions]
    prompt = (
        'Select exactly one certificate_name from: '
        + str(names) + ' or Unknown.\n'
        'Classify the TYPE OF THE DOCUMENT ITSELF, not references inside it.\n'
        'An All in One file contains multiple distinctive STCW training or '
        'proficiency certificate sections, possibly across several pages.\n'
        'A Passport No. field or the words Republic of the Union of Myanmar '
        'alone do NOT establish that the document is a Passport.\n'
        'A Passport is identified by its actual passport identification page, '
        'passport title, identity fields, and preferably MRZ.\n'
        'Inspect document headings and all supplied images. If evidence is '
        'conflicting, incomplete or unclear, select Unknown.\n'
        'Return only JSON with certificate_name, evidence, confidence.\n'
        'OCR text (may be out of reading order):\n' + (text or '')[:10000]
    )
    answer = json_chat(
        'You classify maritime documents using visible document titles and '
        'structural evidence. Do not guess from a passport number reference. '
        'Return only valid JSON.',
        prompt,
        images,
    )
    if not isinstance(answer, dict):
        answer = {}
    name = str(answer.get('certificate_name', 'Unknown'))
    match = next(
        (item for item in definitions if item['name'].casefold() == name.casefold()),
        None,
    )
    if match is None:
        return {
            'certificate_name': 'Unknown', 'certificate_type': None,
            'category': None, 'confidence': 0.0,
            'matched_aliases': [], 'requires_review': True,
        }
    try:
        confidence = float(answer.get('confidence', 0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = min(max(confidence, 0.0), 1.0)
    return {
        'certificate_name': match['name'],
        'certificate_type': match['certificate_type'],
        'category': match['category'],
        'confidence': round(confidence, 2),
        'matched_aliases': [str(answer.get('evidence', 'LLM'))[:120]],
        'requires_review': confidence < 0.8,
    }
