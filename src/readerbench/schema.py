"""The structured page notes a reader model must return, and a validator for them."""
from __future__ import annotations

NOTES_FIELDS = {
    "summary": str,
    "transcription": str,
    "figures": list,
    "tables": list,
    "equations": list,
    "concepts": list,
    "uncertainties": list,
}


def validate_notes(obj) -> list[str]:
    """Return a list of schema problems (empty list means the notes follow the schema)."""
    if not isinstance(obj, dict):
        return ["notes is not a JSON object"]
    errors = []
    for key, typ in NOTES_FIELDS.items():
        if key not in obj:
            errors.append(f"missing key: {key}")
        elif not isinstance(obj[key], typ):
            errors.append(f"wrong type for {key}: expected {typ.__name__}")
    concepts = obj.get("concepts")
    if isinstance(concepts, list):
        for i, c in enumerate(concepts):
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                errors.append(f"concepts[{i}] needs a string 'name'")
                break
    return errors
