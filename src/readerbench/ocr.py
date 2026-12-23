"""Text layer for the 'text' and 'both' conditions.

The public datasets are page images with no PDF text layer, so we OCR them with Tesseract as a
stand-in for the PDF's native text. This is a deliberate difference from the StudyBuddy pilot.
"""
from __future__ import annotations


def ocr_available() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_text(image) -> str:
    import pytesseract

    return pytesseract.image_to_string(image).strip()
