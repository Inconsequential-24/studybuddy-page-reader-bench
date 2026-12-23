"""Prompts. The reader prompt asks for a faithful reading, not a fluent answer."""
from __future__ import annotations

READER_PROMPT = """You are the page reader of a tutoring system. A teacher model will later teach
ONLY from your notes, so be faithful and complete.

{input_block}

Return ONLY one JSON object with exactly these keys:
- "summary": string, 2-3 sentences about what the page says.
- "transcription": string, all readable text in reading order.
- "figures": list of {{"description": string, "labels": [string]}} for each diagram or chart.
- "tables": list of {{"caption": string, "markdown": string}}.
- "equations": list of strings (LaTeX).
- "concepts": list of {{"name": string, "definition": string, "evidence_quote": string}}, where
  evidence_quote is copied word for word from the page.
- "uncertainties": list of strings for anything unclear, cut off or unreadable.

Rules: do not add facts that are not on the page. Do not use outside knowledge.
Keep numbers, units and spelling exactly as written."""

INPUT_BLOCKS = {
    "image": "The page is given as an image.",
    "text": "The page is given as extracted text only (no image):\n<page_text>\n{ocr}\n</page_text>",
    "both": "The page is given as an image, plus text extracted from it (may contain errors):\n<page_text>\n{ocr}\n</page_text>",
}

ANSWER_PROMPT = """Answer the question using ONLY the page notes below. If the notes do not contain the
answer, reply exactly: unanswerable.

<page_notes>
{notes}
</page_notes>

Question: {question}
{options}
{format_rule}"""

DIRECT_PROMPT = """Look at the page image and answer the question.

Question: {question}
{options}
{format_rule}"""

FORMAT_EXTRACTIVE = "Reply with only the answer, as short as possible, copied from the page when you can."
FORMAT_MC = "Reply with only the letter of the correct option."


def reader_prompt(condition: str, ocr: str) -> str:
    if condition not in INPUT_BLOCKS:
        raise ValueError(f"unknown condition {condition!r}")
    block = INPUT_BLOCKS[condition].format(ocr=ocr)
    return READER_PROMPT.format(input_block=block)


def _options_block(q: dict) -> str:
    if not q.get("options"):
        return ""
    return "Options:\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(q["options"]))


def _format_rule(q: dict) -> str:
    return FORMAT_MC if q.get("options") else FORMAT_EXTRACTIVE


def answer_prompt(notes_text: str, q: dict) -> str:
    return ANSWER_PROMPT.format(notes=notes_text, question=q["question"],
                                options=_options_block(q), format_rule=_format_rule(q))


def direct_prompt(q: dict) -> str:
    return DIRECT_PROMPT.format(question=q["question"], options=_options_block(q),
                                format_rule=_format_rule(q))
