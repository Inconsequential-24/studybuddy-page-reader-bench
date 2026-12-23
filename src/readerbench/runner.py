"""Three resumable stages, each appending one JSON line per unit of work.

  read   : reader model turns a page into structured notes          -> notes.jsonl
  answer : a fixed text model answers each question from the notes  -> answers.jsonl
  direct : reader model answers each question straight from the image (baseline) -> direct.jsonl

Re-running a stage skips rows already written, so a crashed Kaggle session can be restarted.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from .jsonutil import extract_json
from .prompts import answer_prompt, direct_prompt, reader_prompt
from .schema import validate_notes


def _done_keys(path: Path, key_fields):
    keys = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if not r.get("error"):          # failed rows are retried on the next run
                        keys.add(tuple(r[k] for k in key_fields))
                except (json.JSONDecodeError, KeyError):
                    continue
    return keys


def _append(path: Path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def quote_support(notes, ocr_text: str):
    """Share of concept evidence quotes found verbatim (whitespace and case ignored) in the OCR text.
    A rough proxy for the StudyBuddy citation lock; None when there is nothing to check."""
    if not isinstance(notes, dict) or not ocr_text.strip():
        return None
    quotes = [c.get("evidence_quote") for c in notes.get("concepts", [])
              if isinstance(c, dict) and isinstance(c.get("evidence_quote"), str) and len(c["evidence_quote"]) >= 5]
    if not quotes:
        return None
    hay = _norm_ws(ocr_text)
    return sum(_norm_ws(q) in hay for q in quotes) / len(quotes)


def run_read(backend, manifest, root: Path, out_path: Path, conditions, model_tag, max_new_tokens=1536):
    done = _done_keys(out_path, ("page_id", "cond"))
    todo = [(p, c) for p in manifest for c in conditions if (p["page_id"], c) not in done]
    for page, cond in tqdm(todo, desc=f"read {model_tag}"):
        row = {"page_id": page["page_id"], "cond": cond, "model": model_tag}
        try:
            image = None if cond == "text" else Image.open(root / page["image"]).convert("RGB")
            res = backend.generate(reader_prompt(cond, page["text"]), image=image,
                                   max_new_tokens=max_new_tokens, json_mode=True)
            obj, strict = extract_json(res.text)
            errs = validate_notes(obj) if obj is not None else ["not parseable"]
            row.update(raw=res.text, notes=obj, valid_json=obj is not None, strict_json=strict,
                       schema_ok=not errs, schema_errors=errs[:5], latency_s=res.latency_s,
                       in_tokens=res.in_tokens, out_tokens=res.out_tokens,
                       quote_support=quote_support(obj, page["text"]))
        except Exception as e:  # keep going; the row is retried on the next run
            row.update(error=f"{type(e).__name__}: {e}")
        _append(out_path, row)


def notes_for_prompt(row: dict) -> str:
    """Parsed notes when available, else the raw reply, so formatting failures are measured once
    (valid_json) and not a second time through the answer score."""
    if row.get("notes") is not None:
        return json.dumps(row["notes"], ensure_ascii=False)
    return row.get("raw") or ""


def run_answer(answerer, manifest, notes_path: Path, out_path: Path, answerer_tag, max_new_tokens=64):
    by_page = {p["page_id"]: p for p in manifest}
    done = _done_keys(out_path, ("qid", "cond", "answerer"))
    rows = [json.loads(line) for line in open(notes_path) if line.strip()]
    for nr in tqdm(rows, desc=f"answer {answerer_tag}"):
        if nr.get("error") or nr["page_id"] not in by_page:
            continue
        for q in by_page[nr["page_id"]]["questions"]:
            if (q["qid"], nr["cond"], answerer_tag) in done:
                continue
            row = {"qid": q["qid"], "page_id": nr["page_id"], "cond": nr["cond"],
                   "reader": nr["model"], "answerer": answerer_tag}
            try:
                res = answerer.generate(answer_prompt(notes_for_prompt(nr), q), image=None,
                                        max_new_tokens=max_new_tokens)
                row.update(pred=res.text.strip(), latency_s=res.latency_s)
            except Exception as e:
                row.update(error=f"{type(e).__name__}: {e}")
            _append(out_path, row)


def run_direct(backend, manifest, root: Path, out_path: Path, model_tag, max_new_tokens=64):
    done = _done_keys(out_path, ("qid",))
    for page in tqdm(manifest, desc=f"direct {model_tag}"):
        image = None
        for q in page["questions"]:
            if (q["qid"],) in done:
                continue
            row = {"qid": q["qid"], "page_id": page["page_id"], "model": model_tag}
            try:
                image = image or Image.open(root / page["image"]).convert("RGB")
                res = backend.generate(direct_prompt(q), image=image, max_new_tokens=max_new_tokens)
                row.update(pred=res.text.strip(), latency_s=res.latency_s,
                           in_tokens=res.in_tokens, out_tokens=res.out_tokens)
            except Exception as e:
                row.update(error=f"{type(e).__name__}: {e}")
            _append(out_path, row)
