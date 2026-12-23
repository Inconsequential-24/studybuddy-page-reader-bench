"""Build the evaluation manifest from public Hugging Face datasets.

Unit of work is a PAGE (one image). Each page keeps up to q_max questions that were seen for it.
Pages from the different sources are interleaved so any prefix of the manifest is stratified,
which lets --limit N give a balanced smaller run.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import yaml


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _first(row, *keys):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return None


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [str(a) for a in x if a is not None and str(a).strip() != ""]
    return [str(x)]


def _image_key(img) -> str:
    return hashlib.sha1(img.convert("RGB").tobytes()).hexdigest()[:16]


def normalize_row(source: str, scfg: dict, row: dict):
    """Turn one dataset row into {page_key, image, q} or None to skip it."""
    img = row.get("image")
    if img is None:
        return None
    if source in ("docvqa", "infographicvqa"):
        answers = _as_list(row.get("answers"))
        if not answers:
            return None
        qid = str(_first(row, "questionId", "question_id"))
        doc = _first(row, "image_url", "docId", "doc_id")
        page = _first(row, "ucsf_document_page_no")
        key = f"{doc}-{page}" if doc is not None else qid
        q = {"qid": f"{source}-{qid}", "question": row["question"], "answers": answers,
             "type": "extractive", "options": None, "answer_idx": None}
    elif source == "chartqa":
        answers = _as_list(row.get("answer"))
        if not answers:
            return None
        key = _image_key(img)
        q = {"qid": f"chartqa-{hashlib.sha1((key + row['question']).encode()).hexdigest()[:10]}",
             "question": row["question"], "answers": answers, "type": "chartqa",
             "options": None, "answer_idx": None}
    elif source in ("ai2d", "scienceqa"):
        if source == "scienceqa":
            flt = scfg.get("filter") or {}
            if flt.get("subject") and str(row.get("subject", "")).lower() != flt["subject"]:
                return None
            options = list(row.get("choices") or [])
            question = row["question"]
            if row.get("hint"):
                question = f"{row['hint']}\n{question}"
        else:
            options = list(row.get("options") or [])
            question = row["question"]
        try:
            idx = int(row["answer"])
        except (KeyError, TypeError, ValueError):
            return None
        if not options or not 0 <= idx < len(options):
            return None
        key = _image_key(img)
        q = {"qid": f"{source}-{hashlib.sha1((key + question).encode()).hexdigest()[:10]}",
             "question": question, "answers": [options[idx]], "type": "mc",
             "options": [str(o) for o in options], "answer_idx": idx}
    else:
        raise ValueError(f"unknown source {source!r}")
    return {"page_key": str(key), "image": img, "q": q}


def hf_stream(scfg: dict, seed: int, buffer: int):
    from datasets import load_dataset  # lazy

    ds = load_dataset(scfg["hf_id"], scfg.get("config"), split=scfg["split"], streaming=True)
    return ds.shuffle(seed=seed, buffer_size=buffer)


def collect_pages(source, scfg, rows, n_pages, q_max, max_scan=200000):
    """Scan shuffled rows, keep the first n_pages distinct pages, each with up to q_max questions."""
    pages: dict[str, dict] = {}
    for scanned, row in enumerate(rows):
        if scanned >= max_scan:
            break
        rec = normalize_row(source, scfg, row)
        if rec is None:
            continue
        key = rec["page_key"]
        if key not in pages:
            if len(pages) >= n_pages:
                continue
            pages[key] = {"image": rec["image"], "questions": []}
        qs = pages[key]["questions"]
        if len(qs) < q_max and all(q["qid"] != rec["q"]["qid"] for q in qs):
            qs.append(rec["q"])
        if len(pages) >= n_pages and all(len(p["questions"]) >= 1 for p in pages.values()):
            break
    return list(pages.values())


def interleave(per_source: dict[str, list], weights: dict[str, float]):
    """Deterministic weighted round-robin: every prefix keeps roughly the target mix."""
    total_w = sum(weights[s] for s in per_source)
    share = {s: weights[s] / total_w for s in per_source}
    taken = {s: 0 for s in per_source}
    out = []
    n = sum(len(v) for v in per_source.values())
    for t in range(n):
        cands = [s for s in per_source if taken[s] < len(per_source[s])]
        s = max(cands, key=lambda s: share[s] * (t + 1) - taken[s])
        out.append((s, per_source[s][taken[s]]))
        taken[s] += 1
    return out


def _save_image(img, path: Path, max_side: int):
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))
    img.save(path, format="PNG")


def build_manifest(cfg: dict, size: str, out_dir, sources=None, seed=0, use_ocr=True, loader=None):
    n_total = cfg["sizes"][size] if size in cfg["sizes"] else int(size)
    names = sources or list(cfg["sources"])
    weights = {s: cfg["sources"][s]["weight"] for s in names}
    wsum = sum(weights.values())
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    loader = loader or (lambda s, scfg: hf_stream(scfg, seed, cfg.get("shuffle_buffer", 500)))

    ocr_fn = None
    if use_ocr:
        from . import ocr as ocrmod

        if ocrmod.ocr_available():
            ocr_fn = ocrmod.ocr_text
        else:
            print("WARNING: tesseract not found; 'text' and 'both' conditions will have empty text.",
                  file=sys.stderr)

    per_source = {}
    for s in names:
        n_s = max(1, round(n_total * weights[s] / wsum))
        scfg = cfg["sources"][s]
        pages = collect_pages(s, scfg, loader(s, scfg), n_s, cfg.get("q_max", 3))
        if len(pages) < n_s:
            print(f"WARNING: {s}: wanted {n_s} pages, got {len(pages)}", file=sys.stderr)
        per_source[s] = pages

    rows = []
    for k, (s, page) in enumerate(interleave(per_source, weights)):
        page_id = f"{s}-{k:05d}"
        img_path = out_dir / "images" / f"{page_id}.png"
        _save_image(page["image"], img_path, cfg.get("max_side_px", 2000))
        text = ocr_fn(page["image"].convert("RGB")) if ocr_fn else ""
        rows.append({"page_id": page_id, "source": s, "image": f"images/{page_id}.png",
                     "text": text, "text_source": "tesseract" if ocr_fn else "none",
                     "questions": page["questions"]})

    with open(out_dir / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    card = {"size": size, "seed": seed, "n_pages": len(rows),
            "n_questions": sum(len(r["questions"]) for r in rows),
            "per_source_pages": {s: len(v) for s, v in per_source.items()},
            "sources": {s: {k: cfg["sources"][s].get(k) for k in ("hf_id", "config", "split", "license_note")}
                        for s in names}}
    with open(out_dir / "dataset_card.json", "w") as f:
        json.dump(card, f, indent=2)
    return card


def read_manifest(path, limit=None):
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def check_schemas(cfg: dict):
    """Print the columns of one row per dataset so name or schema drift is caught before a long build."""
    from datasets import load_dataset

    for s, scfg in cfg["sources"].items():
        try:
            ds = load_dataset(scfg["hf_id"], scfg.get("config"), split=scfg["split"], streaming=True)
            row = next(iter(ds))
            cols = {k: type(v).__name__ for k, v in row.items()}
            rec = normalize_row(s, scfg, row)
            print(f"{s}: columns={cols}\n   normalizes={'yes' if rec else 'NO (row skipped)'}")
        except Exception as e:
            print(f"{s}: FAILED to load {scfg['hf_id']}: {e}")
