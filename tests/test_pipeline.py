"""End-to-end plumbing with synthetic data and mock models (no network, no GPU)."""
import json
import re
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from readerbench.backends.mock import MockBackend
from readerbench.datasets import build_manifest, collect_pages, interleave, normalize_row, read_manifest
from readerbench.runner import quote_support, run_answer, run_direct, run_read
from readerbench.score import bootstrap_ci, collect

CFG = {
    "sizes": {"smoke": 8}, "q_max": 2, "max_side_px": 400, "shuffle_buffer": 10,
    "sources": {
        "docvqa": {"weight": 0.5, "kind": "extractive"},
        "ai2d": {"weight": 0.5, "kind": "mc"},
    },
}


def img(text, size=(300, 120)):
    im = Image.new("RGB", size, "white")
    ImageDraw.Draw(im).text((10, 40), text, fill="black")
    return im


def fake_rows(source, scfg):
    if source == "docvqa":
        for i in range(30):
            yield {"image": img(f"The code is {i}"), "questionId": i, "question": f"What is the code of item {i}?",
                   "answers": [str(i)], "docId": i // 2, "ucsf_document_page_no": "1"}
    else:
        for i in range(30):
            yield {"image": img(f"Diagram {i} Z{i}"), "question": f"Which label for {i}?",
                   "options": ["alpha", "beta", "gamma"], "answer": str(i % 3)}


@pytest.fixture()
def bench(tmp_path):
    build_manifest(CFG, "smoke", tmp_path / "data", seed=0, use_ocr=False, loader=fake_rows)
    return tmp_path


def test_normalize_skips_bad_rows():
    assert normalize_row("docvqa", {}, {"image": None, "question": "q"}) is None
    assert normalize_row("docvqa", {}, {"image": img("x"), "questionId": 1, "question": "q", "answers": None}) is None
    assert normalize_row("ai2d", {}, {"image": img("x"), "question": "q", "options": ["a"], "answer": "5"}) is None
    r = normalize_row("scienceqa", {"filter": {"subject": "natural science"}},
                      {"image": img("x"), "question": "q", "choices": ["a", "b"], "answer": 1,
                       "subject": "natural science", "hint": "H"})
    assert r["q"]["answer_idx"] == 1 and r["q"]["question"].startswith("H\n")
    assert normalize_row("scienceqa", {"filter": {"subject": "natural science"}},
                         {"image": img("x"), "question": "q", "choices": ["a"], "answer": 0,
                          "subject": "social science"}) is None


def test_collect_groups_questions_by_page_and_caps():
    rows = []
    for i in range(6):   # 3 pages, 2 questions each
        rows.append({"image": img("p"), "questionId": i, "question": f"q{i}", "answers": ["a"],
                     "docId": i // 2, "ucsf_document_page_no": "1"})
    pages = collect_pages("docvqa", {}, iter(rows), n_pages=2, q_max=2)
    assert len(pages) == 2
    assert all(1 <= len(p["questions"]) <= 2 for p in pages)


def test_interleave_is_stratified_prefix():
    seq = interleave({"a": list(range(10)), "b": list(range(10, 20))}, {"a": 0.5, "b": 0.5})
    first6 = [s for s, _ in seq[:6]]
    assert first6.count("a") == 3 and first6.count("b") == 3
    seq = interleave({"a": list(range(30)), "b": list(range(30, 40))}, {"a": 0.75, "b": 0.25})
    first8 = [s for s, _ in seq[:8]]
    assert first8.count("a") == 6


def test_build_manifest_contents(bench):
    rows = read_manifest(bench / "data" / "manifest.jsonl")
    assert len(rows) == 8
    assert {r["source"] for r in rows} == {"docvqa", "ai2d"}
    for r in rows:
        assert (bench / "data" / r["image"]).exists()
        assert 1 <= len(r["questions"]) <= 2
    card = json.load(open(bench / "data" / "dataset_card.json"))
    assert card["n_pages"] == 8
    assert len(read_manifest(bench / "data" / "manifest.jsonl", limit=3)) == 3


def oracle_reader(prompt, image):
    """Pretend to read perfectly: copy the OCR-like text from the prompt into the notes."""
    m = re.search(r"<page_text>\n(.*?)\n</page_text>", prompt, re.S)
    text = m.group(1) if m else ""
    return json.dumps({"summary": "s", "transcription": text, "figures": [], "tables": [], "equations": [],
                       "concepts": [{"name": "c", "definition": "d", "evidence_quote": text[:12]}],
                       "uncertainties": []})


def make_answerer(manifest_rows):
    gold = {q["question"]: q for p in manifest_rows for q in p["questions"]}

    def respond(prompt, image):
        question = re.search(r"Question: (.*)", prompt).group(1).strip()
        q = gold[question]
        notes = prompt.split("<page_notes>")[1].split("</page_notes>")[0]
        if q["type"] == "mc":
            return chr(65 + q["answer_idx"])
        return q["answers"][0] if f"code is {q['answers'][0]}." in notes else "unanswerable"
    return respond


def test_full_pipeline_with_perfect_and_blind_readers(bench):
    data = bench / "data"
    # give the manifest a text layer (stand-in for OCR) so the reader has something to copy
    rows = read_manifest(data / "manifest.jsonl")
    for r in rows:
        r["text"] = " ".join(f"The code is {q['answers'][0]}." for q in r["questions"]) if r["source"] == "docvqa" else "diagram"
    with open(data / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    manifest = read_manifest(data / "manifest.jsonl")
    res = bench / "results"

    good = res / "perfect"; good.mkdir(parents=True)
    run_read(MockBackend(oracle_reader), manifest, data, good / "notes.jsonl", ["image", "text", "both"], "perfect")
    run_answer(MockBackend(make_answerer(manifest)), manifest, good / "notes.jsonl", good / "answers.jsonl", "oracle-ans")

    blind = res / "blind"; blind.mkdir()
    run_read(MockBackend(lambda p, i: "I cannot read this."), manifest, data, blind / "notes.jsonl", ["both"], "blind")
    run_answer(MockBackend(make_answerer(manifest)), manifest, blind / "notes.jsonl", blind / "answers.jsonl", "oracle-ans")

    out = collect(res, manifest, {"readers": {}})
    acc = {(r["reader"], r["cond"], r["source"]): r for r in out["accuracy"]}
    # perfect reader: DocVQA-style items answerable from notes in every condition that carries text
    assert acc[("perfect", "text", "docvqa")]["score"] == 1.0
    assert acc[("perfect", "both", "docvqa")]["score"] == 1.0
    assert acc[("perfect", "text", "ALL (pooled)")]["n_questions"] > 0
    # blind reader returns unparseable text and the answerer cannot answer the extractive items
    assert acc[("blind", "both", "docvqa")]["score"] == 0.0
    rel = {(r["reader"], r["cond"]): r for r in out["reliability"]}
    assert rel[("perfect", "both")]["valid_json"] == 1.0 and rel[("perfect", "both")]["schema_ok"] == 1.0
    assert rel[("perfect", "both")]["quote_support"] == 1.0
    assert rel[("blind", "both")]["valid_json"] == 0.0
    assert all(r["mean_s"] >= 0 for r in out["latency"])


def test_resume_does_not_redo_work(bench):
    data = bench / "data"; manifest = read_manifest(data / "manifest.jsonl")
    calls = []

    def counting(prompt, image):
        calls.append(1)
        return oracle_reader(prompt, image)
    out = bench / "n.jsonl"
    run_read(MockBackend(counting), manifest, data, out, ["image"], "m")
    n1 = len(calls)
    run_read(MockBackend(counting), manifest, data, out, ["image"], "m")
    assert len(calls) == n1 == len(manifest)
    assert len(out.read_text().splitlines()) == len(manifest)


def test_errors_are_recorded_and_retried(bench):
    data = bench / "data"; manifest = read_manifest(data / "manifest.jsonl", limit=2)
    out = bench / "e.jsonl"

    def boom(prompt, image):
        raise RuntimeError("rate limited")
    run_read(MockBackend(boom), manifest, data, out, ["image"], "m")
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 2 and all("RuntimeError" in r["error"] for r in rows)
    run_read(MockBackend(oracle_reader), manifest, data, out, ["image"], "m")   # retried
    ok = [json.loads(l) for l in out.read_text().splitlines() if "error" not in json.loads(l)]
    assert len(ok) == 2


def test_direct_baseline(bench):
    data = bench / "data"; manifest = read_manifest(data / "manifest.jsonl")
    gold = {q["question"]: q for p in manifest for q in p["questions"]}
    out = bench / "d.jsonl"
    run_direct(MockBackend(lambda p, i: "A"), manifest, data, out, "m")
    n_q = sum(len(p["questions"]) for p in manifest)
    assert len(out.read_text().splitlines()) == n_q


def test_quote_support():
    notes = {"concepts": [{"evidence_quote": "Plants make food"}, {"evidence_quote": "invented quote here"}]}
    assert quote_support(notes, "Some text. plants  MAKE food from light.") == 0.5
    assert quote_support(notes, "") is None
    assert quote_support({"concepts": []}, "text") is None


def test_bootstrap_ci_bounds_and_degenerate():
    m, lo, hi = bootstrap_ci({"a": [1.0], "b": [0.0], "c": [1.0, 1.0]})
    assert lo <= m <= hi and 0 <= lo and hi <= 1
    m, lo, hi = bootstrap_ci({"a": [1.0], "b": [1.0]})
    assert (m, lo, hi) == (1.0, 1.0, 1.0)
