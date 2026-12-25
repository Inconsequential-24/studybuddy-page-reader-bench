from readerbench.jsonutil import extract_json
from readerbench.prompts import answer_prompt, reader_prompt
from readerbench.schema import validate_notes

GOOD = {"summary": "s", "transcription": "t", "figures": [], "tables": [], "equations": [],
        "concepts": [{"name": "n", "definition": "d", "evidence_quote": "q"}], "uncertainties": []}


def test_extract_json_variants():
    import json
    assert extract_json(json.dumps(GOOD)) == (GOOD, True)
    obj, strict = extract_json("```json\n" + json.dumps(GOOD) + "\n```")
    assert obj == GOOD and strict is False
    obj, strict = extract_json("Here you go: " + json.dumps(GOOD) + " hope it helps")
    assert obj == GOOD and strict is False
    assert extract_json("no json here") == (None, False)
    assert extract_json("{broken") == (None, False)
    assert extract_json(None) == (None, False)


def test_validate_notes():
    assert validate_notes(GOOD) == []
    bad = dict(GOOD); bad.pop("tables")
    assert "missing key: tables" in validate_notes(bad)
    bad = dict(GOOD, summary=3)
    assert any("summary" in e for e in validate_notes(bad))
    assert validate_notes([1]) == ["notes is not a JSON object"]
    assert validate_notes(dict(GOOD, concepts=[{"definition": "x"}]))


def test_prompts():
    assert "<page_text>" not in reader_prompt("image", "ignored")
    assert "HELLO" in reader_prompt("both", "HELLO") and "HELLO" in reader_prompt("text", "HELLO")
    q = {"question": "Which?", "options": ["a", "b"]}
    p = answer_prompt("{}", q)
    assert "A. a" in p and "B. b" in p and "letter" in p
    assert "letter" not in answer_prompt("{}", {"question": "Q", "options": None})


def test_dataset_commands_skip_interpreter_teardown(monkeypatch):
    from readerbench import cli

    exits = []
    monkeypatch.setattr(cli, "check_schemas", lambda cfg: None)
    monkeypatch.setattr(cli.os, "_exit", exits.append)
    cli.main(["check-schemas"])  # called from Python: must return normally
    assert exits == []
    monkeypatch.setattr("sys.argv", ["readerbench", "check-schemas"])
    cli.main()  # called as the command line program
    assert exits == [0]


def test_pick_device_map():
    from types import SimpleNamespace as NS
    from readerbench.backends.hf_vlm import pick_device_map

    def fake(cuda, mps):
        return NS(cuda=NS(is_available=lambda: cuda), backends=NS(mps=NS(is_available=lambda: mps)))

    assert pick_device_map(fake(False, True)) == {"": "mps"}
    assert pick_device_map(fake(True, False)) == "auto"
    assert pick_device_map(fake(False, False)) == "auto"
