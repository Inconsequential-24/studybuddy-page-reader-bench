from readerbench.metrics import anls, levenshtein, parse_choice, relaxed_accuracy, score_question


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3 and levenshtein("abc", "abc") == 0


def test_anls_exact_partial_and_threshold():
    assert anls("Chloroplast", ["chloroplast"]) == 1.0
    assert 0.5 < anls("chloroplasts", ["chloroplast"]) < 1.0   # one extra letter
    assert anls("mitochondria", ["chloroplast"]) == 0.0         # below the 0.5 similarity cut
    assert anls("x", ["wrong", "x"]) == 1.0                     # best of several golds
    assert anls("", [""]) == 1.0


def test_relaxed_accuracy():
    assert relaxed_accuracy("102", ["100"]) == 1.0             # within 5 percent
    assert relaxed_accuracy("110", ["100"]) == 0.0
    assert relaxed_accuracy("45%", ["45"]) == 1.0
    assert relaxed_accuracy("1,000", ["1000"]) == 1.0
    assert relaxed_accuracy("Blue", ["blue"]) == 1.0
    assert relaxed_accuracy("red", ["blue"]) == 0.0
    assert relaxed_accuracy("0", ["0"]) == 1.0 and relaxed_accuracy("1", ["0"]) == 0.0


def test_parse_choice():
    opts = ["a", "b", "c"]
    assert parse_choice("B", opts) == "B"
    assert parse_choice("(c)", opts) == "C"
    assert parse_choice("B. because", opts) == "B"
    assert parse_choice("b", opts) == "B"
    assert parse_choice("D", opts) is None                      # out of range
    assert parse_choice("c", ["x", "y", "c"]) == "C"
    assert parse_choice("unanswerable", opts) is None


def test_score_question_dispatch():
    mc = {"type": "mc", "options": ["x", "y"], "answer_idx": 1, "answers": ["y"]}
    assert score_question(mc, "B") == 1.0 and score_question(mc, "A") == 0.0
    assert score_question({"type": "extractive", "answers": ["42"]}, "42") == 1.0
    assert score_question({"type": "chartqa", "answers": ["100"]}, "103") == 1.0
