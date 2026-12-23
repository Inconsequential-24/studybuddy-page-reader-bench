# Method notes

**Two-stage evaluation.** Stage 1: the reader writes notes (JSON). Stage 2: one fixed text-only model answers
each question from the notes only, or says `unanswerable`. Using the same answerer for every reader keeps the
comparison about reading, not answering. A direct image QA run is kept as a baseline so a gap between
"direct" and "from notes" shows how much the notes lose.

**Unit of work is a page.** Notes are produced once per page and condition and reused for all questions on that page.

**Invalid JSON.** If the reply cannot be parsed, the raw reply is given to the answerer so formatting is
penalised once (valid_json) and not twice.

**Conditions.** `image`, `text` (OCR only), `both`. Default run uses `image,both`. Latency of the `text`
condition is not comparable to the pilot because OCR text is not a PDF text layer.

**Sampling.** Streaming shuffle with a fixed seed and buffer. This is approximately random and reproducible for
the same library versions. Pages that reach the page quota keep only the questions seen so far.

**Budget.** `readerbench budget` multiplies the pilot's per-page seconds by pages and conditions. The pilot
used one page and three conditions, so treat this as a rough guide and re-measure from `notes.jsonl`.

**Fine-tuning later.** Eval pages come from validation and test splits only. For the LoRA step, build training
data from the datasets' training splits or from verified StudyBuddy pages and keep every eval page out of it.
