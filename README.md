# studybuddy-page-reader-bench

Benchmark of vision-language **page readers** for the [StudyBuddy](https://github.com/Inconsequential-24/studybuddy)
PDF tutor, on **public datasets**. It extends the 72-item pilot (one page, latency and valid-JSON only) to a
dataset of hundreds of pages with real accuracy scores.

## The question
StudyBuddy needs a reader ("Model X") that turns a page into structured notes, and a teacher ("Model Y")
that teaches from them. A good reader is *faithful*, so we measure it by what a **fixed** text model can
answer **from the notes alone**:

| Metric | What it tells you |
|---|---|
| **Notes→answer score** (primary) | Did the reader keep the facts, numbers, labels and relations the question needs? |
| Direct image QA score (baseline) | How well does the same model answer straight from the image? |
| valid JSON / strict JSON / schema OK | Format reliability (the pilot only had this) |
| Quote support | Share of `evidence_quote`s found verbatim in the page text (rough stand-in for StudyBuddy's citation lock) |
| Latency, tokens, USD per 100 pages | Cost of reading a textbook |

Scores: ANLS (DocVQA, InfographicVQA), relaxed accuracy with 5% tolerance (ChartQA), accuracy (AI2D, ScienceQA).
Confidence intervals are 95% bootstrap intervals that resample **pages**, not questions.

## Data (all public, downloaded at build time, never redistributed here)
| Source | Hub id | Split | Share |
|---|---|---|---|
| DocVQA | `lmms-lab/DocVQA` (DocVQA) | validation | 30% |
| InfographicVQA | `lmms-lab/DocVQA` (InfographicVQA) | validation | 20% |
| ChartQA | `lmms-lab/ChartQA` | test | 15% |
| AI2D (science diagrams) | `lmms-lab/ai2d` | test | 20% |
| ScienceQA (natural science, with image) | `derek-thomas/ScienceQA` | test | 15% |

Sizes: `smoke` 20 pages, `small` 150, `medium` 500, `large` 1200 (up to 3 questions per page). Pages from all
sources are interleaved, so `--limit N` always gives a balanced subset. Check each dataset's licence before
reuse (`configs/datasets.yaml`).

## Run it (Kaggle, recommended)
1. Create the repo (commands below), then upload `notebooks/kaggle_run.ipynb` to Kaggle.
2. Settings: Internet **On**, Accelerator **GPU T4 x2**. Add Secrets `GEMINI_API_KEY` and `HF_TOKEN`.
3. Run the cells in order. Every stage is resumable.

Locally or on Colab:
```bash
pip install -e ".[data,gemini,local,plots]" && sudo apt-get install tesseract-ocr
python -m pytest -q                         # 18 tests, no network or GPU needed
readerbench check-schemas                   # confirm dataset names and columns still load
readerbench build --size small              # -> data/bench
readerbench budget --pages 150 --conditions 2
readerbench read   --model gemini-flash-a --conditions image,both
readerbench direct --model gemini-flash-a
readerbench read   --model qwen25vl-3b --conditions image,both
readerbench read   --model gemma3-12b --limit 30 --conditions both     # slow: use a prefix
readerbench answer --model qwen25vl-3b --answerer qwen25-7b-text      # same answerer for every reader
readerbench score  --limit 30       # compare all readers on the SAME first 30 pages
```
Model names live in `configs/models.yaml`. The Gemini names are copied from the StudyBuddy deck: check they
exist for your key.

## Create the GitHub repo
```bash
git init -b main && git add . && git commit -m "Page-reader benchmark"
gh repo create Inconsequential-24/studybuddy-page-reader-bench --public --source=. --push
```

## Status and honest limits
- **Tested here** (mock models, synthetic data, real Tesseract): metrics, JSON parsing, schema, dataset
  sampling and interleaving, resume and retry, scoring, reports, figures.
- **Not tested here** (this build environment had no GPU and could not reach Hugging Face or the Gemini API):
  the live Hugging Face loaders, `HFVLMBackend`, `HFTextBackend`, and real Gemini calls. Run
  `readerbench check-schemas` first. If a dataset column differs, fix `normalize_row` in
  `src/readerbench/datasets.py`. The Gemini request objects were constructed but not sent.
- **No PDF text layer** exists in these datasets, so the `text` and `both` conditions use Tesseract OCR as a
  stand-in. That differs from the pilot's native PDF text.
- **Contamination risk**: open models may have seen DocVQA or ChartQA training data. Validation and test
  splits are used, but treat absolute scores with care and compare models against each other.
- **Not yet measured**: the pilot's equation-filed-as-table error needs labels this data does not have.
- See `docs/METHOD.md` for design decisions.
