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

## Results: Qwen2.5-VL-3B, original and fine-tuned
150 pages and 224 questions, 4-bit model on one Kaggle Tesla T4 (December 2026). The same Qwen2.5-7B-Instruct
model answers from the notes in both cases. Scores run from 0 to 1, with 95% intervals in brackets.

| Method | Original | Fine-tuned (LoRA) | Paired change |
|---|---|---|---|
| Notes, image + text | **0.607** (0.540 to 0.678) | 0.545 (0.478 to 0.614) | **-0.063** (-0.106 to -0.020) |
| Notes, image only | 0.544 (0.478 to 0.609) | 0.551 (0.483 to 0.619) | +0.007 (-0.039 to 0.054) |
| Direct answer from image | 0.813 (0.758 to 0.869) | 0.825 (0.771 to 0.877) | +0.012 (-0.026 to 0.049) |

| Reading cost (294 reads) | Original | Fine-tuned (LoRA) |
|---|---|---|
| Time | 5.62 h | 9.33 h |
| GPU energy | 0.367 kWh | 0.567 kWh |
| Estimated CO2e at 0.71 kg/kWh | 261 g | 403 g |
| Outputs cut off at 4,096 tokens (of 300) | 13 | 29 |

- **Writing notes loses information.** The original model scores 0.813 directly but 0.607 through its notes. Part
  of this gap may come from the change of answering model.
- **Fine-tuning on short answers did not help.** Notes from image + text became worse; the other two changes are
  within the uncertainty. Reading used 54% more GPU energy.
- **Limits:** one model, one training configuration and one seed. The adapter was not merged into the weights,
  which may explain part of the extra time. Energy covers the GPU only, and CO2e uses India's average grid factor.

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
python -m pytest -q                         # 20 tests, no network or GPU needed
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
- **Run on Kaggle**: the live Hugging Face loaders and the local Qwen reader and answerer, for the results above.
- **Not scored**: hosted Gemini models, because the free tier's daily request limit was too low for the full set.
  Gemma has not been run on this benchmark.
- **No PDF text layer** exists in these datasets, so the `text` and `both` conditions use Tesseract OCR as a
  stand-in. That differs from the pilot's native PDF text.
- **Contamination risk**: open models may have seen DocVQA or ChartQA training data. Validation and test
  splits are used, but treat absolute scores with care and compare models against each other.
- **Not yet measured**: the pilot's equation-filed-as-table error needs labels this data does not have.
- See `docs/METHOD.md` for design decisions.
