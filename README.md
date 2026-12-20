# Name That LLM

**Which large language model wrote this paragraph?** Authorship attribution across **18 LLMs from 6 providers**
on short passages of 40–250 words.

[![CI](https://github.com/starduong/Name-That-LLM/actions/workflows/ci.yml/badge.svg)](https://github.com/starduong/Name-That-LLM/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-name--that--llm--pool-FFD21E)](https://huggingface.co/datasets/star092304/name-that-llm-pool)
[![Kaggle notebook](https://img.shields.io/badge/Kaggle-notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/stardng/name-that-llm-code)

This project builds a leakage-safe benchmark from community data and climbs a ladder of models, from
hand-crafted stylometry and TF-IDF to fine-tuned DeBERTa-v3, a LoRA-tuned Qwen3 and a weighted ensemble. Every
number below comes from one end-to-end run on Kaggle (2× Tesla T4, ~8.3 h of training).

<p align="center">
  <img src="docs/figures/results_overview.png" width="860" alt="Balanced accuracy of every model on cross-validation, the locked test set and unseen topics">
</p>

|                                     | Balanced accuracy        |
| ----------------------------------- | ------------------------ |
| Random guess                        | 0.056                    |
| Best single model (LoRA Qwen3-1.7B) | 0.439                    |
| **Ensemble, locked test set**       | **0.489** [0.459, 0.519] |
| Ensemble, unseen topics (OOD)       | 0.519                    |

**Links**

- 🤗 Cleaned dataset: [`star092304/name-that-llm-pool`](https://huggingface.co/datasets/star092304/name-that-llm-pool)
- 📓 Full Kaggle run with all outputs: [kaggle.com/code/stardng/name-that-llm-code](https://www.kaggle.com/code/stardng/name-that-llm-code)<br>
  (local copy: [`notebooks/kaggle_run_executed.ipynb`](notebooks/kaggle_run_executed.ipynb))
- 📄 Full report: [`reports/final_report.md`](reports/final_report.md) ·
  data card: [`reports/data_card.md`](reports/data_card.md)

> [!NOTE]
> Code comments, the generated report, the data card and the notebook commentary are in Vietnamese; identifiers,
> tables and figures are in English.

## Contents

- [Task](#task)
- [Data](#data)
- [Evaluation protocol](#evaluation-protocol)
- [Models](#models)
- [Results](#results)
- [Key findings](#key-findings)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Data sources and licences](#data-sources-and-licences)

## Task

Given one AI-written passage of 40–250 words, predict which of 18 models produced it. Labels are grouped into
six provider families:

| Family    | Models                                                                           |
| --------- | -------------------------------------------------------------------------------- |
| OpenAI    | gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra                   |
| Google    | gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash     |
| Anthropic | claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5 |
| Qwen      | qwen3.8-max                                                                      |
| ZAI       | glm-5.3, glm-5.3-flash                                                           |
| Moonshot  | kimi-k3                                                                          |

The primary metric is **balanced accuracy** (BA), with macro-F1, log loss, top-3 accuracy, family accuracy,
within-family accuracy and ECE as secondary metrics.

## Data

Three community collections on Kaggle are merged: the Open Pool (`crtproduction`), the Response Corpus
(`olegzholobov`) and the In-style pool (`prvsiyan`). The pipeline in [`src/data/`](src/data):

1. normalises the labels and keeps the text **verbatim** (only `strip()`; no lower-casing, Unicode
   normalisation or punctuation changes, because typography is a strong signal);
2. filters to 40–250 words and drops weak proxy labels;
3. deduplicates on three levels: exact hash, normalised hash, and MinHash LSH (Jaccard ≥ 0.8);
4. assigns a `prompt_id` to every passage: a hash of the prompt when it is known, otherwise a topic cluster
   (TF-IDF → SVD → top-k graph → agglomerative clustering, threshold tuned on sources that do record prompts);
5. removes leakage: pool passages too close to an evaluation prompt (cosine ≥ 0.85) are dropped;
6. builds the splits and a balanced, prompt-stratified `pool_rank` for subsampling.

| Set              | Size                                     | Role                                                          |
| ---------------- | ---------------------------------------- | ------------------------------------------------------------- |
| Official (proxy) | 2,700 passages = 150 prompts × 18 models | 120 prompts for 5-fold CV, 30 prompts locked as Test-Official |
| Test-OOD         | 5,400 passages (≤ 300 per model)         | whole topic clusters held out from the pool                   |
| Pool             | 440,140 passages                         | training only                                                 |

`scripts/verify_build.py` checks 37 invariants on the built data: unique ids, no prompt shared between splits or
folds, OOD far from the official prompts, and so on.

The cleaned data is published on the Hugging Face Hub as
[**star092304/name-that-llm-pool**](https://huggingface.co/datasets/star092304/name-that-llm-pool). That release
keeps only rows whose licence allows redistribution (438,913 rows) and has the same `train` / `dev` / `test` /
`ood` splits and CV folds:

```python
from datasets import load_dataset

ds = load_dataset("star092304/name-that-llm-pool")      # splits: train, dev, test, ood
labels = ds["train"].features["label"].names              # the 18 model ids
```

> [!IMPORTANT]
> **The evaluation set is a proxy.** The competition's `train.csv` requires a Kaggle account and accepting
> the rules. Without it, the pipeline builds `official_proxy`: 150 prompt groups × 18 models taken from the Open
> Pool (the same structure as the real data) and removed from the training pool. Absolute numbers are therefore
> not comparable with the competition leaderboard; comparisons between methods remain valid. To use the real
> data, put `train.csv` in `data/raw/official/` and rebuild from the `data` stage.

## Evaluation protocol

| Split         | How it is made                                                                                                | Used for                                                                        |
| ------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| CV-Official   | `StratifiedGroupKFold`, 5 folds over `prompt_id`, 120 dev prompts                                             | model selection, ensemble weights, temperature                                  |
| Test-Official | 30 prompts held out with `GroupShuffleSplit` ([`data/splits/test_prompts.txt`](data/splits/test_prompts.txt)) | final score, opened once ([`artifacts/TEST_UNLOCKED`](artifacts/TEST_UNLOCKED)) |
| Test-OOD      | topic clusters of the pool held out entirely                                                                  | robustness to unseen topics                                                     |

- **Never split by row.** Each prompt has exactly one answer from each model, so its topic words appear under all
  18 labels. With a random row split, a model learns to attribute those words to the 17 other models of the
  training fold, and scores drop _below chance_. All internal splits, including the ones used for calibration,
  are grouped by prompt (`group_splits` in [`src/models/base.py`](src/models/base.py)).
- The pool is used for training only. When training fold _k_, pool passages that share a prompt with, or are
  topically close to (centroid cosine ≥ 0.30), the validation prompts of fold _k_ are removed. Pool passages
  close to Test-Official topics are removed permanently.
- Confidence intervals: 95% bootstrap over prompts (1,000 resamples); model comparisons use a paired bootstrap.

## Models

| Tier | Config ([`configs/models/`](configs/models))  | Description                                                                                                                                                           |
| ---- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| T0   | `random`, `majority`                          | floor                                                                                                                                                                 |
| T1   | `style_lr`, `style_lgbm`                      | ~55 stylometric features: punctuation and typography, sentence length, function words, openings/closings ([`src/features/stylometry.py`](src/features/stylometry.py)) |
| T2   | `char_lr`, `word_svc`, `nbsvm`                | char / word TF-IDF, official data only                                                                                                                                |
| T3   | `char_lr_pool`, `word_svc_pool`, `nbsvm_pool` | + 5,000 pool passages per class, sample weight official 3 : pool 1                                                                                                    |
| T4   | `embed_mpnet`, `embed_e5`, `embed_qwen3`      | frozen sentence embeddings + logistic regression (L-BFGS on GPU)                                                                                                      |
| T5   | `deberta_base`, `deberta_large`               | DeBERTa-v3 fine-tuned in fp16, 2 epochs, max length 256                                                                                                               |
| T6   | `lora_qwen_kaggle`                            | LoRA (r = 16) on Qwen3-1.7B, two stages: pool → official. `lora_qwen` is the Qwen3-8B 4-bit variant for GPUs with ≥ 24 GB                                             |
| T7   | `hierarchical`                                | two-stage classifier: family, then model within the family                                                                                                            |
| T8   | `ensemble`                                    | weighted average of log-probabilities with nested out-of-fold weight search, plus temperature scaling                                                                 |

Controlled experiments E1–E9 ([`src/experiments/ablations.py`](src/experiments/ablations.py)) cover Unicode
normalisation and lower-casing, stop words, pool size, pool filtering, word shuffling, punctuation removal,
passage length, flat versus hierarchical classification, and group-aware decoding.

## Results

Balanced accuracy. OOF = out-of-fold predictions on the 120 dev prompts, with 95% bootstrap CI.
Test-Official = 540 passages from 30 locked prompts. Test-OOD = 5,400 passages from unseen topics.

| Tier   | Model                    | OOF (CV)                 | Test-Official            | Test-OOD  | Train time | Inference / 1k |
| ------ | ------------------------ | ------------------------ | ------------------------ | --------- | ---------- | -------------- |
| T0     | random / majority        | 0.056                    | 0.056                    | 0.056     | –          | –              |
| T1     | stylometry + LR          | 0.222 [0.205, 0.237]     | 0.246                    | 0.214     | 2 s        | 1.0 s          |
| T2     | word TF-IDF + SVM        | 0.247 [0.228, 0.265]     | 0.291                    | 0.262     | 6 s        | 0.6 s          |
| T3     | char TF-IDF + LR + pool  | 0.408 [0.389, 0.428]     | 0.404                    | 0.445     | 23 min     | 3.3 s          |
| T3     | word TF-IDF + SVM + pool | 0.419 [0.398, 0.438]     | 0.430                    | **0.461** | 7 min      | 0.8 s          |
| T4     | e5-large embeddings + LR | 0.271 [0.255, 0.287]     | 0.272                    | 0.308     | 6 s\*      | 9.7 s          |
| T5     | DeBERTa-v3-base          | 0.375 [0.358, 0.391]     | 0.376                    | 0.386     | 33 min     | 10.0 s         |
| T5     | DeBERTa-v3-large         | 0.371 [0.354, 0.388]     | 0.398                    | 0.397     | 48 min     | 21.7 s         |
| T6     | LoRA Qwen3-1.7B          | 0.397 [0.381, 0.416]     | 0.439                    | 0.386     | 74 min     | 58.4 s         |
| T7     | hierarchical             | 0.394 [0.375, 0.414]     | 0.394                    | 0.436     | 14 min     | 15.7 s         |
| **T8** | **ensemble**             | **0.501 [0.482, 0.519]** | **0.489 [0.459, 0.519]** | **0.519** | –          | –              |

<sub>\* classifier only; embeddings are cached. Train time is the final fit on the full dev set (CPU for T0–T3/T7,
one T4 GPU for T4–T6). The full table with 17 models, log loss, family accuracy, peak memory and parameter counts
is in [`reports/eval/results_table.md`](reports/eval/results_table.md).</sub>

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/figures/cost_vs_accuracy.png" width="100%" alt="Accuracy versus inference cost">
      <br><sub><b>Cost.</b> TF-IDF + pool sits on the Pareto frontier at under 1 s per 1,000 passages; only the
      ensemble buys more accuracy, at ~150 s.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/figures/robustness_length.png" width="100%" alt="Accuracy versus passage length">
      <br><sub><b>Length.</b> Every model degrades on short inputs; at 32 words the ensemble keeps 0.30 while
      LoRA drops to 0.18.</sub>
    </td>
  </tr>
</table>

**Ensemble.** The largest weights go to LoRA Qwen3 (0.22), the hierarchical model (0.20), word TF-IDF + pool
(0.18), DeBERTa-base (0.14) and DeBERTa-large (0.12); temperature T = 0.68. On Test-Official the ensemble beats
the best single model (LoRA) by +0.050 (paired bootstrap p = 0.012) and every other model with p < 0.001.

**Group-aware decoding (E9).** If it is known that a prompt has exactly one passage from each model, solving the
18 × 18 assignment with the Hungarian algorithm on the ensemble's log-probabilities raises Test-Official BA from
0.489 to **0.667**. This is an upper bound for that setting, not a single-passage result.

**Ablations** (char TF-IDF, OOF BA):

| Experiment | Change                                                | BA                                            |
| ---------- | ----------------------------------------------------- | --------------------------------------------- |
| E6         | remove all punctuation                                | 0.233 → 0.201                                 |
| E1         | NFKC + ASCII punctuation                              | 0.233 → 0.221                                 |
| E2         | remove stop words (word TF-IDF)                       | 0.247 → 0.209                                 |
| E5         | shuffle word order                                    | 0.233 → 0.230                                 |
| E7         | first 16 / 32 / 64 / 128 words only                   | 0.104 / 0.137 / 0.190 / 0.217                 |
| E3         | pool passages per class: 0 / 1k / 2k / 5k / 10k / all | 0.205 / 0.335 / 0.371 / 0.409 / 0.446 / 0.475 |
| E4         | pool without quality filtering                        | 0.409 → 0.419                                 |

<p align="center">
  <img src="docs/figures/learning_curves.png" width="820" alt="Accuracy as pool size and passage length grow">
</p>

**Robustness** (Test-Official BA of the ensemble): original 0.489 · first 128 words 0.465 · first 64 words 0.400 ·
first 32 words 0.296 · ASCII punctuation 0.443 · paraphrased by an outside LLM (Phi-3.5-mini, n = 72) 0.069.


## Key findings

1. **Models have a measurable stylistic fingerprint.** About 55 style features with no vocabulary reach 4× the
   chance level. Em dashes, curly quotes and en dashes separate providers sharply, which is why the text is never
   Unicode-normalised.
2. **Most of the signal is local.** Shuffling word order barely matters (0.233 → 0.230), while removing
   punctuation or stop words costs 3–4 points. Frozen semantic embeddings, trained to ignore style, trail TF-IDF.
3. **Data beats architecture.** Adding the pool lifts TF-IDF from 0.25 to 0.42, and the learning curve has not
   flattened (0.475 with the full pool). TF-IDF + pool beats both DeBERTa models on CV, is the best single model on
   unseen topics, and runs ~13× faster at inference than DeBERTa-base.
4. **Transformers help through diversity.** Fine-tuned models are not better on their own, but their errors differ
   from TF-IDF's: the ensemble gains +0.08 BA (OOF) over the best single model.
5. **Siblings are the hard part.** 80% of the top-15 confusions are within a family (Gemini flash versions,
   GPT-5.6 luna/terra, GLM-5.3/flash). Family accuracy is 0.69 against 0.50 BA overall.
6. **Attribution is fragile.** Paraphrasing by an LLM outside the 18 classes pushes every model back to near
   chance: the classifiers learn surface form, not anything deeper about the source model.
7. **Probabilities are usable.** After temperature scaling, the ensemble's ECE is 0.021 out-of-fold.

<p align="center">
  <img src="docs/figures/typography.png" width="860" alt="Share of passages with em dashes and curly quotes, by model">
  <br><sub><b>Finding 1.</b> Anthropic, ZAI and Moonshot models use em dashes heavily; OpenAI and Google prefer
  curly quotes; Claude and GLM almost never emit curly quotes.</sub>
</p>

<p align="center">
  <img src="docs/figures/confusion_ensemble.png" width="640" alt="Row-normalised confusion matrix of the ensemble">
  <br><sub><b>Finding 5.</b> Errors concentrate inside the provider blocks on the diagonal (Gemini flash versions,
  GPT-5.6 variants); the main cross-provider confusion is claude-fable-5 ↔ GLM-5.3.</sub>
</p>

> [!NOTE]
> **On opening the test set.** Test-Official was opened in the final run (2026-12-20 11:21:06). An earlier Kaggle
> run (2026-12-19) failed on technical errors (DeBERTa fp16, a peft/torchao conflict, a missing calibration file)
> after it had already reached the final evaluation step with the CPU models. Only bugs were fixed between the two
> runs; no hyperparameter, weight or model choice was tuned on Test-Official. All selection uses OOF predictions.

## Reproducing the results

### On Kaggle (recommended: everything, including the GPU models)

1. Attach the processed dataset. To build it yourself, run `python scripts/package_kaggle.py`, which writes
   `kaggle_upload/name-that-llm-processed/`, set your username in `dataset-metadata.json` and upload it.
2. Import [`notebooks/kaggle_name_that_llm.ipynb`](notebooks/kaggle_name_that_llm.ipynb), which is generated by
   `python scripts/make_kaggle_notebook.py` and embeds all of `src/` and `configs/`. Enable **GPU T4 ×2** and
   **Internet**.
3. Choose _Save Version → Save & Run All_ (~9 h). Flags in the first cell: `RUN_LORA` (`"kaggle"` / `"8b"` /
   `None`), `RUN_DEBERTA_LARGE`, `RUN_ABLATIONS`, `RUN_EDA`, `OPEN_TEST`, `MAX_TRAIN_HOURS`.
   Before the long jobs, the notebook checks the environment (package versions, GPUs, imports of every module) and
   runs `python -m src.cli gpucheck`: a few real training steps per GPU model, prediction, save and reload, and a
   time estimate. It stops within minutes if anything is wrong. Each model trains independently; failures go to
   `artifacts/failures/`.
4. If the time limit is reached, attach the previous version's output as input: finished models are skipped and
   unfinished ones resume from their saved folds.
5. Results are packed into `/kaggle/working/ntl_results.zip`. The `artifacts/` and `reports/` folders in this
   repository are exactly that archive. The trained models (~2.8 GB) are only in the Kaggle output.

### Locally (CPU; GPU models are skipped when CUDA is unavailable)

```bash
python -m venv .venv                                    # Python >= 3.10
.venv/bin/pip install -r requirements.txt               # Windows: .venv\Scripts\pip
python -m ipykernel install --sys-prefix --name ntl     # notebook kernel

python -m src.cli download        # raw data via kagglehub -> data/raw/
python -m src.cli data            # cleaning, grouping, splits, data card (~10 min)
python scripts/verify_build.py    # 37 invariant checks
python -m src.cli train cpu       # T0–T3, T4 (mpnet), T7; models with saved OOF are skipped (--force to retrain)
python -m src.cli ensemble        # T8
python -m src.cli ablations       # E1–E9
python -m src.cli eda             # executes notebook 02
python -m src.cli eval --final    # OPENS Test-Official (once): error analysis, robustness, calibration
python -m src.cli report          # writes reports/final_report.md
```

With `make`: `make data && make train MODEL=cpu && make ensemble && make final && make report`.

Notebooks `01`–`04` only call functions from `src/` and draw figures; regenerate them with
`python scripts/make_notebooks.py`. When `artifacts/models/` is empty, as in a fresh clone, notebooks 03 and 04
switch to display-only mode (`USE_SAVED`) and show the saved results instead of recomputing them.

> [!WARNING]
> Do not run `src.cli ensemble` or `src.cli eval` in a fresh clone without the trained models: it would overwrite
> the Kaggle results in `artifacts/` and `reports/` with partial ones.

### Development

```bash
pip install pytest ruff
ruff check src scripts tests && ruff format --check src scripts tests
pytest                                   # fast unit tests on synthetic data; no dataset or GPU needed
python scripts/make_readme_figures.py    # redraw docs/figures/ from the committed results
```

After changing `src/` or `configs/`, regenerate the Kaggle notebook with `python scripts/make_kaggle_notebook.py`
(it embeds the code).

## Repository layout

```
configs/                 data.yaml, experiments.yaml, models/*.yaml (one file per model)
data/raw/SOURCES.md      upstream sources and licences (raw data is not committed)
data/splits/             test_prompts.txt, folds.csv
src/
├── data/                loaders, cleaning, dedup, grouping, leakage, splits, build
├── features/            stylometry, text transforms
├── models/              baselines, linear, LightGBM, embeddings, DeBERTa / LoRA, hierarchical, ensemble
├── eval/                metrics, bootstrap, calibration, group mode, robustness, interpretation, final eval
├── eda/                 analysis helpers for notebook 02
├── experiments/         ablations E1–E9
├── report/              final report generator
├── utils/               I/O, GPU check, Hugging Face prefetch
├── train.py             grouped cross-validation runner
└── cli.py               command-line entry point
scripts/                 verify_build, package_kaggle, export_hf_dataset, make_notebooks, make_kaggle_notebook,
                         make_readme_figures
notebooks/               01_build_data, 02_eda, 03_train, 04_evaluate,
                         kaggle_name_that_llm (to run), kaggle_run_executed (the run, with outputs)
artifacts/               results.csv, ablations.csv, ensemble weights, runs.jsonl, TEST_UNLOCKED,
                         oof/ test/ ood/ (predicted probabilities as .npy + row ids)
reports/                 final_report.md, data_card.md, eval/ (tables), figures/, logs_kaggle/
docs/figures/            README figures (python scripts/make_readme_figures.py)
tests/                   unit tests (pytest), run in CI with ruff
```

## Limitations

- The evaluation set is a proxy built from the Open Pool and may be closer to the pool than the competition data.
- Labels come from community datasets and were not independently verified.
- Source models may have changed behaviour over time under the same name.
- The LoRA model is Qwen3-1.7B rather than Qwen3-8B, to fit the 2× T4 / 9-hour budget; a larger model may do
  better.
- Topic clustering for sources without recorded prompts is approximate (ARI ≈ 0.9 against sources with real
  prompts).
- The paraphrase test uses 72 passages per set, so its confidence intervals are wide.

## Data sources and licences

- Open Pool — [`crtproduction/name-that-llm-open-pool`](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool)
- Response Corpus — [`olegzholobov/name-that-llm-response-corpus`](https://www.kaggle.com/datasets/olegzholobov/name-that-llm-response-corpus)
- In-style pool — [`prvsiyan/ntl-public-in-style-pool-v1`](https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1)

Per-source licences and row counts are listed in [`data/raw/SOURCES.md`](data/raw/SOURCES.md); the Hugging Face
release carries a `license` field on every row. Pretrained models (DeBERTa-v3, Qwen3, Qwen3-Embedding,
e5-large-v2, all-mpnet-base-v2, Phi-3.5-mini) are used under their respective licences on the Hugging Face Hub.
This repository contains no data from the Kaggle competition itself.
