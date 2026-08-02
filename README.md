# AI System for Tactical Casualty Documentation Reconstruction

**Structured extraction of Form 101 medical data from noisy, chaotic Hebrew battlefield radio transcripts**

Academic NLP course project — 2026

---

## Table of Contents

1. [Project Motivation](#1-project-motivation)
2. [Problem Statement](#2-problem-statement)
3. [Pipeline Overview](#3-pipeline-overview)
4. [Dataset](#4-dataset)
5. [Models Compared](#5-models-compared)
6. [Results](#6-results)
7. [Data Quality Incident](#7-data-quality-incident-disclosed-not-hidden)
8. [BERT Improvement Journey](#8-bert-improvement-journey)
9. [Key Findings](#9-key-findings)
10. [Limitations](#10-limitations)
11. [Repository Structure](#11-repository-structure)
12. [Installation & Reproducibility](#12-installation--reproducibility)
13. [Future Work](#13-future-work)
14. [References](#14-references)
15. [Team Members](#15-team-members)

---

## 1. Project Motivation

Systematic documentation of critical medical information (e.g., Form 101 / TCCC card) by battlefield paramedics and first responders is difficult under fire: it requires time, cognitive attention, and conditions that rarely exist in the first critical seconds of an incident. US military data indicates only ~50% of medics regularly document encounters on the battlefield; similar (steadily improving) figures are reported in the IDF Trauma Registry. Only ~67% of data items captured pre-hospital survive to hospital handover, and missing information routinely has to be reconstructed later through clarifying questions.

This project targets the **information-structuring layer** of that broader problem: given a raw, chaotic radio transcript, reconstruct the structured clinical record a paramedic would otherwise have had to write by hand.

## 2. Problem Statement

Given a noisy Hebrew battlefield radio transcript (containing ASR-style phonetic corruption, transmission dropouts, military slang, self-corrections, and multiple speakers), extract a **flat, 20-field JSON object** covering patient demographics, injury mechanism/site, vital signs, conditions, treatments administered, and information reliability — matching a schema aligned with IDF Form 101.

![IDF Form 101 (blank template)](assets/form_101_template.png)
*Figure: IDF Form 101 (blank template) — the paper form this project's schema digitizes.*

**Core constraint**: fields not clearly stated in the transcript must be output as `"unknown"` (or `["unknown"]` for array fields) — a strict zero-hallucination policy, not a best-guess policy.

Example schema fields: `mechanism_of_injury`, `anatomical_site`, `evacuation_priority`, `vital_circulation_status`, `treatment_CAT_applied`, `treatment_medications_given` (array), `information_reliability`. Full schema: [`scheme/JSON_Flat.json`](scheme/JSON_Flat.json).

## 3. Pipeline Overview

```
Clinical profile sampling (attribute rules)
        │
        ▼
GPT-4 noisy Hebrew transcript generation  ──►  validate_sample_quality()
        │
        ▼
Train/test split (seed=42, leakage-checked)
        │
        ├──► GPT-4 zero-shot / one-shot  ──────────┐
        ├──► Phi-3 QLoRA fine-tuning     ──────────┤
        └──► AlephBERT Multi-Head training ────────┤
                                                     ▼
                                    evaluator.py (shared, field-level metrics)
                                                     │
                                                     ▼
                                    Results comparison (§6) + confusion matrices
```

## 4. Dataset

All data is **synthetic** — no real battlefield medical transcripts exist in accessible form, so a generation pipeline (`src/Generator.py`) produces paired (ground-truth profile, noisy Hebrew transcript) samples:

1. A clinical profile is sampled from a constrained attribute space (injury mechanism, site, vitals, treatments) with clinically consistent rules (e.g., amputation → immediate evacuation priority).
2. GPT-4 converts the profile into a chaotic Hebrew radio dialogue, injecting transmission noise (`[רעש סטטי]`, `[קטיעה בקשר]`), phonetic ASR-style corruption, military slang, and self-corrections — at one of three noise levels (Clean / Medium / High).
3. Every generated sample is schema-validated before acceptance (`validate_sample_quality`).

**500** samples generated this way, split **400 train / 100 test** (fixed `random.seed(42)`, zero verbatim overlap — verified directly against the data files, not just in code). An additional **50 samples** were generated later with `gpt-4o-mini` (`src/Generator_additional.py`) to test whether more training data would help; see §8.

| | Count |
|---|---|
| Total generated | 500 (+50 additional) |
| Train | 400 (450 in the data-scaling experiment) |
| Test (held out, never touched by training) | 100 |
| Noise levels | Clean / Medium / High (roughly balanced) |

## 5. Models Compared

Four approaches, all evaluated on the **same 100 held-out test samples**, same methodology (`src/evaluator.py`):

1. **GPT-4 zero-shot** (`src/extractor_zeroshot.py`) — rules + schema only, no example.
2. **GPT-4 one-shot** (`src/extractor.py`) — same rules, plus one worked example in the prompt.
3. **Phi-3-mini-4k-instruct, fine-tuned with QLoRA/PEFT** (`src/finetune.py`) — generative decoder-only approach; produces the JSON directly as text.
4. **AlephBERT Multi-Head Classifier** (`src/bert_classifie_v3.py`) — one classification head per field on top of a shared Hebrew BERT encoder; non-generative by construction.

## 6. Results

| Model | Exact-Match Accuracy | Macro F1 | Hallucinations |
|---|---|---|---|
| GPT-4 zero-shot | 68.60% | 0.698 | 24 |
| GPT-4 one-shot | 67.15% | 0.686 | 32 |
| Phi-3 fine-tuned (QLoRA) | 63.10% | 0.632 | 7 |
| **AlephBERT Multi-Head (final)** | **79.30%** | **0.802** | 16 |

![Model comparison](docs_results/model_comparison.png)

All four numbers come from the exact same 100 `example_id`s, computed by the same evaluation code — a clean, apples-to-apples comparison. Full per-field breakdowns and confusion matrices: [`reports/confusion_matrices/`](reports/confusion_matrices/).

**Statistical caveat**: with n=100 test samples, the 95% confidence interval on an accuracy figure around 70–80% is roughly **±8 percentage points**. Differences smaller than that (e.g., between several of the BERT iterations below) should not be over-interpreted as real effects.

## 7. Data Quality Incident (disclosed, not hidden)

An early version of this project reported **97.90%** accuracy for the fine-tuned model. That number was **invalid** and has been corrected. Root causes, found by auditing the pipeline against the actual data files rather than trusting the reported numbers:

- **Train/test leakage**: an early version of the data-splitting script saved the *full* 500-sample dataset as the training source instead of the 80% train-only split, so all 100 test examples were also trained on (confirmed: 100% verbatim transcript overlap in the affected file).
- **Inference/training prompt mismatch**: the inference script used a different prompt template than the one used during training, so the model didn't reliably know what schema to produce.
- **A corrupted evaluation file** (`ground_truth` empty, unrelated output schema) that produced meaningless inflated scores through the evaluator's `unknown == unknown` default-matching behavior.

All three were found, fixed, and verified against the actual data (not just the code). The corrected fine-tuned-model number is 63.10% — see §6. This is disclosed here deliberately: it materially changed the project's headline conclusion, and the fix (and how it was found) is itself part of the project's methodology.

## 8. BERT Improvement Journey

The BERT classifier went through five documented iterations, each testing a specific hypothesis against the held-out test set:

| Version | Change | Accuracy | Outcome |
|---|---|---|---|
| Original | 10 fixed epochs, no validation | 72.45% | baseline |
| v2 | Split `treatment_CAT_time` into hour+minute heads; added validation split + early stopping; class-weighted loss | 77.90–78.55% | **kept** — early stopping was the main driver |
| v3 | `vital_oxygen_saturation` moved from classification to a regression head (MSE) | **79.30%** | **kept — final model** |
| v4 | Added `pos_weight` to multilabel BCE loss (medications/procedures) | 77.45% | rejected — hallucinations roughly doubled (18→38) |
| v5 | Softened v4's weighting + raised decision threshold | 76.75–78.90% | rejected — did not beat v3 |
| v3 + 50 extra samples | Same v3 architecture, +50 `gpt-4o-mini`-generated samples | 78.90% | **null result** — within the test set's statistical noise floor |

**Structural finding**: `vital_oxygen_saturation` and `treatment_CAT_time` scored 6–18% across *every* BERT variant tried — classification or regression, 400 or 450 training samples, 10 or 100 epochs — while GPT-4/Phi-3 scored 79–87% on the same fields. Generative models can read an exact digit string out of the transcript; a classification/regression head over a pooled BERT embedding structurally cannot do this as reliably. This is treated as an architectural limitation of the approach, not a tuning failure.

## 9. Key Findings

- **Early stopping was the single biggest lever** for BERT — bigger than any architectural change tried afterward (v4, v5, +50 samples all failed to beat the early-stopping-driven v3).
- **More training data (400→450) did not measurably help**, and the difference observed is within the test set's statistical noise floor (§6) — a genuine null result, not a bug.
- **Zero-shot ≈ one-shot** for the GPT-4 baseline (68.60% vs 67.15%) — the one worked example helped mainly on judgment-heavy binary fields (e.g., `treatment_splint_applied`), not on fields where the answer is read directly off the text.
- **Non-generative extraction (BERT) outperformed generative extraction (Phi-3) overall**, but generative approaches remain structurally better on exact-value fields (§8) — the two failure modes are complementary, not one architecture dominating the other everywhere.

## 10. Limitations

- **Exact-value fields (time, percentages) are a structural weak point for classification-head BERT**, not a training-budget problem — see §8.
- **Synthetic-data realism is an open limitation**, as with any project of this kind: all training and evaluation is on LLM-generated Hebrew transcripts, not real battlefield recordings.
- **Scope decision**: this project processes text transcripts, not raw audio. The broader research vision this project is based on explicitly includes audio capture; this project deliberately scopes down to the text-structuring layer, which is the most tractable and novel part for a single-semester project.
- **Small held-out test set (n=100)** limits statistical power — see the confidence-interval caveat in §6.

## 11. Repository Structure

```
.
├── README.md
├── scheme/              # JSON schema definitions
├── src/                 # All source code (see below)
├── data/                # Generated datasets, splits, and evaluation outputs
└── reports/
    └── confusion_matrices/   # Per-field confusion matrices for every model/run
```

`src/` highlights:
- `Generator.py` / `Generator_additional.py` — synthetic data generation
- `prepare_test_set.py` / `prepare_data.py` — train/test split, leakage-safe
- `extractor.py` / `extractor_zeroshot.py` — GPT-4 one-shot / zero-shot baselines
- `finetune.py` — Phi-3 QLoRA fine-tuning
- `bert_classifie.py` — original (pre-improvement) BERT baseline
- `bert_classifie_v3.py` / `bert_predict_v3.py` — **final model** (§8)
- `bert_classifie_v4.py` / `bert_predict_v4.py` — one documented negative-result experiment, kept as evidence (§8)
- `evaluator.py` — shared evaluation logic used for every model in §6

> **Note**: v2 and v5 (two intermediate BERT iterations) are described and reported in §8's results table, but their source code and outputs are not shipped in this repository — only the final model (v3) and one representative rejected experiment (v4) are included as runnable code.
- `validator.py`, `analyze_errors.py`, `visualize_results.py` — QA and analysis utilities

## 12. Installation & Reproducibility

### Clone and set up

```bash
git clone <this-repo-url>
cd battlefield_med_nlp

# Windows (PowerShell)
python -m venv venv
venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file (or set directly) in the project root — never commit this file:

```
OPENAI_API_KEY=your_openai_api_key_here
```

### Component requirements

| Component | Requires | Notes |
|---|---|---|
| Data generation | OpenAI API key | `Generator.py` (gpt-4o) / `Generator_additional.py` (gpt-4o-mini, cost-tracked) |
| GPT-4 baselines | OpenAI API key | `extractor.py`, `extractor_zeroshot.py` — ~100 calls each |
| Phi-3 fine-tuning | CUDA GPU | 4-bit quantization requires an NVIDIA GPU |
| Phi-3 inference (no local GPU) | Google Colab | `src/Phi-3/generate_predictions.ipynb` runs inference on an already-trained adapter — a Colab-based alternative to `generate_predictions.py` |
| BERT training | GPU recommended | `bert_classifie_v3.train()` for discovery runs, `train_production()` for the final model |
| Evaluation | Nothing extra | `evaluator.py` is pure Python, runs on any already-generated prediction file |

## 13. Future Work

- Address the structural `vital_oxygen_saturation` / `treatment_CAT_time` limitation with a fundamentally different approach (e.g., hybrid extractive-pointer head) rather than more data or loss tuning.
- A significantly larger data-scaling experiment (multiples of the current dataset, not +12.5%) to get a statistically meaningful read on whether data volume — as opposed to epochs — is the real remaining lever.
- Full audio pipeline (TTS + noise injection + ASR) to extend from text transcripts to the originally-envisioned voice-capture scope.

## 14. References

This project's topic and motivation (§1) are based on an internal research proposal
provided for the course: *"AI-based system for instant capture and efficient delivery
of critical medical information using the analysis of fragmented speech and chaotic
voice communications of battlefield paramedics and first responders"* — Alexander
Apartsin, HIT (2026, unpublished course material).

## 15. Team Members

- Eli Titiyevsky
- Rotem Balan

Course lecturer: Sasha (Alexander) Apartsin.
