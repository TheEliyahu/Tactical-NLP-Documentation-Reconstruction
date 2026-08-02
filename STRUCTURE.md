# Project Structure

This document describes the repository layout for **AI System for Tactical
Casualty Documentation Reconstruction**. Full methodology and results: see
[`README.md`](README.md).

```
.
├── .gitattributes
├── .gitignore
├── README.md
├── STRUCTURE.md
├── requirements.txt
├── MilitaryMedicine_1.docx                       # background reading, not part of the pipeline
│
├── bert-battlefield-classifier-v3-production/    # final BERT checkpoint — INCOMPLETE, see Notes
│   ├── config.json
│   ├── heads.pt
│   └── label_vocab.json
│
├── lora-battlefield-model/                       # Phi-3 + QLoRA adapter (63.10% accuracy)
│   └── checkpoint-100/
│
├── data/
│   ├── battlefield_dataset.json                  # 500 synthetic samples (source)
│   ├── train_split_raw.json                      # 400 train samples (seed=42)
│   ├── train_dataset.jsonl                       # 400 samples, Phi-3 prompt format
│   ├── test_dataset.jsonl                        # 100 held-out test samples
│   ├── evaluated_dataset_*.json                  # raw model predictions per approach
│   └── final_scored_dataset_*.json               # scored predictions + per-sample metrics
│
├── assets/
│   └── form_101_template.png     # blank IDF Form 101 reference, embedded in README §2
│
├── presentations/
│   └── Battlefield_NLP_Presentation.pptx
│
├── reports/
│   ├── model_comparison.png      # results figure embedded in README §6
│   └── confusion_matrices/
│       ├── baseline/             # GPT-4 one-shot
│       ├── baseline_zeroshot/    # GPT-4 zero-shot
│       ├── bert_v3_production/   # BERT (final model)
│       └── finetuned/            # Phi-3 + QLoRA
│
├── scheme/
│   └── JSON_Flat.json            # 20-field extraction schema
│
└── src/
    ├── evaluator.py                 # shared evaluation engine — used by every approach below
    ├── make_model_comparison.py     # renders reports/model_comparison.png from the predictions
    │
    ├── bert_v3/
    │   ├── bert_classifier_v3.py    # architecture + train() / train_production()
    │   ├── bert_predict_v3.py       # inference over the 100-sample test set
    │   └── bert_evaluator_v3.py     # calls evaluator.py with BERT's paths
    │
    ├── data_pipeline/
    │   ├── config.py                # design reference only — imported by nothing
    │   ├── generator.py             # synthetic transcript generation (GPT-4)
    │   ├── prepare_test_set.py      # 80/20 train/test split (400/100), leakage-checked
    │   └── prepare_data.py          # formats the 400 train samples for Phi-3
    │
    ├── gpt4/
    │   ├── extractor.py             # one-shot baseline
    │   ├── extractor_zeroshot.py    # zero-shot baseline
    │   ├── evaluator_baseline.py    # calls evaluator.py with one-shot's paths
    │   └── evaluator_zeroshot.py    # calls evaluator.py with zero-shot's paths
    │
    ├── phi3/
    │   ├── finetune.py                    # QLoRA fine-tuning
    │   ├── generate_predictions.py        # inference over the 100-sample test set
    │   ├── generate_predictions_colab.ipynb  # Colab-based inference (no local GPU needed)
    │   └── evaluator_finetuned.py         # calls evaluator.py with Phi-3's paths
    │
    └── qa/
        └── validator.py             # schema + distribution checks on the 500-sample dataset
```

## Naming conventions

- `src/` subpackages are `snake_case` with no spaces or hyphens (`bert_v3`,
  `data_pipeline`, `gpt4`, `phi3`, `qa`), so they can be imported and referenced
  in shell commands without quoting.
- Data files pair up by suffix: every `evaluated_dataset_<run>.json` (raw model
  predictions) has a `final_scored_dataset_<run>.json` (scored). The four run
  names — `baseline`, `baseline_zeroshot`, `finetuned`, `bert_v3` — are the same
  strings used for the `reports/confusion_matrices/` subfolders, with the one
  exception that BERT's matrices live in `bert_v3_production/`.

## Constraints that pin this layout

- **`evaluator.py` must stay directly in `src/`** (not in a subfolder). Every
  scoring runner puts `src/` on `sys.path` and does `import evaluator`.
- **Scripts resolve paths from `__file__`, not the working directory.** Anything
  in a `src/` subpackage uses `ROOT = Path(__file__).resolve().parents[2]`;
  `evaluator.py` and `make_model_comparison.py` sit one level higher and use
  `parents[1]`. Moving a file between those two levels without updating the index
  silently points every default path at a directory that does not exist.
- **`bert_classifier_v3.py` and `bert_predict_v3.py` must stay in the same
  folder** — `bert_predict_v3.py` imports directly from `bert_classifier_v3`.

## Notes

- **The v3 checkpoint is incomplete.** `bert-battlefield-classifier-v3-production/`
  contains `config.json`, `heads.pt` and `label_vocab.json`, but not the encoder
  weights (`model.safetensors`) or the tokenizer files. `bert_predict_v3.py`
  therefore cannot load the final model from a fresh clone; retraining with
  `train_production()` recreates a loadable checkpoint. The committed BERT
  predictions and scores are unaffected.
- **Model checkpoints are committed even though `.gitignore` lists them.** Both
  `bert-battlefield-classifier-v3-production/` and `lora-battlefield-model/` are
  named in `.gitignore` but were force-added, so they are tracked. The LoRA folder
  is ~20 MB and includes optimizer/RNG state from `checkpoint-100/` that is only
  useful for resuming training. Either untrack them (and note that the models must
  be supplied separately) or drop them from `.gitignore` — the current state
  contradicts itself.
- Earlier BERT iterations (v2, v4, v5), the `gpt-4o-mini` generator variant and
  the 450-sample split are documented with results in `README.md` §8 but are not
  included here — only the final model (v3) ships as runnable code.
