# Project Structure

This document describes the final repository layout for **AI System for Tactical
Casualty Documentation Reconstruction**. Full methodology and results: see
[`README.md`](README.md).

```
.
├── .gitignore
├── README.md
├── requirements.txt
├── MilitaryMedicine_1.docx
│
├── bert-battlefield-classifier-v3-production/   # final BERT checkpoint (79.30% accuracy)
│
├── lora-battlefield-model/                       # Phi-3 + QLoRA adapter (63.10% accuracy)
│   └── checkpoint-100/
│
├── data/
│   ├── battlefield_dataset.json                  # 500 synthetic samples (source)
│   ├── train_split_raw.json                      # 400 train samples (seed=42)
│   ├── train_dataset.jsonl                        # 400 samples, Phi-3 prompt format
│   ├── test_dataset.jsonl                         # 100 held-out test samples
│   ├── evaluated_dataset_*.json                   # raw model predictions per approach
│   └── final_scored_dataset_*.json                # scored predictions + per-field metrics
│
├── docs_results/
│   └── model_comparison.png     # results chart embedded in README §6
│
├── assets/
│   └── form_101_template.png    # blank IDF Form 101 reference, embedded in README §2
│
├── presentations/
│   ├── Battlefield_NLP_Presentation.pdf
│   └── Battlefield_NLP_Presentation.pptx
│
├── reports/
│   └── confusion_matrices/
│       ├── baseline/            # GPT-4 one-shot
│       ├── baseline_zeroshot/   # GPT-4 zero-shot
│       ├── bert_v3_production/  # BERT (final model)
│       └── finetuned/           # Phi-3 + QLoRA
│
├── scheme/
│   └── JSON_Flat.json           # 20-field extraction schema
│
└── src/
    ├── evaluator.py             # shared evaluation engine — used by every approach below
    │
    ├── BERT v3/
    │   ├── bert_classifier_v3.py    # architecture + train() / train_production()
    │   ├── bert_predict_v3.py       # inference over the 100-sample test set
    │   └── bert_evaluator_v3.py     # calls evaluator.py with BERT's paths
    │
    ├── Data Pipeline/
    │   ├── config.py                 # schema, noise rules, clinical generation logic
    │   ├── Generator.py              # synthetic transcript generation (GPT-4)
    │   ├── prepare_test_set.py       # 400/80/20 train/test split, leakage-checked
    │   └── prepare_data.py           # formats the 400 train samples for Phi-3
    │
    ├── GPT-4/
    │   ├── extractor.py              # one-shot baseline
    │   ├── extractor_zeroshot.py     # zero-shot baseline
    │   └── evaluator_zeroshot.py     # calls evaluator.py with zero-shot's paths
    │
    ├── Phi-3/
    │   ├── finetune.py                    # QLoRA fine-tuning
    │   ├── generate_predictions.py        # inference over the 100-sample test set
    │   └── generate_predictions.ipynb     # Colab-based inference (no local GPU needed)
    │
    └── QA/
        └── validator.py              # schema + distribution checks on the 500-sample dataset
```

## Notes

- **`evaluator.py` must stay directly in `src/`** (not in a subfolder). `bert_evaluator_v3.py`
  and `evaluator_zeroshot.py` both load it via `sys.path.insert(0, "src"); import evaluator`,
  which resolves relative to `src/` itself.
- **`bert_classifier_v3.py` and `bert_predict_v3.py` must stay in the same folder.**
  `bert_predict_v3.py` imports directly from `bert_classifier_v3`.
- Model checkpoint folders (`bert-battlefield-classifier-v3-production/`,
  `lora-battlefield-model/`) are excluded from git via `.gitignore` (large binaries) —
  they exist locally/for submission but are not pushed to GitHub.
- Earlier BERT iterations (v2, v4, v5) and their experiments are documented with results
  in `README.md` §8, but their source code is not included in this repository — only the
  final model (v3) ships as runnable code.
