"""
Runs the final v3 BERT model over the 100-sample held-out test set and writes
predictions in the {ground_truth, target_output, metadata} shape that
evaluator.py expects.

Must stay in the same folder as bert_classifier_v3.py — the import below is a
plain same-directory import.
"""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from bert_classifier_v3 import MultiHeadExtractor, predict

# Project root is two levels up from this file (src/bert_v3/<file>.py).
ROOT = Path(__file__).resolve().parents[2]

# The checkpoint directory that actually ships with the repo. Keep this in sync
# with train_production()'s output_dir in bert_classifier_v3.py.
MODEL_DIR = ROOT / "bert-battlefield-classifier-v3-production"
TEST_PATH = ROOT / "data" / "test_dataset.jsonl"
RESULT_PATH = ROOT / "data" / "evaluated_dataset_bert_v3.json"

device = "cuda" if torch.cuda.is_available() else "cpu"

label_vocab = json.load(open(MODEL_DIR / "label_vocab.json", encoding="utf-8"))
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

model = MultiHeadExtractor(str(MODEL_DIR), label_vocab, freeze_layers=0).to(device)
model.heads.load_state_dict(torch.load(MODEL_DIR / "heads.pt", map_location=device))
model.eval()

with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_data = [json.loads(line) for line in f if line.strip()]

results = []
for sample in test_data:
    pred = predict(sample["transcript"], model, tokenizer, label_vocab, device=device)
    results.append({
        "ground_truth": sample.get("ground_truth", {}),
        "target_output": pred,
        "metadata": {
            "example_id": sample.get("metadata", {}).get("example_id", ""),
            "noise_level": sample.get("metadata", {}).get("noise_level", ""),
        },
    })

RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(RESULT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"Saved {len(results)} predictions to {RESULT_PATH}")
