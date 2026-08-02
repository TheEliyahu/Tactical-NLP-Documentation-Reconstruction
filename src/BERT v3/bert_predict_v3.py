import json
import torch
from transformers import AutoTokenizer

from bert_classifie_v3 import MultiHeadExtractor, predict

OUTPUT_DIR = "./bert-battlefield-classifier-v3-production"
TEST_PATH = "data/test_dataset.jsonl"
RESULT_PATH = "data/evaluated_dataset_bert_v3_450_full.json"

device = "cuda" if torch.cuda.is_available() else "cpu"

label_vocab = json.load(open(f"{OUTPUT_DIR}/label_vocab.json", encoding="utf-8"))
tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)

model = MultiHeadExtractor(OUTPUT_DIR, label_vocab, freeze_layers=0).to(device)
model.heads.load_state_dict(torch.load(f"{OUTPUT_DIR}/heads.pt", map_location=device))
model.eval()

with open(TEST_PATH, "r", encoding="utf-8") as f:
    test_data = [json.loads(line) for line in f]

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

with open(RESULT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"Saved {len(results)} predictions to {RESULT_PATH}")
