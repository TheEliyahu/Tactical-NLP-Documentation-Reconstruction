import json
import random
import os
from pathlib import Path

# Project root is the parent of this file's directory (src/), so paths work
# regardless of the current working directory the script is launched from.
ROOT = Path(__file__).resolve().parent.parent


def prepare_test_set():
    source_file = ROOT / "data" / "battlefield_dataset.json"
    if not source_file.exists():
        print(f"Error: {source_file} not found. Ensure the file is in the project root.")
        return

    (ROOT / "data").mkdir(exist_ok=True)

    with open(source_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Shuffle the data
    random.seed(42)
    random.shuffle(data)

    # Split (20% test, 80% train)
    split_idx = int(len(data) * 0.8)
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    # Save the test set file into data/
    with open(ROOT / 'data' / 'test_dataset.jsonl', 'w', encoding='utf-8') as f:
        for entry in test_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    # Save the train-only split — this is the source file prepare_data.py
    # must work from. Saving the full 500 samples (instead of only the 80%)
    # was the cause of the leakage bug we found: all 100 test examples also
    # appeared in training.
    with open(ROOT / 'data' / 'train_split_raw.json', 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)

    print(f"Success: {len(train_data)} train / {len(test_data)} test samples split with ZERO overlap (seed=42).")
    print(f"   Train split (raw)  -> data/train_split_raw.json")
    print(f"   Test split (jsonl) -> data/test_dataset.jsonl")
    print(f"   Next step: run prepare_data.py — it now reads from train_split_raw.json by default.")

if __name__ == "__main__":
    prepare_test_set()