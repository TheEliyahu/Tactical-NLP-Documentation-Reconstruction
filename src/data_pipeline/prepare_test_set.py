"""
Produces the 400/100 train/test split from data/battlefield_dataset.json.

Two properties this script has to guarantee, both of which it previously got
wrong in a way that silently corrupted results (see README §7):

1. The split must contain no overlap, and prepare_data.py must consume the
   *train-only* file — not the full 500-sample dataset.
2. The split must be REPRODUCIBLE. `random.seed(42)` alone does not give you
   that: shuffle is deterministic only for a fixed input *order*, and
   generator.py appends samples in `concurrent.futures.as_completed` order,
   which varies run to run. Re-running this script against the committed
   dataset therefore used to produce a completely different partition — one
   whose test half overlapped the previously-trained-on data by 82%. The fix is
   to sort by example_id before shuffling, so the split is a function of the
   dataset's *content* rather than of the order it happens to sit in on disk.

Because of (2), regenerating the split invalidates every committed prediction
file in data/ — those were all produced against the split currently on disk. The
script therefore refuses to overwrite an existing split unless run with --force.
"""

import argparse
import json
import random
from pathlib import Path

# Project root is two levels up from this file (src/<subpackage>/<file>.py), so
# paths work regardless of the current working directory the script is launched
# from. NOTE: must stay parents[2] as long as this file lives in a subpackage of
# src/ — parent.parent would resolve to src/ itself and every default path below
# would silently point at a non-existent src/data/... location.
ROOT = Path(__file__).resolve().parents[2]

SPLIT_SEED = 42
TRAIN_FRACTION = 0.8


def prepare_test_set(force=False):
    source_file = ROOT / "data" / "battlefield_dataset.json"
    if not source_file.exists():
        print(f"Error: {source_file} not found. Run generator.py first.")
        return

    train_path = ROOT / "data" / "train_split_raw.json"
    test_path = ROOT / "data" / "test_dataset.jsonl"

    if not force and (train_path.exists() or test_path.exists()):
        print("Refusing to overwrite the existing split.")
        print(f"   {train_path.name} / {test_path.name} already exist.")
        print("   Every data/evaluated_dataset_*.json in this repository was produced")
        print("   against that split. Regenerating it makes those prediction files")
        print("   describe a different test set, and any model retrained afterwards")
        print("   will have been trained on samples the old files score as held-out.")
        print("   Re-run with --force only if you intend to redo the whole pipeline.")
        return

    with open(source_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Canonical input order before shuffling — this is what makes the split
    # reproducible regardless of the order generator.py happened to write.
    data.sort(key=lambda s: s["metadata"]["example_id"])

    random.Random(SPLIT_SEED).shuffle(data)

    split_idx = int(len(data) * TRAIN_FRACTION)
    train_data, test_data = data[:split_idx], data[split_idx:]

    train_ids = {s["metadata"]["example_id"] for s in train_data}
    test_ids = {s["metadata"]["example_id"] for s in test_data}
    overlap = train_ids & test_ids
    if overlap:
        raise SystemExit(f"Split produced {len(overlap)} overlapping example_ids — aborting.")

    test_path.parent.mkdir(parents=True, exist_ok=True)
    with open(test_path, "w", encoding="utf-8") as f:
        for entry in test_data:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # The train-only file prepare_data.py must work from. Writing the full 500
    # samples here instead of only the 80% was the original leakage bug: all 100
    # test examples ended up in training.
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)

    print(f"Success: {len(train_data)} train / {len(test_data)} test, zero overlap (seed={SPLIT_SEED}).")
    print(f"   Train split (raw)  -> {train_path.relative_to(ROOT)}")
    print(f"   Test split (jsonl) -> {test_path.relative_to(ROOT)}")
    print("   Next step: run prepare_data.py — it reads train_split_raw.json by default.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing split (invalidates committed predictions)")
    prepare_test_set(force=parser.parse_args().force)
