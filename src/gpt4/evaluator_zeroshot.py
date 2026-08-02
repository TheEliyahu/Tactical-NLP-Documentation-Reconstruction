"""Scores the GPT-4 zero-shot baseline predictions with the shared evaluator (README §6)."""

import sys
from pathlib import Path

# Project root is two levels up (src/<subpackage>/<file>.py). evaluator.py lives
# directly in src/, so src/ is what has to go on sys.path — anchored to this
# file rather than to the current working directory.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import evaluator

if __name__ == "__main__":
    evaluator.evaluate_pipeline(
        input_path=ROOT / "data" / "evaluated_dataset_baseline_zeroshot.json",
        output_path=ROOT / "data" / "final_scored_dataset_baseline_zeroshot.json",
        matrix_dir=ROOT / "reports" / "confusion_matrices" / "baseline_zeroshot",
        label_prefix="GPT-4 Baseline (zero-shot)",
    )
