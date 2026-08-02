"""Scores the Phi-3 QLoRA fine-tuned predictions with the shared evaluator (README §6)."""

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
        input_path=ROOT / "data" / "evaluated_dataset_finetuned.json",
        output_path=ROOT / "data" / "final_scored_dataset_finetuned.json",
        matrix_dir=ROOT / "reports" / "confusion_matrices" / "finetuned",
        label_prefix="Phi-3 Fine-Tuned (QLoRA)",
    )
