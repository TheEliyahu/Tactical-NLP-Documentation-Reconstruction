import sys
sys.path.insert(0, "src")
import evaluator
evaluator.evaluate_pipeline(
    input_path="data/evaluated_dataset_baseline_zeroshot.json",
    output_path="data/final_scored_dataset_baseline_zeroshot.json",
    matrix_dir="reports/confusion_matrices/baseline_zeroshot",
    label_prefix="GPT-4 Baseline (zero-shot)"
)