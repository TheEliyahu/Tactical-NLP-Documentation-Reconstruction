import sys
sys.path.insert(0, "src")
import evaluator
evaluator.evaluate_pipeline(
    input_path="data/evaluated_dataset_bert_v3.json",
    output_path="data/final_scored_dataset_bert_v3.json",
    matrix_dir="reports/confusion_matrices/bert_v3",
    label_prefix="BERT v3 (O2 regression, epoch 28)"
)