import json
import os
from pathlib import Path

# Project root is two levels up from this file (src/<subpackage>/<file>.py), so
# paths work regardless of the current working directory the script is launched
# from. NOTE: must stay parents[2] as long as this file lives in a subpackage of
# src/ — parent.parent would resolve to src/ itself and every default path below
# would silently point at a non-existent src/data/... location.
ROOT = Path(__file__).resolve().parents[2]


def prepare_training_data(input_path=None, output_path=None):
    # IMPORTANT: defaults to the 80% TRAIN-ONLY split produced by
    # prepare_test_set.py (data/train_split_raw.json) — NOT the full
    # battlefield_dataset.json. Previously this defaulted to the full
    # 500-sample file, which meant every one of the 100 held-out test
    # examples was also included in training (100% train/test leakage,
    # confirmed by checking that all 100 test transcripts appeared verbatim
    # in train_dataset.jsonl). Always run prepare_test_set.py FIRST.
    input_path = str(input_path) if input_path else str(ROOT / "data" / "train_split_raw.json")
    output_path = str(output_path) if output_path else str(ROOT / "data" / "train_dataset.jsonl")

    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found. Run prepare_test_set.py first to create the train/test split.")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # We will format the data for a Causal Language Model (Instruct format)
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in dataset:
            transcript = sample["transcript"]
            # The Ground Truth is the gold standard we want the model to learn to output
            target_output = json.dumps(sample["ground_truth"], ensure_ascii=False)
            
            # Formulate the strict instruction prompt
            instruction = (
                "You are a military combat medic AI. Extract the patient data from the battlefield transcript into a strict JSON schema. "
                "CRITICAL: If a detail is missing or masked by noise, output 'unknown'. ZERO HALLUCINATIONS.\n\n"
                f"Transcript:\n{transcript}"
            )
            
            # Using the standard Llama/Mistral instruction format: <s>[INST] {prompt} [/INST] {answer}</s>
            formatted_text = f"<s>[INST] {instruction} [/INST]\n{target_output}</s>"
            
            # Write to JSONL
            jsonl_line = {"text": formatted_text}
            f.write(json.dumps(jsonl_line, ensure_ascii=False) + "\n")

    print(f"Data preparation complete!")
    print(f"Generated {len(dataset)} training samples at {output_path}")

if __name__ == "__main__":
    prepare_training_data()