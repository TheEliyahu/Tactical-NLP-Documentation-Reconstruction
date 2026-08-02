import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

# Project root is two levels up from this file (src/<subpackage>/<file>.py), so
# paths work regardless of the current working directory the script is launched
# from. NOTE: must stay parents[2] as long as this file lives in a subpackage of
# src/ — parent.parent would resolve to src/ itself and every default path below
# would silently point at a non-existent src/data/... location.
ROOT = Path(__file__).resolve().parents[2]

# Must exactly mirror the instruction template used in prepare_data.py during
# training. Previously this script fell back to the raw, un-instructed
# transcript at inference time (see bug notes below), which is why the model
# had no idea what schema to produce.
INSTRUCTION_TEMPLATE = (
    "You are a military combat medic AI. Extract the patient data from the battlefield transcript into a strict JSON schema. "
    "CRITICAL: If a detail is missing or masked by noise, output 'unknown'. ZERO HALLUCINATIONS.\n\n"
    "Transcript:\n{transcript}"
)


def parse_json_from_output(text):
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        return json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return {}


def build_inference_prompt(sample):
    """
    Reproduce the exact training-time prompt format from prepare_data.py:
        "<s>[INST] {instruction} [/INST]\n{target_output}</s>"
    but stop right after "[/INST]\n" so the model generates the JSON itself.

    test_dataset.jsonl entries are raw dicts with keys
    metadata/ground_truth/transcript/target_output (see prepare_test_set.py) —
    they do NOT have "text" or "label" keys. The previous version of this
    function looked for sample.get("text") or sample.get("transcript") and
    appended a generic "Output in JSON format:" suffix that never matched
    training, and separately pulled ground truth from sample.get("label", {})
    which doesn't exist in this file — both silently defaulted to empty/wrong
    values instead of raising an error, which is how the bug went unnoticed.
    """
    transcript = sample.get("transcript", "")
    instruction = INSTRUCTION_TEMPLATE.format(transcript=transcript)
    return f"<s>[INST] {instruction} [/INST]\n"


def generate_predictions(base_model_path, adapter_path, test_data_path, output_path):
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="cpu",
        torch_dtype=torch.float32,
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    with open(test_data_path, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f]

    results = []

    print(f"Generating predictions for {len(test_data)} samples...")
    for sample in tqdm(test_data):
        if not sample.get("transcript"):
            print(f"Skipping sample, no transcript found. Keys: {list(sample.keys())}")
            continue

        prompt = build_inference_prompt(sample)
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=300)

        prediction_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Only the newly generated continuation should be parsed as JSON —
        # decoding the full sequence (prompt + completion) and searching for
        # the first "{...}" is fine here since the prompt itself contains no
        # braces, but we slice off the prompt explicitly to be safe.
        generated_only = prediction_text[len(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)):]
        prediction_json = parse_json_from_output(generated_only or prediction_text)

        results.append({
            "ground_truth": sample.get("ground_truth", {}),
            "target_output": prediction_json,
            "metadata": {"example_id": sample.get("metadata", {}).get("example_id", "")},
        })

    if Path(output_path).parent != Path("."):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    generate_predictions(
        base_model_path="microsoft/phi-3-mini-4k-instruct",
        adapter_path=str(ROOT / "lora-battlefield-model"),
        test_data_path=str(ROOT / "data" / "test_dataset.jsonl"),
        output_path=str(ROOT / "data" / "evaluated_dataset_finetuned.json"),
    )