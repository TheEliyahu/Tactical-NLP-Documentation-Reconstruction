import os
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# Project root is two levels up from this file (src/<subpackage>/<file>.py), so
# paths work regardless of the current working directory the script is launched
# from. NOTE: must stay parents[2] as long as this file lives in a subpackage of
# src/ — parent.parent would resolve to src/ itself and every default path below
# would silently point at a non-existent src/data/... location.
ROOT = Path(__file__).resolve().parents[2]


def main():
    # --- 1. Settings ---
    MODEL_NAME = "microsoft/phi-3-mini-4k-instruct"
    # IMPORTANT: train_dataset.jsonl must be regenerated from
    # data/train_split_raw.json (the 80% train-only split) via prepare_data.py
    # AFTER running prepare_test_set.py — otherwise this retrains on data that
    # includes the held-out test set (see prepare_data.py / prepare_test_set.py
    # for the leakage fix).
    DATASET_PATH = str(ROOT / "data" / "train_dataset.jsonl")
    OUTPUT_DIR = str(ROOT / "lora-battlefield-model")

    # bitsandbytes 4-bit quantization requires a CUDA GPU — there is no
    # functional CPU fallback for load_in_4bit. Without a local NVIDIA GPU the
    # option is to run this same script on a GPU runtime (e.g. Colab); no
    # fine-tuning notebook ships with this repository. The notebook that is
    # here, generate_predictions_colab.ipynb, does inference on an
    # already-trained adapter, not training.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. bitsandbytes 4-bit quantization (load_in_4bit=True) "
            "requires an NVIDIA GPU and cannot run on CPU. Run this script on a machine "
            "or hosted runtime that has a CUDA GPU."
        )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    # --- 2. Load model (to GPU with 4-bit quantization) ---
    print("Loading model on GPU (4-bit quantization)...")

    # Quantization config (requires bitsandbytes installed)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, 
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto", # Automatically detects and uses the GPU
        torch_dtype=torch.float16 
    )
    model.config.use_cache = False 
    model.config.torch_dtype = torch.float16 

    # --- 3. Prepare for LoRA ---
    print("Preparing model for k-bit training and applying LoRA adapters...")
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=8, 
        lora_alpha=16, 
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    model = get_peft_model(model, peft_config)

    # --- 4. Training configuration ---
    print("Configuring training parameters...")
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2, # Can be increased if there's enough VRAM
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        max_steps=100,
        # fp16=True previously crashed with a GradScaler error in practice, so
        # the checkpoint currently in lora-battlefield-model/ was trained with
        # fp16=False. Kept consistent so a rerun reproduces that setup instead
        # of hitting the same crash.
        fp16=False,
        bf16=False, # Left off in case the GPU doesn't support BFloat16 (e.g. older cards)
        report_to="none",
        dataset_text_field="text",
        max_length=1024 # Can be increased if there's enough VRAM
    )

    # --- 5. Load dataset ---
    print(f"Loading dataset from {DATASET_PATH}...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    # --- 6. Trainer ---
    print("Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model, 
        train_dataset=dataset,
        processing_class=tokenizer, 
        args=sft_config             
    )

    # --- 7. Run and save ---
    print("Starting Training on GPU...")
    trainer.train()

    print(f"Saving Model to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Fine-Tuning Complete!")

if __name__ == "__main__":
    main()