"""
v3:

vital_oxygen_saturation moves from a 24-way classification head to a
single-output REGRESSION head (MSE loss), per the same "jointly estimate a
regression variable and classification variables" pattern taught in the course
lecture slides (1101_MLConcepts.pptx, course material — not part of this
repository): "house price (regression) and type of sale (classification)".

Why: measured field accuracy was 87% (GPT-4 one-shot) / 70% (Phi-3) but only
9-18% across every BERT classification-head variant tried so far -- and this
gap held regardless of training epochs or data size, exactly like
treatment_CAT_time. Verified directly against train_split_raw.json /
test_dataset.jsonl: this field is a plain integer 75-100, "unknown" NEVER
appears (0/400 train, 0/100 test) -- so classification was throwing away the
fact that 96 is a small error and 100 is a big one when the true value is 95;
every wrong class was penalized identically. Regression preserves that
ordering.

Value is min-max normalized to roughly [0, 1] (using the known 75-100 range
from generator.py) before MSE, purely so this loss term sits on a comparable
scale to the cross-entropy terms in the summed multi-task loss -- otherwise
raw MSE on 75-100 values (up to 625) would dwarf every other head's
contribution to the gradient.

Everything else (CAT_time hour/minute split, validation/early stopping,
class-weighted cross-entropy for the remaining categorical fields, output
format, train_production) is unchanged from v2.
"""

import json
import copy
import random
import torch
import torch.nn as nn
from collections import defaultdict
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

# Project root is two levels up from this file (src/bert_v3/<file>.py), so paths
# work regardless of the current working directory the script is launched from.
ROOT = Path(__file__).resolve().parents[2]

BACKBONE = "onlplab/alephbert-base"

# The 400-sample train-only split produced by prepare_test_set.py — this is the
# split the final v3 model reported in README §8 was trained on. (The +50-sample
# data-scaling experiment used a separate 450-sample file that is not shipped in
# this repo; see README §8's "v3 + 50 extra samples" row, a null result.)
TRAIN_PATH = ROOT / "data" / "train_split_raw.json"

# Discovery/early-stopping runs write here; train_production() writes to the
# directory that actually ships with the repo. Both are listed in .gitignore.
OUTPUT_DIR = ROOT / "bert-battlefield-classifier"
PRODUCTION_DIR = ROOT / "bert-battlefield-classifier-v3-production"

CATEGORICAL_FIELDS = [
    "patient_gender", "mechanism_of_injury", "anatomical_site", "evacuation_priority",
    "vital_circulation_status", "vital_respiratory_status", "vital_avpu_scale",
    "condition_airway_injury", "condition_breathing_injury", "condition_shock",
    "treatment_exposure_and_warming_applied", "treatment_splint_applied",
    "treatment_spine_immobilization_applied", "treatment_CAT_applied",
    "treatment_hemostatic_dressing_applied", "information_reliability",
    # NOTE: vital_oxygen_saturation removed from here -- now a regression head.
    # NOTE: treatment_CAT_time removed from here -- hour/minute heads below.
]
MULTILABEL_FIELDS = ["treatment_medications_given", "treatment_procedures_performed"]

TIME_FIELD = "treatment_CAT_time"
HOUR_FIELD = "treatment_CAT_hour"
MINUTE_FIELD = "treatment_CAT_minute"
HOUR_VALUES = [f"{h:02d}" for h in range(24)] + ["unknown"]
MINUTE_VALUES = [f"{m:02d}" for m in range(60)] + ["unknown"]

# --- Regression field ---
REGRESSION_FIELD = "vital_oxygen_saturation"
# Envelope of the two ranges generator.py samples from: randint(75, 92) when
# respiratory status is abnormal, randint(95, 100) when it is normal. Nothing is
# ever generated in 93-94, but the head is a plain scalar regression so the gap
# costs nothing — only the outer bounds matter for the normalization.
REGRESSION_RANGE = (75, 100)

ALL_HEAD_FIELDS = CATEGORICAL_FIELDS + [HOUR_FIELD, MINUTE_FIELD]  # cross-entropy heads
CLASS_WEIGHT_CAP = 5.0
EARLY_STOPPING_PATIENCE = 3
VAL_FRACTION = 0.10
SPLIT_SEED = 42


def split_time(value):
    if not value or value == "unknown":
        return "unknown", "unknown"
    try:
        h, m = value.split(":")
        return f"{int(h):02d}", f"{int(m):02d}"
    except (ValueError, AttributeError):
        return "unknown", "unknown"


def join_time(hour, minute):
    if hour == "unknown" or minute == "unknown":
        return "unknown"
    return f"{hour}:{minute}"


def normalize_o2(value):
    """int/str -> (normalized_float in ~[0,1], is_valid). Invalid/unknown -> (0.0, False)."""
    lo, hi = REGRESSION_RANGE
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0, False
    return (v - lo) / (hi - lo), True


def denormalize_o2(norm_value):
    """normalized_float -> int string, clamped to the valid range."""
    lo, hi = REGRESSION_RANGE
    v = norm_value * (hi - lo) + lo
    v = max(lo, min(hi, round(v)))
    return str(int(v))


def build_label_vocab(dataset_path):
    data = json.load(open(dataset_path, encoding="utf-8"))
    vocab = defaultdict(set)
    for f in CATEGORICAL_FIELDS + MULTILABEL_FIELDS:
        vocab[f].add("unknown")
    for sample in data:
        gt = sample["ground_truth"]
        for f in CATEGORICAL_FIELDS:
            vocab[f].add(str(gt.get(f, "unknown")))
        for f in MULTILABEL_FIELDS:
            for v in gt.get(f, ["unknown"]):
                vocab[f].add(str(v))
    vocab = {f: sorted(v) for f, v in vocab.items()}
    vocab[HOUR_FIELD] = HOUR_VALUES
    vocab[MINUTE_FIELD] = MINUTE_VALUES
    # No vocab needed for REGRESSION_FIELD -- it's a scalar, not a class list.
    # Kept out of `vocab` deliberately so any code that loops over label_vocab
    # for classification purposes doesn't accidentally pick it up.
    return vocab


def compute_class_weights(samples, label_vocab, cap=CLASS_WEIGHT_CAP):
    counts = {f: defaultdict(int) for f in ALL_HEAD_FIELDS}
    for sample in samples:
        gt = sample["ground_truth"]
        for f in CATEGORICAL_FIELDS:
            counts[f][str(gt.get(f, "unknown"))] += 1
        h, m = split_time(gt.get(TIME_FIELD, "unknown"))
        counts[HOUR_FIELD][h] += 1
        counts[MINUTE_FIELD][m] += 1

    weights = {}
    for f in ALL_HEAD_FIELDS:
        vocab = label_vocab[f]
        n = sum(counts[f].values()) or 1
        k = len(vocab)
        w = [min(n / (k * max(counts[f].get(v, 0), 1)), cap) for v in vocab]
        weights[f] = torch.tensor(w, dtype=torch.float32)
    return weights


class BattlefieldDataset(Dataset):
    def __init__(self, samples, tokenizer, label_vocab, max_length=256):
        self.data = samples
        self.tokenizer = tokenizer
        self.label_vocab = label_vocab
        self.max_length = max_length
        self.field2id = {f: {v: i for i, v in enumerate(vs)} for f, vs in label_vocab.items()}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        gt = sample["ground_truth"]
        enc = self.tokenizer(sample["transcript"], truncation=True, padding="max_length",
                              max_length=self.max_length, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}

        for f in CATEGORICAL_FIELDS:
            val = str(gt.get(f, "unknown"))
            item[f"label_{f}"] = torch.tensor(self.field2id[f].get(val, self.field2id[f]["unknown"]))

        hour, minute = split_time(gt.get(TIME_FIELD, "unknown"))
        item[f"label_{HOUR_FIELD}"] = torch.tensor(self.field2id[HOUR_FIELD][hour])
        item[f"label_{MINUTE_FIELD}"] = torch.tensor(self.field2id[MINUTE_FIELD][minute])

        o2_norm, o2_valid = normalize_o2(gt.get(REGRESSION_FIELD, "unknown"))
        item[f"label_{REGRESSION_FIELD}"] = torch.tensor(o2_norm, dtype=torch.float32)
        item[f"label_{REGRESSION_FIELD}_valid"] = torch.tensor(o2_valid, dtype=torch.bool)

        for f in MULTILABEL_FIELDS:
            vec = torch.zeros(len(self.label_vocab[f]))
            for v in gt.get(f, ["unknown"]):
                if str(v) in self.field2id[f]:
                    vec[self.field2id[f][str(v)]] = 1.0
            item[f"label_{f}"] = vec

        return item


class MultiHeadExtractor(nn.Module):
    def __init__(self, backbone_name_or_path, label_vocab, freeze_layers=6):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name_or_path)
        hidden = self.backbone.config.hidden_size

        for i, layer in enumerate(self.backbone.encoder.layer):
            if i < freeze_layers:
                for p in layer.parameters():
                    p.requires_grad = False

        self.heads = nn.ModuleDict()
        for f in ALL_HEAD_FIELDS:
            self.heads[f] = nn.Linear(hidden, len(label_vocab[f]))
        for f in MULTILABEL_FIELDS:
            self.heads[f] = nn.Linear(hidden, len(label_vocab[f]))
        # Regression head: single scalar output, no vocab/softmax involved.
        self.heads[REGRESSION_FIELD] = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        logits = {f: head(cls) for f, head in self.heads.items()}
        return {"logits": logits}


def compute_loss(logits, batch, class_weights=None, device="cpu", o2_loss_weight=1.0):
    loss = 0.0
    for f in ALL_HEAD_FIELDS:
        key = f"label_{f}"
        if key not in batch:
            continue
        w = class_weights[f].to(device) if class_weights else None
        loss = loss + nn.functional.cross_entropy(logits[f], batch[key], weight=w)
    for f in MULTILABEL_FIELDS:
        key = f"label_{f}"
        if key not in batch:
            continue
        loss = loss + nn.functional.binary_cross_entropy_with_logits(logits[f], batch[key])

    # Regression term -- masked so any (currently nonexistent, but defensively
    # handled) "unknown" targets don't corrupt the loss with a meaningless 0.0.
    valid_key = f"label_{REGRESSION_FIELD}_valid"
    if valid_key in batch:
        mask = batch[valid_key]
        if mask.any():
            pred = logits[REGRESSION_FIELD].squeeze(-1)[mask]
            target = batch[f"label_{REGRESSION_FIELD}"][mask]
            loss = loss + o2_loss_weight * nn.functional.mse_loss(pred, target)
    return loss


@torch.no_grad()
def evaluate_macro_accuracy(model, loader, device):
    """Internal metric for model selection / early stopping only (not a
    replacement for evaluator.py). Regression field counted as "correct"
    using the same denormalize-and-round-to-int logic used at inference."""
    model.eval()
    correct = defaultdict(int)
    total = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        logits = out["logits"]
        bsz = batch["input_ids"].size(0)
        total += bsz
        for f in ALL_HEAD_FIELDS:
            pred = logits[f].argmax(dim=-1)
            correct[f] += (pred == batch[f"label_{f}"]).sum().item()
        for f in MULTILABEL_FIELDS:
            probs = torch.sigmoid(logits[f])
            pred_bin = (probs > 0.5).float()
            correct[f] += (pred_bin == batch[f"label_{f}"]).all(dim=-1).sum().item()

        pred_norm = logits[REGRESSION_FIELD].squeeze(-1)
        true_norm = batch[f"label_{REGRESSION_FIELD}"]
        for i in range(bsz):
            if denormalize_o2(pred_norm[i].item()) == denormalize_o2(true_norm[i].item()):
                correct[REGRESSION_FIELD] += 1

    fields = ALL_HEAD_FIELDS + MULTILABEL_FIELDS + [REGRESSION_FIELD]
    per_field_acc = {f: correct[f] / total for f in fields}
    macro_acc = sum(per_field_acc.values()) / len(fields)
    return macro_acc, per_field_acc


def predict(transcript, model, tokenizer, label_vocab, device="cpu", max_length=256):
    model.eval()
    enc = tokenizer(transcript, truncation=True, padding="max_length",
                     max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
    logits = out["logits"]

    result = {}
    for f in CATEGORICAL_FIELDS:
        pred_id = logits[f].argmax(dim=-1).item()
        result[f] = label_vocab[f][pred_id]

    hour = label_vocab[HOUR_FIELD][logits[HOUR_FIELD].argmax(dim=-1).item()]
    minute = label_vocab[MINUTE_FIELD][logits[MINUTE_FIELD].argmax(dim=-1).item()]
    result[TIME_FIELD] = join_time(hour, minute)

    result[REGRESSION_FIELD] = denormalize_o2(logits[REGRESSION_FIELD].item())

    for f in MULTILABEL_FIELDS:
        probs = torch.sigmoid(logits[f])[0]
        result[f] = [label_vocab[f][i] for i, p in enumerate(probs) if p > 0.5] or ["unknown"]
    return result


def train(
    train_path=TRAIN_PATH,
    output_dir=OUTPUT_DIR,
    max_epochs=15,
    batch_size=8,
    lr=2e-5,
    freeze_layers=6,
    use_class_weights=True,
    o2_loss_weight=1.0,
    device=None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    all_samples = json.load(open(train_path, encoding="utf-8"))
    label_vocab = build_label_vocab(train_path)

    rng = random.Random(SPLIT_SEED)
    shuffled = all_samples[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * VAL_FRACTION))
    val_samples, train_samples = shuffled[:n_val], shuffled[n_val:]
    print(f"Train: {len(train_samples)}  Val: {len(val_samples)} (seed={SPLIT_SEED})")

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    train_ds = BattlefieldDataset(train_samples, tokenizer, label_vocab)
    val_ds = BattlefieldDataset(val_samples, tokenizer, label_vocab)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    class_weights = compute_class_weights(train_samples, label_vocab) if use_class_weights else None

    model = MultiHeadExtractor(BACKBONE, label_vocab, freeze_layers=freeze_layers).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    total_steps = max_epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_acc, best_epoch, epochs_without_improvement = -1.0, -1, 0
    best_state = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            loss = compute_loss(out["logits"], batch, class_weights, device, o2_loss_weight)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        val_acc, per_field = evaluate_macro_accuracy(model, val_loader, device)
        print(f"Epoch {epoch}/{max_epochs}  train_loss={running_loss/len(train_loader):.4f}  "
              f"val_macro_acc={val_acc:.4f}  val_o2_acc={per_field[REGRESSION_FIELD]:.4f}")

        if val_acc > best_acc:
            best_acc, best_epoch, epochs_without_improvement = val_acc, epoch, 0
            best_state = {
                "backbone": copy.deepcopy(model.backbone.state_dict()),
                "heads": copy.deepcopy(model.heads.state_dict()),
            }
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch} (best was epoch {best_epoch}, "
                      f"val_macro_acc={best_acc:.4f})")
                break

    print(f"Restoring best checkpoint: epoch {best_epoch}, val_macro_acc={best_acc:.4f}")
    model.backbone.load_state_dict(best_state["backbone"])
    model.heads.load_state_dict(best_state["heads"])

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    torch.save(model.heads.state_dict(), f"{output_dir}/heads.pt")
    json.dump(label_vocab, open(f"{output_dir}/label_vocab.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(
        {"best_epoch": best_epoch, "best_val_macro_acc": best_acc, "per_field_val_acc": per_field},
        open(f"{output_dir}/training_summary.json", "w", encoding="utf-8"), indent=2,
    )
    print(f"Done. Saved to {output_dir}")
    return model, tokenizer, label_vocab


def train_production(
    train_path=TRAIN_PATH,
    output_dir=PRODUCTION_DIR,
    epochs=23,
    batch_size=8,
    lr=2e-5,
    freeze_layers=6,
    use_class_weights=True,
    o2_loss_weight=1.0,
    device=None,
):
    """Same as v2's train_production -- fixed epoch count, no validation
    carve-out, trains on all samples. Use once train() above has told you
    the right epoch count for THIS version (v3's number may differ from
    v2's 23, since the loss landscape changed -- don't assume it's still 23
    without checking)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    all_samples = json.load(open(train_path, encoding="utf-8"))
    label_vocab = build_label_vocab(train_path)
    print(f"Production run: training on all {len(all_samples)} samples for {epochs} epochs "
          f"(no validation split, no early stopping).")

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    train_ds = BattlefieldDataset(all_samples, tokenizer, label_vocab)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    class_weights = compute_class_weights(all_samples, label_vocab) if use_class_weights else None

    model = MultiHeadExtractor(BACKBONE, label_vocab, freeze_layers=freeze_layers).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            loss = compute_loss(out["logits"], batch, class_weights, device, o2_loss_weight)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
        print(f"Epoch {epoch}/{epochs}  train_loss={running_loss/len(train_loader):.4f}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    torch.save(model.heads.state_dict(), f"{output_dir}/heads.pt")
    json.dump(label_vocab, open(f"{output_dir}/label_vocab.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    json.dump(
        {"mode": "production", "epochs": epochs, "n_train_samples": len(all_samples)},
        open(f"{output_dir}/training_summary.json", "w", encoding="utf-8"), indent=2,
    )
    print(f"Done. Saved to {output_dir}")
    return model, tokenizer, label_vocab


if __name__ == "__main__":
        train(max_epochs=100)
