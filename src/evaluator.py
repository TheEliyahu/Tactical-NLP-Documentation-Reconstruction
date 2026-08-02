import json
import os
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

# Project root is the parent of this file's directory (src/), so paths work
# regardless of the current working directory the script is launched from.
ROOT = Path(__file__).resolve().parent.parent


def _build_confusion_matrix(y_true, y_pred, labels):
    """Minimal drop-in replacement for sklearn.metrics.confusion_matrix,
    so this script has one less external dependency."""
    idx = {lbl: i for i, lbl in enumerate(labels)}
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        cm[idx[t]][idx[p]] += 1
    return cm


def _plot_matrix(cm, labels_x, labels_y, title, save_path):
    """Minimal drop-in replacement for sklearn's ConfusionMatrixDisplay."""
    n_x, n_y = len(labels_x), len(labels_y)
    figsize = (max(5, n_x * 1.2), max(4.5, n_y * 1.1))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    ax.set_xticks(range(n_x))
    ax.set_xticklabels(labels_x, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(n_y))
    ax.set_yticklabels(labels_y, fontsize=9)
    max_val = max((max(row) for row in cm), default=0)
    for i in range(n_y):
        for j in range(n_x):
            val = cm[i][j]
            color = "white" if max_val and val > max_val / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9, fontweight='bold')
    plt.colorbar(im, ax=ax)
    ax.set_title(title, fontsize=12, pad=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

FIELDS_TO_EVALUATE = [
    "patient_gender", "mechanism_of_injury", "anatomical_site",
    "evacuation_priority", "vital_circulation_status", "vital_respiratory_status",
    "vital_oxygen_saturation", "vital_avpu_scale", "condition_airway_injury",
    "condition_breathing_injury", "condition_shock",
    "treatment_exposure_and_warming_applied", "treatment_splint_applied",
    "treatment_spine_immobilization_applied", "treatment_CAT_applied",
    "treatment_CAT_time", "treatment_hemostatic_dressing_applied",
    "treatment_medications_given", "treatment_procedures_performed",
    "information_reliability"
]
ARRAY_FIELDS = {"treatment_medications_given", "treatment_procedures_performed"}


def evaluate_pipeline(
    input_path=None,
    output_path=None,
    matrix_dir=None,
    label_prefix="",
):
    """
    Evaluate a scored dataset (list of samples with ground_truth/target_output).

    matrix_dir: where to save confusion matrix PNGs. Always pass a distinct
        per-run subfolder of reports/confusion_matrices so runs don't overwrite
        each other's PNGs.

    In normal use you don't call this with defaults — each model has a thin
    runner that passes its own paths explicitly:
        src/gpt4/evaluator_baseline.py     (GPT-4 one-shot)
        src/gpt4/evaluator_zeroshot.py     (GPT-4 zero-shot)
        src/phi3/evaluator_finetuned.py    (Phi-3 QLoRA)
        src/bert_v3/bert_evaluator_v3.py   (BERT v3, final)
    The defaults below just mirror the Phi-3 run so the module stays runnable
    on its own.

    label_prefix: prepended to console report + matrix titles, so it's clear
        which run (e.g. "Baseline" vs "Fine-Tuned") the numbers belong to.
    """
    input_path = str(input_path) if input_path else str(ROOT / "data" / "evaluated_dataset_finetuned.json")
    output_path = str(output_path) if output_path else str(ROOT / "data" / "final_scored_dataset_finetuned.json")
    matrix_dir = str(matrix_dir) if matrix_dir else str(ROOT / "reports" / "confusion_matrices" / "finetuned")

    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    label = f"[{label_prefix}] " if label_prefix else ""
    print(f"{label}Starting deep evaluation on {len(dataset)} samples...\n")

    # Guard against the failure mode that produced this project's original
    # bogus 97.90% (README §7). Matching is done on gt.get(key, "unknown") vs
    # pred.get(key, "unknown"), so a sample whose ground_truth is empty or
    # missing scores a PERFECT 100% on every field — "unknown" == "unknown" —
    # and silently inflates the run. The corrupted file that caused the
    # incident looked exactly like this. It stayed possible after that fix, so
    # it is checked for explicitly here rather than left to be rediscovered.
    n_empty_gt = sum(1 for s in dataset if not s.get("ground_truth"))
    if n_empty_gt:
        print("!" * 75)
        print(f"{label}WARNING: {n_empty_gt}/{len(dataset)} samples have an empty or missing")
        print("  'ground_truth'. Those samples score 100% on every field by default-matching")
        print("  ('unknown' == 'unknown') and will inflate every metric below.")
        print("  This is the exact defect behind the invalid 97.90% in README section 7.")
        print("  Fix the input file before trusting these numbers.")
        print("!" * 75 + "\n")
    field_metrics = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0, "ExactMatch": 0})
    total_hallucinations = 0

    fields_to_evaluate = FIELDS_TO_EVALUATE
    array_fields = ARRAY_FIELDS

    # Per-field true/pred arrays, collected for the confusion matrices.
    per_field_data = defaultdict(lambda: {"true": [], "pred": []})

    # Global (all-fields) outcome matrix — GT state (Known / Unknown) x
    # Predicted outcome (Correct Match / Wrong Value / Predicted Unknown).
    # Replaces the previous "global_json_confusion_matrix.png" which
    # miscategorized every cell as GT=Unknown regardless of the real value.
    global_counts = defaultdict(int)

    for sample in dataset:
        gt = sample.get("ground_truth", {})
        pred = sample.get("target_output", {})

        for key in fields_to_evaluate:
            gt_val = gt.get(key, "unknown")
            pred_val = pred.get(key, "unknown")

            # ----------------------------------------------------
            # Layer 1: array-type fields (set-based evaluation)
            # ----------------------------------------------------
            if key in array_fields:
                gt_list = gt_val if isinstance(gt_val, list) else [gt_val]
                pred_list = pred_val if isinstance(pred_val, list) else [pred_val]

                gt_set = set([str(x).lower().strip() for x in gt_list])
                pred_set = set([str(x).lower().strip() for x in pred_list])

                if gt_set == pred_set:
                    field_metrics[key]["ExactMatch"] += 1

                tp = len(gt_set.intersection(pred_set))
                fp = len(pred_set - gt_set)
                fn = len(gt_set - pred_set)

                field_metrics[key]["TP"] += tp
                field_metrics[key]["FP"] += fp
                field_metrics[key]["FN"] += fn

                if "unknown" in gt_set and pred_set != {"unknown"}:
                    total_hallucinations += 1

                gt_is_unknown = gt_set == {"unknown"} or gt_set == set()
                pred_is_unknown = pred_set == {"unknown"} or pred_set == set()
                row = "Unknown" if gt_is_unknown else "Known Value"
                if gt_set == pred_set:
                    col = "Correct Match"
                elif pred_is_unknown:
                    col = "Predicted Unknown"
                else:
                    col = "Wrong Value"
                global_counts[(row, col)] += 1

                # Array values are joined into a sorted string for categorical
                # comparison in the confusion matrix.
                per_field_data[key]["true"].append(", ".join(sorted(list(gt_set))))
                per_field_data[key]["pred"].append(", ".join(sorted(list(pred_set))))

            # ----------------------------------------------------
            # Layer 2: plain string fields (strict exact match)
            # ----------------------------------------------------
            else:
                str_gt = str(gt_val).lower().strip()
                str_pred = str(pred_val).lower().strip()

                if str_gt == str_pred:
                    field_metrics[key]["ExactMatch"] += 1
                    field_metrics[key]["TP"] += 1
                else:
                    field_metrics[key]["FP"] += 1
                    field_metrics[key]["FN"] += 1

                if str_gt == "unknown" and str_pred != "unknown":
                    total_hallucinations += 1

                row = "Unknown" if str_gt == "unknown" else "Known Value"
                if str_gt == str_pred:
                    col = "Correct Match"
                elif str_pred == "unknown":
                    col = "Predicted Unknown"
                else:
                    col = "Wrong Value"
                global_counts[(row, col)] += 1

                per_field_data[key]["true"].append(str_gt)
                per_field_data[key]["pred"].append(str_pred)

    # ----------------------------------------------------
    # Per-field confusion matrices
    # ----------------------------------------------------
    os.makedirs(matrix_dir, exist_ok=True)
    print(f"{label}Generating individual confusion matrices for fields...")

    for field in fields_to_evaluate:
        y_t = per_field_data[field]["true"]
        y_p = per_field_data[field]["pred"]

        # Collect all unique labels that actually appeared for this field.
        unique_labels = sorted(list(set(y_t + y_p)))

        # Skip fields with only one value, or ones too open-ended (e.g. many
        # distinct times) to plot as a readable matrix.
        if len(unique_labels) <= 1:
            continue
        if len(unique_labels) > 15:
            print(f"   Skipping matrix for '{field}': too many unique values ({len(unique_labels)}) to plot clearly.")
            continue

        cm = _build_confusion_matrix(y_t, y_p, unique_labels)
        _plot_matrix(
            cm, unique_labels, unique_labels,
            f"{label}Confusion Matrix: {field}",
            f"{matrix_dir}/{field}_confusion_matrix.png",
        )

    print(f"{label}All available field matrices saved to '{matrix_dir}/'.\n")

    # ----------------------------------------------------
    # Global outcome matrix (2 GT states x 3 predicted outcomes), aggregated
    # across all fields and all samples. Fixes the previous
    # "global_json_confusion_matrix.png", which incorrectly bucketed every
    # single cell under GT=Unknown regardless of the field's real value.
    # ----------------------------------------------------
    gt_rows = ["Known Value", "Unknown"]
    pred_cols = ["Correct Match", "Wrong Value", "Predicted Unknown"]
    global_matrix = [[global_counts[(r, c)] for c in pred_cols] for r in gt_rows]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(global_matrix, cmap=plt.cm.Blues)
    ax.set_xticks(range(len(pred_cols)))
    ax.set_xticklabels(pred_cols, rotation=20, ha='right')
    ax.set_yticks(range(len(gt_rows)))
    ax.set_yticklabels(gt_rows)
    max_val = max((max(r) for r in global_matrix), default=0)
    for i in range(len(gt_rows)):
        for j in range(len(pred_cols)):
            val = global_matrix[i][j]
            color = "white" if max_val and val > max_val / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax)
    ax.set_ylabel("Actual State (Ground Truth)")
    ax.set_xlabel("Predicted State")
    ax.set_title(f"{label}Global JSON Extraction Outcome Matrix (All Fields)", fontsize=12, pad=12, fontweight='bold')
    plt.tight_layout()
    global_matrix_name = "global_json_confusion_matrix.png"
    plt.savefig(f"{matrix_dir}/{global_matrix_name}", dpi=300)
    plt.close()
    print(f"{label}Global outcome matrix saved to '{matrix_dir}/{global_matrix_name}'.\n")

    # ----------------------------------------------------
    # Per-sample scores, written into metadata.scores.* on each sample of the
    # output file. Computed per sample rather than copy-pasted between the
    # baseline and fine-tuned runs, which is what an earlier version did.
    # ----------------------------------------------------
    for sample in dataset:
        gt = sample.get("ground_truth", {})
        pred = sample.get("target_output", {})
        correct = 0
        tp_s = fp_s = fn_s = 0
        for key in fields_to_evaluate:
            gt_val = gt.get(key, "unknown")
            pred_val = pred.get(key, "unknown")
            if key in array_fields:
                gt_list = gt_val if isinstance(gt_val, list) else [gt_val]
                pred_list = pred_val if isinstance(pred_val, list) else [pred_val]
                gt_set = set(str(x).lower().strip() for x in gt_list)
                pred_set = set(str(x).lower().strip() for x in pred_list)
                if gt_set == pred_set:
                    correct += 1
                tp_s += len(gt_set & pred_set)
                fp_s += len(pred_set - gt_set)
                fn_s += len(gt_set - pred_set)
            else:
                sg, sp = str(gt_val).lower().strip(), str(pred_val).lower().strip()
                if sg == sp:
                    correct += 1
                    tp_s += 1
                else:
                    fp_s += 1
                    fn_s += 1
        sample_acc = correct / len(fields_to_evaluate)
        sample_prec = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0
        sample_rec = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0
        sample_f1 = 2 * sample_prec * sample_rec / (sample_prec + sample_rec) if (sample_prec + sample_rec) > 0 else 0
        sample.setdefault("metadata", {})["scores"] = {
            "accuracy": round(sample_acc, 4),
            "f1_score": round(sample_f1, 4),
            "precision": round(sample_prec, 4),
            "recall": round(sample_rec, 4),
        }

    if os.path.dirname(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    # Print detailed per-field evaluation report
    print("="*75)
    print(f"{label}{'Field Name':<40} | {'Exact Match':<12} | {'F1 Score'}")
    print("="*75)

    overall_f1_sum = 0
    overall_acc_sum = 0

    for field in fields_to_evaluate:
        m = field_metrics[field]
        acc = m["ExactMatch"] / len(dataset) if len(dataset) > 0 else 0
        precision = m["TP"] / (m["TP"] + m["FP"]) if (m["TP"] + m["FP"]) > 0 else 0
        recall = m["TP"] / (m["TP"] + m["FN"]) if (m["TP"] + m["FN"]) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        overall_acc_sum += acc
        overall_f1_sum += f1

        print(f"{field:<40} | {acc*100:>10.1f}% | {f1:.4f}")

    print("="*75)
    avg_acc = overall_acc_sum / len(fields_to_evaluate)
    avg_f1 = overall_f1_sum / len(fields_to_evaluate)

    print(f"{label}OVERALL PERFORMANCE METRICS:")
    print(f"   Mean Exact Match Accuracy: {avg_acc*100:.2f}%")
    print(f"   Macro F1 Score:            {avg_f1:.4f}")
    print(f"   Total System Hallucinations: {total_hallucinations}")
    print("="*75)

    return {
        "n_samples": len(dataset),
        "mean_accuracy": avg_acc,
        "macro_f1": avg_f1,
        "hallucinations": total_hallucinations,
        # Non-zero means the numbers above are inflated — see the warning block
        # at the top of this function.
        "n_empty_ground_truth": n_empty_gt,
    }

if __name__ == "__main__":
    evaluate_pipeline()