"""
Renders reports/model_comparison.png — the results figure embedded in README §6.

The numbers are NOT hard-coded: each model's summary metrics come from
evaluator.evaluate_pipeline() run over that model's committed prediction file,
so the figure cannot drift out of sync with the data or with the §6 table.

Three separate panels rather than one combined chart: accuracy, macro F1 and
hallucination count are on three different scales, and plotting them against a
shared or secondary axis would imply a comparability that doesn't exist.
"""

import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# This file sits directly in src/, so the project root is one level up.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluator

# (display name, evaluated_dataset_*.json stem)
MODELS = [
    ("GPT-4 zero-shot", "baseline_zeroshot"),
    ("GPT-4 one-shot", "baseline"),
    ("Phi-3 fine-tuned (QLoRA)", "finetuned"),
    ("AlephBERT Multi-Head", "bert_v3"),
]

# The final model is the point of the figure, so it carries the accent hue and
# every other model recedes to the de-emphasis gray. The accent follows the
# *entity* in all three panels — it does not move to whichever bar happens to
# win a given panel (Phi-3 wins the hallucination panel and still stays gray).
ACCENT = "#2a78d6"
MUTED = "#898781"
EMPHASIZED = "AlephBERT Multi-Head"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"

PANELS = [
    ("Exact-match accuracy", "mean_accuracy", lambda v: v * 100, "{:.2f}%", "higher is better"),
    ("Macro F1", "macro_f1", lambda v: v, "{:.3f}", "higher is better"),
    ("Hallucinations", "hallucinations", lambda v: v, "{:.0f}", "lower is better"),
]


def collect_metrics():
    """Run the shared evaluator over each model's predictions and return its
    summary dict. Matrices/scored output go to a throwaway directory so this
    never overwrites the committed artifacts in reports/ or data/."""
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, stem in MODELS:
            summary = evaluator.evaluate_pipeline(
                input_path=ROOT / "data" / f"evaluated_dataset_{stem}.json",
                output_path=Path(tmp) / f"scored_{stem}.json",
                matrix_dir=Path(tmp) / f"cm_{stem}",
                label_prefix=name,
            )
            if summary is None:
                raise SystemExit(f"Missing predictions for {name} (data/evaluated_dataset_{stem}.json)")
            results[name] = summary
    return results


def bar(ax, y, width, height, color):
    """Horizontal bar anchored at x=0.

    Deliberately a plain rectangle rather than a rounded-end patch: the three
    panels have very different x ranges (0-100, 0-1, 0-40) and FancyBboxPatch
    measures its corner radius in data units, so a radius that looks right on
    the accuracy panel overflows the axis and covers the tick labels on the
    F1 panel. Equal visual rounding across panels would need display-space
    drawing; a square end costs nothing here.
    """
    ax.barh(y, width, height=height, color=color, linewidth=0, zorder=2)


def main():
    results = collect_metrics()

    # One shared row order across all panels, best accuracy at the top.
    order = sorted(MODELS, key=lambda m: results[m[0]]["mean_accuracy"], reverse=True)
    names = [n for n, _ in order]
    y_pos = list(range(len(names)))[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    fig.patch.set_facecolor(SURFACE)

    for ax, (title, key, scale, fmt, direction) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        values = [scale(results[n][key]) for n in names]
        vmax = max(values)

        for y, name, v in zip(y_pos, names, values):
            bar(ax, y, v, 0.5, ACCENT if name == EMPHASIZED else MUTED)
            ax.text(v + vmax * 0.035, y, fmt.format(v), va="center", ha="left",
                    fontsize=10.5, color=INK,
                    fontweight="bold" if name == EMPHASIZED else "normal")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=10, color=INK)
        for lbl, name in zip(ax.get_yticklabels(), names):
            if name == EMPHASIZED:
                lbl.set_fontweight("bold")
                lbl.set_color(INK)

        ax.set_xlim(0, vmax * 1.28)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_title(title, fontsize=11.5, color=INK, fontweight="bold",
                     pad=14, loc="left")
        ax.text(0, 1.02, direction, transform=ax.transAxes, fontsize=9,
                color=INK_SECONDARY, va="bottom", ha="left")

        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.grid(False)
        ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=9, length=0)
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)

    n = next(iter(results.values()))["n_samples"]
    fig.suptitle(
        "Form 101 extraction — all four approaches on the same "
        f"{n} held-out test samples",
        fontsize=13, color=INK, fontweight="bold", x=0.012, ha="left", y=1.06,
    )
    fig.text(0.012, 0.985,
             "Scored by src/evaluator.py; identical field list and matching logic for every model.",
             fontsize=9.5, color=INK_SECONDARY, ha="left")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = ROOT / "reports" / "model_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
