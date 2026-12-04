"""Rebuild Figure 6 from verified Stage B predictions and Stage C arm logs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_downstream_lora import (
    ARMS as B_ARMS, SUBSETS, aggregate, read_json, seed_metrics, verify_predictions,
)

ROOT = Path(__file__).resolve().parents[1]
STEM = "fig6_downstream_and_ablations"
INK = "#1c2731"
BLUE = "#215c8a"
TEAL = "#207d77"
ORANGE = "#ad542c"
PALE = "#eaf3fa"
NEUTRAL = "#626b75"
ORDER = (
    "direct_prompting", "fixed_chunk_2000", "fixed_chunk_plus_filters", "full_framework",
    "ablation_no_chunk_filter", "ablation_no_score_filter", "ablation_no_both_filters",
)
LABELS = (
    "Direct prompting",
    "Fixed 2,000 chars",
    "Fixed 2,000 chars + both filters",
    "Semantic chunks + both filters",
    "Semantic chunks + score filter",
    "Semantic chunks + chunk filter",
    "Semantic chunks",
)


def verified_stage_b(results):
    b = results / "downstream"
    summary = read_json(b / "downstream_summary.json")
    if summary["status"] != "complete":
        raise ValueError("Stage B has no complete run summary")
    b_cfg, train = (summary["config"][key] for key in ("benchmark", "training"))
    benchmark = {subset: read_json(results / "benchmarks" / f"cmb_{subset}.json") for subset in SUBSETS}
    if any(len(rows) != 150 for rows in benchmark.values()):
        raise ValueError("Expected 150 official exam items per subset")
    runs = {}
    for i, arm in enumerate(B_ARMS):
        seeds = [None] if i == 0 else train["seeds"]
        runs[arm] = []
        for seed in seeds:
            filename = "zero_shot.json" if seed is None else f"seed_{seed}.json"
            run = read_json(b / "predictions" / arm / filename)
            if run["arm"] != arm or run["seed"] != seed:
                raise ValueError(f"Prediction identity mismatch: {arm}/{filename}")
            verify_predictions(benchmark, run["predictions"])
            if seed_metrics(run["predictions"]) != run["metrics"]:
                raise ValueError(f"Recorded accuracy mismatch: {arm}/{filename}")
            runs[arm].append(run)
    accuracy, comparisons = aggregate(runs, b_cfg, train)
    if accuracy != summary["accuracy"] or comparisons != summary["comparisons"]:
        raise ValueError("Recomputed Stage B estimates differ from the archived summary")
    return accuracy, comparisons


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": "#adb6be", "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def panel_letter(ax, letter, x=-0.03):
    ax.text(x, 1.05, letter, transform=ax.transAxes, fontsize=17, fontweight="bold", va="bottom")


def downstream_panel(ax, accuracy, comparisons):
    panel_letter(ax, "A")
    markers = ("o", "s")
    colors = (BLUE, TEAL)
    for subset, color, marker, offset, label in zip(
        SUBSETS, colors, markers, (-0.12, 0.12),
        ("Hepatobiliary (n = 150)", "General regression check (n = 150)"),
    ):
        data = [accuracy[arm][subset] for arm in B_ARMS]
        x = np.arange(len(data)) + offset
        y = [100 * entry["mean_accuracy"] for entry in data]
        sd = [100 * entry["seed_sd"] for entry in data[1:]]
        ax.plot(x, y, color=color, marker=marker, lw=1.4, ms=6, label=label, zorder=4)
        ax.errorbar(x[1:], y[1:], sd, fmt="none", ecolor=color, capsize=4, lw=1.5, zorder=3)
    diff = comparisons["hepatobiliary"]["corrected_vs_uncorrected_pre_lora"]
    delta = 100 * diff["mean_accuracy_delta"]
    low, high = [100 * x for x in diff["mean_accuracy_delta_ci95_paired_bootstrap"]]
    ax.plot([1.88, 1.88, 2.88, 2.88], [82.1, 82.7, 82.7, 82.1], color=BLUE, lw=1.05)
    ax.text(2.38, 83.05, f"{delta:+.2f} pp [{low:.2f}, {high:.2f}]", ha="center", color=BLUE, fontsize=10)
    ax.set(
        ylabel="Accuracy (%)", xlim=(-0.43, 3.43), ylim=(67, 86.6), xticks=range(4),
        xticklabels=["Base\nzero-shot", "Naive\nLoRA", "Uncorrected\n289 items", "Corrected\n204 items"],
    )
    ax.yaxis.grid(color="#e2e7ed", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9.1)
    ax.text(
        0, -0.18, "Error bars show seed SD across three LoRA runs.\n"
        "Bracket shows the paired item-bootstrap 95% CI for Corrected − Uncorrected.",
        transform=ax.transAxes, fontsize=8.6, va="top", color=NEUTRAL, linespacing=1.4,
    )


def ablation_panel(ax, rows):
    panel_letter(ax, "B", x=-0.588)
    table = {row["arm"]: row for row in rows}
    if set(table) != set(ORDER) or any(table[name]["slots_requested"] != 60 for name in ORDER):
        raise ValueError("Expected seven complete 60-slot Stage C arms")
    data = [table[name] for name in ORDER]
    y = np.arange(len(data))
    ax.axhspan(1.52, 3.48, color=PALE, lw=0, zorder=0)
    for key, color, marker, offset, label in (
        ("lexical_f1_retained", BLUE, "o", -0.19, "Token overlap F1"),
        ("rouge_l_retained", TEAL, "s", 0, "ROUGE-L F1"),
        ("contamination_retained", ORANGE, "D", 0.19, "Back-matter contamination"),
    ):
        points = np.array([float(r[key]) if r[key] is not None else np.nan for r in data]) * 100
        ax.scatter(points, y + offset, marker=marker, s=34, color=color, label=label, zorder=5, clip_on=False)
    ax.set(
        xlabel="Metric value (%)", xlim=(-2, 101), xticks=[0, 20, 40, 60, 80, 100],
        ylim=(6.5, -0.5), yticks=y, yticklabels=LABELS,
    )
    ax.tick_params(axis="y", length=0, pad=8, labelsize=9)
    for label in ax.get_yticklabels()[2:4]:
        label.set_fontweight("bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.xaxis.grid(color="#e2e7ed", lw=0.8)
    ax.set_axisbelow(True)
    ax.text(1.047, 1.02, "Retained", transform=ax.transAxes, fontsize=8.8, ha="left", color=NEUTRAL)
    for i, row in enumerate(data):
        ax.text(1.06, i, f'{row["retained"]}/{row["slots_requested"]}',
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9.2)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.40, -0.15), ncol=3, frameon=False,
              borderaxespad=0, fontsize=8.7, columnspacing=1.15, handletextpad=0.35)
    ax.text(
        0, -0.24, "Shaded rows use the same two filters. Metrics use retained items.\n"
        "The archive's semantic chunks vary in length.",
        transform=ax.transAxes, fontsize=8.6, va="top", color=NEUTRAL, linespacing=1.4,
    )


def generate(results, output):
    setup_style()
    values, comparisons = verified_stage_b(results)
    summary = read_json(results / "stageC/analysis.json")
    # The 180-mm printed width retains the nominal text size of both panels.
    fig = plt.figure(figsize=(7.1, 8.2), layout=None)
    downstream_panel(fig.add_axes((0.12, 0.61, 0.80, 0.32)), values, comparisons)
    ablation_panel(fig.add_axes((0.39, 0.14, 0.50, 0.33)), summary["ablation_arms"])
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{STEM}.png", dpi=300)
    fig.savefig(output / f"{STEM}.pdf", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-stage-b", action="store_true")
    args = parser.parse_args()
    if args.verify_stage_b:
        verified_stage_b(args.results_dir)
        print("Verified Stage B predictions and bootstrap summaries for all 10 runs.")
    else:
        generate(args.results_dir, args.output_dir or args.results_dir / "figures")


if __name__ == "__main__":
    main()

