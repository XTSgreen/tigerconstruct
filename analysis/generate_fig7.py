"""Reproduce Figure 7 on CPU from the archived Stage E1–E3 exports."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})

RESULTS = Path(__file__).resolve().parents[1] / "results"
STEM = "fig7_multispecialty_downstream"
TABLES = {
    "E1": "stageE1_hepatobiliary_opt",
    "E2": "stageE2_microbiology_cmb",
    "E3": "stageE3_qwen3base_hepatobiliary",
}
E1_BASE, E1_CORRECTED = "base_qwen3_4b", "corrected_post_lora_opt"
E2_ARMS = (E1_BASE, "strongconstruct_curated_sft", "unfiltered_low_tier_sft")
E3_ARMS = (
    "base_qwen3_4b_pretrained", "naive_data_lora_base",
    "uncorrected_pre_lora_base", "corrected_post_lora_base",
)
E2_SETS = {"microbiology": 180, "general_regression": 150}
E3_SETS = {"hepatobiliary": 150, "biliary_focused": 41, "general_regression": 150}
SEEDS = (42, 43, 44)
TAB10 = mpl.colormaps["tab10"].colors
BASE_STYLE = ("#50565b", "o")
E3_STYLES = (BASE_STYLE, (TAB10[1], "^"), (TAB10[4], "s"), (TAB10[0], "D"))
E2_STYLES = (BASE_STYLE, (mpl.colormaps["viridis"](0.50), "s"),
             (mpl.colormaps["viridis"](0.16), "D"))


def close(actual, expected, label):
    if not isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: CSV, JSON or recomputed value disagrees")


def select(rows, **fields):
    return [row for row in rows if all(row[key] == value for key, value in fields.items())]


def one(rows, **fields):
    matched = select(rows, **fields)
    if len(matched) != 1:
        raise ValueError(f"Expected one row for {fields}, found {len(matched)}")
    return matched[0]


def accuracy(stage, csv_rows, summary, subsets, arms):
    is_e2 = stage == "E2"
    kind = "metric" if is_e2 else "row_type"
    value = "estimate" if is_e2 else "accuracy"
    mean_kind = "mean_accuracy" if is_e2 else "arm_accuracy"
    output = {}
    for subset, n in subsets.items():
        for arm in arms:
            label = f"Stage {stage} {subset} {arm}"
            seeds = (None,) if arm == E3_ARMS[0] else SEEDS
            csv_seeds = select(csv_rows, benchmark=subset, arm=arm, **{kind: "seed_accuracy"})
            if is_e2:
                aggregate = summary["accuracy"][subset][arm]
                json_seeds = aggregate["per_seed"]
            else:
                aggregate = one(summary["cmb_aggregates"], benchmark=subset, arm=arm)
                json_seeds = select(summary["per_seed_cmb"], benchmark=subset, arm=arm)
            reported = one(csv_rows, benchmark=subset, arm=arm, **{kind: mean_kind})
            if len(csv_seeds) != len(seeds) or len(json_seeds) != len(seeds):
                raise ValueError(f"{label}: wrong number of seed rows")
            values = []
            for seed in seeds:
                record = one(csv_seeds, seed="" if seed is None else str(seed))
                archived = one(json_seeds, seed=seed)
                correct = int(record["correct"])
                if int(record["n"]) != n or archived["n"] != n or not 0 <= correct <= n:
                    raise ValueError(f"{label}: invalid denominator or count")
                close(correct, archived["correct"], label)
                close(record[value], correct / n, label)
                close(archived["accuracy"], correct / n, label)
                values.append(correct / n)
            center = mean(values)
            spread = stdev(values) if len(values) > 1 else None
            close(reported["n"], n, label)
            close(aggregate["n"], n, label)
            close(reported[value], center, label)
            close(aggregate["mean" if is_e2 else "accuracy"], center, label)
            if spread is None:
                if reported["seed_sd"] or aggregate["seed_sd"] is not None:
                    raise ValueError(f"{label}: a single evaluation has no seed SD")
            else:
                close(reported["seed_sd"], spread, label)
                close(aggregate["seed_sd"], spread, label)
            output[subset, arm] = (100 * center, None if spread is None else 100 * spread)
    return output


def clinical(csv_rows, json_rows, arms, metrics, scale):
    output = []
    for metric in metrics:
        values = []
        for arm, seed in zip(arms, (None, 42)):
            recorded = one(csv_rows, benchmark="clinical_qa", arm=arm,
                           seed="" if seed is None else str(seed))
            archived = one(json_rows, benchmark="clinical_qa", arm=arm, seed=seed)
            label = f"{arm} {metric}"
            close(recorded["n"], 50, label)
            close(archived["n"], 50, label)
            close(recorded[metric], archived[metric], label)
            values.append(float(recorded[metric]) * scale)
        output.append(values)
    return output


def read_inputs(results):
    tables, summaries = {}, {}
    for stage, stem in TABLES.items():
        with (results / "tables" / f"{stem}.csv").open(encoding="utf-8-sig", newline="") as stream:
            tables[stage] = list(csv.DictReader(stream))
        path = results / f"stage{stage}" / "summary.json"
        summaries[stage] = json.loads(path.read_text(encoding="utf-8-sig"))
    stage_e2 = accuracy("E2", tables["E2"], summaries["E2"], E2_SETS, E2_ARMS)
    stage_e3 = accuracy("E3", tables["E3"], summaries["E3"], E3_SETS, E3_ARMS)
    rubric = clinical(tables["E1"], summaries["E1"]["results"], (E1_BASE, E1_CORRECTED),
                      ("completeness", "factuality"), 1)
    lexical = clinical(tables["E3"], summaries["E3"]["clinical_qa"],
                       (E3_ARMS[0], E3_ARMS[-1]), ("token_f1", "rouge_l"), 100)
    return stage_e2, stage_e3, rubric, lexical


def heading(fig, letter, title, model, y):
    fig.text(0.035, y, letter, fontsize=12, fontweight="bold", va="center")
    fig.text(0.071, y, title, fontsize=10, fontweight="bold", va="center")
    fig.text(0.969, y, model, fontsize=7.5, ha="right", va="center", color="#40474e")


def style_legend(fig, labels, styles, y):
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", markersize=4.5,
               markerfacecolor="white" if (color, marker) == BASE_STYLE else color, label=label)
        for label, (color, marker) in zip(labels, styles)
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.071, y),
               ncol=len(labels), borderaxespad=0, handlelength=1.0, columnspacing=1.45)


def accuracy_axis(ax, data, subset, arms, styles, title, n, ticks, delta=None, show_ylabel=False):
    for pos, (arm, (color, marker)) in enumerate(zip(arms, styles)):
        value, sd = data[subset, arm]
        ax.errorbar(pos, value, yerr=sd or None, fmt=marker, markersize=4, color=color,
                    markerfacecolor="white" if arm == arms[0] else color,
                    elinewidth=0.9, capsize=3.2, barsabove=True, zorder=3)
        ax.annotate(f"{value:.2f}", (pos, value + (sd or 0)), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.8)
    subtitle = f"n = {n}"
    if delta:
        first, last, label = delta
        change = data[subset, last][0] - data[subset, first][0]
        subtitle += f"  |  {label} {change:+.2f} pp"
    ax.set_title(f"{title}\n{subtitle}", loc="left", pad=5, linespacing=1.28)
    ax.set_xlim(-0.53, len(arms) - 0.47)
    ax.set_ylim(ticks[0] - 0.4, ticks[-1] + 1.7)
    ax.set_yticks(ticks)
    ax.set_xticks([])
    ax.grid(axis="y", color="#dde1e5", linewidth=0.55, zorder=0)
    if show_ylabel:
        ax.set_ylabel("Accuracy (%)")
    else:
        ax.tick_params(axis="y", labelleft=False, length=0)
        ax.spines["left"].set_visible(False)


def clinical_axis(ax, pairs, metrics, label, title, limits, ticks, tick_format):
    for y, (before, after) in zip((1, 0), pairs):
        ax.plot((before, after), (y, y), color="#a2aab2", linewidth=1.2, zorder=1)
        for value, (color, marker), offset, align in (
            (before, BASE_STYLE, -6, "right"), (after, E3_STYLES[-1], 6, "left"),
        ):
            ax.plot(value, y, marker=marker, color=color, markersize=4.8,
                    markerfacecolor="white" if align == "right" else color, zorder=2)
            ax.annotate(f"{value:.2f}", (value, y), xytext=(offset, 0), textcoords="offset points",
                        ha=align, va="center", fontsize=7)
    ax.set_title(title, loc="left", pad=4, fontweight="bold")
    ax.set_yticks((1, 0), labels=metrics)
    ax.set_ylim(-0.7, 1.7)
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.xaxis.set_major_formatter(FormatStrFormatter(tick_format))
    ax.set_xlabel(label)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def generate(results, output):
    e2, e3, rubric, lexical = read_inputs(results)
    fig = plt.figure(figsize=(183 / 25.4, 150 / 25.4), facecolor="white")

    heading(fig, "A", "Hepatobiliary CMB-Exam", "Stage E3  |  Qwen3-4B-Base", 0.966)
    style_legend(fig, ("Zero-shot base", "Naive QLoRA", "Uncorrected QLoRA", "Corrected QLoRA"),
                 E3_STYLES, 0.938)
    a_titles = ("Hepatobiliary", "Biliary subset", "General regression")
    for i, ((subset, n), title) in enumerate(zip(E3_SETS.items(), a_titles)):
        ax = fig.add_axes((0.104 + 0.297 * i, 0.693, 0.270, 0.143))
        delta = (E3_ARMS[0], E3_ARMS[-1], "Corrected") if i == 2 else None
        accuracy_axis(ax, e3, subset, E3_ARMS, E3_STYLES, title, n, (70, 75, 80, 85),
                      delta, show_ylabel=i == 0)

    heading(fig, "B", "Clinical microbiology CMB-Exam",
            "Stage E2  |  Qwen3-4B-Instruct-2507", 0.644)
    style_legend(fig, ("Zero-shot base", "Curated 5/5-chunk SFT", "Score-blind textbook + workbook SFT"),
                 E2_STYLES, 0.616)
    for i, ((subset, n), title) in enumerate(zip(E2_SETS.items(), ("Clinical microbiology", "General regression"))):
        ax = fig.add_axes((0.104 + 0.453 * i, 0.369, 0.411, 0.145))
        delta = (E2_ARMS[0], E2_ARMS[-1], "Score-blind") if i == 0 else None
        accuracy_axis(ax, e2, subset, E2_ARMS, E2_STYLES, title, n, (68, 70, 72, 74, 76),
                      delta, show_ylabel=i == 0)

    heading(fig, "C", "Held-out hepatobiliary clinical QA (n = 50)", "", 0.323)
    style_legend(fig, ("Zero-shot base", "Corrected QLoRA (seed 42)"),
                 (BASE_STYLE, E3_STYLES[-1]), 0.295)
    clinical_axis(fig.add_axes((0.164, 0.133, 0.328, 0.088)), rubric,
                  ("Completeness", "Factuality"), "Mean automated rubric score (1–5)",
                  "Stage E1  |  Qwen3-4B-Instruct-2507", (3.92, 4.77), (4.0, 4.2, 4.4, 4.6), "%.1f")
    clinical_axis(fig.add_axes((0.647, 0.133, 0.321, 0.088)), lexical,
                  ("Token F1", "ROUGE-L"), "Mean reference overlap (%)",
                  "Stage E3  |  Qwen3-4B-Base", (8, 40), (10, 20, 30, 40), "%.0f")

    notes = (
        "A–B  Points show accuracy averaged across seeds 42–44 where available. Error bars show sample seed SD.",
        "A uses one zero-shot run. B screened all CMB-Exam test stems and retained zero flagged training items.",
        "C averages 50 items. E1 uses automated ratings. E3 uses reference overlap. Axis ranges differ by metric.",
    )
    for i, note in enumerate(notes):
        fig.text(0.035, 0.05 - i * 0.0175, note, fontsize=6.6, color="#40474e")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{STEM}.png", dpi=300)
    fig.savefig(output / f"{STEM}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.results_dir / "figures"
    generate(args.results_dir, output)
    print(f"Verified Stage E1–E3 CSV/JSON values and generated {output / STEM}.png and .pdf")


if __name__ == "__main__":
    main()
