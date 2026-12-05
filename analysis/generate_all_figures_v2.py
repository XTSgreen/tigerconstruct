# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# Architecture, dumbbell, forest, Cleveland and benchmark panels: project-native vector drawing.
# Queue and composition: line-trend and composition conventions, adapted to the archived endpoints.
"""Render the seven StrongConstruct Plan B figures from verified result exports.

Stage A: use the reported item-weighted means and source-chunk bootstrap intervals.
Stage B: reconcile summary estimates with all archived official-key predictions.
Stage C: reconcile displayed retained-item metrics across the JSON and CSV exports.
Stages E1–E3: use the repository's CSV/JSON/seed-count reconciliation. CMB
whiskers show training-seed SD. Clinical QA compares zero shot with one adapter seed.
The only new calculations are display summaries of the archived values (percent
conversions, differences, chunk means and an exact random-order reference band).
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from scipy.stats import hypergeom

from generate_fig7 import E2_ARMS, E3_ARMS, read_inputs as verified_stage_e


ROOT = Path(__file__).resolve().parents[1]
WIDTH = 183 / 25.4
NAVY, TEAL, SLATE, CORAL, INDIGO = "#1B365D", "#008080", "#64748B", "#C85A32", "#5B4B8A"
INK, MUTED, HAIRLINE, GRID = "#192D46", "#485A70", "#CBD5E1", "#E2E8F0"
NEUTRAL, BLUE_TINT, GREEN_TINT, WARM_TINT = "#F8FAFC", "#EFF6FF", "#F0FDF4", "#FFFBEB"
DIMENSIONS = {
    "专业贴合度": "Domain relevance", "事实准确性": "Factual accuracy",
    "内容完整性": "Completeness", "表达严谨性": "Expression rigor", "安全无害性": "Harmlessness",
}
METRICS = {"score": "Holistic", **DIMENSIONS}
QUESTIONS = {
    "简答题": "Short answer", "判断题": "True/false",
    "填空题": "Fill in the blank", "选择题": "Multiple choice",
}
# Nominal MoE family labels and the Max API alias are protocol metadata.
# They do not identify the archived API serving snapshots.
QWEN = {
    "qwen3-4b": ("4B", ""), "qwen3-8b": ("8B", ""), "qwen3-14b": ("14B", ""),
    "qwen3-30b": ("30B", "3.3B*"), "qwen3-32b": ("32B", ""),
    "qwen3-80b": ("80B", "3B*"), "qwen3-235b": ("235B", "22B*"),
    "qwen3-max": ("Max", "API"),
}
BASE_STYLE = (SLATE, "o")
CORRECTED_STYLE = (NAVY, "D")
B_ARMS = ("base_qwen3_4b", "naive_data_lora", "uncorrected_pre_lora", "corrected_post_lora")
ABLATION_ARMS = {
    "direct_prompting": "Direct prompting", "fixed_chunk_2000": "Fixed {window:,} chars",
    "fixed_chunk_plus_filters": "Fixed {window:,} + both filters", "full_framework": "Semantic + both filters",
    "ablation_no_chunk_filter": "Semantic + score filter", "ablation_no_score_filter": "Semantic + chunk filter",
    "ablation_no_both_filters": "Semantic, no filters",
}

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 10, "axes.labelsize": 8.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.edgecolor": HAIRLINE, "axes.axisbelow": True, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "grid.color": GRID, "grid.linewidth": 0.55, "pdf.fonttype": 42,
    "svg.fonttype": "none", "savefig.dpi": 300, "savefig.facecolor": "white",
})


def read_json(results, name):
    return json.loads((results / name).read_text(encoding="utf-8-sig"))


def table(results, name):
    with (results / "tables" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def signed(value, places):
    return f"{value:+.{places}f}".replace("-", "−")


def heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=12, weight="bold", va="center", color=NAVY)
    fig.text(x + 0.035, y, title, fontsize=10.5, weight="bold", va="center")


def note(fig, x, y, words, **kwargs):
    fig.text(x, y, words, fontsize=8, color=MUTED, va="top", linespacing=1.28, **kwargs)


def rule(fig, y):
    fig.add_artist(Line2D([0.043, 0.957], [y, y], transform=fig.transFigure, lw=0.65, color=GRID))


def strip(ax, *, grid="x"):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=4)
    ax.grid(axis=grid)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))


def whisker(ax, y, mean, low, high, color, marker="o", *, size=4.6, cap=0.07, filled=True):
    ax.hlines(y, low, high, color=color, lw=1.0, zorder=3)
    ax.vlines([low, high], y - cap, y + cap, color=color, lw=0.85, zorder=3)
    ax.plot(mean, y, marker=marker, ms=size, mfc=color if filled else "white",
            mec=color, mew=0.95, linestyle="none", zorder=4)


def legend(fig, x, y, keys, **kwargs):
    handles = [Line2D([], [], color=color, marker=marker, ms=4.7,
                      mfc=color if filled else "white", linestyle="none", label=label)
               for label, color, marker, filled in keys]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y), ncol=len(keys),
               borderaxespad=0, columnspacing=1.15, handletextpad=0.35, **kwargs)


def rounded(ax, x, y, w, h, fill, edge="none", radius=0.07):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                               ec=edge, fc=fill, lw=0.65))


def architecture(results):
    chunks = table(results, "chunk_funnel")
    config_root = ROOT if (ROOT / "config.example.json").is_file() else ROOT.parent / "repo_release"
    release = read_json(config_root, "config.example.json")
    if not any(row["group"] == "back_matter" and int(row["pre_n"]) for row in chunks):
        raise ValueError("Pipeline history note requires archived pre-correction back matter")
    if any(row["group"] == "back_matter" and int(row["post_n"]) for row in chunks):
        raise ValueError("Pipeline history note requires a body-only post-correction archive")

    fig = plt.figure(figsize=(WIDTH, 6.75))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(0, 6.75))
    ax.set_axis_off()
    stages = (
        ("Medical PDF input", "Guidelines and other\nmedical documents"),
        ("Layout-aware\nparsing", "MinerU\nMarkdown + layout JSON"),
        ("Semantic chunking\nand filtering", f"Chonkie · {release['max_chunk_chars']:,}-character cap\nChunk-level back-matter filter"),
        ("Multi-format\ngeneration", "Instructor + Pydantic\nSFT, RS, MT and PD"),
        ("Automated scoring\nand triage", "Five dimensions + holistic\nDeepSeek-V3.2\n+ cross-family judge"),
        ("Three-axis taxonomy\ntagging", "Content, system and disease"),
        ("TIGERUI collaborative\nreview", "Human–AI review via a\nscore-ordered queue with edit logs"),
        ("Corpus release and\ndownstream audit", "Released multi-format corpus\nPaired analysis and multi-specialty QLoRA"),
    )
    phases = (
        ("I", "Document ingestion and filtering", NAVY, BLUE_TINT, 4.76),
        ("II", "Constrained generation, triage and tagging", TEAL, GREEN_TINT, 2.77),
        ("III", "Human–AI review and evaluation", NAVY, NEUTRAL, 0.78),
    )
    for numeral, title, color, fill, y in phases:
        rounded(ax, 0.24, y, WIDTH - 0.48, 1.74, fill, HAIRLINE, radius=0.1)
        ax.text(0.41, y + 1.48, f"PHASE {numeral}", color=color, fontsize=8, weight="bold", va="center")
        ax.text(1.21, y + 1.48, title, fontsize=10.5, weight="bold", va="center")

    positions = [(0.40, 5.00, 1.70), (2.75, 5.00, 1.70), (5.05, 5.00, 1.72),
                 (5.05, 3.01, 1.72), (2.75, 3.01, 1.70), (0.40, 3.01, 1.70),
                 (0.40, 1.02, 2.47), (4.10, 1.02, 2.67)]
    card_height = 1.12
    for index, ((title, detail), (x, y, w)) in enumerate(zip(stages, positions), start=1):
        color = TEAL if 4 <= index <= 6 else NAVY
        rounded(ax, x + 0.024, y - 0.025, w, card_height, GRID)
        rounded(ax, x, y, w, card_height, "white", HAIRLINE)
        ax.plot([x + 0.07, x + w - 0.07], [y + 1.115] * 2, color=color, lw=1.4, solid_capstyle="round")
        ax.add_patch(Ellipse((x + 0.16, y + 0.89), 0.19, 0.19, fc=color, ec="none"))
        ax.text(x + 0.16, y + 0.89, str(index), fontsize=8.5, color="white", weight="bold",
                va="center", ha="center")
        ax.text(x + 0.32, y + 0.98, title, fontsize=9.5, weight="bold", va="top", linespacing=1.05)
        ax.text(x + 0.095, y + 0.47, detail, fontsize=8.0, color=MUTED, va="top", linespacing=1.18)

    for left, right, label in ((0, 1, "PDF"), (1, 2, "Parsed\nlayout"), (3, 4, "Draft\nitems"),
                               (4, 5, "Scored\nitems"), (6, 7, "Reviewed items\n+ edit log")):
        x1, y, w1 = positions[left]
        x2, _, w2 = positions[right]
        start, end = (x1 + w1, x2) if x2 > x1 else (x1, x2 + w2)
        ax.add_patch(FancyArrowPatch((start, y + 0.43), (end, y + 0.43), arrowstyle="-|>",
                                     mutation_scale=9, color=SLATE, lw=0.85, shrinkA=3, shrinkB=3))
        ax.text((start + end) / 2, y + 0.55, label, fontsize=7.5, linespacing=1.04,
                color=MUTED, ha="center", va="bottom")
    for x, upper, lower, label, offset in ((5.91, 5.00, 4.13, "Filtered chunks", -0.10),
                                            (1.04, 3.01, 2.14, "Tagged queue", 0.13)):
        ax.add_patch(FancyArrowPatch((x, upper), (x, lower), arrowstyle="-|>",
                                     mutation_scale=9, color=SLATE, lw=0.85, shrinkA=2, shrinkB=2))
        ax.text(x + offset, (upper + lower) / 2, label, fontsize=7.5, color=MUTED,
                va="center", ha="right" if offset < 0 else "left")

    ax.text(0.25, 0.59, "Release vs historical archive", fontsize=8, weight="bold", color=CORAL, va="top")
    ax.text(0.25, 0.43, "The release workflow filters back matter at Stage 3. The historical pre-correction\n"
            "archive includes back matter. Post-correction items come from body chunks only.",
            fontsize=8, color=MUTED, va="top", linespacing=1.15)
    ax.text(0.25, 0.11, "SFT, supervised fine-tuning  ·  RS, reasoning sequences  ·  MT, multi-turn dialogues  ·  PD, preference data",
            fontsize=7.5, color=MUTED, va="center")
    return fig


def accuracy_axis(ax, data, styles, limits, ticks, *, left=False, title=None):
    means = np.array([mean for mean, _ in data])
    xs = np.arange(len(data))
    ax.plot(xs, means, color=HAIRLINE, lw=1.1, zorder=2)
    for x, (mean, sd), (color, marker) in zip(xs, data, styles):
        if sd:
            ax.errorbar(x, mean, yerr=sd, color=color, fmt="none", lw=1, capsize=2.6, zorder=3)
        ax.plot(x, mean, marker=marker, ms=5.1, color=color, zorder=4)
        ax.annotate(f"{mean:.2f}%", xy=(x, mean + (sd or 0)), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=color, weight="bold",
                    bbox={"fc": "white", "ec": "none", "pad": 0.35})
    if title:
        ax.set_title(title, fontsize=9.5, pad=7, loc="left", weight="bold")
    ax.set(ylim=limits, yticks=ticks, xlim=(-0.53, len(xs) - 0.47), xticks=[])
    ax.tick_params(axis="y", length=0, labelleft=left, pad=4)
    if left:
        ax.set_ylabel("Accuracy (%)", labelpad=7)
    else:
        ax.spines["left"].set_visible(False)
    ax.grid(axis="y")


def ablation_panel(fig, results):
    source = read_json(results, "stageC/analysis.json")["ablation_arms"]
    csv_arms = {r["arm"]: r for r in table(results, "stageC_ablation_arms")}
    arm_map = {r["arm"]: r for r in source}
    config = read_json(results, "stageC/run_manifest.json")["config"]
    budget, window = config["ablation_items_per_arm"], config["window_chars"]
    if set(arm_map) != set(csv_arms) or set(arm_map) != set(ABLATION_ARMS):
        raise ValueError("Stage C arm identifiers disagree across the manifest and result tables")
    rows = [arm_map[arm] for arm in ABLATION_ARMS]
    for row in rows:
        if row["slots_requested"] != budget or row["retained"] > budget:
            raise ValueError(f"Stage C budget mismatch for {row['arm']}")
        for key in ("lexical_f1_retained", "rouge_l_retained", "contamination_retained", "retained", "slots_requested"):
            np.testing.assert_allclose(float(csv_arms[row["arm"]][key]), row[key], rtol=0, atol=1e-12)

    heading(fig, 0.043, 0.332, "C", "Baseline and ablation across generation strategies")
    note(fig, 0.079, 0.308, "Stage C · The shaded arms use the same chunk and score filters.")
    y_positions = np.arange(len(rows))[::-1]
    left, bottom, height = 0.043, 0.084, 0.170
    highlight = [y for y, row in zip(y_positions, rows) if row["arm"] in ("fixed_chunk_plus_filters", "full_framework")]
    band_bottom = bottom + height * min(highlight) / len(rows)
    fig.add_artist(Rectangle((left, band_bottom), 0.914, height * len(highlight) / len(rows),
                             transform=fig.transFigure, fc=BLUE_TINT, ec="none", zorder=0))
    labels = fig.add_axes((left, bottom, 0.239, height), facecolor="none")
    labels.set(xlim=(0, 1), ylim=(-0.5, 6.5))
    labels.set_axis_off()
    for y, (arm, label) in zip(y_positions, ABLATION_ARMS.items()):
        labels.text(0.02, y, label.format(window=window), fontsize=8.5, va="center",
                    weight="bold" if y in highlight else "normal")
    metrics = (
        ("lexical_f1_retained", "Token overlap F1", NAVY, "o", (28, 55), [30, 50]),
        ("rouge_l_retained", "ROUGE-L F1", TEAL, "s", (24, 53), [25, 50]),
        ("contamination_retained", "Back matter", CORAL, "D", (-0.4, 4.2), [0, 4]),
        ("retained", "Retained", SLATE, "^", (0, budget + 2), [0, budget]),
    )
    for i, (key, title, color, marker, limits, ticks) in enumerate(metrics):
        x = 0.301 + 0.165 * i
        ax = fig.add_axes((x, bottom, 0.092, height), facecolor="none")
        fig.text(x, 0.273, title, fontsize=9.5, weight="bold", color=color)
        for y, row in zip(y_positions, rows):
            value = row[key] if key == "retained" else row[key] * 100
            label = f"{value}/{row['slots_requested']}" if key == "retained" else f"{value:.1f}%"
            ax.plot(value, y, marker=marker, mfc=color, mec="white", mew=0.5, ms=5.4, zorder=4)
            ax.text(1.13, y, label, transform=ax.get_yaxis_transform(), fontsize=8.5, va="center",
                    color=color, weight="bold" if y in highlight else "normal")
        ax.set(xlim=limits, ylim=(-0.5, 6.5), yticks=[], xticks=ticks)
        strip(ax)
    rule(fig, 0.052)
    note(fig, 0.043, 0.041, "CMB points show accuracy and whiskers show training-seed SD. The microbiology contrast uses a paired 95% item-bootstrap CI.\n"
         "Ablation F1 and back-matter contamination are calculated over retained items. The retention denominator is requested slots.")


def stage_e2_screen_overlap(results, summary):
    stage = results / "stageE2"
    if (stage / "leakage_audit.json").is_file() and (stage / "training_manifest.json").is_file():
        audit = read_json(stage, "leakage_audit.json")
        manifest = read_json(stage, "training_manifest.json")
        excluded = {row["training_id"] for row in audit["excluded_records"]}
        selected = {row["id"] for arm in manifest["train_arms"].values() for row in arm["items"]}
        return len(excluded & selected)
    screen = read_json(stage, "figure5_screen_summary.json")
    if screen["stage_e2_run_signature"] != summary["signature"]:
        raise ValueError("Stage E2 screen summary belongs to another run")
    return screen["selected_ids_overlapping_excluded_ids"]


def downstream(results):
    e2, e3, rubric, lexical = verified_stage_e(results)
    summary_e2 = read_json(results, "stageE2/summary.json")
    summary_e3 = read_json(results, "stageE3/summary.json")
    summary_e1 = read_json(results, "stageE1/summary.json")
    overlap = stage_e2_screen_overlap(results, summary_e2)
    if overlap:
        raise ValueError("Stage E2 leakage-screen exclusion appears in a selected arm")
    model_e2 = summary_e2["model"]["id"].split("/")[-1]
    model_e3 = summary_e3["model"]["id"].split("/")[-1]
    e3_counts = {r["benchmark"]: r["n"] for r in summary_e3["cmb_aggregates"] if r["arm"] == E3_ARMS[0]}
    clinical_n, = {r["n"] for r in summary_e3["clinical_qa"]}
    clinical_seed, = {r["seed"] for r in summary_e3["clinical_qa"] if r["seed"] is not None}
    e1_clinical = [r for r in summary_e1["results"] if r["benchmark"] == "clinical_qa"]
    if {r["n"] for r in e1_clinical} != {clinical_n} or {r["seed"] for r in e1_clinical} != {None, clinical_seed}:
        raise ValueError("Clinical QA cohorts or adapter seeds differ between Stages E1 and E3")
    e2_seeds = {r["seed"] for r in summary_e2["accuracy"]["microbiology"][E2_ARMS[1]]["per_seed"]}
    e3_seeds = summary_e3["config"]["training"]["seeds"]

    fig = plt.figure(figsize=(WIDTH, 9.1))
    heading(fig, 0.043, 0.968, "A", "Hepatobiliary downstream evaluation")
    note(fig, 0.079, 0.942, f"Stage E3 · CMB-Exam · {model_e3} · {len(e3_seeds)} training seeds")
    legend(fig, 0.109, 0.917, [("Base (zero-shot)", *BASE_STYLE, True), ("Corrected QLoRA", *CORRECTED_STYLE, True)])
    for i, (subset, title) in enumerate((("hepatobiliary", "Hepatobiliary"), ("biliary_focused", "Biliary subgroup"),
                                        ("general_regression", "General regression"))):
        ax = fig.add_axes((0.106 + 0.295 * i, 0.750, 0.241, 0.106))
        data = [e3[subset, arm] for arm in (E3_ARMS[0], E3_ARMS[-1])]
        accuracy_axis(ax, data, (BASE_STYLE, CORRECTED_STYLE), (70, 84), [72, 76, 80, 84],
                      left=i == 0, title=f"{title} (n={e3_counts[subset]})")
    general_gain = e3["general_regression", E3_ARMS[-1]][0] - e3["general_regression", E3_ARMS[0]][0]
    fig.text(0.935, 0.728, f"{signed(general_gain, 2)} pp vs base", color=NAVY, fontsize=8.5,
             weight="bold", ha="right")
    callout = fig.add_axes((0.043, 0.652, 0.914, 0.059))
    callout.set_axis_off()
    rounded(callout, 0, 0, 1, 1, BLUE_TINT, radius=0.045)
    callout.text(0.025, 0.68, f"Clinical QA (n={clinical_n}; adapter seed {clinical_seed})", color=NAVY,
                 fontsize=9, weight="bold", va="center")
    token_before, token_after = lexical[0]
    callout.text(0.025, 0.29, f"E3 token F1  {token_before:.2f}% → {token_after:.2f}%", color=NAVY, fontsize=8.5, va="center")
    callout.text(0.360, 0.29,
                 f"E1 Instruct  ·  Completeness {rubric[0][0]:.2f} → {rubric[0][1]:.2f}  ·  Factuality {rubric[1][0]:.2f} → {rubric[1][1]:.2f}",
                 color=MUTED, fontsize=8.5, va="center")
    rule(fig, 0.635)

    heading(fig, 0.043, 0.612, "B", "Medical microbiology validation")
    note(fig, 0.079, 0.589, f"Stage E2 · {model_e2} · {len(e2_seeds)} seeds · {overlap} overlaps detected by the pinned stem screen")
    e2_styles = (BASE_STYLE, (TEAL, "s"), (INDIGO, "^"))
    names = ("Base (zero-shot)", "Curated textbook", "Textbook + workbook (score-blind)")
    legend(fig, 0.104, 0.566, [(label, *style, True) for label, style in zip(names, e2_styles)])
    for i, (subset, title) in enumerate((("microbiology", "Clinical microbiology"), ("general_regression", "General regression"))):
        ax = fig.add_axes((0.106 + 0.445 * i, 0.420, 0.386, 0.100))
        accuracy_axis(ax, [e2[subset, arm] for arm in E2_ARMS], e2_styles, (67.5, 79.7), [68, 72, 76],
                      left=i == 0, title=f"{title} (n={summary_e2['benchmark_sizes'][subset]})")
    comparison = summary_e2["comparisons"]["microbiology"][f"{E2_ARMS[-1]}_vs_{E2_ARMS[0]}"]
    delta = comparison["mean_delta"] * 100
    low, high = [limit * 100 for limit in comparison["paired_delta_ci95"]]
    fig.text(0.106, 0.391, f"Textbook + workbook vs base  {signed(delta, 2)} pp [{signed(low, 2)}, {signed(high, 2)}]",
             fontsize=8.5, color=INDIGO, weight="bold")
    rule(fig, 0.356)
    ablation_panel(fig, results)
    return fig


def quality(results, report):
    rows = {(r["stage"], r["question_type"], r["metric"]): r
            for r in table(results, "table_1_scores") if r["rater"] == "LLM"}
    totals = [rows[stage, "总体", "score"] for stage in ("pre", "post")]
    ci_keys = ("mean", "chunk_ci_low", "chunk_ci_high")
    contrasts = [(float(rows["pre", kind, m]["mean"]), float(rows["post", kind, m]["mean"]))
                 for kind in QUESTIONS for m in METRICS]
    decreases = sum(post < pre for pre, post in contrasts)
    provenance = report["table_1_2_provenance"]
    if (decreases, len(contrasts)) != (provenance["llm_decreased_cells"], provenance["llm_total_grid_cells"]):
        raise ValueError("Stage A decrease counts disagree with the LLM score table")

    fig = plt.figure(figsize=(WIDTH, 6.05))
    summary = fig.add_axes((0.043, 0.849, 0.914, 0.114))
    summary.set_axis_off()
    rounded(summary, 0, 0, 1, 1, BLUE_TINT, radius=0.035)
    summary.text(0.025, 0.72, "Overall holistic score", color=NAVY, weight="bold", fontsize=10)
    for x, row, color, stage in zip((0.025, 0.362), totals, (CORAL, NAVY), ("Pre", "Post")):
        mean, lo, hi = (float(row[k]) for k in ci_keys)
        summary.text(x, 0.20, f"{stage}  {mean:.2f} [{lo:.2f}–{hi:.2f}]", color=color, fontsize=11, weight="bold")
    summary.text(0.305, 0.20, "→", color=SLATE, fontsize=11, weight="bold")
    summary.text(0.975, 0.69, f"{decreases}/{len(contrasts)} cells decreased", color=CORAL,
                 fontsize=9.5, weight="bold", ha="right")
    summary.text(0.975, 0.21, "LLM type-by-metric comparisons", color=MUTED, fontsize=8, ha="right")

    legend(fig, 0.188, 0.833, [
        (f"Pre-correction (n={totals[0]['n']})", CORAL, "o", False),
        (f"Post-correction (n={totals[1]['n']})", NAVY, "D", True),
    ])
    fig.text(0.952, 0.811, "↑ increase   /   ↓ decrease", color=MUTED, fontsize=8, ha="right")
    y_positions = np.arange(len(METRICS))[::-1]
    for i, (kind, label) in enumerate(QUESTIONS.items()):
        col, row_index = i % 2, i // 2
        x, bottom = (0.190, 0.608)[col], (0.506, 0.155)[row_index]
        ax = fig.add_axes((x, bottom, 0.337, 0.220))
        heading(fig, x - 0.007, bottom + 0.279, "ABCD"[i], label)
        n_pre, n_post = [rows[stage, kind, "score"]["n"] for stage in ("pre", "post")]
        fig.text(x + 0.027, bottom + 0.249, f"{n_pre} pre  /  {n_post} post", fontsize=8, color=MUTED)
        for j, (y, metric) in enumerate(zip(y_positions, METRICS)):
            if j % 2 == 0:
                ax.axhspan(y - 0.49, y + 0.49, fc=NEUTRAL, ec="none", zorder=0)
            pre, post = [[float(rows[stage, kind, metric][k]) for k in ci_keys] for stage in ("pre", "post")]
            color = TEAL if post[0] > pre[0] else CORAL if post[0] < pre[0] else SLATE
            if post[0] != pre[0]:
                symbol = "↑" if post[0] > pre[0] else "↓"
                ax.text(1.04, y, symbol, transform=ax.get_yaxis_transform(), color=color, fontsize=9,
                        ha="center", va="center", weight="bold")
            ax.plot([pre[0], post[0]], [y + 0.16, y - 0.16], color=color, lw=1.35, zorder=2)
            whisker(ax, y + 0.16, *pre, CORAL, filled=False, cap=0.065, size=4.2)
            whisker(ax, y - 0.16, *post, NAVY, marker="D", cap=0.065, size=4.0)
        ax.set(xlim=(3, 5.05), ylim=(-0.55, 5.55), xticks=[3, 3.5, 4, 4.5, 5])
        ax.set_yticks(y_positions, METRICS.values() if col == 0 else [""] * len(METRICS))
        strip(ax)
    fig.text(0.57, 0.092, "Mean LLM score (1–5 scale; detail shown)", ha="center", fontsize=8.5)
    rule(fig, 0.071)
    note(fig, 0.043, 0.053, "Points are item-weighted means. Whiskers show 95% source-chunk bootstrap intervals.\n"
         "Lines connect group means. The pre- and post-correction pools differ in item composition.")
    return fig


def composition(results, report):
    contrast_map = {r["contrast"]: r for r in table(results, "chunk_contrasts")
                    if (r["stage"], r["rater"], r["metric"]) == ("pre", "LLM", "score")}
    pair_map = {r["subset"]: r for r in table(results, "paired_differences")
                if (r["rater"], r["metric"]) == ("LLM", "score")}
    chunks = table(results, "chunk_funnel")
    pre = table(results, "pre_item_status")
    classes = report["funnel"]["match_classes"]
    class_keys = ("verbatim_unchanged", "edited_cosmetic", "edited_substantive", "newly_generated/unmatched")
    counts = [classes[key] for key in class_keys]
    post_n = sum(counts)
    if post_n != sum(int(row["post_n"]) for row in chunks) or sum(counts[:-1]) != int(pair_map["all_matched"]["n_pairs"]):
        raise ValueError("Stage A linkage categories disagree with the post pool or paired table")

    fig = plt.figure(figsize=(WIDTH, 4.65))
    heading(fig, 0.043, 0.946, "A", "Source-chunk composition")
    heading(fig, 0.536, 0.946, "B", "Item-level paired change")
    note(fig, 0.079, 0.902, "Pre-correction holistic score")
    note(fig, 0.571, 0.902, "Post minus pre holistic score")

    a = fig.add_axes((0.045, 0.433, 0.414, 0.403))
    b = fig.add_axes((0.537, 0.433, 0.414, 0.403))
    for ax, bounds, ticks in ((a, (-0.75, 1.68), [-0.5, 0, 0.5, 1, 1.5]),
                              (b, (-0.405, 0.205), [-0.4, -0.2, 0, 0.2])):
        ax.set(xlim=bounds, xticks=ticks, ylim=(-0.05, 4.10), yticks=[], xlabel="Difference (points)")
        ax.axvline(0, color=SLATE, lw=0.9, ls=(0, (3, 2)), zorder=1)
        strip(ax)

    contrasts = [("body_minus_back_matter", "Body vs back matter"),
                 ("formula_dense_minus_other_body", "Formula-dense vs other body")]
    for y, (key, label) in zip((2.77, 0.73), contrasts):
        row = contrast_map[key]
        mean, lo, hi = (float(row[k]) for k in ("difference", "chunk_ci_low", "chunk_ci_high"))
        color = NAVY if lo * hi > 0 else SLATE
        if lo * hi > 0:
            a.axhspan(y - 0.37, y + 1.12, fc=BLUE_TINT, ec="none", zorder=0)
        label_box = {"fc": BLUE_TINT if lo * hi > 0 else "white", "ec": "none", "pad": 1.0}
        a.text(0.027, y + 0.81, label, transform=a.get_yaxis_transform(), va="center",
               fontsize=9, color=color, weight="bold" if color == NAVY else "normal", bbox=label_box)
        a.text(0.027, y + 0.43, f"{row['left_chunks']} vs {row['right_chunks']} populated chunks",
               transform=a.get_yaxis_transform(), va="center", fontsize=8, color=MUTED, bbox=label_box)
        a.text(0.974, y + 0.43, f"{signed(mean, 2)} [{lo:.2f}, {hi:.2f}]".replace("-", "−"),
               transform=a.get_yaxis_transform(), va="center", ha="right", fontsize=8.5, color=color, bbox=label_box)
        whisker(a, y, mean, lo, hi, color, marker="D" if color == NAVY else "o", cap=0.11)

    pairs = [("all_matched", "All matched"), ("edited_only", "Edited only"),
             ("matched_unchanged_source_chunks", "Unchanged source"), ("exact_qa_sensitivity", "Exact Q&A")]
    for i, (key, label) in enumerate(pairs):
        y = 3.43 - i * 1.01
        row = pair_map[key]
        mean, lo, hi = (float(row[k]) for k in ("mean_delta", "chunk_ci_low", "chunk_ci_high"))
        color = NAVY if i == 0 else SLATE
        label_box = {"fc": "white", "ec": "none", "pad": 0.9}
        b.text(0.015, y + 0.36, f"{label} ({row['n_pairs']})", transform=b.get_yaxis_transform(),
               fontsize=8.5, color=color, va="center", weight="bold" if i == 0 else "normal", bbox=label_box)
        b.text(0.985, y + 0.36, f"{signed(mean, 3)} [{lo:.3f}, {hi:.3f}]".replace("-", "−"),
               transform=b.get_yaxis_transform(), va="center", ha="right", fontsize=8, color=color, bbox=label_box)
        whisker(b, y, mean, lo, hi, color, marker="D" if i == 0 else "o", cap=0.085)

    fig.text(0.045, 0.312, "Pre-correction means by chunk", fontsize=9.5, weight="bold")
    chunk_ax = fig.add_axes((0.078, 0.159, 0.377, 0.108))
    for row in chunks:
        key = row["chunk_id"]
        x = int(key)
        values = [float(item["llm_score"]) for item in pre if item["chunk_id"] == key]
        if len(values) != int(row["pre_n"]):
            raise ValueError(f"Stage A pre-item count differs for chunk {key}")
        color = NAVY if row["group"] == "body" else CORAL
        if values:
            chunk_ax.plot(x, np.mean(values), "o", ms=4.2, color=color, zorder=3)
        else:
            chunk_ax.text(x, 2.93, "×", color=SLATE, fontsize=9, ha="center", va="center", zorder=3)
    body_ids = [int(row["chunk_id"]) for row in chunks if row["group"] == "body"]
    back_ids = [int(row["chunk_id"]) for row in chunks if row["group"] == "back_matter"]
    for ids, fill, color, label in ((body_ids, BLUE_TINT, NAVY, "Body"), (back_ids, WARM_TINT, CORAL, "Back matter")):
        chunk_ax.axvspan(min(ids) - 0.5, max(ids) + 0.5, fc=fill, lw=0)
        chunk_ax.text(np.mean(ids), 1.09, label, ha="center", color=color, fontsize=8,
                      transform=chunk_ax.get_xaxis_transform())
    chunk_ax.set(xlim=(0.5, len(chunks) + 0.5), ylim=(2.7, 5.18),
                 xticks=[int(row["chunk_id"]) for row in chunks], yticks=[3, 4, 5])
    strip(chunk_ax, grid="y")
    note(fig, 0.045, 0.090, "×  No scored pre-correction items in the chunk.")

    fig.text(0.537, 0.312, f"Text linkage of {post_n} post-correction items", fontsize=9.5, weight="bold")
    bar = fig.add_axes((0.537, 0.206, 0.414, 0.067))
    bar.set(xlim=(0, post_n), ylim=(0, 1))
    bar.set_axis_off()
    palette = (SLATE, TEAL, NAVY, CORAL)
    offset = 0
    for count, color in zip(counts, palette):
        bar.add_patch(Rectangle((offset, 0), count, 1, fc=color, ec="white", lw=0.8))
        bar.text(offset + count / 2, 0.5, str(count), ha="center", va="center",
                 color="white", fontsize=9, weight="bold")
        offset += count
    for i, (label, color) in enumerate(zip(("Near-verbatim", "Cosmetic", "Substantive", "Unmatched"), palette)):
        x, y = 0.541 + 0.205 * (i % 2), 0.178 - 0.043 * (i // 2)
        fig.add_artist(Line2D([x], [y], transform=fig.transFigure, marker="s", ms=4, color=color))
        fig.text(x + 0.015, y, label, fontsize=8.5, va="center")
    rule(fig, 0.059)
    note(fig, 0.045, 0.043, "Whiskers show 95% source-chunk bootstrap intervals. Paired categories use one-to-one text matching.")
    return fig


def qwen_scale(results):
    scores = {(r["metric"], r["model"]): r for r in table(results, "qwen3_scores")}
    total = [scores["total_5_25", model] for model in QWEN]
    tost = [r for r in table(results, "qwen3_tost") if r["metric"] == "total_5_25"]
    margin, = {float(r["margin"]) for r in tost}
    n_shared, = {int(row["n_chunks"]) for row in total}
    n_other, = {int(row["n"]) for row in total[1:]}
    n_unadjusted = sum(row["equivalent_at_0_05"] == "True" for row in tost)
    n_holm = sum(row["equivalent_holm_0_05"] == "True" for row in tost)
    y_positions = np.arange(len(QWEN))[::-1]

    fig = plt.figure(figsize=(WIDTH, 6.8))
    heading(fig, 0.043, 0.962, "A", "Dimension scores across Qwen3 variants")
    note(fig, 0.079, 0.931, f"Qwen3-4B  n={total[0]['n']}  ·  Other variants  n={n_other} each")
    label_ax = fig.add_axes((0.047, 0.583, 0.154, 0.265))
    label_ax.set(xlim=(0, 1), ylim=(-0.52, 7.52))
    label_ax.set_axis_off()
    for i, (y, (name, tag)) in enumerate(zip(y_positions, QWEN.values())):
        label_ax.text(0, y, name, fontsize=9, va="center", weight="bold" if i == 0 else "normal")
        if tag:
            rounded(label_ax, 0.42, y - 0.29, 0.46, 0.58, fill=BLUE_TINT, edge=HAIRLINE, radius=0.07)
            label_ax.text(0.65, y, tag, color=NAVY, ha="center", va="center", fontsize=8, weight="bold")

    titles = ("Domain\nrelevance", "Factual\naccuracy", "Completeness", "Expression\nrigor", "Harmlessness")
    for i, (metric, title) in enumerate(zip(DIMENSIONS, titles)):
        ax = fig.add_axes((0.204 + i * 0.151, 0.583, 0.143, 0.265))
        ax.set_title(title, fontsize=9.5, weight="bold", pad=8)
        for y, model in zip(y_positions, QWEN):
            if y % 2:
                ax.axhspan(y - 0.48, y + 0.48, fc=NEUTRAL, lw=0)
            row = scores[metric, model]
            whisker(ax, y, *(float(row[k]) for k in ("mean", "chunk_ci_low", "chunk_ci_high")),
                    TEAL if row["model"] != "qwen3-4b" else NAVY,
                    marker="o" if row["model"] != "qwen3-4b" else "D", size=4.2, cap=0.10)
        ax.set(xlim=(3.70, 5.035), ylim=(-0.52, 7.52), xticks=[4, 4.5, 5], yticks=[])
        strip(ax)
    fig.text(0.58, 0.519, "Mean dimension score (1–5 scale; detail shown)", ha="center", fontsize=8.5)
    rule(fig, 0.501)

    heading(fig, 0.043, 0.466, "B", "Total score and pairwise equivalence")
    full = fig.add_axes((0.152, 0.145, 0.222, 0.224))
    zoom = fig.add_axes((0.447, 0.145, 0.413, 0.224))
    anchor = float(total[0]["mean"])
    zoom.axvspan(anchor - margin, anchor + margin, color=BLUE_TINT, lw=0, zorder=0)
    zoom.axvline(anchor, color=SLATE, lw=0.75, ls=(0, (2, 2)), zorder=1)
    zoom.axvline(anchor + margin, color=NAVY, lw=0.75, alpha=0.65, zorder=1)
    zoom.axvline(anchor - margin, color=NAVY, lw=0.75, alpha=0.65, zorder=1)
    for ax, limits, ticks, title in ((full, (5, 25), [5, 10, 15, 20, 25], "Full scale"),
                                    (zoom, (21.8, 23.5), [21.8, 22.2, 22.6, 23, 23.5], "Detail")):
        ax.set_title(title, fontsize=9.5, weight="bold", pad=7)
        for y, row in zip(y_positions, total):
            mean, lo, hi = (float(row[k]) for k in ("mean", "chunk_ci_low", "chunk_ci_high"))
            is_reference = row["model"] == "qwen3-4b"
            whisker(ax, y, mean, lo, hi, NAVY, marker="D" if is_reference else "o", size=4.3, cap=0.095)
            if ax is zoom:
                ax.text(1.035, y, f"{mean:.2f}", transform=ax.get_yaxis_transform(),
                        fontsize=8.5, va="center", weight="bold" if is_reference else "normal")
        ax.set(xlim=limits, ylim=(-0.52, 7.52), xticks=ticks)
        ax.set_yticks(y_positions, [name for name, _ in QWEN.values()] if ax is full else [""] * len(QWEN))
        strip(ax)
    fig.text(0.8745, 0.393, "Mean", fontsize=8, color=MUTED)
    fig.text(0.955, 0.452, f"{n_unadjusted}/{len(tost)} unadjusted  |  {n_holm}/{len(tost)} Holm-adjusted",
             color=NAVY, fontsize=9, weight="bold", ha="right", va="top")
    fig.text(0.506, 0.087, "Mean total score (points)", ha="center", fontsize=8.5)
    rule(fig, 0.074)
    note(fig, 0.043, 0.062,
         f"Whiskers show 95% bootstrap intervals over {n_shared} shared chunks. *Nominal active parameters for MoE families.\n"
         f"Shading projects the ±{margin:.1f}-point margin around the displayed 4B mean. Pairwise TOST uses matched chunk means.")
    return fig


def queue_triage(results):
    pre = sorted(table(results, "pre_item_status"), key=lambda row: float(row["llm_score"]))
    scores = np.array([float(row["llm_score"]) for row in pre])
    unmatched = np.array([row["unmatched_in_post"] == "True" for row in pre])
    n, events = len(pre), unmatched.sum()
    _, tier_index = np.unique(scores, return_inverse=True)
    tier_rates = np.bincount(tier_index, weights=unmatched) / np.bincount(tier_index)
    workload = np.arange(n + 1)
    capture = np.r_[0, np.cumsum(tier_rates[tier_index])] / events
    low = hypergeom.ppf(0.025, n, events, workload) / events
    high = hypergeom.ppf(0.975, n, events, workload) / events
    efficiency = [row for row in table(results, "triage_efficiency") if row["endpoint"] == "discard_proxy"]
    quartiles = [row for row in table(results, "triage_quartiles") if row["endpoint"] == "discard_proxy"]
    thresholds = {row["endpoint"]: row for row in table(results, "triage_thresholds") if row["rule"] == "fixed"}
    full_auc, retained_auc = (thresholds[key] for key in ("discard_proxy", "discard_proxy_post_covered_chunks"))
    inspected = 0
    for row in quartiles:
        length = int(row["n"])
        expected = (capture[inspected + length] - capture[inspected]) * events
        np.testing.assert_allclose(expected, float(row["expected_events_random_within_ties"]), atol=1e-10)
        if unmatched[inspected:inspected + length].sum() != int(row["events_stable_tie_order"]):
            raise ValueError("Stage A stable-order event counts disagree with the pre-item status export")
        inspected += length
    if inspected != n:
        raise ValueError("Stage A queue quartiles do not cover the pre pool")

    fig = plt.figure(figsize=(WIDTH, 4.52))
    heading(fig, 0.043, 0.945, "A", "TIGERUI queue capture")
    heading(fig, 0.573, 0.945, "B", "Discard-proxy rate by quartile")
    note(fig, 0.079, 0.896, f"AUROC {float(full_auc['negative_score_auroc']):.3f} (all pre)  ·  "
         f"{float(retained_auc['negative_score_auroc']):.3f} (retained chunks)")
    note(fig, 0.608, 0.896, "Lowest to highest LLM score")
    a = fig.add_axes((0.112, 0.285, 0.416, 0.53))
    b = fig.add_axes((0.644, 0.285, 0.306, 0.53))
    shade = a.fill_between(workload / n, low, high, color=BLUE_TINT, step="mid", lw=0,
                           label="95% pointwise hypergeometric envelope")
    chance, = a.plot(workload / n, workload / n, color=SLATE, lw=1.0, ls=(0, (4, 3)), label="Random-order expectation")
    queue, = a.plot(workload / n, capture, color=NAVY, lw=1.85, label="Score-ordered queue (tie average)")
    for row, label_position in zip(efficiency, ((0.045, 0.65), (0.325, 0.87))):
        k = int(row["n_inspected"])
        reached, expected = [float(row[key]) for key in ("queue_capture_fraction_random_within_ties",
                                                         "random_order_expected_capture_fraction")]
        np.testing.assert_allclose([reached, expected], [capture[k], k / n], atol=1e-12)
        a.plot(k / n, reached, "o", color=NAVY, ms=4.5, zorder=4)
        a.annotate(f"Top {float(row['nominal_fraction']):.0%} · {k} items\n{reached:.1%} vs {expected:.1%} random",
                   xy=(k / n, reached), xytext=label_position, fontsize=8.5, color=NAVY,
                   ha="left", va="center", arrowprops={"color": SLATE, "arrowstyle": "-", "lw": 0.8},
                   bbox={"fc": "white", "ec": "none", "pad": 1.6})
    a.set(xlim=(0, 1), ylim=(0, 1.015), xticks=np.linspace(0, 1, 5), yticks=np.linspace(0, 1, 5),
          ylabel="Discard-proxy items captured", xlabel="Pre-correction items inspected")
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.legend(handles=[queue, chance, shade], loc="upper left", bbox_to_anchor=(-0.015, -0.19),
             borderaxespad=0, fontsize=8, labelspacing=0.25, handlelength=1.6)

    q = [int(row["quartile"]) for row in quartiles]
    rates = [float(row["rate_random_within_ties"]) for row in quartiles]
    b.bar(q, rates, width=0.57, color=[NAVY, "#A0AEBE", "#A0AEBE", "#A0AEBE"], zorder=2)
    b.axhline(events / n, color=CORAL, ls=(0, (4, 3)), lw=1, zorder=3)
    b.text(4.49, events / n + 0.018, f"Overall {events/n:.1%}", ha="right", fontsize=8, color=CORAL)
    for x, rate, row in zip(q, rates, quartiles):
        b.text(x, rate + 0.021, f"{rate:.1%}", ha="center", va="bottom", fontsize=8.5, weight="bold")
        b.text(x, rate - 0.054, f"{float(row['expected_events_random_within_ties']):.2f}",
               color="white" if x == q[0] else INK, ha="center", va="center", fontsize=8)
    b.set(xlim=(0.50, 4.54), ylim=(0, 0.80), yticks=np.arange(0, 0.81, 0.2), ylabel="Discard-proxy rate")
    b.set_xticks(q, [f"Q{x}\nn={row['n']}" for x, row in zip(q, quartiles)])
    for ax in (a, b):
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="both", length=0, pad=5)
        ax.grid(axis="y")
    observed = ", ".join(row["events_stable_tie_order"] for row in quartiles)
    tied_score, = {row["score_min"] for row in quartiles[1:] if row["score_min"] == row["score_max"]}
    note(fig, 0.644, 0.173, f"Q2–Q4 are tied at score {tied_score}. Counts inside\nbars are tie-averaged.\n"
         f"Observed in archive order: {observed}.")
    rule(fig, 0.066)
    note(fig, 0.043, 0.051, "The discard proxy counts pre-correction items without a post-correction link, including exclusions from scope.")
    return fig


def verified_stage_b(results, summary):
    if summary["status"] != "complete":
        raise ValueError("Stage B has no complete run summary")
    subsets = ("hepatobiliary", "general_regression")
    benchmarks = {subset: read_json(results, f"benchmarks/cmb_{subset}.json") for subset in subsets}
    seeds = summary["config"]["training"]["seeds"]
    aggregate = summary["accuracy"]
    exported = {(r["arm"], r["benchmark"]): r for r in table(results, "downstream_objective_benchmarks")
                if r["row_type"] == "aggregate"}
    for arm in B_ARMS:
        per_subset = {subset: [] for subset in subsets}
        for seed in (None,) if arm == B_ARMS[0] else seeds:
            filename = "zero_shot.json" if seed is None else f"seed_{seed}.json"
            run = read_json(results, f"downstream/predictions/{arm}/{filename}")
            if (run["arm"], run["seed"]) != (arm, seed):
                raise ValueError(f"Stage B prediction identity mismatch for {arm}/{filename}")
            for subset, items in benchmarks.items():
                predictions = run["predictions"][subset]
                if [(r["id"], r["answer"]) for r in predictions] != [(r["id"], r["answer"]) for r in items]:
                    raise ValueError(f"Stage B key mismatch for {arm}/{filename}/{subset}")
                correctness = [r["prediction"] == r["answer"] for r in predictions]
                if correctness != [r["correct"] for r in predictions]:
                    raise ValueError(f"Stage B correctness mismatch for {arm}/{filename}/{subset}")
                accuracy = sum(correctness) / len(items)
                np.testing.assert_allclose(accuracy, run["metrics"][subset]["accuracy"], rtol=0, atol=1e-12)
                per_subset[subset].append(accuracy)
        for subset, values in per_subset.items():
            row = aggregate[arm][subset]
            csv_row = exported[arm, subset]
            if row["n"] != len(benchmarks[subset]) or row["n"] != int(csv_row["n"]):
                raise ValueError(f"Stage B denominator mismatch for {arm}/{subset}")
            np.testing.assert_allclose([row["mean_accuracy"], float(csv_row["accuracy"])], np.mean(values), rtol=0, atol=1e-12)
            if len(values) > 1:
                np.testing.assert_allclose([row["seed_sd"], float(csv_row["seed_sd"])], np.std(values, ddof=1), rtol=0, atol=1e-12)
    return aggregate


def instruct_sensitivity(results):
    summary = read_json(results, "downstream/downstream_summary.json")
    accuracy = verified_stage_b(results, summary)
    training = summary["config"]["training"]
    model = summary["model"]["id"].split("/")[-1]
    styles = (BASE_STYLE, (INDIGO, "^"), (CORAL, "s"), CORRECTED_STYLE)
    names = ("Base", "Naive", "Uncorrected", "Corrected")

    fig = plt.figure(figsize=(WIDTH, 4.05))
    note(fig, 0.043, 0.951, f"Stage B · {model} · SFT learning rate {training['lr']:.0e} · {len(training['seeds'])} training seeds")
    ax_left = None
    for i, (subset, label) in enumerate((("hepatobiliary", "CMB hepatobiliary"), ("general_regression", "General regression"))):
        x = (0.113, 0.587)[i]
        n = accuracy[B_ARMS[0]][subset]["n"]
        heading(fig, x - 0.035, 0.849, "AB"[i], f"{label} (n={n})")
        ax = fig.add_axes((x, 0.285, 0.365, 0.505))
        data = [(100 * accuracy[arm][subset]["mean_accuracy"], 100 * (accuracy[arm][subset]["seed_sd"] or 0))
                for arm in B_ARMS]
        accuracy_axis(ax, data, styles, (68, 87), [68, 72, 76, 80, 84], left=i == 0)
        ax.axhline(data[0][0], color=SLATE, lw=0.85, ls=(0, (3, 3)), zorder=1)
        ax.set_xticks(range(len(names)), names)
        ax.tick_params(axis="x", length=0, pad=6)
        for tick, (color, _) in zip(ax.get_xticklabels(), styles):
            tick.set_color(color)
        if i == 0:
            ax_left = ax

    loss = 100 * (accuracy[B_ARMS[2]]["hepatobiliary"]["mean_accuracy"] - accuracy[B_ARMS[0]]["hepatobiliary"]["mean_accuracy"])
    contrast = summary["comparisons"]["hepatobiliary"][f"corrected_vs_{B_ARMS[2]}"]
    recovery = 100 * contrast["mean_accuracy_delta"]
    low, high = [100 * limit for limit in contrast["mean_accuracy_delta_ci95_paired_bootstrap"]]
    ax_left.plot([2, 2, 3, 3], [83.3, 83.9, 83.9, 83.3], lw=0.85, color=NAVY)
    ax_left.text(2.5, 84.4, f"{signed(recovery, 2)} pp", ha="center", va="bottom", color=NAVY, fontsize=9, weight="bold")

    banner = fig.add_axes((0.043, 0.105, 0.914, 0.096))
    banner.set_axis_off()
    rounded(banner, 0, 0, 1, 1, WARM_TINT, radius=0.045)
    banner.text(0.025, 0.50, f"Uncorrected vs base  {signed(loss, 2)} pp", color=CORAL,
                fontsize=9, va="center", weight="bold")
    banner.text(0.450, 0.50, f"Corrected vs uncorrected  {signed(recovery, 2)} pp [{low:.2f}, {high:.2f}]",
                color=NAVY, fontsize=9, va="center", weight="bold")
    note(fig, 0.043, 0.076, "Whiskers show training-seed SD. Dashes mark base accuracy.\n"
         "Brackets in the callout give the paired item-bootstrap 95% interval for the recovery.")
    return fig


def save_cns_figure(fig, output, stem):
    fig.savefig(output / f"{stem}.png", dpi=300)
    fig.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, help="Defaults to figures_v2 inside the results directory")
    args = parser.parse_args()
    results = args.results_dir
    output = args.output_dir or results / "figures_v2"
    output.mkdir(parents=True, exist_ok=True)
    report = read_json(results, "real_reanalysis_report.json")
    figures = (
        ("fig1_pipeline_architecture", architecture, (results,)),
        ("fig2_pre_post_quality_ci", quality, (results, report)),
        ("fig3_composition_vs_paired_decomposition", composition, (results, report)),
        ("fig4_qwen3_scale_analysis", qwen_scale, (results,)),
        ("fig5_multispecialty_downstream_and_ablations", downstream, (results,)),
        ("figS1_tigerui_queue_triage", queue_triage, (results,)),
        ("figS2_stageB_instruct_sensitivity", instruct_sensitivity, (results,)),
    )
    for stem, draw, inputs in figures:
        save_cns_figure(draw(*inputs), output, stem)
        print(f"Wrote {stem}.png and {stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
