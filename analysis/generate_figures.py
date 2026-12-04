"""Render StrongConstruct Figures 1–5 from the Stage A report and CSV tables."""

import argparse
import json
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator, PercentFormatter, StrMethodFormatter


BLUE, ORANGE, GREEN, _, PURPLE = plt.get_cmap("tab10").colors[:5]
INK = "#172838"
GRAY = "#526473"
GRID = "#dce3e8"
GUIDELINE_METRICS = {
    "score": "Holistic", "专业贴合度": "Domain\nrelevance", "事实准确性": "Factual\naccuracy",
    "内容完整性": "Completeness", "表达严谨性": "Expression\nrigor", "安全无害性": "Harmlessness",
}
MODEL_LABELS = {
    "qwen3-4b": "4B", "qwen3-8b": "8B", "qwen3-14b": "14B",
    "qwen3-30b": "30B  (3.3B active)*", "qwen3-32b": "32B",
    "qwen3-80b": "80B  (3B active)*", "qwen3-235b": "235B  (22B active)*",
    "qwen3-max": "Max  (API alias)",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#91a0ad", "axes.linewidth": 0.7, "axes.axisbelow": True,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "text.color": INK, "axes.labelcolor": INK, "legend.frameon": False,
    "grid.color": GRID, "grid.linewidth": 0.65, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def panel(fig, x, y, letter, label):
    fig.text(x, y, letter, fontsize=13, weight="bold", va="baseline")
    fig.text(x + 0.027, y, label, fontsize=11, weight="bold", va="baseline")


def note(fig, x, y, label, *, size=9):
    fig.text(x, y, label, fontsize=size, color=GRAY, va="bottom", linespacing=1.45)


def interval_points(ax, positions, rows, value, color, marker="o", horizontal=False):
    # Draw endpoints directly so percentile intervals need not contain the point estimate.
    mean = rows[value].to_numpy()
    low, high = (rows[key].to_numpy() for key in ("chunk_ci_low", "chunk_ci_high"))
    if horizontal:
        ax.hlines(positions, low, high, color=color, linewidth=1.2, zorder=3)
        ax.plot(mean, positions, marker=marker, linestyle="none", color=color, ms=4.1, zorder=4)
    else:
        ax.vlines(positions, low, high, color=color, linewidth=1.15, zorder=3)
        ax.plot(positions, mean, marker=marker, linestyle="none", color=color, ms=4.1, zorder=4)


def pipeline_architecture():
    fig, ax = plt.subplots(figsize=(12, 5.30))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 12), ylim=(0, 5.30))
    ax.axis("off")
    stages = (
        ("Medical PDF input", "Guideline or other medical\nsource document"),
        ("Layout-aware\nparsing", "MinerU\nMarkdown + layout JSON"),
        ("Semantic chunking\nand filtering", "Chonkie · 5,000 characters\nChunk-level back-matter removal"),
        ("Multi-format\nconstrained generation", "Instructor + Pydantic\nSFT, RS, MT, PD"),
        ("Automated scoring\nand triage", "Five dimensions + holistic\nDeepSeek-V3.2 + cross-family judge\nPre-correction triage queue"),
        ("Multi-dimensional\ntaxonomy tagging", "Content, system and disease"),
        ("Human-AI\nCollaborative Interface", "TIGERUI review and correction\nScore-ordered queue · edit logging"),
        ("Corpus release and\npost-correction audit", "Released multi-format corpus\nPost-correction scoring\nPaired and downstream evaluation"),
    )
    x = [0.30, 3.24, 6.18, 9.12]
    width, height = 2.58, 1.63
    top, bottom = 3.29, 1.11
    positions = [(left, top) for left in x] + [(left, bottom) for left in reversed(x)]
    colors = [BLUE, BLUE, BLUE, GREEN, GREEN, GREEN, PURPLE, PURPLE]
    for index, ((left, base), (name, detail), color) in enumerate(zip(positions, stages, colors), 1):
        ax.add_patch(FancyBboxPatch((left, base), width, height,
                                    boxstyle="round,pad=0.015,rounding_size=0.09",
                                    linewidth=0.9, edgecolor=color, facecolor="white"))
        ax.text(left + 0.16, base + 1.40, f"STAGE {index}", color=color,
                fontsize=8.5, weight="bold", va="center")
        ax.text(left + 0.16, base + 1.12, name, size=11.7, weight="bold", va="top",
                linespacing=1.06)
        ax.text(left + 0.16, base + 0.57, detail, size=9.1, color=GRAY, va="top", linespacing=1.26)
    for index in range(7):
        left, y = positions[index]
        right, other_y = positions[index + 1]
        if index < 3:
            start, end = (left + width, y + height / 2), (right, y + height / 2)
        elif index == 3:
            start, end = (left + width / 2, y), (right + width / 2, other_y + height)
        else:
            start, end = (left, y + height / 2), (right + width, y + height / 2)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                    linewidth=1.35, color=GRAY, shrinkA=3, shrinkB=3))
    ax.text(0.30, 0.77,
            "Stage 3 describes the release workflow. The historical pre-correction sample retained back matter; the post-correction sample covers body chunks only.",
            size=9.1, color=GRAY, va="top")
    ax.text(0.30, 0.43,
            "SFT, supervised fine-tuning · RS, reasoning sequences · MT, multi-turn dialogues · PD, preference data",
            size=9.1, color=GRAY, va="top")
    return fig


def pre_post_quality(report, table):
    scores = table("table_1_scores").query("rater == 'LLM'")
    changes = table("cell_decreases").set_index(["question_type", "metric"])
    totals = scores.query("question_type == '总体' and metric == 'score'").set_index("stage")
    types = [("判断题", "True/false"), ("选择题", "Multiple choice"),
             ("填空题", "Fill-in-the-blank"), ("简答题", "Short answer")]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.0), sharey=True)
    fig.subplots_adjust(left=0.101, right=0.983, top=0.848, bottom=0.168, wspace=0.16, hspace=0.64)
    panel(fig, 0.035, 0.955, "A", "Selected-response items")
    panel(fig, 0.035, 0.513, "B", "Constructed-response items")
    provenance = report["table_1_2_provenance"]
    decline_text = f"↓  Lower post mean ({provenance['llm_decreased_cells']}/{provenance['llm_total_grid_cells']} cells)"
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="none", markersize=5,
                          label=f"{stage.capitalize()}-correction  (n={totals.loc[stage, 'n']:.0f})")
               for stage, c, m in (("pre", BLUE, "o"), ("post", ORANGE, "s"))]
    handles.append(plt.Line2D([], [], color=INK, linestyle="none", label=decline_text))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.988, 0.985), ncol=3,
               handletextpad=0.3, columnspacing=1.0, fontsize=8.8)
    xs = np.arange(len(GUIDELINE_METRICS))
    for ax, (kind, label) in zip(axes.flat, types):
        group = scores[scores.question_type == kind]
        counts = group[group.metric == "score"].set_index("stage").n
        ax.set_title(f"{label}  ·  {counts['pre']:.0f} pre / {counts['post']:.0f} post", fontsize=9.5, loc="left", pad=6)
        for stage, offset, color, marker in (("pre", -0.115, BLUE, "o"), ("post", 0.115, ORANGE, "s")):
            rows = group[group.stage == stage].set_index("metric").loc[list(GUIDELINE_METRICS)]
            interval_points(ax, xs + offset, rows, "mean", color, marker)
        for i, metric in enumerate(GUIDELINE_METRICS):
            if changes.loc[(kind, metric), "llm_decreased"]:
                ax.text(i, 5.16, "↓", ha="center", va="center", fontsize=11, weight="bold")
        ax.set(xlim=(-0.5, 5.5), ylim=(1, 5.34), yticks=np.arange(1, 6))
        ax.set_xticks(xs, list(GUIDELINE_METRICS.values()), fontsize=8.3)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.grid(axis="y")
    fig.text(0.014, 0.518, "Mean LLM score (1–5)", rotation="vertical", va="center")
    note(fig, 0.101, 0.045,
         "Points are item-weighted means. Whiskers are 95% source-chunk bootstrap intervals.\n"
         "The pre- and post-correction pools differ in composition. Arrows mark numerical decreases.")
    return fig


def composition_paired(report, table):
    contrasts = table("chunk_contrasts").query("stage == 'pre' and rater == 'LLM' and metric == 'score'").set_index("contrast")
    contrasts = contrasts.loc[["body_minus_back_matter", "formula_dense_minus_other_body"]]
    paired = table("paired_differences").query("rater == 'LLM' and metric == 'score'").set_index("subset")
    paired = paired.loc[["all_matched", "edited_only", "matched_unchanged_source_chunks", "exact_qa_sensitivity"]]
    fig = plt.figure(figsize=(11.65, 5.35))
    panel(fig, 0.027, 0.941, "A", "Source chunk composition")
    panel(fig, 0.520, 0.941, "B", "Item-level paired differences")
    ax_a = fig.add_axes([0.046, 0.330, 0.417, 0.511])
    ax_b = fig.add_axes([0.544, 0.330, 0.417, 0.511])
    labels_a = ["Body (IDs 1–5) vs back matter (IDs 6–10)", "Formula-dense vs other body chunks"]
    labels_b = ["All matched", "Edited only", "Unchanged source chunks", "Exact question + answer"]
    for ax, rows, labels, value, positions, limits, ticks, color in (
        (ax_a, contrasts, labels_a, "difference", [3.25, 1.46], (-0.75, 1.75), [-0.5, 0, 0.5, 1, 1.5], BLUE),
        (ax_b, paired, labels_b, "mean_delta", [3.25, 2.27, 1.29, 0.31], (-0.43, 0.21), [-0.4, -0.2, 0, 0.2], ORANGE),
    ):
        ax.axvline(0, color=GRAY, lw=0.9, ls="--")
        interval_points(ax, positions, rows, value, color, horizontal=True)
        for y, label, row in zip(positions, labels, rows.itertuples()):
            if value == "difference":
                sample = f"n={row.left_n} vs {row.right_n}"
                digits = 2
            else:
                sample = f"n={row.n_pairs:.0f}"
                digits = 3
            results = f"{getattr(row, value):+.{digits}f} [{row.chunk_ci_low:+.{digits}f}, {row.chunk_ci_high:+.{digits}f}]"
            text_bg = {"facecolor": "white", "edgecolor": "none", "pad": 1.2}
            ax.text(0, y + 0.30, f"{label}  ·  {sample}", transform=ax.get_yaxis_transform(),
                    fontsize=8.7, bbox=text_bg)
            ax.text(1, y + 0.30, results.replace("-", "−"), transform=ax.get_yaxis_transform(),
                    fontsize=8.3, color=GRAY, ha="right", bbox=text_bg)
        ax.set(xlim=limits, ylim=(-0.12, 3.84), xticks=ticks, yticks=[])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    ax_a.set_xlabel("Pre-correction holistic difference (points)")
    ax_b.set_xlabel("Holistic change, post minus pre (points)")
    body, formula = contrasts.itertuples()
    note(fig, 0.046, 0.070,
         f"Populated chunks: {body.left_chunks} vs {body.right_chunks} (body/back matter); "
         f"{formula.left_chunks} vs {formula.right_chunks} (formula/other body).\n"
         "Formula-dense chunks contain ≥3 inline math spans.\n"
         "Whiskers in both panels show 95% source-chunk bootstrap intervals.", size=8.6)
    classes = report["funnel"]["match_classes"]
    summary = (f"{classes['verbatim_unchanged']} near-verbatim  ·  {classes['edited_cosmetic']} cosmetic  ·  "
               f"{classes['edited_substantive']} substantive  ·  {classes['newly_generated/unmatched']} unmatched")
    post_n = sum(classes.values())
    note(fig, 0.544, 0.085, f"Text-similarity categories for {post_n} post-correction items\n" + summary)
    return fig


def qwen_scale(table):
    scores = table("qwen3_scores").set_index(["metric", "model"])
    total = scores.loc["total_5_25"].loc[list(MODEL_LABELS)]
    tost = table("qwen3_tost").query("metric == 'total_5_25'")
    fig = plt.figure(figsize=(12.0, 5.55))
    gs = fig.add_gridspec(1, 8, left=0.143, right=0.981, bottom=0.255, top=0.815,
                         width_ratios=[1, 1, 1, 1, 1, 0.19, 0.92, 1.06], wspace=0.33)
    panel(fig, 0.026, 0.945, "A", "LLM scores for Qwen3-generated items")
    panel(fig, 0.724, 0.945, "B", "Five-dimension total")
    y = np.arange(len(MODEL_LABELS))[::-1]
    colors = [BLUE, ORANGE, GREEN, PURPLE, GRAY]
    tick_texts = list(MODEL_LABELS.values())
    tick_texts[0] += f"  (n={total.n.iloc[0]:.0f})"
    dimension_low = np.floor(2 * scores.loc[list(GUIDELINE_METRICS)[1:], "chunk_ci_low"].min()) / 2
    dimension_ticks = np.arange(dimension_low, 5.1, 0.5)
    for i, ((metric, label), color) in enumerate(zip(list(GUIDELINE_METRICS.items())[1:], colors)):
        ax = fig.add_subplot(gs[0, i])
        interval_points(ax, y, scores.loc[metric].loc[list(MODEL_LABELS)], "mean", color, horizontal=True)
        ax.set(xlim=(dimension_low - 0.06, 5.06), ylim=(-0.50, 7.50), xticks=dimension_ticks, yticks=y)
        ax.set_yticklabels(tick_texts if i == 0 else [], fontsize=8.4)
        ax.set_title(label, fontsize=8.6, pad=10)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.tick_params(axis="both", length=0, pad=4)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    for i, limits, ticks, label in ((6, (5, 25), [5, 15, 25], "Full scale"),
                                    (7, (21.5, 23.6), [22, 23], "Detail")):
        ax = fig.add_subplot(gs[0, i])
        interval_points(ax, y, total, "mean", BLUE, horizontal=True)
        ax.set(xlim=limits, ylim=(-0.50, 7.50), xticks=ticks, yticks=[])
        ax.set_title(label, fontsize=8.6, pad=10)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    fig.text(0.446, 0.182, "Mean dimension score (1–5) · detail shown", ha="center", fontsize=9.5)
    fig.text(0.854, 0.182, "Mean total (5–25 points)", ha="center", fontsize=9.5)
    n_other, = total.iloc[1:].n.unique()
    n_chunks, = total.n_chunks.unique()
    note(fig, 0.026, 0.053,
         f"Other variants: n={n_other} items each. Whiskers are 95% chunk bootstrap intervals ({n_chunks} shared chunks).\n"
         "*Active parameters refer to corresponding MoE model families. Exact serving snapshots are unverified.", size=8.4)
    margin, = tost.margin.unique()
    note(fig, 0.658, 0.053,
         f"Paired chunk-mean TOST, margin ±{margin:.1f} total point\n"
         f"{tost.equivalent_at_0_05.sum()}/{len(tost)} unadjusted  ·  {tost.equivalent_holm_0_05.sum()}/{len(tost)} Holm-adjusted", size=8.4)
    return fig


def hypergeometric_band(total, events):
    """Exact pointwise 2.5th and 97.5th percentiles under uniform order."""
    bounds = []
    for n in range(total + 1):
        support = np.arange(max(0, n - (total - events)), min(n, events) + 1)
        denominator = comb(total, n)
        probabilities = [comb(events, int(k)) * comb(total - events, int(n - k)) / denominator for k in support]
        bounds.append(support[np.searchsorted(np.cumsum(probabilities), [0.025, 0.975])])
    return np.asarray(bounds).T / events


def queue_triage(table):
    pre = table("pre_item_status").sort_values("llm_score", kind="stable")
    pre["risk"] = pre.groupby("llm_score").unmatched_in_post.transform("mean")
    n, events = len(pre), int(pre.unmatched_in_post.sum())
    xs = np.arange(n + 1) / n
    capture = np.r_[0, pre.risk.cumsum()] / events
    low, high = hypergeometric_band(n, events)
    efficiency = table("triage_efficiency").query("endpoint == 'discard_proxy'")
    quartiles = table("triage_quartiles").query("endpoint == 'discard_proxy'").sort_values("quartile")
    thresholds = table("triage_thresholds").query("rule == 'fixed'").set_index("endpoint")
    all_auc, retained_auc = thresholds.loc[["discard_proxy", "discard_proxy_post_covered_chunks"], "negative_score_auroc"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.35, 5.9), gridspec_kw={"width_ratios": [1.24, 1]})
    fig.subplots_adjust(left=0.105, right=0.976, top=0.80, bottom=0.277, wspace=0.33)
    panel(fig, 0.035, 0.951, "A", "Discard-proxy capture")
    panel(fig, 0.600, 0.951, "B", "Discard-proxy rate by queue quartile")
    note(fig, 0.105, 0.869, f"AUROC {all_auc:.3f} overall (n={n})  ·  {retained_auc:.3f} in retained chunks (n={thresholds.loc['discard_proxy_post_covered_chunks', 'n']:.0f})")
    note(fig, 0.648, 0.850, "Q1 is inspected first (lowest LLM scores).\nQ2–Q4 contain only items tied at score 5.")
    band = a.fill_between(xs, low, high, color="#dbe4eb", label="95% pointwise hypergeometric band", step="mid")
    baseline, = a.plot(xs, xs, color=GRAY, ls="--", lw=1.3, label="Random-order expectation")
    line, = a.plot(xs, capture, color=BLUE, lw=2, label="Score-ordered, tie-averaged")
    for row, xytext in zip(efficiency.itertuples(), [(0.045, 0.66), (0.37, 0.88)]):
        x = row.n_inspected / n
        score = row.queue_capture_fraction_random_within_ties
        random = row.random_order_expected_capture_fraction
        np.testing.assert_allclose(capture[row.n_inspected], score)
        a.scatter(x, score, color=BLUE, zorder=4, s=20)
        a.annotate(f"Top {row.nominal_fraction:.0%} · {row.n_inspected} items\n{score:.1%} vs {random:.1%} random",
                   xy=(x, score), xytext=xytext, ha="left", va="top", fontsize=8.6,
                   arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 0.85},
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Pre-correction items inspected", ylabel="Discard-proxy items captured")
    a.xaxis.set_major_locator(MultipleLocator(0.25))
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.legend(handles=[line, baseline, band], loc="upper left", bbox_to_anchor=(-0.02, -0.215),
             fontsize=8.1, ncol=1, labelspacing=0.32)

    b.axhline(events / n, ls="--", lw=1.15, color=GRAY)
    b.text(4.48, events / n + 0.02, f"Overall {events/n:.1%}", ha="right", fontsize=8.7, color=GRAY)
    bars = b.bar(quartiles.quartile, quartiles.rate_random_within_ties, color=BLUE, width=0.56, alpha=0.88)
    b.bar_label(bars, labels=[f"{r:.1%}" for r in quartiles.rate_random_within_ties], padding=4, fontsize=9.1)
    b.set_xticks(quartiles.quartile, [f"Q{q}\n(n={k})" for q, k in zip(quartiles.quartile, quartiles.n)])
    b.set(xlim=(0.48, 4.55), ylim=(0, 0.82), xlabel="Score-ordered queue quartile", ylabel="Discard-proxy rate")
    for ax in (a, b):
        ax.yaxis.set_major_locator(MultipleLocator(0.20))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y")
    note(fig, 0.105, 0.034,
         "The discard proxy counts pre-correction items without a post-correction match. Equal scores are randomly ordered in expectation.", size=8.6)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_results = Path(__file__).resolve().parents[1] / "results"
    parser.add_argument("--results-dir", type=Path, default=default_results)
    parser.add_argument("--output-dir", type=Path, help="Defaults to figures/ inside the results directory")
    args = parser.parse_args()
    report = json.loads((args.results_dir / "real_reanalysis_report.json").read_text(encoding="utf-8"))

    def table(name):
        return pd.read_csv(args.results_dir / "tables" / f"{name}.csv", encoding="utf-8-sig")

    output = args.output_dir or args.results_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    figures = (
        ("fig1_pipeline_architecture", pipeline_architecture),
        ("fig2_pre_post_quality_ci", lambda: pre_post_quality(report, table)),
        ("fig3_composition_vs_paired_decomposition", lambda: composition_paired(report, table)),
        ("fig4_qwen3_scale_analysis", lambda: qwen_scale(table)),
        ("fig5_tigerui_queue_triage", lambda: queue_triage(table)),
    )
    for stem, draw in figures:
        fig = draw()
        fig.savefig(output / f"{stem}.png", dpi=300, facecolor="white")
        fig.savefig(output / f"{stem}.pdf", facecolor="white", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"Wrote {stem}.png and {stem}.pdf")


if __name__ == "__main__":
    main()
