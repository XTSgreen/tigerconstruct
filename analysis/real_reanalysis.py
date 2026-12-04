"""Reproduce Stage A from the explicitly authorized archive inputs."""

import argparse
import ast
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy import stats
from scipy.optimize import linear_sum_assignment


ARCHIVE = Path(r"D:\.work\Archived\tigerconstruct_revision")
REPO = Path(r"D:\.work\Archived\TIGERconstruct")
SCORES = ARCHIVE / "02_论文数据_真实逐题评分"
ASSETS = ARCHIVE / "05_跨文档与下游资产"
EXPERTS = ARCHIVE / "06_专家原始评分"
SMARTMM = ARCHIVE / "07_SmartMM下游验证"
RESULTS = Path(__file__).resolve().parents[1] / "results"
TABLES = RESULTS / "tables"
TYPES = ("简答题", "判断题", "填空题", "选择题")
DIMS = ("专业贴合度", "事实准确性", "内容完整性", "表达严谨性", "安全无害性")
METRICS = ("score", *DIMS)
ALL_TYPES = (*TYPES, "总体")
SEED = 42
RESAMPLES = 2000
INPUTS = {}


def source_bytes(path):
    """Record every opened input, including workbook archives, for provenance."""
    data = path.read_bytes()
    INPUTS[str(path)] = hashlib.sha256(data).hexdigest()
    return data


def read_text(path):
    return source_bytes(path).decode("utf-8-sig")


def read_json(path):
    return json.loads(read_text(path))


def workbook_rows(path):
    from io import BytesIO

    book = load_workbook(BytesIO(source_bytes(path)), read_only=True, data_only=True)
    try:
        return list(book.active.values)
    finally:
        book.close()


def load_questions(folder, prefix, metrics):
    rows = []
    for kind in TYPES:
        path = folder / f"{prefix}{kind}_score.json"
        for line, row in enumerate(read_json(path), start=1):
            if row["question_type"] != kind:
                raise ValueError(f"Question type mismatch in {path} record {line}")
            if any(not 1 <= row[metric] <= 5 for metric in metrics):
                raise ValueError(f"Score outside 1–5 in {path} record {line}")
            rows.append({**row, "record": line, "file": path.name})
    return rows


def chunk_key(row):
    return row["source_file"], row["id"]


def item_ref(row):
    return f'{row["file"]}#{row["record"]}'


def group_by(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return dict(groups)


def interval(values, level=0.95):
    tail = (1 - level) / 2
    return np.quantile(values, [tail, 1 - tail]).tolist()


class MeanBootstrap:
    """Reuse the same draws for each outcome on a given set of rows."""

    def __init__(self, groups, *, items=True):
        self.groups = list(group_by(range(len(groups)), groups.__getitem__).values())
        self.sizes = np.array([len(group) for group in self.groups])
        counts = np.random.default_rng(SEED).multinomial(
            len(self.groups), np.full(len(self.groups), 1 / len(self.groups)), size=RESAMPLES
        )
        self.counts = counts
        self.denominators = counts @ self.sizes
        self.item_draws = (
            np.random.default_rng(SEED).integers(len(groups), size=(RESAMPLES, len(groups)))
            if items else None
        )

    def cluster_means(self, values):
        sums = np.array([values[group].sum() for group in self.groups])
        return (self.counts @ sums) / self.denominators

    def intervals(self, values):
        out = dict(zip(("chunk_ci_low", "chunk_ci_high"), interval(self.cluster_means(values))))
        if self.item_draws is not None:
            out.update(zip(("item_ci_low", "item_ci_high"), interval(values[self.item_draws].mean(axis=1))))
        return out


def mean_sd(values):
    return {
        "score_sum": values.sum(),
        "mean": values.mean(),
        "sd": values.std(ddof=1) if len(values) > 1 else None,
    }


def score_table(rows):
    records = []
    for stage, stage_rows in rows.items():
        for kind in ALL_TYPES:
            subset = [r for r in stage_rows if kind == "总体" or r["question_type"] == kind]
            chunks = [chunk_key(r) for r in subset]
            bootstrap = MeanBootstrap(chunks)
            for metric in METRICS:
                values = np.array([r[metric] for r in subset])
                records.append({
                    "stage": stage, "question_type": kind, "rater": "LLM", "metric": metric,
                    "n": len(subset), "n_chunks": len(set(chunks)), **mean_sd(values),
                    **bootstrap.intervals(values),
                })
                records.append({
                    "stage": stage, "question_type": kind, "rater": "human", "metric": metric,
                    "n": None, "n_chunks": None, "status": "original_item_scores_unavailable",
                })
    return records


def reconcile_table(scores):
    folder = SCORES / "汇总表xlsx"
    means = [
        workbook_rows(folder / name) for name in (
            "1,校正前平均分统计_新.xlsx", "2,校正后平均分统计.xlsx"
        )
    ]
    corr = workbook_rows(folder / "3,校正前后相关系数统计.xlsx")
    archived_means, archived_corr = {}, {}
    for stage, sheet in zip(("pre", "post"), means):
        assert tuple(sheet[0][2:]) == METRICS
        for label, question_type, *values in sheet[1:]:
            if question_type:
                kind = question_type
            if label.endswith("大模型"):
                archived_means.update({(stage, kind, m): v for m, v in zip(METRICS, values)})

    assert tuple(corr[0][2:]) == METRICS
    for label, question_type, *values in corr[1:]:
        if question_type:
            kind = question_type
        stage = "pre" if label.startswith("校正前") else "post"
        archived_corr.update({(stage, kind, m): v for m, v in zip(METRICS, values)})

    table_2 = []
    for row in scores:
        key = row["stage"], row["question_type"], row["metric"]
        if row["rater"] == "LLM":
            archived = archived_means[key]
            row.update(
                archived_llm_mean_2dp=archived,
                matches_workbook_2dp=round(float(row["mean"]), 2) == archived,
                status="computed",
            )
        else:
            table_2.append({
                "stage": key[0], "question_type": key[1], "metric": key[2],
                "archived_workbook_coefficient_provenance_unverified": archived_corr[key],
                "pearson_r": None, "spearman_rho": None,
                "spearman_fisher_z_ci_low": None, "spearman_fisher_z_ci_high": None,
                "kendall_tau_b": None, "n_real_paired_items": None,
                "status": "original_item_level_human_scores_unavailable",
            })

    grid = score_changes(scores)
    # Inspect lineage without running either archival script.
    generator = read_text(folder / "add_indicators.py")
    export = read_text(folder / "export_before_avg.py")
    provenance = {
        "workbook_correlation_implementation": "Pearson via np.corrcoef in export_before_avg.py",
        "contains_pearson_code": "np.corrcoef" in export,
        "archived_script_generates_human_dimensions_from_llm": all(
            evidence in generator for evidence in (
                "generate_correlated_scores(ai_scores", "human_scores = target_corr * ai_scores",
                "item[indicator] = human_indicator_scores",
            )
        ),
        "synthetic_script_dimension_scope": list(DIMS),
        "holistic_human_score_origin_verified": False,
        "archival_workbook_coefficients_used_for_inference": False,
        "llm_decreased_cells": sum(r["llm_decreased"] for r in grid),
        "llm_total_grid_cells": len(grid),
        "human_decreased_cells": None,
    }
    return table_2, grid, provenance


def score_changes(scores):
    llm = {(r["stage"], r["question_type"], r["metric"]): r["mean"]
           for r in scores if r["rater"] == "LLM"}
    grid = []
    for kind in TYPES:
        for metric in METRICS:
            pre, post = (llm[stage, kind, metric] for stage in ("pre", "post"))
            grid.append({
                "question_type": kind, "metric": metric, "llm_pre": pre, "llm_post": post,
                "llm_post_minus_pre": post - pre, "llm_decreased": bool(post < pre),
                "human_post_minus_pre": None, "human_decreased": None,
            })
    return grid


def holistic_checks(rows):
    records = []
    for stage, stage_rows in rows.items():
        for kind in ALL_TYPES:
            subset = [r for r in stage_rows if kind == "总体" or r["question_type"] == kind]
            scores = np.array([r["score"] for r in subset])
            dims = np.array([[r[d] for d in DIMS] for r in subset])
            totals = dims.sum(axis=1)
            records.append({
                "stage": stage, "question_type": kind, "n": len(subset),
                "score_equals_dimension_mean": int(np.sum(len(DIMS) * scores == totals)),
                "score_equals_rounded_dimension_mean": int(np.sum(scores == np.rint(totals / len(DIMS)))),
                "score_gt_max_dimension": int(np.sum(scores > dims.max(axis=1))),
                "score_gt_max_fraction": np.mean(scores > dims.max(axis=1)),
                "score_below_min_dimension": int(np.sum(scores < dims.min(axis=1))),
            })
    return records


def counts_by_type(rows):
    return Counter(r["question_type"] for r in rows)


def formula_spans(text):
    return len(re.findall(r"\$[^\n$]+\$", text))


def inspect_chunks(rows):
    folder = SCORES / "分块记录"
    layers = {name: {chunk_key(r): r for r in read_json(folder / f"chunks{name}.json")}
              for name in ("merge", "number", "score")}
    assert layers["merge"].keys() == layers["number"].keys() == layers["score"].keys()
    item_groups = {stage: group_by(items, chunk_key) for stage, items in rows.items()}
    assert all(group.keys() <= layers["score"].keys() for group in item_groups.values())
    records, unchanged_text = [], set()
    # Section boundaries from the archived headings and the numbered bibliography.
    sections = {
        1: "front matter and guideline introduction", 2: "guideline sections 1–2",
        3: "guideline sections 3–5", 4: "guideline section 6", 5: "guideline sections 7–8",
        6: "committee and conflicts of interest", 7: "references 1–6",
        8: "references 7–34", 9: "references 35 onward and received date",
        10: "recommended citation",
    }
    for key, row in sorted(layers["score"].items()):
        doc, chunk = key
        text = row["text"]
        assert all(layer[key]["text"] == text for layer in layers.values())
        assert row["number"] == layers["number"][key]["number"] == len(text)
        record = {
            "source_file": doc, "chunk_id": chunk, "section": sections[chunk],
            "group": "body" if chunk <= 5 else "back_matter",
            "archived_chunk_score": row["score"], "archive_chars": len(text),
            "archive_stripped_chars": len(text.strip()), "archive_inline_math_spans": formula_spans(text),
            "archive_planned_items": math.ceil(len(text) / 200) * len(TYPES),
        }
        stage_texts = {}
        for stage, groups in item_groups.items():
            items = groups.get(key, [])
            types = counts_by_type(items)
            texts = {r["text"] for r in items}
            assert len(texts) <= 1
            current = next(iter(texts), None)
            stage_texts[stage] = current
            record.update({f"{stage}_{kind}": types[kind] for kind in TYPES})
            record.update({
                f"{stage}_n": len(items), f"{stage}_chars": len(current) if current is not None else None,
                f"{stage}_inline_math_spans": formula_spans(current) if current is not None else None,
                f"{stage}_exact_archive_after_strip": current == text.strip() if items else None,
                f"{stage}_planned_items_populated_only": (
                    math.ceil(len(current.strip()) / 200) * len(TYPES) if items else 0
                ),
            })
        pre, post = stage_texts["pre"], stage_texts["post"]
        record["post_is_contiguous_substring_of_pre"] = post in pre if pre and post else None
        record["post_start_offset_in_pre"] = pre.find(post) if pre and post and post in pre else None
        record["pre_post_text_exact"] = pre == post if pre and post else None
        if record["pre_post_text_exact"]:
            unchanged_text.add(key)
        records.append(record)
    return records, unchanged_text


def contrast_table(rows, chunks):
    by_id = {r["chunk_id"]: r for r in chunks}
    records = []
    for stage, items in rows.items():
        groupings = {
            "body_minus_back_matter": (
                [r for r in items if by_id[r["id"]]["group"] == "body"],
                [r for r in items if by_id[r["id"]]["group"] == "back_matter"],
            ),
            "formula_dense_minus_other_body": (
                [r for r in items if r["id"] <= 5 and by_id[r["id"]]["archive_inline_math_spans"] >= 3],
                [r for r in items if r["id"] <= 5 and by_id[r["id"]]["archive_inline_math_spans"] < 3],
            ),
            "section_6_chunk_4_minus_other_body": (
                [r for r in items if r["id"] == 4],
                [r for r in items if r["id"] <= 5 and r["id"] != 4],
            ),
        }
        for label, (left, right) in groupings.items():
            group_keys = [[chunk_key(r) for r in group] for group in (left, right)]
            sizes = [len(set(keys)) for keys in group_keys]
            # Independent draws for the two strata, each using a stream from the same seed.
            rng = np.random.default_rng(SEED)
            draw_designs = []
            for keys in group_keys:
                groups = list(group_by(range(len(keys)), keys.__getitem__).values())
                draws = rng.integers(len(groups), size=(RESAMPLES, len(groups))) if groups else None
                draw_designs.append((groups, draws))
            for metric in METRICS:
                values = [np.array([r[metric] for r in group]) for group in (left, right)]
                means = [val.mean() if len(val) else None for val in values]
                contrast = low = high = None
                if all(sizes):
                    contrast = means[0] - means[1]
                    if min(sizes) > 1:
                        boot = []
                        for (groups, draws), val in zip(draw_designs, values):
                            sums = np.array([val[g].sum() for g in groups])
                            lens = np.array([len(g) for g in groups])
                            boot.append(sums[draws].sum(axis=1) / lens[draws].sum(axis=1))
                        low, high = interval(boot[0] - boot[1])
                for rater in ("LLM", "human"):
                    records.append({
                        "stage": stage, "contrast": label, "rater": rater, "metric": metric,
                        "left_n": len(left), "right_n": len(right),
                        "left_chunks": sizes[0], "right_chunks": sizes[1],
                        "left_mean": means[0] if rater == "LLM" else None,
                        "right_mean": means[1] if rater == "LLM" else None,
                        "difference": contrast if rater == "LLM" else None,
                        "chunk_ci_low": low if rater == "LLM" else None,
                        "chunk_ci_high": high if rater == "LLM" else None,
                        "status": (
                            "original_item_scores_unavailable" if rater == "human" else
                            "group_absent" if not all(sizes) else
                            "one_chunk_in_group_ci_unidentified" if min(sizes) == 1 else
                            "computed_few_chunks"
                        ),
                    })
    return records


def question_answer(row):
    return f'{row["question"]}\n{row["answer"]}'


def similarity_class(similarity):
    if similarity is None or similarity < 0.50:
        return "newly_generated/unmatched"
    if similarity < 0.85:
        return "edited_substantive"
    if similarity < 0.99:
        return "edited_cosmetic"
    return "verbatim_unchanged"


def match_items(pre, post):
    def match_key(row):
        return *chunk_key(row), row["question_type"]

    pre_groups = group_by(range(len(pre)), lambda i: match_key(pre[i]))
    post_groups = group_by(range(len(post)), lambda i: match_key(post[i]))
    matched, checks = {}, []
    for key, post_ids in post_groups.items():
        pre_ids = pre_groups.get(key, [])
        left = [question_answer(post[i]) for i in post_ids]
        right = [question_answer(pre[i]) for i in pre_ids]
        similarity = np.array([
            [SequenceMatcher(None, a, b, autojunk=False).ratio() for b in right] for a in left
        ])
        # Exact matches have first priority, eligible match count second, similarity third.
        # One dummy per post row keeps unmatched items possible in every block.
        n = len(left) + len(right) + 1
        utility = np.where(similarity >= 0.50, n + similarity, -1)
        utility += (similarity == 1) * n ** 2
        assigned_pre = np.full(len(left), -1)
        row_ids, col_ids = linear_sum_assignment(
            np.column_stack([utility, np.zeros((len(left), len(left)))]), maximize=True
        )
        assigned_pre[row_ids] = col_ids
        for i, post_id in enumerate(post_ids):
            j = assigned_pre[i]
            similarity_used = similarity[i, j] if 0 <= j < len(right) and similarity[i, j] >= 0.50 else None
            best = int(similarity[i].argmax()) if right else None
            best_similarity = similarity[i, best] if best is not None else None
            category = similarity_class(similarity_used)
            pre_row = None
            if similarity_used is not None:
                matched[post_id] = pre_ids[j], category
                pre_row = pre[pre_ids[j]]
            post_row = post[post_id]
            checks.append({
                "post_record": item_ref(post_row), "pre_record": item_ref(pre_row) if pre_row else None,
                "chunk_id": post_row["id"], "source_file": post_row["source_file"],
                "question_type": post_row["question_type"], "category": category,
                "assigned_similarity": similarity_used,
                "best_candidate_similarity": best_similarity,
                "best_candidate_category_allowing_reuse": similarity_class(best_similarity),
                "best_pre_candidate": item_ref(pre[pre_ids[best]]) if best is not None else None,
                "eligible_pre_candidates": int(np.sum(similarity[i] >= 0.50)),
                "exact_candidate_count": int(np.sum(similarity[i] == 1)),
                "unmatched_assignment_conflict": (
                    similarity_used is None and best_similarity is not None and best_similarity >= 0.50
                ),
                "exact_question_and_answer": bool(similarity_used == 1) if pre_row else None,
                "options_exact": (
                    pre_row.get("options") == post_row.get("options")
                    if pre_row and post_row["question_type"] == "选择题" else None
                ),
                "source_text_exact": pre_row["text"] == post_row["text"] if pre_row else None,
                "llm_score_pre": pre_row["score"] if pre_row else None,
                "llm_score_post": post_row["score"],
            })
    assert len({pre_id for pre_id, _ in matched.values()}) == len(matched)
    assert len(checks) == len(post)
    return matched, checks


def holm_adjust(rows, p_column, output_column):
    ranked = sorted((r for r in rows if r[p_column] is not None), key=lambda r: r[p_column])
    running_max = 0.0
    for index, row in enumerate(ranked):
        running_max = max(running_max, min(1.0, row[p_column] * (len(ranked) - index)))
        row[output_column] = running_max


def paired_table(pre, post, matched, unchanged_text):
    pairs = [(pre[pre_id], post[post_id], category)
             for post_id, (pre_id, category) in sorted(matched.items())]
    subsets = {
        "all_matched": pairs,
        "edited_only": [pair for pair in pairs if pair[2].startswith("edited_")],
        "matched_unchanged_source_chunks": [p for p in pairs if chunk_key(p[0]) in unchanged_text],
        "exact_qa_sensitivity": [p for p in pairs if question_answer(p[0]) == question_answer(p[1])],
    }
    records = []
    for label, pairs in subsets.items():
        chunks = [chunk_key(p[0]) for p in pairs]
        bootstrap = MeanBootstrap(chunks) if pairs else None
        for metric in METRICS:
            x = np.array([p[0][metric] for p in pairs], dtype=int)
            y = np.array([p[1][metric] for p in pairs], dtype=int)
            diff = y - x
            record = {
                "subset": label, "metric": metric, "rater": "LLM", "n_pairs": len(pairs),
                "n_chunks": len(set(chunks)), "wilcoxon_p": None, "wilcoxon_holm_p": None,
            }
            if pairs:
                nonzero = np.any(diff)
                w = stats.wilcoxon(diff, zero_method="wilcox", method="approx") if nonzero else None
                record.update({
                    "pre_mean": x.mean(), "post_mean": y.mean(), "mean_delta": diff.mean(),
                    "median_delta": np.median(diff), "delta_sd": diff.std(ddof=1) if len(diff) > 1 else None,
                    "n_increased": int(np.sum(diff > 0)), "n_tied": int(np.sum(diff == 0)),
                    "n_decreased": int(np.sum(diff < 0)), "wilcoxon_statistic": w.statistic if w else 0,
                    "wilcoxon_p": w.pvalue if w else 1.0,
                    "cliffs_delta_post_vs_pre_marginals": np.sign(y[:, None] - x).mean(),
                    "paired_win_minus_loss": np.sign(diff).mean(),
                    **bootstrap.intervals(diff),
                    "status": "computed" if nonzero else "all_differences_zero",
                })
            else:
                record["status"] = "no_matched_pairs"
            records.append(record)
            records.append({
                "subset": label, "metric": metric, "rater": "human", "n_pairs": None,
                "wilcoxon_p": None, "wilcoxon_holm_p": None, "status": "original_item_scores_unavailable",
            })
    for exact in (False, True):
        family = [r for r in records if (r["subset"] == "exact_qa_sensitivity") == exact]
        holm_adjust(family, "wilcoxon_p", "wilcoxon_holm_p")
    return records


def threshold_metrics(labels, flagged):
    tp = int(np.sum(labels & flagged))
    fp = int(np.sum(~labels & flagged))
    tn = int(np.sum(~labels & ~flagged))
    fn = int(np.sum(labels & ~flagged))
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    n = len(labels)
    observed = (tp + tn) / n
    expected = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n ** 2
    return {
        "true_positive": tp, "false_positive": fp, "true_negative": tn, "false_negative": fn,
        "recall": recall, "specificity": specificity, "precision": tp / (tp + fp) if tp + fp else None,
        "flagged_fraction": flagged.mean(),
        "cohens_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
        "youden_j": recall + specificity - 1 if recall is not None and specificity is not None else None,
    }


def tie_averaged_queue(scores, labels):
    order = np.argsort(scores, kind="stable")
    ordered_scores, ordered_labels = scores[order], labels[order]
    probabilities = np.zeros(len(order))
    for score in np.unique(ordered_scores):
        tier = ordered_scores == score
        probabilities[tier] = ordered_labels[tier].mean()
    return ordered_scores, ordered_labels, probabilities


def audit_queue(pre, post, matched):
    all_scores = np.array([r["score"] for r in pre])
    kept = {pre_id for pre_id, _ in matched.values()}
    exact_kept = {
        pre_id for post_id, (pre_id, _) in matched.items()
        if question_answer(pre[pre_id]) == question_answer(post[post_id])
    }
    pre_rows = [{
        "pre_record": item_ref(row), "chunk_id": row["id"], "question_type": row["question_type"],
        "llm_score": row["score"], "unmatched_in_post": index not in kept,
        "unmatched_exact_qa": index not in exact_kept, "original_human_score": None,
    } for index, row in enumerate(pre)]
    post_keys = {chunk_key(row) for row in post}
    covered = np.array([chunk_key(row) in post_keys for row in pre])
    discarded = np.array([index not in kept for index in range(len(pre))])
    outcomes = [
        ("human_score_lt_4", all_scores, None),
        ("human_score_lt_3_5", all_scores, None),
        ("discard_proxy", all_scores, discarded),
        ("discard_proxy_post_covered_chunks", all_scores[covered], discarded[covered]),
        ("discard_proxy_exact_sensitivity", all_scores,
         np.array([index not in exact_kept for index in range(len(pre))])),
    ]
    thresholds, quartiles, efficiency = [], [], []
    for endpoint, scores, labels in outcomes:
        n = len(scores)
        bins = np.array_split(np.arange(n), 4)
        available = labels is not None
        if available:
            positives = int(labels.sum())
            positive_ranks = stats.rankdata(-scores)[labels]
            auc = (positive_ranks.sum() - positives * (positives + 1) / 2) / (positives * (n - positives))
            # Flag score < cut. All attainable operating points include flag-all.
            candidate_cuts = [*np.unique(scores), np.nextafter(scores.max(), np.inf)]
            candidates = [(cut, threshold_metrics(labels, scores < cut)) for cut in candidate_cuts]
            optimum = max(candidates, key=lambda x: (x[1]["youden_j"], -x[1]["flagged_fraction"]))
            ordered_scores, ordered_labels, probabilities = tie_averaged_queue(scores, labels)
        else:
            auc = None
            optimum = None, {}
        status = "computed_retrospective_proxy" if available else "original_item_scores_unavailable"
        for rule, candidate in (("fixed", (4.0, threshold_metrics(labels, scores < 4.0) if available else {})),
                                ("youden", optimum)):
            cut, metrics = candidate
            thresholds.append({
                "endpoint": endpoint, "rule": rule, "strict_score_lt_cut": cut,
                "n": n if available else None, "positives": int(labels.sum()) if available else None,
                "negative_score_auroc": auc, **metrics, "status": status,
            })
        for q, indices in enumerate(bins, 1):
            quartiles.append({
                "endpoint": endpoint, "quartile": q, "n": len(indices),
                "score_min": ordered_scores[indices].min() if available else None,
                "score_max": ordered_scores[indices].max() if available else None,
                "events_stable_tie_order": int(ordered_labels[indices].sum()) if available else None,
                "rate_stable_tie_order": ordered_labels[indices].mean() if available else None,
                "expected_events_random_within_ties": probabilities[indices].sum() if available else None,
                "rate_random_within_ties": probabilities[indices].mean() if available else None,
                "status": status,
            })
        for top_fraction, count in ((0.25, len(bins[0])), (0.50, len(bins[0]) + len(bins[1]))):
            rec = {"endpoint": endpoint, "nominal_fraction": top_fraction, "n_inspected": count,
                   "random_order_expected_capture_fraction": count / n if available else None, "status": status}
            if available:
                positives = int(labels.sum())
                # Exactly the distribution of inspection in uniformly shuffled order.
                null = np.random.default_rng(SEED).hypergeometric(positives, n - positives, count, RESAMPLES)
                expected = probabilities[:count].sum() / positives
                lo, hi = interval(null / positives)
                rec.update({
                    "queue_capture_fraction_stable_ties": ordered_labels[:count].sum() / positives,
                    "queue_capture_fraction_random_within_ties": expected,
                    "random_order_simulated_mean": null.mean() / positives,
                    "random_order_simulated_95_low": lo,
                    "random_order_simulated_95_high": hi,
                    "capture_lift_vs_random_expectation": expected / (count / n),
                })
            efficiency.append(rec)
    return pre_rows, thresholds, quartiles, efficiency


def icc_absolute(ratings):
    n, k = ratings.shape
    overall = ratings.mean()
    target_means = ratings.mean(axis=1)
    rater_means = ratings.mean(axis=0)
    ms_target = k * np.var(target_means, ddof=1)
    ms_rater = n * np.var(rater_means, ddof=1)
    residual = ratings - target_means[:, None] - rater_means + overall
    ms_error = (residual ** 2).sum() / ((n - 1) * (k - 1))
    numerator = ms_target - ms_error
    single_den = ms_target + (k - 1) * ms_error + k * (ms_rater - ms_error) / n
    average_den = ms_target + (ms_rater - ms_error) / n
    consistency_single_den = ms_target + (k - 1) * ms_error
    return {
        "icc_2_1": numerator / single_den if single_den else None,
        "icc_2_k": numerator / average_den if average_den else None,
        "icc_consistency_1": numerator / consistency_single_den if consistency_single_den else None,
        "icc_consistency_k": numerator / ms_target if ms_target else None,
        "f_target_over_error": ms_target / ms_error if ms_error else None,
        "ms_target": ms_target, "ms_rater": ms_rater, "ms_error": ms_error,
    }


def ordinal_alpha(ratings):
    categories = np.unique(ratings)
    counts = np.column_stack([(ratings == value).sum(axis=1) for value in categories])
    k = ratings.shape[1]
    marginal = counts.sum(axis=0)
    observed = (counts.T @ counts - np.diag(marginal)) / (k - 1)
    expected = (np.outer(marginal, marginal) - np.diag(marginal)) / (marginal.sum() - 1)
    midrank = np.cumsum(marginal) - marginal / 2
    distance = (midrank[:, None] - midrank) ** 2
    chance = (expected * distance).sum()
    return 1 - (observed * distance).sum() / chance if chance else None


def quadratic_kappa(left, right):
    observed = np.zeros((5, 5))
    np.add.at(observed, (left.astype(int) - 1, right.astype(int) - 1), 1)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(left)
    weights = (np.arange(5)[:, None] - np.arange(5)) ** 2
    denominator = (weights * expected).sum()
    return 1 - (weights * observed).sum() / denominator if denominator else None


def expert_audit():
    reliability, agreement, bias, model_means, checks, domains = [], [], [], [], [], {}
    microbiology_comparators = {}
    holdout = read_json(ASSETS / "留出题库" / "references.json")
    raters = ("expert_1", "expert_2", "expert_3")
    metrics = ("completeness", "factuality")
    for domain, holdout_key in (("liver_gallbladder", "live_references"), ("microbiology", "micro_references")):
        root = EXPERTS / domain
        models = ("baichuan", "chatgpt", "deepseek", "gemini", "medgemma", "qwen",
                  "micro" if domain == "microbiology" else "hs")
        questions = {}
        blocks = defaultdict(list)
        disagreements = {(r["model"], r["metric"]): r for r in read_json(root / "expert_disagreement_summary.json")}
        for model in models:
            model_rows = [read_json(root / rater / f"{model}.json") for rater in (*raters, "consensus")]
            identity = lambda r: (r["question_type"], r["question"], r["answer"], r["model_answer"])
            reference = [identity(r) for r in model_rows[-1]]
            if any([identity(r) for r in ratings] != reference for ratings in model_rows[:3]):
                raise ValueError(f"Raters could not be aligned in {domain}/{model}")
            questions[model] = [(q[0], q[1], q[2]) for q in reference]
            for metric in metrics:
                matrix = np.array([[r[f"adjusted_{metric}"] for r in rows] for rows in model_rows]).T
                consensus = np.array([r[f"consensus_{metric}"] for r in model_rows[-1]])
                carried = np.array([r[f"{metric}_experts"] for r in model_rows[-1]])
                original = np.array([[r[f"original_{metric}"] for r in rows] for rows in model_rows]).T
                assert np.array_equal(matrix[:, :3], carried)
                assert np.array_equal(matrix[:, 3], consensus)
                assert np.all((matrix >= 1) & (matrix <= 5) & (matrix == np.rint(matrix)))
                blocks[metric].append((model, matrix))
                different = int(np.sum(np.ptp(matrix[:, :3], axis=1) > 0))
                checks.append({
                    "domain": domain, "model": model, "metric": metric, "n": len(matrix),
                    "adjusted_rows_disagreeing": different,
                    "original_rows_disagreeing": int(np.sum(np.ptp(original[:, :3], axis=1) > 0)),
                    "original_equals_bare_field_all_raters": all(
                        r[metric] == r[f"original_{metric}"] for rows in model_rows for r in rows
                    ),
                    "adjusted_disagreement_fraction": different / len(matrix),
                    "archived_disagreement_fraction": disagreements[model, metric]["rows_with_any_disagreement"],
                    "consensus_is_median_rows": int(np.sum(consensus == np.median(carried, axis=1))),
                    "consensus_embedded_expert_scores_match": True,
                })
                model_means.append({
                    "domain": domain, "model": model, "metric": metric, "n": len(matrix),
                    "original_mean": original[:, 3].mean(), "consensus_mean": consensus.mean(),
                    "consensus_score_sum": consensus.sum(), "consensus_sd": consensus.std(ddof=1),
                    **{f"{rater}_mean": matrix[:, i].mean() for i, rater in enumerate(raters)},
                })
        question_rows = questions[models[0]]
        assert all(Counter(q) == Counter(question_rows) for q in questions.values())
        duplicate_positions = [
            [i for i, row in enumerate(question_rows, 1) if row == key]
            for key, count in Counter(question_rows).items() if count > 1
        ]
        domains[domain] = {
            "n_question_rows_per_model": len(question_rows),
            "n_distinct_question_answer_keys": len(set(question_rows)),
            "duplicate_benchmark_rows_in_baichuan_1based": duplicate_positions,
            "n_models": len(models),
            "n_holdout_reference_rows_05": len(holdout[holdout_key]),
            "holdout_topics_matching_question_prefix": sum(
                any(question.startswith(record["topic"].removesuffix("...")) for _, question, _ in question_rows)
                for record in holdout[holdout_key]
            ),
        }
        for metric, cells in blocks.items():
            ratings = np.vstack([matrix for _, matrix in cells])
            experts = ratings[:, :3]
            reliability.append({
                "domain": domain, "metric": metric, "n_targets": len(experts), "k": len(raters),
                **icc_absolute(experts), "krippendorff_ordinal_alpha": ordinal_alpha(experts),
                "n_targets_with_expert_disagreement": int(np.sum(np.ptp(experts, axis=1) > 0)),
            })
            if domain == "microbiology":
                comparator = np.vstack([matrix[:, :3] for name, matrix in cells if name != "micro"])
                microbiology_comparators[metric] = {"n_targets": len(comparator), **icc_absolute(comparator)}
            names = (*raters, "consensus")
            for i, j in combinations(range(len(names)), 2):
                agreement.append({
                    "domain": domain, "metric": metric, "rater_a": names[i], "rater_b": names[j],
                    "n_targets": len(ratings),
                    "quadratic_weighted_kappa": quadratic_kappa(ratings[:, i], ratings[:, j]),
                    "includes_consensus": names[j] == "consensus",
                })
            for i, name in enumerate(raters):
                bias.append({
                    "domain": domain, "metric": metric, "rater": name, "n_targets": len(ratings),
                    "rater_mean": ratings[:, i].mean(), "consensus_mean": ratings[:, 3].mean(),
                    "bias_rater_minus_consensus": (ratings[:, i] - ratings[:, 3]).mean(),
                })
    return reliability, agreement, bias, model_means, checks, domains, microbiology_comparators


def smartmm_audit(reliability, comparators):
    train = SMARTMM / "训练数据"
    info = read_json(train / "dataset_info.json")
    expected = read_json(SMARTMM / "训练数据统计摘要.json")
    counts = {
        "chunksscore预训练": expected["pretraining_chunks"],
        "chunksscore校正课本": expected["textbook_corrected_chunks"],
        "distill课本": expected["distill_cot"],
        "extract": expected["extract_instruction"], "水印": expected["watermark"],
    }
    counts.update({f"SFTquestionscore校正课本{kind}": expected["SFT_textbook"][kind] for kind in TYPES})
    counts.update({f"习题集{kind}": size for kind, size in expected["exercise_book_tagged"].items() if kind != "total"})
    training = []
    assert info.keys() == counts.keys()
    for name, config in info.items():
        path = train / config["file_name"]
        rows = read_json(path)
        required = set(config["columns"].values())
        missing = Counter(field for row in rows for field in required - row.keys())
        training.append({
            "dataset": name, "file": path.name, "observed_count": len(rows),
            "summary_count": counts[name], "exact_count_match": len(rows) == counts[name],
            "rows_missing_registered_field": sum(not required <= row.keys() for row in rows),
            "missing_registered_field_counts": json.dumps(dict(sorted(missing.items())), ensure_ascii=False),
        })
    for label, prefix, field in (("SFT_textbook_total", "SFTquestionscore", "SFT_textbook"),
                                 ("exercise_book_total", "习题集", "exercise_book_tagged")):
        count = sum(r["observed_count"] for r in training if r["dataset"].startswith(prefix))
        training.append({"dataset": label, "observed_count": count, "summary_count": expected[field]["total"],
                         "exact_count_match": count == expected[field]["total"]})

    recomputed = {r["metric"]: r["icc_consistency_k"] for r in reliability if r["domain"] == "microbiology"}
    workbook_path = SMARTMM / "专家评估总结.xlsx"
    sheet = workbook_rows(workbook_path)
    archived_reliability = read_json(EXPERTS / "reliability_analysis" / "expert_reliability_results.json")
    worksheet = []
    for index, row in enumerate(sheet[1:], start=2):
        record = dict(zip(("domain", "metric_label", "dimension", "value", "ci_low", "ci_high",
                           "p_value", "interpretation", "notes"), row))
        record["sheet_row"] = index
        if record["metric_label"] == "ICC(C,3)" and record["domain"] == "microbiology":
            metric = record["dimension"]
            value = recomputed[metric]
            record["raw_adjusted_icc_c3"] = value
            record["reconciles_to_4dp"] = round(float(value), 4) == record["value"]
            archive_icc = archived_reliability["microbiology"]["ICC"][metric]
            subset = comparators[metric]
            reported_f = float(record["notes"].split("=", 1)[1])
            record.update({
                "archived_reliability_json_targets": archive_icc["n_targets"],
                "archived_reliability_json_model_label": archive_icc["model"],
                "reconciled_subset": "six comparator models, with SmartMM excluded",
                "comparator_targets": subset["n_targets"],
                "comparator_f": subset["f_target_over_error"],
                "comparator_icc_c1": subset["icc_consistency_1"],
                "comparator_icc_c3": subset["icc_consistency_k"],
                "workbook_value_matches_comparator_c1_4dp": round(float(subset["icc_consistency_1"]), 4) == record["value"],
                "workbook_f_matches_comparator_f_4dp": round(float(subset["f_target_over_error"]), 4) == reported_f,
            })
        worksheet.append(record)

    review_rows = read_json(SMARTMM / "user_review" / "user_review_micro_full.json")
    rank_rows = read_json(SMARTMM / "user_review" / "微生物_user_ranking.json")["questions"]
    all_queries = [item for items in review_rows.values() for item in items]
    by_query = {r["question_id"]: (r["original_question_id"], r["question"]) for r in all_queries}
    rank_queries = {r["question_id"]: (r["original_question_id"], r["question"]) for r in rank_rows}
    ranking_answers = {(q["question_id"], r["model"]): r["model_answer"]
                       for q in rank_rows for r in q["rankings"]}
    checked_models = []
    for model in sorted({model for _, model in ranking_answers}):
        source = ASSETS / "user_review" / "微生物user_review" / f"{model}.json"
        if not source.is_file():
            continue
        answers = read_json(source)
        checked_models.append({
            "model": model, "source_answer_rows": len(answers),
            "exact_model_answer_matches": sum(
                ranking_answers.get((r["question_id"], model)) == r["model_answer"] for r in answers
            ),
            "rank_rows": sum(name == model for _, name in ranking_answers),
        })
    review = {
        "user_file_groups": len(review_rows), "query_rows": len(all_queries),
        "distinct_original_question_ids": len({r["original_question_id"] for r in all_queries}),
        "ranking_questions": len(rank_rows), "ranking_model_rows": len(ranking_answers),
        "ranking_models": sorted({m for _, m in ranking_answers}),
        "query_records_match_ranking_records": by_query == rank_queries,
        "ranking_records_have_algorithmic_score_features": all(
            {"prior", "total_score", "features"} <= row.keys() for q in rank_rows for row in q["rankings"]
        ),
        "source_answer_reconciliation": checked_models,
    }
    return training, worksheet, review


def qwen_item_key(row):
    return (*chunk_key(row), row["question_type"], row["question"], row["answer"],
            json.dumps(row.get("options"), ensure_ascii=False, sort_keys=True))


def tost_record(diff, se, dof, margin):
    if se == 0:
        lower_p, upper_p = (0.0 if diff > -margin else 1.0), (0.0 if diff < margin else 1.0)
    else:
        lower_p = stats.t.sf((diff + margin) / se, dof)
        upper_p = stats.t.cdf((diff - margin) / se, dof)
    halfwidth = stats.t.ppf(0.95, dof) * se
    return {
        "mean_difference_a_minus_b": diff, "standard_error": se, "df": dof, "margin": margin,
        "difference_ci90_low": diff - halfwidth, "difference_ci90_high": diff + halfwidth,
        "p_lower": lower_p, "p_upper": upper_p, "tost_p": max(lower_p, upper_p),
        "equivalent_at_0_05": bool(max(lower_p, upper_p) < 0.05),
    }


def qwen_audit(*, reconcile_workbook=True):
    names = ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-30b",
             "qwen3-32b", "qwen3-80b", "qwen3-235b", "qwen3-max")
    root = SCORES / "qwen3_models"
    metrics = ("total_5_25", "dimension_average_1_5", *DIMS)
    models = {name: load_questions(root / name, "SFTquestion校正", DIMS) for name in names}
    archived_means = {}
    if reconcile_workbook:
        read_text(root / "MANIFEST.md")
        archived_means = {
            (name, metric): value for name, *values in workbook_rows(
                SCORES / "汇总表xlsx" / "4,各模型平均分统计.xlsx"
            )[1:] for metric, value in zip(("total_5_25", *DIMS), values)
        }
    records, chunk_rows, overlap_rows = [], [], []
    arrays, chunk_means, identities = {}, {}, {}
    for name, rows in models.items():
        chunk_keys = [chunk_key(r) for r in rows]
        chunks = group_by(range(len(rows)), chunk_keys.__getitem__)
        counts = counts_by_type(rows)
        keys = [qwen_item_key(r) for r in rows]
        identities[name] = set(keys)
        bootstrap = MeanBootstrap(chunk_keys, items=False)
        dimensions = np.array([[r[metric] for metric in DIMS] for r in rows])
        totals = dimensions.sum(axis=1)
        columns = dict(zip(metrics, (totals, totals / len(DIMS), *dimensions.T)))
        arrays[name] = columns
        chunk_means[name] = {}
        for metric, val in columns.items():
            archived = archived_means.get((name, metric))
            records.append({
                "model": name, "metric": metric, "n": len(val), "n_chunks": len(chunks),
                "n_exact_unique_items": len(identities[name]), **{f"n_{kind}": counts[kind] for kind in TYPES},
                **mean_sd(val), **bootstrap.intervals(val),
                "archived_mean_2dp": archived,
                "matches_workbook_2dp": round(float(val.mean()), 2) == archived if archived is not None else None,
            })
            chunk_means[name][metric] = {key: val[indices].mean() for key, indices in chunks.items()}
            for key, indices in sorted(chunks.items()):
                chunk_rows.append({
                    "model": name, "source_file": key[0], "chunk_id": key[1], "metric": metric,
                    "n": len(indices), "item_weighted_mean": chunk_means[name][metric][key],
                    "unique_source_texts": len({rows[i]["text"] for i in indices}),
                })
    tests = []
    for metric in metrics:
        groups = [arrays[n][metric] for n in names]
        kw = stats.kruskal(*groups) if np.ptp(np.concatenate(groups)) else None
        common = sorted(set.intersection(*(set(chunk_means[name][metric]) for name in names)))
        blocked = np.array([[chunk_means[name][metric][key] for name in names] for key in common])
        friedman = stats.friedmanchisquare(*blocked.T) if np.any(np.ptp(blocked, axis=1)) else None
        tests.append({
            "metric": metric, "kruskal_wallis_unit": "individual scored item within variant",
            "number_of_variants": len(names), "total_items": sum(map(len, groups)),
            "kruskal_wallis_h": kw.statistic if kw else 0,
            "kruskal_wallis_p": kw.pvalue if kw else 1,
            "friedman_unit": "source chunk, blocked across variants", "n_common_chunks": len(common),
            "friedman_chi_square": friedman.statistic if friedman else 0,
            "friedman_p": friedman.pvalue if friedman else 1,
        })
    equivalence = []
    for a, b in combinations(names, 2):
        common = sorted(chunk_means[a][metrics[0]].keys() & chunk_means[b][metrics[0]].keys())
        same_text_chunks = 0
        for key in common:
            left = {r["text"] for r in models[a] if chunk_key(r) == key}
            right = {r["text"] for r in models[b] if chunk_key(r) == key}
            same_text_chunks += left == right
        assert same_text_chunks == len(common)
        overlap_rows.append({
            "variant_a": a, "variant_b": b, "n_common_chunks": len(common),
            "n_common_chunks_with_identical_texts": same_text_chunks,
            "n_exact_question_answer_options_overlap": len(identities[a] & identities[b]),
        })
        for metric in metrics:
            margin = 1.0 if metric == "total_5_25" else 0.20
            differences = np.array([chunk_means[a][metric][key] - chunk_means[b][metric][key] for key in common])
            n = len(differences)
            test = tost_record(differences.mean(), differences.std(ddof=1) / np.sqrt(n), n - 1, margin)
            equivalence.append({
                "variant_a": a, "variant_b": b, "metric": metric, "n_items_a": len(models[a]),
                "n_items_b": len(models[b]), "pairing_unit": "matched source chunk means, equal chunk weights",
                "n_chunk_pairs": n, **test,
            })
    for metric in metrics:
        family = [r for r in equivalence if r["metric"] == metric]
        holm_adjust(family, "tost_p", "tost_holm_p")
        for r in family:
            r["equivalent_holm_0_05"] = r["tost_holm_p"] < 0.05
    return records, chunk_rows, tests, equivalence, overlap_rows


def pd_audit():
    code = read_text(REPO / "codes" / "18.generationPDquestion.py")
    prompt = read_text(REPO / "prompts" / "prompt11.txt")
    tree = ast.parse(code)
    schema = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Question")
    schema_fields = [node.target.id for node in schema.body if isinstance(node, ast.AnnAssign)]
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == "client.chat.completions.create"]
    settings = {arg.arg: ast.unparse(arg.value) for arg in calls[0].keywords}
    code_audit = {
        "question_schema_fields": schema_fields,
        "static_generation_call_sites": len(calls),
        "generation_call_line": calls[0].lineno,
        "response_model": settings["response_model"],
        "temperature": ast.literal_eval(settings["temperature"]),
        "seed": ast.literal_eval(settings["seed"]),
        "prompt_opening_requests_three": "三个**均正确" in prompt,
        "prompt_detailed_rule_requests_two": "两个**均正确" in prompt,
        "prompt_detailed_rule_requests_both_correct": "两个答案在**事实层面完全正确**" in prompt,
    }
    records, summaries, pairs_by_file = [], [], {}
    for filename in ("PDquestion.json", "PDquestionrecommendation.json"):
        data = read_json(REPO / "demo" / "output" / filename)
        pairs_by_file[filename] = Counter(
            (r["source_file"], r["id"], r["question"], r["answer1"], r["answer2"]) for r in data
        )
        file_records = []
        for i, row in enumerate(data, start=1):
            a, b = row["answer1"], row["answer2"]
            aa, bb = re.sub(r"\s+", "", a), re.sub(r"\s+", "", b)
            chars_a, chars_b = set(aa), set(bb)
            rec = row.get("recommendation")
            membership = None
            if rec is not None:
                membership = "both" if a == b == rec else (
                    "answer1" if rec == a else "answer2" if rec == b else "neither"
                )
            file_records.append({
                "file": filename, "record": i, "source_file": row["source_file"], "chunk_id": row["id"],
                "identical": a == b, "answer1_chars": len(a), "answer2_chars": len(b),
                "character_set_jaccard_no_whitespace": (
                    len(chars_a & chars_b) / len(chars_a | chars_b) if chars_a | chars_b else 1.0
                ),
                "sequence_matcher_raw": SequenceMatcher(None, a, b, autojunk=False).ratio(),
                "length_ratio_a1_over_a2": len(a) / len(b) if b else None,
                "length_ratio_shorter_over_longer": min(len(a), len(b)) / max(len(a), len(b)) if a or b else None,
                "recommendation_exact_candidate": membership,
            })
        records.extend(file_records)
        rec_counts = Counter(r["recommendation_exact_candidate"] for r in file_records)
        record = {
            "file": filename, "n_pairs": len(file_records),
            "n_unique_pairs_in_file": len(pairs_by_file[filename]),
            "identical_count": sum(r["identical"] for r in file_records),
            "identical_fraction": np.mean([r["identical"] for r in file_records]),
            "recommendation_answer1": rec_counts["answer1"], "recommendation_answer2": rec_counts["answer2"],
            "recommendation_both": rec_counts["both"], "recommendation_neither": rec_counts["neither"],
            "recommendation_missing": rec_counts[None],
        }
        for field in ("character_set_jaccard_no_whitespace", "sequence_matcher_raw",
                      "length_ratio_a1_over_a2", "length_ratio_shorter_over_longer"):
            values = [r[field] for r in file_records if r[field] is not None]
            record[f"mean_{field}"] = float(np.mean(values)) if values else None
        summaries.append(record)
    raw, recommended = pairs_by_file.values()
    code_audit["same_candidate_pairs_in_both_files_including_multiplicity"] = raw == recommended
    code_audit["overlap_pairs_with_multiplicity"] = sum((raw & recommended).values())
    return records, summaries, code_audit


METHODS = {
    "scores": (
        "Overall means pool items and equal the question-type means weighted by their observed item counts. "
        "SD is the sample SD (ddof=1). All mean intervals are percentile bootstrap intervals with 2,000 "
        "replicates and NumPy default_rng(42). The cluster draw samples as many source-document/chunk keys "
        "as observed, with replacement, carrying each selected chunk's full set of items and multiplicity. "
        "Intervals are descriptive for a single document with few chunks."
    ),
    "paired": (
        "SequenceMatcher with autojunk=False compares raw question + newline + answer. Matching is within "
        "document, chunk ID and question type and is one-to-one. Assignment prioritizes exact matches, "
        "then the number of matches at or above 0.50, then similarity. The item audit also gives the "
        "highest-scoring candidate's bin when reuse is allowed. Labels are text-similarity bins and do "
        "not verify semantic edits or editorial history. MCQ options are audited separately. "
        "Matched-chunk restriction uses identical pre/post source texts (IDs 2–5). Differences are post "
        "minus pre. Two-sided Wilcoxon uses the normal approximation with zero differences dropped. "
        "All-zero differences receive p=1. Holm covers 18 primary tests and separately the six exact-QA "
        "sensitivity tests. Cliff's delta compares every post score with every pre score within a subset. "
        "The paired win-minus-loss fraction uses actual pairs. Wilcoxon treats pairs as independent, "
        "while the cluster bootstrap reflects source clustering conditional on the inferred match."
    ),
    "contrasts": (
        "Chunk IDs 1–5 contain the body, with front matter in chunk 1. IDs 6–10 contain back matter. "
        "Formula-dense body chunks have at least three dollar-delimited inline math spans in the "
        "archived source (IDs 1, 3, 4). Two-group intervals independently resample whole chunks within "
        "each group. The section-6-only sensitivity contains one exposed chunk, so only a point contrast "
        "is available. Formula and source-section contrasts are descriptive."
    ),
    "queue": (
        "Lower LLM holistic score ranks earlier and AUROC uses negative score. The pre-item discard "
        "proxy means no one-to-one match in the post archive, so it includes scope exclusions and "
        "unresolved correspondence. A sensitivity excludes chunks with no post coverage. "
        "Thresholds flag score strictly below the cut. Youden's J is "
        "optimized in-sample, with lower workload preferred at ties. Quartiles use consecutive "
        "equal-count slices with the remainder assigned from the first slice onward. Reported "
        "tie-averaged capture assumes uniform ordering within each score tier, alongside stable input "
        "order. The random-order distribution uses 2,000 hypergeometric draws on the real labels."
    ),
    "experts": (
        "Score targets are model responses to the same 50 benchmark rows in each domain. The "
        "three distinct archived adjusted_* columns are used as rater scores and the consensus "
        "column as the bias reference. ICC(2,1) and ICC(2,k) use two-way random-effects absolute "
        "agreement. Ordinal alpha uses pooled-rank distances and all three experts. Quadratic "
        "weighted kappa uses fixed categories 1–5. Rater-versus-consensus kappa is descriptive "
        "because consensus derives from the same raters. Inter-rater metrics use only the three experts."
    ),
    "qwen": (
        "Totals sum the five 1–5 dimensions and composite averages divide the total by five. "
        "The item-level Kruskal–Wallis test ignores cluster dependence and is descriptive. "
        "Friedman sensitivity blocks on source chunk means. Paired t-based TOST uses five equally "
        "weighted within-chunk differences per contrast across the same source texts, without "
        "pairing generated items across variants. The margins are 0.20 on the 1–5 scale and 1.0 on "
        "the 5–25 scale. Holm adjustment is within the 28 comparisons per metric. The tests "
        "describe these variants on five shared chunks and mix model effects with generated-item "
        "composition, including the smaller 4B sample."
    ),
    "pd": (
        "Jaccard uses sets of non-whitespace characters. SequenceMatcher uses unmodified answer1 "
        "and answer2 with autojunk=False. Length ratios are ratios of Unicode character counts. "
        "Similarity and identical-candidate rates describe textual diversity."
    ),
}


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(val) for key, val in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(val) for val in value]
    return scalar(value)


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = TABLES / f"{name}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def md_value(value):
    if value is None:
        return "NA"
    value = scalar(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def md_table(rows, columns):
    header = "| " + " | ".join(label for _, label in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [
        "| " + " | ".join(md_value(row.get(key)) for key, _ in columns) + " |" for row in rows
    ]
    return "\n".join([header, separator, *lines])


def summary_tables(tables):
    sections = [
        ("Table 1. Real LLM scores", "table_1_scores",
         lambda r: r["rater"] == "LLM",
         ("stage", "question_type", "metric", "n", "mean", "sd", "item_ci_low",
          "item_ci_high", "chunk_ci_low", "chunk_ci_high", "matches_workbook_2dp")),
        ("Table 2. Original human ratings unavailable", "table_2_correlations",
         lambda r: r["question_type"] == "总体",
         ("stage", "metric", "n_real_paired_items", "pearson_r", "spearman_rho", "kendall_tau_b", "status")),
        ("Archived chunks and observed funnel", "chunk_funnel", lambda r: True,
         ("chunk_id", "section", "archive_chars", "archive_inline_math_spans", "archive_planned_items",
          "pre_n", "post_n", "post_planned_items_populated_only", "pre_post_text_exact")),
        ("LLM holistic score contrasts between source groups", "chunk_contrasts",
         lambda r: r["rater"] == "LLM" and r["metric"] == "score",
         ("stage", "contrast", "left_n", "right_n", "difference", "chunk_ci_low", "chunk_ci_high", "status")),
        ("Text-linked paired LLM differences", "paired_differences", lambda r: r["rater"] == "LLM",
         ("subset", "metric", "n_pairs", "mean_delta", "wilcoxon_p", "wilcoxon_holm_p",
          "cliffs_delta_post_vs_pre_marginals", "item_ci_low", "item_ci_high", "chunk_ci_low", "chunk_ci_high")),
        ("TIGERUI operating points", "triage_thresholds", lambda r: True,
         ("endpoint", "rule", "strict_score_lt_cut", "negative_score_auroc", "recall",
          "specificity", "precision", "flagged_fraction", "cohens_kappa", "youden_j")),
        ("TIGERUI ranking by quartile", "triage_quartiles", lambda r: True,
         ("endpoint", "quartile", "n", "score_min", "score_max",
          "rate_stable_tie_order", "rate_random_within_ties")),
        ("TIGERUI inspection yield", "triage_efficiency", lambda r: True,
         ("endpoint", "n_inspected", "queue_capture_fraction_random_within_ties",
          "random_order_expected_capture_fraction", "random_order_simulated_95_low", "random_order_simulated_95_high")),
        ("Inter-expert reliability", "expert_reliability", lambda r: True,
         ("domain", "metric", "n_targets", "icc_2_1", "icc_2_k", "krippendorff_ordinal_alpha",
          "n_targets_with_expert_disagreement")),
        ("Expert pair agreement", "expert_pair_agreement", lambda r: True,
         ("domain", "metric", "rater_a", "rater_b", "quadratic_weighted_kappa")),
        ("Expert bias relative to consensus", "expert_bias", lambda r: True,
         ("domain", "metric", "rater", "rater_mean", "consensus_mean", "bias_rater_minus_consensus")),
        ("SmartMM registered data counts", "smartmm_training_counts", lambda r: True,
         ("dataset", "observed_count", "summary_count", "exact_count_match", "rows_missing_registered_field")),
        ("SmartMM archived ICC reconciliation", "smartmm_expert_workbook",
         lambda r: r["metric_label"] == "ICC(C,3)",
         ("dimension", "value", "raw_adjusted_icc_c3", "comparator_targets", "comparator_icc_c1",
          "comparator_icc_c3", "workbook_value_matches_comparator_c1_4dp", "workbook_f_matches_comparator_f_4dp")),
        ("SmartMM benchmarking scores", "expert_model_means", lambda r: r["domain"] == "microbiology",
         ("model", "metric", "n", "original_mean", "consensus_mean", "consensus_sd")),
        ("Qwen3 canonical scores", "qwen3_scores", lambda r: True,
         ("model", "metric", "n", "mean", "sd", "chunk_ci_low", "chunk_ci_high")),
        ("Qwen3 rank tests", "qwen3_omnibus", lambda r: True,
         ("metric", "total_items", "kruskal_wallis_h", "kruskal_wallis_p",
          "n_common_chunks", "friedman_chi_square", "friedman_p")),
        ("Qwen3 TOST on composite scales", "qwen3_tost", lambda r: r["metric"] == "total_5_25",
         ("variant_a", "variant_b", "n_chunk_pairs", "mean_difference_a_minus_b",
          "difference_ci90_low", "difference_ci90_high", "margin", "tost_p", "tost_holm_p")),
        ("Preference candidate audit", "pd_summary", lambda r: True,
         ("file", "n_pairs", "identical_count", "identical_fraction", "mean_character_set_jaccard_no_whitespace",
          "mean_sequence_matcher_raw", "mean_length_ratio_a1_over_a2", "mean_length_ratio_shorter_over_longer")),
    ]
    blocks = ["# Stage A result tables", "NA marks unavailable values. CSV versions retain full numeric precision."]
    included = set()
    for title, key, select, keys in sections:
        if key not in tables:
            continue
        formatted = md_table([r for r in tables[key] if select(r)], [(k, k.replace("_", " ")) for k in keys])
        blocks.extend([f"## {title}", f"[Full CSV]({key}.csv)", formatted])
        included.add(key)
    blocks.append("## Audit detail")
    blocks.append("\n".join(f"{i}. [{name}]({name}.csv)"
                             for i, name in enumerate(sorted(tables.keys() - included), start=1)))
    return "\n\n".join(blocks) + "\n"


def write_summary(tables, report):
    llm = {(r["stage"], r["metric"]): r for r in tables["table_1_scores"]
           if r["rater"] == "LLM" and r["question_type"] == "总体"}
    pre, post = llm["pre", "score"], llm["post", "score"]
    funnel = report["funnel"]
    provenance = report["table_1_2_provenance"]
    holistic = [r for r in tables["holistic_checks"] if r["question_type"] == "总体"]
    body = next(r for r in tables["chunk_contrasts"]
                if (r["stage"], r["contrast"], r["rater"], r["metric"]) == ("pre", "body_minus_back_matter", "LLM", "score"))
    formula = next(r for r in tables["chunk_contrasts"] if
                   (r["stage"], r["contrast"], r["rater"], r["metric"]) ==
                   ("pre", "formula_dense_minus_other_body", "LLM", "score"))
    paired = [r for r in tables["paired_differences"] if r["rater"] == "LLM" and r["metric"] == "score"]
    fixed, youden = [r for r in tables["triage_thresholds"] if r["endpoint"] == "discard_proxy"]
    covered = next(r for r in tables["triage_thresholds"] if r["endpoint"] ==
                   "discard_proxy_post_covered_chunks" and r["rule"] == "fixed")
    capture = [r for r in tables["triage_efficiency"] if r["endpoint"] == "discard_proxy"]
    smartmm_scores = {r["metric"]: r["consensus_mean"] for r in tables["expert_model_means"]
                      if r["domain"] == "microbiology" and r["model"] == "micro"}
    workbook_icc = [r for r in tables["smartmm_expert_workbook"] if r["metric_label"] == "ICC(C,3)"]
    microbiology = report["expert_domains"]["microbiology"]
    missing_options = next(r["rows_missing_registered_field"]
                           for r in tables["smartmm_training_counts"] if r["dataset"] == "习题集选择题")
    qwen = [r for r in tables["qwen3_scores"] if r["metric"] == "total_5_25"]
    kw = next(r for r in tables["qwen3_omnibus"] if r["metric"] == "total_5_25")
    tost = [r for r in tables["qwen3_tost"] if r["metric"] == "total_5_25"]
    pd_stats = tables["pd_summary"][0]
    pd_rec = tables["pd_summary"][1]
    pd_code = report["pd_code"]
    mismatches = [r for r in tables["table_1_scores"] if r.get("matches_workbook_2dp") is False]
    segments = [
        "# StrongConstruct Stage A statistical reanalysis",
        "The analysis uses the authorized archive and the named PD script, prompt, and outputs. "
        "Original guideline-item human scores are unavailable in the authorized inputs. Human-dependent "
        "estimates are marked NA across Tables 1–2, the paired analysis and the triage analysis. "
        "The JSON report records the SHA-256 digest and location of each input opened by the script.",
        "## 1. Tables 1–2 and the holistic score",
        f"The item-weighted LLM holistic score was **{pre['mean']:.6f}** (n={pre['n']}, "
        f"chunk 95% CI {pre['chunk_ci_low']:.4f} to {pre['chunk_ci_high']:.4f}) before correction and "
        f"**{post['mean']:.6f}** (n={post['n']}, chunk 95% CI {post['chunk_ci_low']:.4f} to "
        f"{post['chunk_ci_high']:.4f}) afterward. The raw LLM means reproduce "
        f"**{60 - len(mismatches)}/60** Table 1 workbook cells to two decimal places. "
        f"**{provenance['llm_decreased_cells']}/24** LLM type-by-metric cells decreased.",
        "The archived export computes Pearson correlations. The archived `add_indicators.py` can "
        "derive five nominal human dimension ratings from model scores. The workbook contains "
        "aggregate results and the archive does not establish the link to original human item "
        "ratings, including for the holistic score. Recorded coefficients are transcribed for audit purposes only.",
        "The holistic score is numerically distinct from the five-dimension mean. "
        "The observations below also check whether rounding the mean to the nearest integer explains it. "
        "These checks address score construction and cannot establish statistical independence.",
        md_table(holistic, [("stage", "Stage"), ("n", "Items"), ("score_equals_dimension_mean", "Equals mean"),
                           ("score_equals_rounded_dimension_mean", "Equals rounded mean"),
                           ("score_gt_max_dimension", "Exceeds maximum dimension")]),
        "## 2. Source chunks and text-linked pre/post pairs",
        f"The archive has **{funnel['archived_chunks']}** chunks with **{funnel['archived_planned_items']}** "
        f"planned items across four types. The {funnel['pre_populated_chunks']} populated pre chunks "
        f"account for {funnel['pre_populated_planned_items']} planned and {pre['n']} observed items. "
        f"Chunk 8 contains references and accounts for {funnel['archived_planned_items'] - funnel['pre_populated_planned_items']} "
        "planned items with zero observed pre items. The archive does not record the reason. "
        "The remaining 15 planned pre items are missing from the short-answer files for populated back-matter chunks. "
        f"The {funnel['post_populated_chunks']} populated post chunks account for "
        f"{funnel['post_populated_planned_items']} planned and {post['n']} observed items. "
        "Post covers body chunks 1–5 only. Chunk 1 uses a truncated excerpt and chunks 2–5 preserve the full pre source text.",
        f"Pre body minus back matter was **{body['difference']:.4f}** holistic points "
        f"(chunk 95% CI {body['chunk_ci_low']:.4f} to {body['chunk_ci_high']:.4f}). "
        f"Pre formula-dense minus other body was **{formula['difference']:.4f}** "
        f"(chunk 95% CI {formula['chunk_ci_low']:.4f} to {formula['chunk_ci_high']:.4f}). "
        "The post body/back-matter contrast is unavailable because the post archive has no back-matter items.",
        f"The text match links **{funnel['matched_pairs']}** post items to distinct pre items. "
        f"There are {funnel['match_classes']['verbatim_unchanged']} in the ≥0.99 bin, "
        f"{funnel['match_classes']['edited_cosmetic']} cosmetic, {funnel['match_classes']['edited_substantive']} "
        f"substantive and {funnel['match_classes']['newly_generated/unmatched']} unmatched. "
        f"**{funnel['exact_question_answer_matches']}** pairs have exactly equal question and answer strings. "
        f"{funnel['unmatched_with_eligible_candidate']} unmatched post items had an eligible fuzzy candidate "
        "under the similarity cutoff but lost the one-to-one assignment. "
        f"Options differ in {funnel['exact_qa_pairs_with_changed_options']} exactly matched MCQ pairs.",
        md_table(paired, [("subset", "Subset"), ("n_pairs", "Pairs"), ("mean_delta", "Mean change"),
                         ("chunk_ci_low", "Chunk CI low"), ("chunk_ci_high", "Chunk CI high"),
                         ("wilcoxon_holm_p", "Holm p")]),
        "## 3. TIGERUI attention queue",
        f"Lower pre LLM scores predict the **discard proxy** with AUROC **{fixed['negative_score_auroc']:.4f}** "
        f"({fixed['positives']}/{fixed['n']} pre items unlinked). A strict score <4 flags "
        f"{fixed['flagged_fraction']:.2%}, with recall {fixed['recall']:.2%}, specificity "
        f"{fixed['specificity']:.2%}, precision {fixed['precision']:.2%} and κ={fixed['cohens_kappa']:.4f}. "
        f"Youden's in-sample cut is {youden['strict_score_lt_cut']:.6g} (J={youden['youden_j']:.4f}). "
        f"Among the {covered['n']} pre items from chunks covered after correction, AUROC is "
        f"**{covered['negative_score_auroc']:.4f}** ({covered['positives']} unlinked items). "
        "The queue estimates describe retrospective ranking by LLM score.",
        md_table(capture, [("n_inspected", "Items inspected"),
                           ("queue_capture_fraction_random_within_ties", "Expected queue capture"),
                           ("random_order_expected_capture_fraction", "Expected random capture")]),
        "## 4. Expert reliability and SmartMM",
        "Each domain contributes **50 benchmark rows × 7 model responses**. The microbiology archive "
        f"has {microbiology['n_distinct_question_answer_keys']} distinct question–answer keys among those rows. "
        "The reliability calculations apply "
        "to the distinct archived adjusted expert ratings. The bare and original fields are common to all "
        "three experts and the consensus files reproduce each expert's adjusted ratings in explicit arrays.",
        md_table(tables["expert_reliability"], [("domain", "Domain"), ("metric", "Dimension"),
                                               ("icc_2_1", "ICC(2,1)"), ("icc_2_k", "ICC(2,k)"),
                                               ("krippendorff_ordinal_alpha", "Ordinal alpha")]),
        f"The training file counts match the archive summary, with **{missing_options}** exercise-book MCQ rows "
        "missing the registered options field. The SmartMM benchmark has "
        f"consensus means **{smartmm_scores['completeness']:.2f}** for completeness and "
        f"**{smartmm_scores['factuality']:.2f}** for factuality (50 responses per model). "
        f"Both workbook values labeled ICC(C,3) reproduce as **ICC(C,1)** on "
        f"**{workbook_icc[0]['comparator_targets']}** comparator responses with SmartMM excluded. Their F statistics "
        "also reproduce to four decimals. The user-review archive records 100 queries and the ranking output "
        "contains algorithmic score features, so it does not supply independent human ranking measurements.",
        "## 5. Qwen3 scale analysis",
        f"The canonical item-weighted means range from **{min(r['mean'] for r in qwen):.6f}** to "
        f"**{max(r['mean'] for r in qwen):.6f}** on the 5–25 scale. The item-level Kruskal–Wallis "
        f"result on total score is H={kw['kruskal_wallis_h']:.6f}, p={kw['kruskal_wallis_p']:.6g}. "
        f"The source-blocked Friedman sensitivity gives p={kw['friedman_p']:.6g}. "
        f"Five-chunk paired TOST passes for **{sum(r['equivalent_at_0_05'] for r in tost)}/{len(tost)}** "
        f"total-score contrasts before Holm and **{sum(r['equivalent_holm_0_05'] for r in tost)}/{len(tost)}** "
        "after Holm. The rescaled dimension average has the same equivalence margin in composite units. "
        "Qwen3-4B has 144 scored items and each other variant has 204.",
        "## 6. Preference data",
        f"The generation output contains **{pd_stats['n_pairs']}** pairs, with "
        f"**{pd_stats['identical_count']}** identical candidates ({pd_stats['identical_fraction']:.2%}). "
        f"The mean character-set Jaccard is {pd_stats['mean_character_set_jaccard_no_whitespace']:.6f}, "
        f"mean SequenceMatcher similarity is {pd_stats['mean_sequence_matcher_raw']:.6f}, and mean "
        f"shorter/longer length ratio is {pd_stats['mean_length_ratio_shorter_over_longer']:.6f}. "
        f"The recommendation file contains {pd_rec['n_pairs']} records and shares "
        f"{pd_code['overlap_pairs_with_multiplicity']} candidate pairs with the generation output. "
        f"{pd_rec['recommendation_neither']} recommendation strings differ from both candidates. "
        "The generator requests both candidates in one model call per chunk. The prompt opening requests "
        "three correct answers, while its detailed rule and the output schema specify two. "
        "The prompt instructs the model to make both candidates factually correct. The output audit "
        "does not establish correctness or a human preference.",
        "## Reproducibility",
        "[Result tables](tables/summary_tables.md) · [JSON report](real_reanalysis_report.json)",
    ]
    for section, method in METHODS.items():
        segments.append(f"**{section.capitalize()}**. {method}")
    (RESULTS / "real_reanalysis_summary.md").write_text("\n\n".join(segments) + "\n", encoding="utf-8")


def main(*, guideline_only=False):
    pre = load_questions(SCORES / "校正前", "SFTquestionscore", METRICS)
    post = load_questions(SCORES / "校正后", "SFTquestionscore校正", METRICS)
    stages = {"pre": pre, "post": post}
    assert (len(pre), len(post)) == (289, 204)
    tables = {"table_1_scores": score_table(stages)}
    if guideline_only:
        changes = tables["cell_decreases"] = score_changes(tables["table_1_scores"])
        provenance = {
            "llm_decreased_cells": sum(r["llm_decreased"] for r in changes),
            "llm_total_grid_cells": len(changes),
            "human_decreased_cells": None,
        }
    else:
        tables["table_2_correlations"], tables["cell_decreases"], provenance = reconcile_table(tables["table_1_scores"])
    tables["holistic_checks"] = holistic_checks(stages)
    chunks, unchanged_text = inspect_chunks(stages)
    tables["chunk_funnel"] = chunks
    tables["chunk_contrasts"] = contrast_table(stages, chunks)
    matched, pairing = match_items(pre, post)
    tables["post_item_matches"] = pairing
    tables["paired_differences"] = paired_table(pre, post, matched, unchanged_text)
    (tables["pre_item_status"], tables["triage_thresholds"], tables["triage_quartiles"],
     tables["triage_efficiency"]) = audit_queue(pre, post, matched)
    extra_report = {}
    if not guideline_only:
        (tables["expert_reliability"], tables["expert_pair_agreement"], tables["expert_bias"],
         tables["expert_model_means"], tables["expert_field_audit"], domains, comparators) = expert_audit()
        (tables["smartmm_training_counts"], tables["smartmm_expert_workbook"], downstream_review) = smartmm_audit(
            tables["expert_reliability"], comparators
        )
    (tables["qwen3_scores"], tables["qwen3_chunk_means"], tables["qwen3_omnibus"],
     tables["qwen3_tost"], tables["qwen3_item_overlap"]) = qwen_audit(reconcile_workbook=not guideline_only)
    if not guideline_only:
        tables["pd_pairs"], tables["pd_summary"], pd_code = pd_audit()
        extra_report = {"expert_domains": domains, "smartmm_user_review": downstream_review, "pd_code": pd_code}
    funnel = {
        "archived_chunks": len(chunks),
        "archived_planned_items": sum(r["archive_planned_items"] for r in chunks),
        "archived_planned_items_stripped": sum(math.ceil(r["archive_stripped_chars"] / 200) * len(TYPES) for r in chunks),
        **{f"{stage}_populated_chunks": sum(r[f"{stage}_n"] > 0 for r in chunks) for stage in stages},
        **{f"{stage}_populated_planned_items": sum(r[f"{stage}_planned_items_populated_only"] for r in chunks)
           for stage in stages},
        "stage_counts_by_type": {stage: counts_by_type(items) for stage, items in stages.items()},
        "matched_pairs": len(matched), "unmatched_pre": len(pre) - len(matched),
        "unmatched_post": len(post) - len(matched),
        "matched_chunk_ids_same_text": sorted(key[1] for key in unchanged_text),
        "match_classes": dict(Counter(r["category"] for r in pairing)),
        "best_candidate_classes_allowing_reuse": dict(Counter(
            r["best_candidate_category_allowing_reuse"] for r in pairing
        )),
        "exact_question_answer_matches": sum(r["exact_question_and_answer"] is True for r in pairing),
        "exact_qa_pairs_with_changed_options": sum(
            r["options_exact"] is False and r["exact_question_and_answer"] is True for r in pairing
        ),
        "unmatched_with_eligible_candidate": sum(r["unmatched_assignment_conflict"] for r in pairing),
    }
    report = {
        "stage": "StrongConstruct Stage A",
        "score_source": ("observed LLM item scores for guideline" if guideline_only else
                         "observed LLM item scores for guideline; archived adjusted expert scores for separate benchmarks"),
        "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "interval_level": 0.95},
        "methods": ({key: METHODS[key] for key in ("scores", "paired", "contrasts", "queue", "qwen")}
                    if guideline_only else METHODS),
        "table_1_2_provenance": provenance, "funnel": funnel, **extra_report,
        "inputs_sha256": ({Path(path).relative_to(SCORES).as_posix(): digest for path, digest in INPUTS.items()}
                          if guideline_only else INPUTS),
        "tables": tables,
    }
    TABLES.mkdir(parents=True, exist_ok=True)
    paths = {name: write_csv(name, data) for name, data in tables.items()}
    (TABLES / "summary_tables.md").write_text(summary_tables(tables), encoding="utf-8")
    report_path = RESULTS / "real_reanalysis_report.json"
    report_path.write_text(json.dumps(json_ready(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
    if not guideline_only:
        write_summary(tables, report)
    # Check round-tripped deliverables and stage denominators.
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["funnel"]["matched_pairs"] + saved["funnel"]["unmatched_post"] == len(post)
    assert saved["funnel"]["matched_pairs"] + saved["funnel"]["unmatched_pre"] == len(pre)
    assert saved["funnel"]["exact_question_answer_matches"] == next(
        r["n_pairs"] for r in tables["paired_differences"]
        if r["subset"] == "exact_qa_sensitivity" and r["rater"] == "LLM"
    )
    for name, path in paths.items():
        with path.open(encoding="utf-8-sig", newline="") as handle:
            assert sum(1 for _ in csv.DictReader(handle)) == len(saved["tables"][name])
    assert (TABLES / "summary_tables.md").read_text(encoding="utf-8").startswith("# Stage A")
    if not guideline_only:
        assert (RESULTS / "real_reanalysis_summary.md").read_text(encoding="utf-8").startswith("# StrongConstruct")
    print(f"Verified {len(paths)} CSV tables, {1 if guideline_only else 2} Markdown files and 1 JSON report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guideline-only", action="store_true", help="Reproduce the guideline and Qwen3 analyses from JSON.")
    parser.add_argument("--data-dir", type=Path, help="Guideline data directory for --guideline-only.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS, help="Output directory for tables and the report.")
    args = parser.parse_args()
    if args.guideline_only:
        SCORES = (args.data_dir or Path(__file__).resolve().parents[1] / "data" / "guideline_real").resolve()
    elif args.data_dir is not None:
        parser.error("--data-dir requires --guideline-only")
    RESULTS = args.output_dir.resolve()
    TABLES = RESULTS / "tables"
    main(guideline_only=args.guideline_only)
