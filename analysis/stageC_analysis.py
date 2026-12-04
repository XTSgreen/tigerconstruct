"""Statistical analysis and tabular exports for Stage C."""
import csv
import math
from collections import Counter

import numpy as np
from scipy import stats

from real_reanalysis import DIMS, METRICS, TYPES, item_ref, json_ready, match_items
from run_stageC_experiments import LABELS, log, read_json, write_json
from stageC_ablations import ARMS, evidence_text, lexical

RUBRIC_ORDER = (*DIMS, "score")
AGREEMENT_NAMES = ("spearman", "kendall_tau_b", "pearson", "ba_bias", "ba_lower_loa", "ba_upper_loa", "mae", "flag_ge_1")
ARMS_METRICS = ("retention_yield", "lexical_f1_yield", "lexical_f1_retained", "rouge_l_retained", "contamination_retained")


def ci(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    return tuple(float(x) for x in np.quantile(finite, (0.025, 0.975)))


def finite(value):
    return float(value) if np.isfinite(value) else None


def scalar_mean(values):
    return float(np.mean(values)) if len(values) else None


def item_samples(n, draws, rng):
    return rng.integers(0, n, size=(draws, n))


def cluster_samples(groups, draws, rng):
    keys = sorted(set(groups))
    group_ids = np.asarray(groups)
    locations = [np.flatnonzero(group_ids == key) for key in keys]
    choices = rng.integers(0, len(keys), size=(draws, len(keys)))
    return [np.concatenate([locations[j] for j in indices]) for indices in choices]


def sample_matrix(samples):
    if isinstance(samples, np.ndarray):
        return [(np.arange(len(samples)), samples)]
    # Group by sample length to vectorize unequal-size cluster replicates.
    groups = {}
    for i, indices in enumerate(samples):
        groups.setdefault(len(indices), []).append((i, indices))
    return [(np.array([i for i, _ in group]), np.stack([idx for _, idx in group])) for group in groups.values()]


def correlations(x, y):
    xx, yy = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (xx * yy).sum(1) / np.sqrt((xx * xx).sum(1) * (yy * yy).sum(1))


def agreement(x, y):
    # x is the archived DeepSeek score. Bias and LoA are Qwen minus DeepSeek.
    delta = y - x
    bias = delta.mean(1)
    spread = 1.96 * delta.std(1, ddof=1)
    return np.column_stack((
        correlations(stats.rankdata(x, axis=1), stats.rankdata(y, axis=1)),
        [stats.kendalltau(a, b, variant="b").statistic for a, b in zip(x, y)],
        correlations(x, y), bias, bias - spread, bias + spread,
        np.abs(delta).mean(1), (np.abs(delta) >= 1).mean(1),
    ))


def fisher_z(rho, n):
    if math.isnan(rho):
        return None, None
    if abs(rho) >= 1:
        return float(np.sign(rho)), float(np.sign(rho))
    z = np.arctanh(rho)
    return tuple(float(x) for x in np.tanh(z + np.array([-1, 1]) * 1.96 / np.sqrt(n - 3)))


def agreement_tables(archive_records, cfg):
    table = []
    for stage, records in (
        ("pre", archive_records["pre"]), ("post", archive_records["post"]),
        ("pooled", archive_records["pre"] + archive_records["post"]),
    ):
        n = len(records)
        groups = [row["chunk_id"] for row in records]
        rng = np.random.default_rng(cfg["seed"])
        draws = cfg["bootstrap_replicates"]
        methods = {
            "item": sample_matrix(item_samples(n, draws, rng)),
            "chunk": sample_matrix(cluster_samples(groups, draws, rng)),
        }
        x = np.array([[r["deepseek"][d] for d in RUBRIC_ORDER] for r in records], dtype=float)
        y = np.array([[r["qwen"][d] for d in RUBRIC_ORDER] for r in records], dtype=float)
        for dim, name in enumerate(RUBRIC_ORDER):
            estimates = agreement(x[:, dim][None, :], y[:, dim][None, :])[0]
            boots = {}
            for method, batches in methods.items():
                samples = np.empty((draws, len(AGREEMENT_NAMES)))
                for positions, indices in batches:
                    samples[positions] = agreement(x[indices, dim], y[indices, dim])
                boots[method] = samples
            for col, metric in enumerate(AGREEMENT_NAMES):
                z_lo, z_hi = fisher_z(estimates[col], n) if metric == "spearman" else (None, None)
                entry = {
                    "population": stage, "dimension": name, "metric": metric,
                    "n": n, "n_chunks": len(set(groups)), "estimate": finite(estimates[col]),
                    "fisher_z_ci_low": z_lo, "fisher_z_ci_high": z_hi,
                }
                for method, samples in boots.items():
                    lo, hi = ci(samples[:, col])
                    entry.update({
                        f"{method}_bootstrap_ci_low": lo, f"{method}_bootstrap_ci_high": hi,
                        f"{method}_bootstrap_defined": int(np.isfinite(samples[:, col]).sum()),
                    })
                table.append(entry)
    return table


def build_archive_records(pre, post, chunks, out, cfg):
    sources = {c["id"]: c["text"] for c in chunks}
    arrays = {}
    for stage, rows in (("pre", pre), ("post", post)):
        ratings = read_json(out / f"judge_{stage}.json")
        audit = read_json(out / f"grounding_{stage}.json")
        references = {item_ref(r) for r in rows}
        if ratings.keys() != references or audit.keys() != references:
            raise ValueError(f"Incomplete archived audit for {stage}")
        result = []
        for row in rows:
            ref = item_ref(row)
            grade, raw = ratings[ref], audit[ref]
            qwen = dict(zip(RUBRIC_ORDER, grade["choices"]))
            source = sources[row["id"]]
            overlap = lexical(evidence_text(row), source)
            result.append({
                "record": ref, "source_file": row["source_file"], "chunk_id": row["id"],
                "question_type": row["question_type"], "question": row["question"], "answer": row["answer"],
                "options": row.get("options"), "deepseek": {d: row[d] for d in METRICS}, "qwen": qwen,
                "qwen_minus_deepseek": {d: qwen[d] - row[d] for d in METRICS},
                "flag_ge_1": {d: abs(qwen[d] - row[d]) >= 1 for d in METRICS},
                "grounding": LABELS[raw["choices"][0] - 1], "lexical": overlap,
                "lexical_low_overlap_flag": overlap["precision"] < cfg["audit_low_lexical_precision"],
                "judge_source_text": row["text"], "grounding_source_text": source,
            })
        write_json(out / f"archive_{stage}_per_item.json", result)
        arrays[stage] = result
    return arrays


def wilson(k, n):
    interval = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return float(interval.low), float(interval.high)


def label_count(rows):
    counts = Counter(r["grounding"] for r in rows)
    n = len(rows)
    k = counts["unsupported"]
    lo, hi = wilson(k, n)
    return {
        "n": n, **{key: counts[key] for key in LABELS},
        "unsupported_rate": k / n, "wilson_ci_low": lo, "wilson_ci_high": hi,
        "low_lexical_overlap_n": sum(row["lexical_low_overlap_flag"] for row in rows),
        "supported_low_lexical_overlap_n": sum(
            row["lexical_low_overlap_flag"] and row["grounding"] == "supported" for row in rows
        ),
        "mean_lexical_f1": scalar_mean([row["lexical"]["f1"] for row in rows]),
        "mean_rouge_l": scalar_mean([row["lexical"]["rouge_l"] for row in rows]),
    }


def score_distributions(archive):
    table = []
    for stage, rows in archive.items():
        for metric in RUBRIC_ORDER:
            for judge in ("deepseek", "qwen"):
                counts = Counter(row[judge][metric] for row in rows)
                table.append({
                    "stage": stage, "dimension": metric, "judge": judge, "n": len(rows),
                    **{f"score_{point}_n": counts[point] for point in range(1, 6)},
                    "fraction_at_maximum": counts[5] / len(rows),
                })
    return table


def grounding_tables(pre, post, archive, out, cfg):
    matches, match_log = match_items(pre, post)
    if len(matches) != 167:
        raise ValueError(f"Expected 167 archived text links, obtained {len(matches)}")
    original, revised = archive["pre"], archive["post"]
    pairs = []
    for i, (j, category) in sorted(matches.items()):
        a, b = original[j], revised[i]
        pairs.append({
            "pre_record": a["record"], "post_record": b["record"], "chunk_id": a["chunk_id"],
            "question_type": a["question_type"], "category": category,
            "pre_label": a["grounding"], "post_label": b["grounding"],
            "pre_lexical_f1": a["lexical"]["f1"], "post_lexical_f1": b["lexical"]["f1"],
        })
    write_json(out / "grounding_167_pairs.json", pairs)
    write_json(out / "archive_pair_linkage.json", json_ready(match_log))
    shared = {1, 2, 3, 4, 5}
    scopes = {
        "all_items": (original, revised),
        "matched_chunks_1_to_5": (
            [r for r in original if r["chunk_id"] in shared],
            [r for r in revised if r["chunk_id"] in shared],
        ),
        "167_paired_items": ([original[j] for i, (j, _) in sorted(matches.items())],
                            [revised[i] for i in sorted(matches)]),
    }
    rates, contrasts = [], []
    for scope, (prior, after) in scopes.items():
        a, b = label_count(prior), label_count(after)
        rates.extend({"scope": scope, "stage": stage, **count} for stage, count in (("pre", a), ("post", b)))
        independent = [[a["unsupported"], a["n"] - a["unsupported"]],
                       [b["unsupported"], b["n"] - b["unsupported"]]]
        x = np.array([r["grounding"] == "unsupported" for r in prior], dtype=int)
        y = np.array([r["grounding"] == "unsupported" for r in after], dtype=int)
        paired = scope == "167_paired_items"
        rng = np.random.default_rng(cfg["seed"])
        draws = cfg["bootstrap_replicates"]
        indices_a = item_samples(len(x), draws, rng)
        indices_b = indices_a if paired else item_samples(len(y), draws, rng)
        item_dist = y[indices_b].mean(1) - x[indices_a].mean(1)
        c0 = np.array([r["chunk_id"] for r in prior])
        c1 = np.array([r["chunk_id"] for r in after])
        keys = sorted(set(c0) | set(c1))
        a_tab = np.array([(x[c0 == key].sum(), (c0 == key).sum()) for key in keys])
        b_tab = np.array([(y[c1 == key].sum(), (c1 == key).sum()) for key in keys])
        clusters = rng.integers(0, len(keys), (draws, len(keys)))
        a_sums, b_sums = a_tab[clusters].sum(1), b_tab[clusters].sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            chunk_dist = b_sums[:, 0] / b_sums[:, 1] - a_sums[:, 0] / a_sums[:, 1]
        fisher_result = stats.fisher_exact(independent)
        mcnemar = None
        lost, gained = None, None
        if paired:
            lost = int(((x == 1) & (y == 0)).sum())
            gained = int(((x == 0) & (y == 1)).sum())
            mcnemar = float(stats.binomtest(lost, lost + gained, 0.5).pvalue) if lost + gained else 1.0
        item_lo, item_hi = ci(item_dist)
        chunk_lo, chunk_hi = ci(chunk_dist)
        contrasts.append({
            "scope": scope, "pre_n": len(x), "post_n": len(y), "n_source_chunks": len(keys),
            "post_minus_pre": float(y.mean() - x.mean()),
            "item_bootstrap_ci_low": item_lo, "item_bootstrap_ci_high": item_hi,
            "chunk_bootstrap_ci_low": chunk_lo, "chunk_bootstrap_ci_high": chunk_hi,
            "fisher_exact_p_descriptive": float(fisher_result.pvalue),
            "paired_mcnemar_exact_p": mcnemar, "unsupported_to_other": lost, "other_to_unsupported": gained,
        })
    strata = [
        {"chunk_id": chunk, "stage": stage, **label_count(rows)}
        for stage, records in archive.items()
        for chunk in sorted({r["chunk_id"] for r in records})
        for rows in [[r for r in records if r["chunk_id"] == chunk]]
    ]
    transition = [
        {"pre_label": a, "post_label": b, "n": sum(r["pre_label"] == a and r["post_label"] == b for r in pairs)}
        for a in LABELS for b in LABELS
    ]
    return rates, contrasts, strata, transition


def sensitivity_tables(archive, out):
    sample = read_json(out / "sensitivity_sample.json")
    originals = {row["record"]: row["qwen"] for row in archive["pre"]}
    if len(sample) != 60 or Counter(x["question_type"] for x in sample) != Counter(dict.fromkeys(TYPES, 15)):
        raise ValueError("Prompt sensitivity sample is not stratified 15 per type")
    x = np.array([[originals[item["record"]][d] for d in DIMS] for item in sample])
    table, cells, groups = [], [], []
    for variant in ("paraphrase_1", "paraphrase_2"):
        logbook = read_json(out / f"sensitivity_{variant}.json")
        if logbook.keys() != {item["record"] for item in sample}:
            raise ValueError(f"Incomplete sensitivity variant {variant}")
        y = np.array([logbook[item["record"]]["choices"][:5] for item in sample])
        delta = y - x
        drift = delta.mean(0)
        table.append({
            "variant": variant, "n_items": len(x), "paired_cells": int(delta.size),
            "max_abs_dimension_mean_drift": float(np.abs(drift).max()),
            "mean_abs_drift_across_dimensions": float(np.abs(drift).mean()),
            "mean_abs_item_cell_drift": float(np.abs(delta).mean()),
            "changed_cells": int((delta != 0).sum()), "changed_cell_rate": float((delta != 0).mean()),
        })
        for group, keep in [("all_types", np.ones(len(sample), dtype=bool))] + [
            (typ, np.array([item["question_type"] == typ for item in sample])) for typ in TYPES
        ]:
            for j, dim in enumerate(DIMS):
                groups.append({
                    "variant": variant, "question_type": group, "dimension": dim, "n": int(keep.sum()),
                    "original_mean": float(x[keep, j].mean()), "variant_mean": float(y[keep, j].mean()),
                    "mean_drift": float(delta[keep, j].mean()), "changed_n": int((delta[keep, j] != 0).sum()),
                })
            if group == "all_types":
                table[-1]["max_abs_type_dimension_mean_drift"] = max(
                    abs(float(delta[np.array([item["question_type"] == typ for item in sample]), j].mean()))
                    for typ in TYPES for j in range(len(DIMS))
                )
        for i, item in enumerate(sample):
            for j, dim in enumerate(DIMS):
                cells.append({
                    **item, "variant": variant, "dimension": dim,
                    "original": int(x[i, j]), "paraphrase": int(y[i, j]), "drift": int(delta[i, j]),
                })
    write_json(out / "sensitivity_600_paired_cells.json", cells)
    return table, groups


def ablation_tables(out, cfg):
    rows_by_arm = {}
    table = []
    pool_raw = {pool: read_json(out / f"ablation_pool_{pool}.json") for pool in ("direct", "fixed", "semantic")}
    for name, pool, cf, sf in ARMS:
        rows = read_json(out / f"arm_{name}.json")
        n = len(rows)
        if n != cfg["ablation_items_per_arm"]:
            raise ValueError(f"Incomplete generation slots for {name}")
        counts = Counter(row["status"] for row in rows)
        retained = [r for r in rows if r["status"] == "retained"]
        emitted = sum(r["raw_line"] is not None for r in rows)
        raw = pool_raw[pool]
        valid = sum(r["valid"] for r in rows)
        low = {"emitted": emitted, "valid": valid, "retained": len(retained)}
        if emitted != sum(counts[k] for k in ("chunk_excluded", "format_invalid", "score_excluded", "retained")):
            raise ValueError(f"Unreconciled counts in {name}: {low}")
        identity = {
            "arm": name, "pool": pool, "chunk_filter": int(cf), "score_filter": int(sf),
            "slots_requested": n, "total_response_records_emitted": sum(r["raw_line"] is not None for r in raw),
            "generated_in_budget": emitted, "overflow_records": sum(not r["budgeted"] for r in raw),
            "json_object_valid_in_budget": sum(r["json_object_valid"] for r in rows),
            "json_object_validity_per_slot": sum(r["json_object_valid"] for r in rows) / n,
            "json_object_validity_among_emitted": (
                sum(r["json_object_valid"] for r in rows) / emitted if emitted else None
            ),
            "missing_slots": counts["missing"], "schema_valid_in_budget": valid,
            "chunk_excluded_replay": counts["chunk_excluded"], "format_excluded_after_chunk": counts["format_invalid"],
            "score_excluded": counts["score_excluded"], "retained": len(retained),
            "schema_validity_per_slot": valid / n, "schema_validity_among_emitted": valid / emitted if emitted else None,
            "type_match_in_budget": sum(bool(r["type_matches"]) for r in rows),
            "retention_yield": len(retained) / n,
            "retained_exact_dup_n": sum(r["exact_duplicate"] for r in retained),
            "retained_near_dup_n": sum(r["near_duplicate"] for r in retained),
            "retained_exact_dup_rate": scalar_mean([r["exact_duplicate"] for r in retained]),
            "retained_near_dup_rate": scalar_mean([r["near_duplicate"] for r in retained]),
            "retained_contamination_n": sum(r["contamination"]["flag"] for r in retained),
            "retained_from_majority_back_matter_n": sum(r["back_matter_fraction"] > 0.5 for r in retained),
            "contamination_retained": scalar_mean([r["contamination"]["flag"] for r in retained]),
            "lexical_f1_retained": scalar_mean([r["lexical"]["f1"] for r in retained]),
            "rouge_l_retained": scalar_mean([r["lexical"]["rouge_l"] for r in retained]),
            "lexical_f1_yield": sum(r["lexical"]["f1"] for r in retained) / n,
        }
        identity.update({
            f"automated_mean_{dim}": scalar_mean([r["qwen_scores"][dim] for r in retained])
            for dim in RUBRIC_ORDER
        })
        identity["automated_mean_five_dimension_average"] = scalar_mean([
            sum(r["qwen_scores"][dim] for dim in DIMS) / len(DIMS) for r in retained
        ])
        table.append(identity)
        rows_by_arm[name] = rows
    return table, rows_by_arm


def matched_filter_contrasts(table):
    by_name = {row["arm"]: row for row in table}
    columns = (
        "retained", "schema_validity_per_slot", "retained_exact_dup_rate", "retained_near_dup_rate",
        "contamination_retained", "lexical_f1_retained", "rouge_l_retained", "lexical_f1_yield",
    )
    comparisons = []
    for name, sem_key, fixed_key in (
        ("both_filters", "full_framework", "fixed_chunk_plus_filters"),
        ("neither_filter", "ablation_no_both_filters", "fixed_chunk_2000"),
    ):
        semantic, fixed = by_name[sem_key], by_name[fixed_key]
        for metric in columns:
            a, b = semantic[metric], fixed[metric]
            comparisons.append({
                "shared_filter_state": name, "metric": metric, "semantic": a, "fixed_2000": b,
                "semantic_minus_fixed": a - b if a is not None and b is not None else None,
            })
    return comparisons


def interaction_values(values, kept, indices, conditioned_on_retention):
    subset = values[:, indices]
    if conditioned_on_retention:
        counts = kept[:, indices].sum(2)
        with np.errstate(divide="ignore", invalid="ignore"):
            means = subset.sum(2) / counts
    else:
        means = subset.mean(2)
    return means[3] - means[2] - means[1] + means[0]


def interaction_table(rows, cfg):
    order = ("ablation_no_both_filters", "ablation_no_chunk_filter", "ablation_no_score_filter", "full_framework")
    arms = [rows[name] for name in order]
    ids = [[row["record"] for row in arm] for arm in arms]
    if any(other != ids[0] for other in ids[1:]):
        raise ValueError("Semantic filter arms do not share an aligned candidate pool")
    n = len(ids[0])
    g = [row["block_id"] for row in arms[0]]
    rng = np.random.default_rng(cfg["seed"])
    draws = cfg["bootstrap_replicates"]
    sample_types = {
        "item": sample_matrix(item_samples(n, draws, rng)),
        "chunk": sample_matrix(cluster_samples(g, draws, rng)),
    }
    kept = np.array([[r["status"] == "retained" for r in arm] for arm in arms])
    output = []
    for metric in ARMS_METRICS:
        conditional = metric.endswith("_retained")
        if metric == "retention_yield":
            values = kept.astype(float)
        elif metric.startswith("lexical_f1"):
            values = np.array([[(r["lexical"] or {}).get("f1", 0) for r in arm] for arm in arms]) * kept
        elif metric.startswith("rouge_l"):
            values = np.array([[(r["lexical"] or {}).get("rouge_l", 0) for r in arm] for arm in arms]) * kept
        else:
            values = np.array([[(r["contamination"] or {}).get("flag", False) for r in arm] for arm in arms]) * kept
        est = interaction_values(values, kept, np.arange(n)[None, :], conditional)[0]
        denominators = kept.sum(1) if conditional else np.full(4, n)
        group_means = [
            float(total / denom) if denom else None for total, denom in zip(values.sum(1), denominators)
        ]
        for method, groups in sample_types.items():
            distribution = np.full(draws, np.nan)
            for positions, indices in groups:
                distribution[positions] = interaction_values(values, kept, indices, conditional)
            valid = distribution[np.isfinite(distribution)]
            lo, hi = ci(valid)
            # Bootstrap under a centered null on the same resampling scale.
            p = (np.sum(np.abs(valid - est) >= abs(est)) + 1) / (len(valid) + 1) if np.isfinite(est) and len(valid) else None
            output.append({
                "metric": metric, "resampling": method, "n_semantic_slots": n, "n_chunks": len(set(g)),
                **dict(zip(("mean_00_neither", "mean_01_score_only", "mean_10_chunk_only", "mean_11_both"), group_means)),
                "interaction_11_minus_10_minus_01_plus_00": finite(est),
                "bootstrap_ci_low": lo, "bootstrap_ci_high": hi, "bootstrap_null_centered_p": p,
                "defined_replicates": len(valid),
            })
    return output


def value_str(value):
    if value is None:
        return "NA"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)


def write_tables(folder, name, rows):
    path = folder / f"stageC_{name}"
    keys = list(rows[0])
    with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    with path.with_suffix(".md").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"# Stage C {name.replace('_', ' ')}\n\n")
        handle.write("| " + " | ".join(keys) + " |\n")
        handle.write("| " + " | ".join("---" for _ in keys) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(value_str(row[key]) for key in keys) + " |\n")


def report(pre, post, chunks, results, cfg):
    out = results / "stageC"
    archive = build_archive_records(pre, post, chunks, out, cfg)
    agreement_rows = agreement_tables(archive, cfg)
    rates, contrasts, strata, transition = grounding_tables(pre, post, archive, out, cfg)
    sensitivity, sensitivity_detail = sensitivity_tables(archive, out)
    ablation, arm_rows = ablation_tables(out, cfg)
    interaction = interaction_table(arm_rows, cfg)
    tables = {
        "cross_family_agreement": agreement_rows, "judge_score_distributions": score_distributions(archive),
        "grounding_rates": rates,
        "grounding_contrasts": contrasts, "grounding_by_chunk": strata,
        "grounding_paired_transitions": transition, "prompt_sensitivity": sensitivity,
        "prompt_sensitivity_by_cell_mean": sensitivity_detail, "ablation_arms": ablation,
        "filter_interaction": interaction, "matched_filter_chunking_contrasts": matched_filter_contrasts(ablation),
    }
    folders = results / "tables"
    folders.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_tables(folders, name, rows)
    write_json(out / "analysis.json", json_ready(tables))
    write_summary(results, tables, cfg)
    log("Stage C tables and summary written")


def write_summary(results, table, cfg):
    runtime = read_json(results / "stageC/ablation_runtime.json")
    sections = [
        "# StrongConstruct Stage C",
        "",
        "## Cross-family agreement",
        "",
        "A pinned Qwen3-4B-Instruct-2507 checkpoint independently rescored the 289 archived pre-correction and 204 archived post-correction items using greedy 4-bit NF4 inference. The original five archived rubric sections and holistic anchors each used a separate one-digit response. Rubric anchors were placed after the item and context to share a cached source prefix across independent forward passes. An initial joint-output pilot showed strong score concentration and was excluded from the result tables. Source text, questions, options, and keys were supplied without the archived DeepSeek scores.",
        "",
        "| Population | n | Holistic Spearman rho | Fisher-z 95% CI | Chunk bootstrap 95% CI | Holistic MAE | Flag at absolute difference ≥1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    agreement_rows = table["cross_family_agreement"]
    for stage in ("pre", "post", "pooled"):
        by_metric = {r["metric"]: r for r in agreement_rows if r["population"] == stage and r["dimension"] == "score"}
        s = by_metric["spearman"]
        sections.append(
            f'| {stage} | {s["n"]} | {value_str(s["estimate"])} | '
            f'[{value_str(s["fisher_z_ci_low"])}, {value_str(s["fisher_z_ci_high"])}] | '
            f'[{value_str(s["chunk_bootstrap_ci_low"])}, {value_str(s["chunk_bootstrap_ci_high"])}] | '
            f'{by_metric["mae"]["estimate"]:.3f} | {by_metric["flag_ge_1"]["estimate"]:.2%} |'
        )
    sections += [
        "", f"The agreement table includes Kendall tau-b, Pearson r, Bland–Altman bias and 95% limits of agreement, MAE, and disagreement flags for all six scales. Bias is Qwen minus DeepSeek. Both item and whole-chunk paired percentile bootstrap intervals use {cfg['bootstrap_replicates']:,} resamples. The Fisher-z interval for Spearman is an approximation with tied scores. Post-correction contains five source clusters.",
        "", "## Source grounding", "",
        "Qwen classified question and keyed-answer claims against the original chunksmerge text for both stages. The lexical audit records maximum sentence or adjacent-sentence token overlap F1 and exact ROUGE-L F1 on the same span. For selected options it checks the option text. For true/false items it checks the statement, and classification handles the truth label. Lexical overlap verifies textual coverage and cannot determine entailment or polarity. Low lexical precision is flagged for review; model labels are retained as recorded.",
        "",
        "| Population | Unsupported pre | Unsupported post | Post − pre | Chunk-bootstrap 95% CI | Fisher exact p | Paired exact McNemar p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_scope = {(r["scope"], r["stage"]): r for r in table["grounding_rates"]}
    for r in table["grounding_contrasts"]:
        a, b = by_scope[(r["scope"], "pre")], by_scope[(r["scope"], "post")]
        sections.append(
            f'| {r["scope"]} | {a["unsupported"]}/{a["n"]} ({a["unsupported_rate"]:.2%}) | '
            f'{b["unsupported"]}/{b["n"]} ({b["unsupported_rate"]:.2%}) | {100*r["post_minus_pre"]:+.2f} pp | '
            f'[{100*r["chunk_bootstrap_ci_low"]:.2f}, {100*r["chunk_bootstrap_ci_high"]:.2f}] pp | '
            f'{r["fisher_exact_p_descriptive"]:.4g} | {value_str(r["paired_mcnemar_exact_p"])} |'
        )
    sections += [
        "", "Fisher p values summarize the marginal 2×2 tables under independent-item assumptions. The 167-pair comparison uses exact McNemar inference and Stage A linkage based on one-to-one text matching within source chunk and question type. Wilson intervals accompany each observed rate in the rate table. The two comparative bootstrap intervals resample items or source chunks with common draws for linked pairs.", "",
        "## Prompt sensitivity", "",
        "The seed-42 pre-correction sample contains 60 items, 15 from each question type. Five dimensions give 300 paired score comparisons per paraphrase, 600 across both. The 300 original scores were reused from the archive evaluation, for 600 additional model ratings and 900 ratings represented in the comparison. The archived anchors form the original condition, and the output format is held constant.",
        "",
        "| Paraphrase | Maximum absolute dimension-mean drift | Maximum absolute type × dimension mean drift | Mean absolute dimension-mean drift | Changed cells |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in table["prompt_sensitivity"]:
        sections.append(
            f'| {r["variant"]} | {r["max_abs_dimension_mean_drift"]:.3f} | '
            f'{r["max_abs_type_dimension_mean_drift"]:.3f} | {r["mean_abs_drift_across_dimensions"]:.3f} | '
            f'{r["changed_cells"]}/{r["paired_cells"]} ({r["changed_cell_rate"]:.2%}) |'
        )
    sections += [
        "", "## Seven-arm comparison", "",
        "Each arm starts from a budget of 60 generation slots. The three base pools use the full guideline, consecutive fixed 2,000-character windows, or the archived semantic chunks. The fixed two arms share one realized pool. The four semantic arms share a second pool so both filter factors can be toggled on identical items. The chunk exclusion is replayed before format and score exclusion. It discards slots sourced from windows with over 50% text from archived back matter (chunks 6–10). Candidate generation for excluded chunks is logged to measure the counterfactual no-filter outcome.",
        "",
        f"The score filter retains items with Qwen holistic score ≥{cfg['score_keep_min']}. Qwen also generated and scored the candidates, so automated rubric means are descriptive and selection-dependent. Objective measurements use per-record JSON and item-schema validation, exact and near duplicate flags, content-based back-matter contamination, and lexical F1/ROUGE-L against the generation context. Exact duplicates have the same normalized type, question, key, and options as an earlier retained item. Near duplicates are non-exact items with question-and-answer string similarity at or above the configured cutoff. A contamination flag is triggered by bibliographic or editorial markers or stronger lexical evidence in the back matter. The fixed-plus-filters comparison holds both filter rules constant. Window lengths and coverage still differ between fixed and semantic chunking.",
        "",
        "| Arm | Emitted in budget | Chunk excluded | Invalid after chunk filter | Score excluded | Retained | Schema valid / 60 | Contamination / retained | Lexical F1 | ROUGE-L F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in table["ablation_arms"]:
        sections.append(
            f'| {r["arm"]} | {r["generated_in_budget"]} | {r["chunk_excluded_replay"]} | '
            f'{r["format_excluded_after_chunk"]} | {r["score_excluded"]} | {r["retained"]} | '
            f'{r["schema_valid_in_budget"]} | {r["retained_contamination_n"]}/{r["retained"]} | '
            f'{value_str(r["lexical_f1_retained"])} | {value_str(r["rouge_l_retained"])} |'
        )
    sections += [
        "", "### Filter interaction", "",
        "Interaction is the difference of differences on the four semantic arms (both − chunk only − score only + neither). Lexical F1 yield assigns zero to unretained slots, so it measures lexical coverage delivered per scheduled slot. Retained-only metrics have arm-specific denominators and describe changes in retained composition. Two-sided p values use the centered bootstrap null. Inference is conditional on the observed guideline and model outputs.",
        "",
        "| Objective measure | Chunk-bootstrap interaction | 95% CI | p |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in table["filter_interaction"]:
        if r["resampling"] == "chunk":
            sections.append(
                f'| {r["metric"]} | {value_str(r["interaction_11_minus_10_minus_01_plus_00"])} | '
                f'[{value_str(r["bootstrap_ci_low"])}, {value_str(r["bootstrap_ci_high"])}] | '
                f'{value_str(r["bootstrap_null_centered_p"])} |'
            )
    primary = next(
        row for row in table["filter_interaction"]
        if row["metric"] == "lexical_f1_yield" and row["resampling"] == "chunk"
    )
    lo, hi, pvalue = primary["bootstrap_ci_low"], primary["bootstrap_ci_high"], primary["bootstrap_null_centered_p"]
    if sum(row["score_excluded"] for row in table["ablation_arms"]) == 0:
        interpretation = (
            "The score filter excluded zero items at the specified cutoff. All 2,000 resamples therefore "
            "gave zero interaction. The interval describes the identical observed retention masks."
        )
    elif lo is not None and lo > 0 and pvalue < 0.05:
        interpretation = "The primary lexical F1 yield measure showed a positive interaction in this run."
    elif hi is not None and hi < 0 and pvalue < 0.05:
        interpretation = "The primary lexical F1 yield measure showed a negative interaction in this run."
    else:
        interpretation = "Evidence for a positive filter interaction on lexical F1 yield was inconclusive at this budget."
    sections.extend(("", interpretation))
    sections += [
        "", f"Ablation invocation wall time including inference and export was {runtime['wall_seconds_this_invocation']/60:.2f} minutes. See the run metadata for checkpoint reuse.",
        "", "## Figure 6 caption", "",
        "A. Objective CMB-Exam accuracy on 150 hepatobiliary and 150 general regression items. Points summarize three LoRA seeds, with bars showing seed SD. Base is a single deterministic zero-shot evaluation. The bracket gives the hepatobiliary Corrected minus Uncorrected difference and its 95% paired item-bootstrap CI. B. Lexical overlap F1, ROUGE-L F1, and back-matter contamination across seven Stage C arms, each allocated 60 generation slots. Metrics are computed on retained items, with per-arm denominators shown. Shading marks the fixed-window and semantic conditions with identical filter rules.",
        "", "## Reproduction files", "",
        "The stageC directory contains original candidate outputs, per-item judge and grounding outputs, prompt text and hashes, fixed and semantic pool decisions, the inferred linkage, 600 sensitivity cell comparisons, and the machine-readable analysis. The tables directory contains CSV and Markdown exports. Figure 6 uses the verified Stage B prediction results and the Stage C arm table.",
    ]
    (results / "stageC_summary.md").write_text("\n".join(sections) + "\n", encoding="utf-8")

