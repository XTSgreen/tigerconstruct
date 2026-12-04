"""Run the second-specialty clinical microbiology CMB experiment."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from difflib import SequenceMatcher
import gc
import math
import os
from pathlib import Path
import random
import re
import statistics
import unicodedata

if __name__ == "__main__":
    # PEFT can probe the Hub for base-model metadata during adapter serialization.
    os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
from scipy.sparse import csr_matrix
import torch
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from peft import PeftModel
from transformers import AutoTokenizer, set_seed

from run_downstream_lora import (
    BENCHMARKS, LETTERS, ROOT, benchmark_prompts, environment, evaluate, interval,
    load_base, log, normalize_stem, paired_mcnemar, prompt_ids, read_json,
    seed_metrics, sha_file, sha_object, verify_predictions, write_json,
)
from run_stageE1_hepatobiliary_opt import train


CONFIG = ROOT / "configs/lora_config_stageE2.yaml"
OUTPUT = ROOT / "results/stageE2"
ARMS = ("base_qwen3_4b", "unfiltered_low_tier_sft", "strongconstruct_curated_sft")
METADATA = ("exam_type", "exam_class", "exam_subject", "question_type")
VISUAL = re.compile(r"如下图|见下图|见图|如图所示|为下图|下图为|如下表|见下表|见表|下表为")
OPTION_START = re.compile(r"(?<!\S)([A-F])(?:[.、:)]\s*|\s+)")
CONTROL = re.compile(r"<\|[^|]+\|>|</?think>")


def verify_hash(path, expected):
    actual = sha_file(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
    return actual


def scope_patterns(cfg):
    return [re.compile(cfg[key], re.IGNORECASE) for key in (
        "target_pattern", "target_subject_pattern", "clinical_pattern", "outside_scope_pattern",
    )]


def load_cmb(cfg):
    source_path = Path(hf_hub_download(
        cfg["dataset_id"], cfg["questions_file"], revision=cfg["revision"],
        repo_type="dataset", local_files_only=True,
    ))
    gold_path = BENCHMARKS / "cmb_official_answers.json"
    general_path = BENCHMARKS / "cmb_general_regression.json"
    verify_hash(source_path, cfg["questions_sha256"])
    verify_hash(gold_path, cfg["answers_sha256"])
    verify_hash(general_path, cfg["general_sha256"])
    source, gold, general = map(read_json, (source_path, gold_path, general_path))
    gold_by_id = {row["id"]: row for row in gold}
    source_by_id = {row["id"]: row for row in source}
    if len(source_by_id) != 11200 or len(source) != len(source_by_id):
        raise ValueError("Expected 11,200 unique CMB-Exam source IDs")
    if len(gold) != len(gold_by_id) or source_by_id.keys() != gold_by_id.keys():
        raise ValueError("Official CMB question and answer identifiers disagree")
    if len({row["id"] for row in general}) != len(general) or len(general) != cfg["general_n"]:
        raise ValueError("Unexpected pinned general-regression size or duplicate IDs")
    for item in general:
        row = source_by_id[item["id"]]
        if (item["question"] != row["question"].strip()
                or item["options"] != cmb_options(row)
                or item["answer"] != gold_by_id[item["id"]]["answer"].strip()
                or any(item[field] != row[field] for field in METADATA)):
            raise ValueError(f"General-regression item disagrees with pinned CMB: {item['id']}")
    return source, gold_by_id, general


def cmb_options(row):
    return {key: text.strip() for key, text in sorted(row["option"].items()) if text and text.strip()}


def ngrams(stem, width):
    return {stem[i:i + width] for i in range(len(stem) - width + 1)}


def item_overlap(stem, other, cfg):
    width = cfg["stem_ngram"]
    if not stem or not other:
        return False
    if ngrams(stem, width) & ngrams(other, width):
        return True
    threshold = cfg["stem_similarity_threshold"]
    matcher = SequenceMatcher(None, stem, other, autojunk=False)
    return matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold


def build_benchmark(source, gold, general, cfg):
    target, subject, clinical, out_of_scope = scope_patterns(cfg)
    fixed_ids = {item["id"] for item in general}
    fixed_stems = [normalize_stem(item["question"]) for item in general]
    candidates, counts = [], Counter()
    seen_stems = set()
    for row in sorted(source, key=lambda item: item["id"]):
        qid, stem = row["id"], row["question"].strip()
        if not (target.search(stem) or subject.search(row["exam_subject"] or "")):
            continue
        counts["topic_matches"] += 1
        if row["question_type"] != "单项选择题":
            counts["excluded_non_single_choice"] += 1
            continue
        key = gold[qid]
        options, answer = cmb_options(row), key["answer"].strip()
        if (any(row[field] != key[field] for field in METADATA)
                or not 4 <= len(options) <= len(LETTERS)
                or list(options) != list(LETTERS[:len(options)]) or answer not in options):
            counts["excluded_invalid_options_or_metadata"] += 1
            continue
        if not clinical.search(stem) or out_of_scope.search("\n".join((stem, *options.values()))):
            counts["excluded_outside_clinical_scope"] += 1
            continue
        normalized = normalize_stem(stem)
        if not normalized or VISUAL.search(stem):
            counts["excluded_visual_or_empty"] += 1
            continue
        if qid in fixed_ids or any(item_overlap(normalized, other, cfg) for other in fixed_stems):
            counts["excluded_general_overlap"] += 1
            continue
        if normalized in seen_stems:
            counts["excluded_internal_exact_stem_duplicate"] += 1
            continue
        seen_stems.add(normalized)
        candidates.append({
            "id": qid, "question": stem, "options": options, "answer": answer,
            "keyword_matches": sorted(set(target.findall(stem))),
            **{field: row[field] for field in METADATA},
        })
    n = cfg["microbiology_n"]
    if not 150 <= n <= 200 or len(candidates) < n:
        raise ValueError(f"Expected at least {n} clinical benchmark candidates, found {len(candidates)}")
    counts["eligible"] = len(candidates)
    selected = sorted(random.Random(cfg["benchmark_seed"]).sample(candidates, n), key=lambda x: x["id"])
    document = {
        "dataset_id": cfg["dataset_id"], "dataset_commit": cfg["revision"],
        "split": "CMB-Exam test", "config": {key: cfg[key] for key in (
            "questions_file", "questions_sha256", "answers_sha256", "general_sha256", "scope",
            "target_pattern", "target_subject_pattern", "clinical_pattern", "outside_scope_pattern",
            "benchmark_seed", "stem_similarity_threshold", "stem_ngram",
        )},
        "rule": "Topic in the stem or named specialty. Clinical focus in stem. Official single choice with four to six contiguous valid options and matching gold metadata. Exclude visual dependencies, duplicate normalized stems and any pinned general-set overlap by ID or stem rule. Uniformly sample from the remaining source-ID ordered pool.",
        "counts": dict(counts), "n": n, "general_overlap": 0,
        "ids": [row["id"] for row in selected], "items": selected,
    }
    write_json(BENCHMARKS / "cmb_microbiology.json", document)
    log(f"Clinical microbiology benchmark: {n}/{len(candidates)} items; general-regression overlap: 0")
    return {"microbiology": selected, "general_regression": general}


def normalized_option_text(value):
    return unicodedata.normalize("NFKC", value).strip()


def training_options(value):
    if not value:
        return {}
    text = normalized_option_text(value)
    matches = list(OPTION_START.finditer(text))
    labels = [match[1] for match in matches]
    if len(labels) < 4 or labels != list(LETTERS[:len(labels)]) or matches[0].start() != 0:
        return {}
    return {
        label: text[match.end():matches[index + 1].start() if index + 1 < len(matches) else len(text)].strip()
        for index, (label, match) in enumerate(zip(labels, matches))
    }


def load_corpus(cfg):
    root = Path(cfg["source_root"])
    score_path = root / cfg["source_chunk_scores"]
    chunks = read_json(score_path)
    chunk_by_id = {x["id"]: (normalize_stem(x["text"]), x["score"]) for x in chunks}
    if len(chunk_by_id) != len(chunks):
        raise ValueError("Duplicate parent chunk identifiers")
    rows, files = [], {}
    for filename, kind in cfg["source_files"].items():
        path = root / filename
        data = read_json(path)
        scores, raw_fields = Counter(), Counter()
        for line, item in enumerate(data):
            raw_fields.update(item.keys())
            source_score = None
            if "source_file" in item:
                parent_stem, source_score = chunk_by_id[item["id"]]
                if normalize_stem(item["text"]) != parent_stem:
                    raise ValueError(f"Parent chunk text disagrees with archive ID in {filename}:{line}")
            scores[str(source_score)] += 1
            rows.append({
                "id": f"{filename}:{line}", "source_file": filename, "source_chunk_id": item["id"] if source_score is not None else None,
                "format": kind, "question": item["question"].strip(), "answer": item["answer"].strip(),
                "raw_options": item.get("options", ""), "source_chunk_score": source_score,
            })
        files[filename] = {
            "sha256": sha_file(path), "rows": len(data), "field_counts": dict(raw_fields),
            "source_chunk_score_counts": dict(scores),
        }
    return rows, {
        "files": files, "parent_chunk_file": score_path.name,
        "parent_chunk_sha256": sha_file(score_path),
        "parent_chunk_score_counts": dict(Counter(str(item["score"]) for item in chunks)),
        "score_interpretation": "The recorded grades describe textbook source chunks. Textbook items are joined to their parent chunks by chunk ID and verified normalized full-chunk text. Workbook scores are unavailable.",
    }


def count_feature_matrices(left, right):
    """Use multiset character intersection as SequenceMatcher's exact upper bound."""
    features = {}
    matrices = []
    for stems in (left, right):
        columns, pointers = [], [0]
        for stem in stems:
            for char, count in Counter(stem).items():
                columns.extend(features.setdefault((char, i), len(features)) for i in range(count))
            pointers.append(len(columns))
        matrices.append((columns, pointers))
    return [
        csr_matrix(
            (np.ones(len(columns), dtype=np.int32), columns, pointers),
            shape=(len(pointers) - 1, len(features)),
        )
        for columns, pointers in matrices
    ]


def all_leakage_matches(rows, test, cfg):
    """Audit every raw training/CMB pair, bypassing only provably below-threshold ratios."""
    width, threshold = cfg["stem_ngram"], cfg["stem_similarity_threshold"]
    fraction = Fraction(str(threshold))
    left = list(dict.fromkeys(normalize_stem(row["question"]) for row in rows))
    right = [normalize_stem(row["question"]) for row in test]
    left_features, right_features = count_feature_matrices(left, right)
    right_features = right_features.transpose().tocsr()
    right_lengths = np.asarray(list(map(len, right)))
    matchers = [SequenceMatcher(None, "", stem, autojunk=False) for stem in right]
    gram_to_test = defaultdict(set)
    for index, stem in enumerate(right):
        for gram in ngrams(stem, width):
            gram_to_test[gram].add(index)
    results = {}
    full_ratios = 0
    for start in range(0, len(left), 256):
        intersections = left_features[start:start + 256] @ right_features
        for offset, stem in enumerate(left[start:start + 256]):
            overlaps = defaultdict(dict)
            for gram in ngrams(stem, width):
                for j in gram_to_test.get(gram, ()):
                    overlaps[j]["ngram_overlap"] = True
            lo, hi = intersections.indptr[offset:offset + 2]
            indices, values = intersections.indices[lo:hi], intersections.data[lo:hi]
            valid = indices[
                2 * fraction.denominator * values
                >= fraction.numerator * (len(stem) + right_lengths[indices])
            ]
            for j in valid:
                matcher = matchers[j]
                matcher.set_seq1(stem)
                ratio = matcher.ratio()
                full_ratios += 1
                if ratio >= threshold:
                    overlaps[j]["sequence_matcher_ratio"] = ratio
            if stem == "":
                results[stem] = []
            elif overlaps:
                results[stem] = [
                    {"cmb_id": test[j]["id"], **overlaps[j]} for j in sorted(overlaps)
                ]
        if start % 4096 == 0:
            log(f"Leakage audit: {min(start + 256, len(left))}/{len(left)} unique source stems checked")
    return results, {"unique_candidate_stems": len(left), "full_sequence_matcher_ratios": full_ratios}


def eligible_rows(rows, overlaps, eval_cfg, tokenizer, max_len):
    _, _, clinical, out_of_scope = scope_patterns(eval_cfg)
    counts, valid = defaultdict(Counter), []
    for row in rows:
        stem, answer = row["question"], row["answer"]
        norm = normalize_stem(stem)
        raw_options = row["raw_options"]
        filename = row["source_file"]
        prompt_text = "\n".join((stem, raw_options, answer))
        if overlaps.get(norm):
            reason = "leakage"
        elif not norm or not answer or VISUAL.search(stem) or CONTROL.search(prompt_text):
            reason = "invalid_or_visual_question"
        elif not clinical.search(stem) or out_of_scope.search(prompt_text):
            reason = "outside_clinical_scope"
        else:
            reason = "eligible"
            if row["format"] == "single_choice":
                options = training_options(raw_options)
                answer = normalized_option_text(answer).upper()
                if answer not in options or not all(options.values()):
                    reason = "invalid_or_non_single_choice"
                else:
                    choices = "\n".join(f"{key}. {option}" for key, option in options.items())
                    stem = f"请回答下面的医学单项选择题。只输出一个大写选项字母。\n\n{stem}\n{choices}"
            if reason == "eligible":
                prefix = prompt_ids(tokenizer, stem)
                targets = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
                if len(prefix) + len(targets) > max_len:
                    reason = "over_max_seq_len"
                else:
                    valid.append({**row, "normalized_stem": norm, "example": (prefix + targets, len(prefix))})
        counts[filename][reason] += 1
    # When equivalent stems occur in different formats or sources, keep the first eligible archive row.
    unique = {}
    for row in valid:
        key = row["normalized_stem"]
        if key in unique:
            counts[row["source_file"]]["eligible"] -= 1
            counts[row["source_file"]]["duplicate_candidate_stem"] += 1
        else:
            unique[key] = row
    return list(unique.values()), {filename: dict(values) for filename, values in counts.items()}


def prepare(cfg, tokenizer):
    ev, train_cfg = cfg["evaluation"], cfg["training"]
    source, gold, general = load_cmb(ev)
    benchmarks = build_benchmark(source, gold, general, ev)
    rows, schema = load_corpus(cfg)
    audit_path = OUTPUT / "leakage_audit.json"
    signature = sha_object({
        "dataset_hash": ev["questions_sha256"], "rule": [ev["stem_similarity_threshold"], ev["stem_ngram"]],
        "files": {name: meta["sha256"] for name, meta in schema["files"].items()},
        "algorithm": "NFKC-and-casefold-then-alphanumeric-v1",
    })
    selected_ids = {row["id"] for row in benchmarks["microbiology"]}
    general_ids = {row["id"] for row in general}
    if audit_path.exists() and (audit := read_json(audit_path)).get("signature") == signature:
        by_stem = {}
        removed_by_id = {record["training_id"]: record["matches"] for record in audit["excluded_records"]}
        for row in rows:
            if row["id"] in removed_by_id:
                by_stem[normalize_stem(row["question"])] = removed_by_id[row["id"]]
    else:
        by_stem, diagnostic = all_leakage_matches(rows, source, ev)
        excluded = [
            {"training_id": row["id"], "matches": by_stem[stem]}
            for row in rows if by_stem.get(stem := normalize_stem(row["question"]))
        ]
        audit = {
            "signature": signature, "train_source_schema": schema,
            "rule": "NFKC, casefold, keep alphanumeric characters, then SequenceMatcher(autojunk=False) >= 0.60 or any common 8-character substring. All raw candidate rows compared to all pinned CMB-Exam test stems. Exact multiset intersection safely prunes below-threshold SequenceMatcher evaluations.",
            "candidate_rows": len(rows), "cmb_test_rows": len(source),
            "logical_pairs_checked": len(source) * len(rows), **diagnostic,
            "excluded_records": excluded,
        }
    audit["train_source_schema"] = schema
    excluded = audit["excluded_records"]
    audit["removed_any_test"] = len(excluded)
    audit["removed_selected_microbiology"] = sum(
        any(match["cmb_id"] in selected_ids for match in record["matches"]) for record in excluded
    )
    audit["removed_pinned_general"] = sum(
        any(match["cmb_id"] in general_ids for match in record["matches"]) for record in excluded
    )
    audit["removed_by_source"] = dict(Counter(row["training_id"].split(":")[0] for row in excluded))
    audit["removed_with_sequence_matcher"] = sum(
        any("sequence_matcher_ratio" in match for match in row["matches"]) for row in excluded
    )
    audit["removed_with_8gram"] = sum(
        any("ngram_overlap" in match for match in row["matches"]) for row in excluded
    )
    write_json(audit_path, audit)
    valid, counts = eligible_rows(rows, by_stem, ev, tokenizer, train_cfg["max_seq_len"])
    audit["training_eligibility_by_source"] = counts
    audit["eligible_pool_by_format"] = dict(Counter(row["format"] for row in valid))
    audit["eligible_high_parent_score_pool_by_format"] = dict(Counter(
        row["format"] for row in valid if row["source_chunk_score"] == train_cfg["curated_chunk_score"]
    ))
    audit["general_regression_n"] = len(general_ids)
    audit["microbiology_test_n"] = len(selected_ids)
    audit["cross_test_overlaps"] = 0
    write_json(audit_path, audit)
    log(f"Removed {len(excluded)} source candidates across pinned CMB; "
        f"{audit['removed_selected_microbiology']} overlap selected microbiology items; "
        f"{audit['removed_pinned_general']} overlap the general set")
    log(f"Eligible formats {audit['eligible_pool_by_format']}; high parent score "
        f"{audit['eligible_high_parent_score_pool_by_format']}")
    return benchmarks, valid, audit


def select_arms(valid, audit, cfg):
    curated, control = [], []
    rng = random.Random(cfg["sample_seed"])
    for kind, target in cfg["items_by_format"].items():
        pool = [row for row in valid if row["format"] == kind]
        high = [row for row in pool if row["source_chunk_score"] == cfg["curated_chunk_score"]]
        if len(high) < target or len(pool) < 2 * target:
            raise ValueError(f"{kind}: target {target}, high-scoring {len(high)}, total {len(pool)}")
        picked = rng.sample(high, target)
        curated.extend(picked)
        selected = {row["id"] for row in picked}
        control.extend(rng.sample([row for row in pool if row["id"] not in selected], target))
    arms = dict(zip(ARMS[1:], (control, curated)))
    source_exclusions = {row["training_id"] for row in audit["excluded_records"]}
    all_stems = set()
    info = {}
    for arm, rows in arms.items():
        rows.sort(key=lambda row: row["id"])
        ids, stems = {row["id"] for row in rows}, {row["normalized_stem"] for row in rows}
        if (len(rows) != cfg["items_per_arm"] or len(ids) != len(rows) or len(stems) != len(rows)
                or all_stems.intersection(stems) or ids.intersection(source_exclusions)):
            raise ValueError(f"{arm}: invalid sample size, duplicate stem or test leakage")
        all_stems.update(stems)
        lengths = [len(row["example"][0]) for row in rows]
        info[arm] = {
            "n": len(rows), "format_counts": dict(Counter(row["format"] for row in rows)),
            "source_counts": dict(Counter(row["source_file"] for row in rows)),
            "parent_score_counts": dict(Counter(str(row["source_chunk_score"]) for row in rows)),
            "mean_tokens": statistics.mean(lengths), "max_tokens": max(lengths),
            "assistant_tokens_per_epoch": sum(len(ids) - prefix for ids, prefix in (r["example"] for r in rows)),
            "sample_sha256": sha_object([(row["id"], row["example"]) for row in rows]),
            "items": [{field: row[field] for field in (
                "id", "format", "source_file", "source_chunk_id", "source_chunk_score",
            )} for row in rows],
        }
    write_json(OUTPUT / "training_manifest.json", {
        "rule": "Fixed per-format sample sizes in both arms. Uniformly sample the curated arm from textbook items linked to a 5/5 parent chunk. Randomly sample the score-blind control from the remaining eligible textbook and workbook items of each format. Both arms use identical clinical scope, sequence length limits, validation, stem deduplication and leakage rules. Selection is reused for all optimizer seeds.",
        "source_score_scope": "The grades describe archived textbook source chunks. Workbook scores are unavailable. The control uses score-blind sampling and differs in source composition.",
        "random_seed": cfg["sample_seed"], "train_arms": info,
    })
    return arms, info


def prediction(model, tokenizer, benchmarks, encodings, cfg, arm, seed, signature, training=None):
    path = OUTPUT / "predictions" / arm / f"seed_{seed}.json"
    if path.exists():
        result = read_json(path)
        if (result["signature"], result["arm"], result["seed"]) != (signature, arm, seed):
            raise ValueError(f"Prediction provenance mismatch: {path}")
        verify_predictions(benchmarks, result["predictions"])
        if result["metrics"] != seed_metrics(result["predictions"]):
            raise ValueError(f"Saved prediction metrics disagree: {path}")
        return result
    outputs, scorer = evaluate(model, tokenizer, benchmarks, encodings, cfg["batch_size"])
    verify_predictions(benchmarks, outputs)
    result = {
        "arm": arm, "seed": seed, "signature": signature, "training": training,
        "scorer": scorer, "metrics": seed_metrics(outputs), "predictions": outputs,
    }
    write_json(path, result)
    log(f"{arm}/{seed} results {result['metrics']}")
    return result


def summarize(results, cfg):
    rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    replicates = cfg["evaluation"]["bootstrap_replicates"]
    seeds = cfg["training"]["seeds"]
    stats, comparisons = {}, {}
    for subset in next(iter(results.values()))[0]["metrics"]:
        correct = {
            arm: np.asarray([[item["correct"] for item in r["predictions"][subset]] for r in runs], dtype=bool)
            for arm, runs in results.items()
        }
        n = correct[ARMS[0]].shape[1]
        bootstrap_ids = rng.integers(0, n, size=(replicates, n))
        stats[subset] = {}
        for arm, values in correct.items():
            accuracy = values.mean(axis=1)
            stats[subset][arm] = {
                "n": n, "mean": float(accuracy.mean()), "seed_sd": float(accuracy.std(ddof=1)),
                "accuracy_ci95": interval(values.mean(axis=0), bootstrap_ids),
                "per_seed": [{"seed": result["seed"], **result["metrics"][subset]} for result in results[arm]],
            }
        comparisons[subset] = {}
        for candidate, baseline in ((ARMS[2], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[1], ARMS[0])):
            a, b = correct[candidate], correct[baseline]
            delta = a.astype(float) - b
            comparisons[subset][f"{candidate}_vs_{baseline}"] = {
                "arm": candidate, "comparator": baseline,
                "mean_delta": float(delta.mean()),
                "paired_delta_ci95": interval(delta.mean(axis=0), bootstrap_ids),
                "per_seed": [
                    {
                        "seed": seed, "delta": float(delta[i].mean()),
                        "paired_delta_ci95": interval(delta[i], bootstrap_ids),
                        **paired_mcnemar(a[i], b[i]),
                    } for i, seed in enumerate(seeds)
                ],
            }
    return stats, comparisons


def export_tables(stats, comparisons):
    folder = ROOT / "results/tables"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder / "stageE2_microbiology_cmb"
    fields = (
        "benchmark", "metric", "arm", "comparator", "seed", "n", "correct", "estimate",
        "seed_sd", "ci95_low", "ci95_high", "candidate_only_correct", "comparator_only_correct",
        "exact_mcnemar_p",
    )
    csv_rows = []
    lines = [
        "# Stage E2 clinical microbiology and infectious disease",
        "",
        "Accuracy uses the highest next-token log-probability among the original valid choices. "
        "Intervals resample test items and keep predictions paired across arms and seeds. "
        "Exact two-sided McNemar tests use the matched predictions separately for each seed.",
        "",
        "The control is a score-blind random sample from the remaining eligible training items. "
        "The curated sample uses textbook questions linked to parent chunks scored 5/5. "
        "These scores describe the source chunks. Both training arms use 1,500 items "
        "and identical format counts. General-regression estimates refer to the fixed 150-item check.",
        "",
        "| Benchmark | Arm | n | Correct per seed | Mean accuracy | Seed SD | 95% CI |",
        "|---|---|---:|---|---:|---:|---|",
    ]
    for subset, arms in stats.items():
        for arm, metric in arms.items():
            low, high = metric["accuracy_ci95"]
            counts = ", ".join(str(row["correct"]) for row in metric["per_seed"])
            n = metric["n"]
            lines.append(f"| {subset} | {arm} | {n} | {counts} | {metric['mean']:.2%} | "
                         f"{metric['seed_sd']:.2%} | [{low:.2%}, {high:.2%}] |")
            csv_rows.append({
                "benchmark": subset, "metric": "mean_accuracy", "arm": arm, "n": n,
                "estimate": metric["mean"], "seed_sd": metric["seed_sd"], "ci95_low": low, "ci95_high": high,
            })
            csv_rows.extend({
                "benchmark": subset, "metric": "seed_accuracy", "arm": arm, "seed": row["seed"],
                "n": n, "correct": row["correct"], "estimate": row["accuracy"],
            } for row in metric["per_seed"])
    lines.extend((
        "", "| Benchmark | Arm | Comparator | Mean delta (pp) | Paired 95% CI (pp) | Exact McNemar p (42, 43, 44) |",
        "|---|---|---|---:|---|---|",
    ))
    for subset, pairs in comparisons.items():
        for comparison in pairs.values():
            arm, baseline = comparison["arm"], comparison["comparator"]
            delta = comparison["mean_delta"]
            low, high = comparison["paired_delta_ci95"]
            ps = ", ".join(f"{row['p_value']:.6g}" for row in comparison["per_seed"])
            n = stats[subset][arm]["n"]
            lines.append(f"| {subset} | {arm} | {baseline} | {100 * delta:+.2f} | "
                         f"[{100 * low:+.2f}, {100 * high:+.2f}] | {ps} |")
            csv_rows.append({
                "benchmark": subset, "metric": "mean_accuracy_delta", "arm": arm, "comparator": baseline,
                "n": n, "estimate": delta, "ci95_low": low, "ci95_high": high,
            })
            csv_rows.extend({
                "benchmark": subset, "metric": "seed_accuracy_delta", "arm": arm, "comparator": baseline,
                "seed": row["seed"], "n": row["n"], "estimate": row["delta"],
                "ci95_low": row["paired_delta_ci95"][0], "ci95_high": row["paired_delta_ci95"][1],
                "candidate_only_correct": row["corrected_only_correct"],
                "comparator_only_correct": row["comparator_only_correct"], "exact_mcnemar_p": row["p_value"],
            } for row in comparison["per_seed"])
    csv_temp = prefix.with_suffix(".csv.tmp")
    with csv_temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    csv_temp.replace(prefix.with_suffix(".csv"))
    md_temp = prefix.with_suffix(".md.tmp")
    md_temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    md_temp.replace(prefix.with_suffix(".md"))


def run(cfg, model_dir, tokenizer, benchmarks, valid, audit):
    train_cfg, eval_cfg, model_cfg = cfg["training"], cfg["evaluation"], cfg["model"]
    arms, details = select_arms(valid, audit, train_cfg)
    signatures = {
        "config": sha_file(CONFIG), "benchmark": sha_object(benchmarks), "leakage": audit["signature"],
        "input_sample": {arm: values["sample_sha256"] for arm, values in details.items()},
    }
    signature = sha_object(signatures)
    source = {"id": model_cfg["id"], "revision": model_cfg["revision"]}
    if (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
            or train_cfg["batch_size"] * train_cfg["gradient_accumulation_steps"] != train_cfg["effective_batch_size"]):
        raise RuntimeError("Configured CUDA/bfloat16 or gradient-accumulation contract is not available")
    encodings = benchmark_prompts(tokenizer, benchmarks)
    results = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for seed in train_cfg["seeds"]:
            pred_path = OUTPUT / "predictions" / arm / f"seed_{seed}.json"
            if pred_path.exists():
                results[arm].append(prediction(None, tokenizer, benchmarks, encodings, eval_cfg, arm, seed, signature))
                continue
            set_seed(seed)
            model = load_base(model_dir, model_cfg)
            training = None
            if arm != ARMS[0]:
                run_dir = OUTPUT / "runs" / arm / f"seed_{seed}"
                training_signature = sha_object((signature, arm, seed))
                training_path = run_dir / "training.json"
                if training_path.exists():
                    training = read_json(training_path)
                    if training["signature"] != training_signature:
                        raise ValueError(f"Training provenance mismatch: {training_path}")
                else:
                    log(f"Training {arm}/{seed} on {len(arms[arm])} archived examples")
                    training = train(
                        model, tokenizer, [row["example"] for row in arms[arm]],
                        train_cfg, source, arm, seed, run_dir, training_signature,
                    )
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                    model = load_base(model_dir, model_cfg)
                verify_hash(run_dir / "adapter/adapter_model.safetensors", training["adapter_sha256"])
                model = PeftModel.from_pretrained(model, run_dir / "adapter", is_trainable=False)
            results[arm].append(prediction(model, tokenizer, benchmarks, encodings, eval_cfg, arm, seed, signature, training))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    stats, comparisons = summarize(results, cfg)
    export_tables(stats, comparisons)
    write_json(OUTPUT / "summary.json", {
        "signature": signature, "inputs": signatures, "model": source, "environment": environment(),
        "benchmark_sizes": {name: len(rows) for name, rows in benchmarks.items()},
        "accuracy": stats, "comparisons": comparisons,
        "bootstrap": "Percentile 95% interval from paired item resampling with training seeds held fixed.",
        "mcnemar": "Exact two-sided binomial test on discordant test items within each matched seed.",
        "training_manifest": "training_manifest.json", "leakage_audit": "leakage_audit.json",
        "general_regression_scope": "Observed accuracy change on the fixed 150-item CMB check.",
    })
    log("Stage E2 completed with nine verified prediction files and both summary tables")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    model_dir = snapshot_download(model_cfg["id"], revision=model_cfg["revision"], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    benchmarks, valid, audit = prepare(cfg, tokenizer)
    if not args.prepare_only:
        run(cfg, model_dir, tokenizer, benchmarks, valid, audit)


if __name__ == "__main__":
    main()
