"""Train and evaluate the Stage E3 pretrained Qwen3-4B hepatobiliary comparison."""

import argparse
from collections import Counter
import csv
import gc
import hashlib
import inspect
from pathlib import Path
import statistics

from huggingface_hub import snapshot_download
import numpy as np
from peft import PeftModel
from safetensors import safe_open
import torch
from transformers import AutoTokenizer, StoppingCriteriaList, StopStringCriteria
import yaml

import run_downstream_lora as downstream
import run_stageE1_hepatobiliary_opt as e1
from run_downstream_lora import ROOT, RESULTS, log, read_json, sha_file, sha_object, write_json


CONFIG = ROOT / "configs/lora_config_stageE3.yaml"
OUT = RESULTS / "stageE3"
TABLE = RESULTS / "tables/stageE3_qwen3base_hepatobiliary"
BASE = "base_qwen3_4b_pretrained"
NAIVE = "naive_data_lora_base"
PRE = "uncorrected_pre_lora_base"
POST = "corrected_post_lora_base"
TRAINING_ARMS = {NAIVE: (e1.NAIVE, 199), PRE: (e1.PRE, 277), POST: (e1.POST, 192)}
BILIARY = "biliary_focused"
CLINICAL_METRICS = ("token_f1", "rouge_l", "clinical_keyword_recall")


def load_frozen_inputs(protocol):
    config_path = ROOT / protocol["stage_e1_config"]
    audit_path = ROOT / protocol["stage_e1_audit"]
    e1_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pinned = read_json(audit_path)
    pools, benchmarks, clinical, biliary, hashes, _ = e1.load_inputs(e1_cfg)
    if (hashes != pinned["source_sha256"] or clinical != pinned["clinical_items"]
            or biliary != pinned["biliary_ids"] or len(biliary) != 41):
        raise ValueError("Stage E1 input hashes, clinical records or biliary subgroup changed")
    for subset, rows in benchmarks.items():
        if any(not set(row["options"]).issubset("ABCDE") for row in rows):
            raise ValueError(f"Unsupported option label in {subset}")
    screened, audit = e1.audit_and_filter(pools, benchmarks, clinical, e1_cfg["clinical_overlap"])
    if audit != pinned["arms"]:
        raise ValueError("Recomputed screening differs from the Stage E1 audit")
    keywords = e1_cfg["clinical_keywords"]
    if set(keywords) != {row["id"] for row in clinical}:
        raise ValueError("Clinical keyword coverage differs from the Stage E1 holdout")
    for row in clinical:
        metrics = e1.lexical_scores(row["answer"], row["answer"], keywords[row["id"]])
        if metrics["clinical_keyword_recall"] != 1.0:
            raise ValueError(f"Clinical keyword groups do not cover reference {row['id']}")

    arms = {}
    clean = {}
    for arm, (e1_arm, expected) in TRAINING_ARMS.items():
        clean[arm] = screened[e1_arm]
        if len(clean[arm]) != expected:
            raise ValueError(f"Incorrect retained training count for {arm}")
        arms[arm] = {"stage_e1_arm": e1_arm, **audit[e1_arm],
                     "included_rows_sha256": sha_object(clean[arm])}
    record = {
        "stage_e1_config_sha256": sha_file(config_path),
        "stage_e1_audit_sha256": sha_file(audit_path),
        "source_sha256": hashes,
        "arms": arms,
        "biliary_ids": biliary,
        "clinical_items_sha256": sha_object(clinical),
        "clinical_n": len(clinical),
        "screen_scope": pinned["screen_scope"],
        "exclusion_reasons": pinned["exclusion_reasons"],
        "shared_test_concepts": pinned["shared_test_concepts"],
    }
    write_json(OUT / "data_audit.json", record)
    log(f"Verified Stage E1 sources, screening and row IDs; training sizes "
        f"{[len(rows) for rows in clean.values()]}, CMB sizes {[len(rows) for rows in benchmarks.values()]}, "
        f"biliary subgroup {len(biliary)}, clinical items {len(clinical)}")
    return clean, benchmarks, clinical, set(biliary), keywords, record


def model_snapshot(cfg, allow_download=False):
    options = {"revision": cfg["revision"], "endpoint": "https://huggingface.co",
               "allow_patterns": ["*.json", "*.txt", "*.safetensors"]}
    try:
        model_dir = Path(snapshot_download(cfg["id"], local_files_only=True, **options))
        if not (model_dir / "model.safetensors.index.json").is_file():
            raise FileNotFoundError("Missing safetensors index")
        shards = read_json(model_dir / "model.safetensors.index.json")["weight_map"].values()
        if not all((model_dir / shard).is_file() for shard in set(shards)):
            raise FileNotFoundError("Missing safetensors shard")
    except FileNotFoundError:
        if not allow_download:
            raise
        model_dir = Path(snapshot_download(cfg["id"], max_workers=4, **options))
    if model_dir.name != cfg["revision"]:
        raise ValueError("Hugging Face snapshot is not at the requested commit")
    weight_map = read_json(model_dir / "model.safetensors.index.json")["weight_map"]
    shards = sorted(set(weight_map.values()))
    expected_hashes = cfg.get("shard_sha256")
    if expected_hashes is not None and set(shards) != expected_hashes.keys():
        raise ValueError("Safetensors index differs from the pinned repository shard list")
    hashes = {}
    log(f"Verifying safetensors for {cfg['id']} at {cfg['revision']}")
    for shard in shards:
        path = model_dir / shard
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {key for key, value in weight_map.items() if value == shard}:
                raise ValueError(f"Safetensors index keys differ in {shard}")
        checksum = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                checksum.update(block)
        hashes[shard] = checksum.hexdigest()
        if expected_hashes is not None and hashes[shard] != expected_hashes[shard]:
            raise ValueError(f"SHA-256 verification failed for {shard}")
    for path in sorted(model_dir.glob("*.json")):
        hashes[path.name] = sha_file(path)
    return model_dir, {"id": cfg["id"], "revision": cfg["revision"], "file_sha256": hashes}


def prompt_ids(tokenizer, protocol, question):
    prompt = protocol["prompt_template"].format(question=question)
    return tokenizer.encode(prompt, add_special_tokens=False)


def encode_examples(tokenizer, rows, protocol, max_len):
    examples = []
    formats = Counter()
    for row in rows:
        question, answer = row["question"], row["answer"]
        options = row.get("options", {})
        if not question or not answer:
            raise ValueError(f"Empty training text in {row['id']}")
        if options:
            if len(set(answer)) != len(answer) or set(answer) - options.keys():
                raise ValueError(f"Invalid archived option key in {row['id']}")
            kind = "单项选择题" if len(answer) == 1 else "多项选择题"
            choices = "\n".join(f"{label}. {text}" for label, text in sorted(options.items()))
            question = f"请回答下面的医学{kind}。先输出正确选项的大写字母，再给出选项内容。\n\n{question}\n{choices}"
            answer = answer + "\n" + "；".join(options[label] for label in answer)
            formats[kind] += 1
        else:
            formats[row.get("question_type", "fixed_chunk_qa")] += 1
        prefix = prompt_ids(tokenizer, protocol, question)
        target = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prefix) + len(target) > max_len:
            raise ValueError(f"Training item {row['id']} exceeds {max_len} tokens")
        examples.append((prefix + target, len(prefix)))
    return examples, {"items_by_type": dict(formats), "max_tokens": max(len(ids) for ids, _ in examples),
                      "assistant_tokens_per_epoch": sum(len(ids) - prefix for ids, prefix in examples)}


def train_adapters(model_dir, tokenizer, pools, cfg, signature):
    training = dict(cfg["training"])
    training["effective_batch_size"] = training["batch_size"] * training["grad_accum"]
    records = {}
    for arm, rows in pools.items():
        examples, formats = encode_examples(tokenizer, rows, cfg["protocol"], training["max_seq_len"])
        log(f"{arm} training input formats: {formats}")
        for seed in training["seeds"]:
            key = e1.run_name(arm, seed)
            folder = OUT / "runs" / key
            path = folder / "training.json"
            run_signature = sha_object([signature, key])
            if path.exists():
                record = read_json(path)
            else:
                log(f"Training {key}")
                model = downstream.load_base(str(model_dir), cfg["model"])
                record = e1.train(model, tokenizer, examples, training, cfg["model"],
                                  arm, seed, folder, run_signature)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            if (record["signature"] != run_signature or record["arm"] != arm or record["seed"] != seed
                    or record["n"] != len(examples) or len(record["epochs"]) != training["epochs"]
                    or record["adapter_sha256"] != sha_file(folder / "adapter/adapter_model.safetensors")):
                raise ValueError(f"Incomplete or mismatched adapter {key}")
            records[key] = {**record, "input_formats": formats}
    return records


def benchmark_encodings(tokenizer, protocol, benchmarks):
    encoded = {}
    for subset, rows in benchmarks.items():
        encoded[subset] = []
        for row in rows:
            choices = "\n".join(f"{label}. {text}" for label, text in row["options"].items())
            question = "请回答下面的医学单项选择题。只输出一个大写选项字母。\n\n" + row["question"] + "\n" + choices
            encoded[subset].append(prompt_ids(tokenizer, protocol, question))
    return encoded


@torch.inference_mode()
def clinical_answers(model, tokenizer, clinical, keywords, cfg, path, signature):
    evaluation, protocol = cfg["evaluation"], cfg["protocol"]
    model.eval()
    planned_ids = [row["id"] for row in clinical]
    if path.exists():
        record = read_json(path)
        answers = record["answers"]
        if record["signature"] != signature or [answer["id"] for answer in answers] != planned_ids[:len(answers)]:
            raise ValueError(f"Clinical generation signature/ID mismatch in {path}")
        if len(answers) == len(planned_ids):
            return answers
    else:
        answers = []
    stop_ids = [tokenizer.convert_tokens_to_ids(token) for token in protocol["stop_tokens"]]
    if (len(set(stop_ids)) != len(stop_ids)
            or any(tokenizer.convert_ids_to_tokens(i) != token for i, token in zip(stop_ids, protocol["stop_tokens"]))):
        raise ValueError("Stop tokens do not match the pretrained tokenizer")
    stops = protocol["stop_strings"]
    criteria = StoppingCriteriaList([StopStringCriteria(tokenizer, stop_strings=stops)])
    size = evaluation["generation_batch_size"]
    budget = evaluation["max_new_tokens"]
    for start in range(len(answers), len(clinical), size):
        items = clinical[start:start + size]
        encodings = [prompt_ids(tokenizer, protocol,
                                "请用中文直接回答这道临床问题，完整说明相关要点。\n\n" + row["question"])
                     for row in items]
        if max(map(len, encodings)) + budget > model.config.max_position_embeddings:
            raise ValueError("Clinical prompt and generation exceed model context")
        batch = downstream.cuda_batch(encodings, tokenizer.pad_token_id)
        generated = model.generate(
            **batch, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
            max_new_tokens=budget, stopping_criteria=criteria,
            eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
        )
        for row, tokens in zip(items, generated[:, batch["input_ids"].shape[1]:].cpu().tolist()):
            end = next((i for i, token in enumerate(tokens) if token in stop_ids), len(tokens))
            text = tokenizer.decode(tokens[:end], skip_special_tokens=False)
            markers = [(text.index(marker), marker) for marker in stops if marker in text]
            cutoff, stop_string = min(markers, default=(len(text), None))
            if stop_string is not None:
                finish = "section_marker"
            elif end < len(tokens):
                finish = tokenizer.convert_ids_to_tokens(tokens[end])
            elif end == budget:
                finish = "max_new_tokens"
            else:
                raise ValueError(f"Unexplained clinical generation stop on item {row['id']}")
            answer = text[:cutoff].strip()
            answers.append({
                "id": row["id"], "answer": answer, "token_ids_before_eos": tokens[:end],
                "finish_reason": finish, "generation_token_limit_hit": finish == "max_new_tokens",
                **e1.lexical_scores(answer, row["answer"], keywords[row["id"]]),
            })
        write_json(path, {"signature": signature, "answers": answers})
        log(f"{path.parent.name}/{path.stem} clinical answers {len(answers)}/{len(clinical)}")
    return answers


def evaluate_runs(model_dir, tokenizer, cfg, signatures, training, benchmarks, clinical, keywords, biliary):
    encodings = benchmark_encodings(tokenizer, cfg["protocol"], benchmarks)
    model = downstream.load_base(str(model_dir), cfg["model"])
    plan = [(BASE, None)] + [(arm, seed) for arm in TRAINING_ARMS for seed in cfg["training"]["seeds"]]
    runs, answers = {}, {}
    for arm, seed in plan:
        key = e1.run_name(arm, seed)
        adapter = training.get(key)
        identity = [key, adapter["adapter_sha256"] if adapter else None]
        cmb_signature = sha_object([signatures["cmb"], identity])
        clinical_signature = sha_object([signatures["clinical"], identity])
        cmb_path = OUT / "predictions" / f"{key}.json"
        clinical_path = OUT / "clinical_answers" / f"{key}.json"
        want_clinical = seed is None or seed == cfg["evaluation"]["clinical_seed"]
        pending_clinical = want_clinical and (not clinical_path.exists()
                                               or len(read_json(clinical_path)["answers"]) < len(clinical))
        active = model
        if adapter and (not cmb_path.exists() or pending_clinical):
            active = PeftModel.from_pretrained(model, OUT / "runs" / key / "adapter", is_trainable=False)
        if cmb_path.exists():
            stored = read_json(cmb_path)
        else:
            predictions, scorer = downstream.evaluate(active, tokenizer, benchmarks, encodings,
                                                       cfg["evaluation"]["cmb_batch_size"])
            stored = {"signature": cmb_signature, "arm": arm, "seed": seed, "predictions": predictions, "scorer": scorer}
            write_json(cmb_path, stored)
        if stored["signature"] != cmb_signature or stored["arm"] != arm or stored["seed"] != seed:
            raise ValueError(f"Prediction signature or arm mismatch in {key}")
        predictions = stored["predictions"]
        downstream.verify_predictions(benchmarks, predictions)
        predictions[BILIARY] = [row for row in predictions["hepatobiliary"] if row["id"] in biliary]
        runs[key] = {**stored, "predictions": predictions, "metrics": downstream.seed_metrics(predictions)}
        log(f"{key} CMB results {runs[key]['metrics']}")
        if want_clinical:
            answers[key] = clinical_answers(active, tokenizer, clinical, keywords, cfg, clinical_path, clinical_signature)
        if active is not model:
            model = active.unload()
        del active
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return runs, answers


def automated_rubric(judge_dir, cfg, judge_identity, clinical, answers, env):
    path = OUT / "rubric_scores.json"
    evaluation = cfg["evaluation"]
    signature = sha_object([judge_identity, cfg["model"], env, evaluation["judge_shuffle_seed"],
                            evaluation["judge_batch_size"], e1.RUBRICS, clinical, answers,
                            inspect.getsource(e1.judge_answers), inspect.getsource(downstream.prompt_ids),
                            inspect.getsource(downstream.load_base), inspect.getsource(downstream.cuda_batch)])
    if path.exists():
        judged = read_json(path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(judge_dir, local_files_only=True)
        model = downstream.load_base(str(judge_dir), cfg["model"])
        judged = {"signature": signature, "automated_rubric_judge": judge_identity, "rubrics": e1.RUBRICS,
                  "records": e1.judge_answers(model, tokenizer, clinical, answers, evaluation)}
        write_json(path, judged)
    expected = {(key, row["id"], metric) for key, rows in answers.items() for row in rows for metric in e1.RUBRICS}
    scores = {(row["run"], row["id"], row["dimension"]): row["score"] for row in judged["records"]}
    if (judged["signature"] != signature or scores.keys() != expected or len(judged["records"]) != len(expected)
            or any(score not in range(1, 6) for score in scores.values())):
        raise ValueError("Invalid, incomplete or duplicate rubric scores")
    return scores


def stage_signatures(cfg, base, env, pools, benchmarks, clinical, keywords):
    protocol, evaluation = cfg["protocol"], cfg["evaluation"]
    shared = [base, cfg["model"], env, protocol["prompt_template"], protocol["eos_token"],
              inspect.getsource(prompt_ids), inspect.getsource(downstream.load_base)]
    return {
        "training": sha_object([shared, cfg["training"], pools, inspect.getsource(encode_examples),
                                 inspect.getsource(e1.train), inspect.getsource(e1.assistant_loss)]),
        "cmb": sha_object([shared, evaluation["cmb_batch_size"], benchmarks,
                            inspect.getsource(benchmark_encodings), inspect.getsource(downstream.evaluate),
                            inspect.getsource(downstream.cuda_batch)]),
        "clinical": sha_object([shared, protocol["stop_tokens"], protocol["stop_strings"],
                                 {key: evaluation[key] for key in ("max_new_tokens", "generation_batch_size", "temperature")},
                                 clinical, keywords, inspect.getsource(clinical_answers),
                                 inspect.getsource(e1.lexical_scores), inspect.getsource(e1.metric_tokens),
                                 inspect.getsource(e1.lcs_length), inspect.getsource(e1.keyword_key),
                                 inspect.getsource(downstream.cuda_batch)]),
    }


def summarize(runs, answers, scores, cfg):
    accuracy_rows = [{"arm": run["arm"], "seed": run["seed"], "benchmark": bench, **measured}
                     for run in runs.values() for bench, measured in run["metrics"].items()]
    summary, comparisons = [], []
    eval_cfg = cfg["evaluation"]
    seeds = cfg["training"]["seeds"]
    rng = np.random.default_rng(eval_cfg["bootstrap_seed"])
    for benchmark in ("hepatobiliary", BILIARY, "general_regression"):
        def correctness(arm, seed):
            return [row["correct"] for row in runs[e1.run_name(arm, seed)]["predictions"][benchmark]]

        matrices = {BASE: np.asarray([correctness(BASE, None)], dtype=bool)}
        matrices.update({arm: np.asarray([correctness(arm, seed) for seed in seeds], dtype=bool)
                         for arm in TRAINING_ARMS})
        n = matrices[BASE].shape[1]
        draws = rng.integers(0, n, size=(eval_cfg["bootstrap_replicates"], n))
        for arm, values in matrices.items():
            summary.append({
                "benchmark": benchmark, "arm": arm, "n": n, "accuracy": float(values.mean()),
                "seed_sd": float(values.mean(axis=1).std(ddof=1)) if arm != BASE else None,
                "accuracy_ci95": downstream.interval(values.mean(axis=0), draws),
                "correct_by_seed": values.sum(axis=1).tolist(),
            })
        if benchmark == "general_regression":
            continue
        corrected = matrices[POST]
        for comparator in (BASE, NAIVE, PRE):
            other = np.broadcast_to(matrices[comparator], corrected.shape)
            delta = corrected.astype(float) - other
            comparisons.append({
                "benchmark": benchmark, "arm": POST, "comparator": comparator, "n": n,
                "delta": float(delta.mean()), "paired_delta_ci95": downstream.interval(delta.mean(axis=0), draws),
                "per_seed": [{"seed": seed, "delta": float(delta[i].mean()),
                              "paired_delta_ci95": downstream.interval(delta[i], draws),
                              **downstream.paired_mcnemar(corrected[i], other[i])}
                             for i, seed in enumerate(seeds)],
                "seed_majority_exact_mcnemar": downstream.paired_mcnemar(
                    corrected.sum(axis=0) > len(seeds) / 2, other.sum(axis=0) > len(seeds) / 2),
            })

    clinical = []
    for key, rows in answers.items():
        clinical.append({
            "benchmark": "clinical_qa", "arm": runs[key]["arm"], "seed": runs[key]["seed"], "n": len(rows),
            **{metric: statistics.mean(row[metric] for row in rows) for metric in CLINICAL_METRICS},
            **{metric: statistics.mean(scores[key, row["id"], metric] for row in rows) for metric in e1.RUBRICS},
            "generation_token_limit_hits": sum(row["generation_token_limit_hit"] for row in rows),
            "empty_answers": sum(not row["answer"] for row in rows),
            "finish_reasons": dict(Counter(row["finish_reason"] for row in rows)),
        })
    return accuracy_rows, summary, comparisons, clinical


def export_tables(per_seed, summary, comparisons, clinical):
    def flat(row, kind):
        row = {"row_type": kind, **row}
        for key in ("accuracy_ci95", "paired_delta_ci95"):
            if key in row:
                row[f"{key}_low"], row[f"{key}_high"] = row.pop(key)
        return row

    data = [flat(row, "seed_accuracy") for row in per_seed]
    data.extend(flat({**row, "correct_by_seed": " / ".join(map(str, row["correct_by_seed"]))}, "arm_accuracy")
                for row in summary)
    for result in comparisons:
        pair = {key: result[key] for key in ("benchmark", "arm", "comparator", "n")}
        data.append(flat({**pair, "delta": result["delta"], "paired_delta_ci95": result["paired_delta_ci95"]},
                         "paired_comparison"))
        for trial in result["per_seed"]:
            data.append(flat({**pair, **trial}, "seed_mcnemar"))
        data.append(flat({**pair, **result["seed_majority_exact_mcnemar"]}, "seed_majority_mcnemar"))
    data.extend(flat({k: v for k, v in row.items() if k != "finish_reasons"}, "clinical") for row in clinical)
    fields = list(dict.fromkeys(key for row in data for key in row))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    with TABLE.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(data)

    lines = [
        "# Stage E3 · Qwen/Qwen3-4B-Base", "",
        "## CMB exact-match accuracy", "",
        "| Benchmark | Arm | Correct / n (seeds 42, 43, 44 for QLoRA) | Accuracy (%) | Seed SD (pp) | Item 95% CI (%) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in summary:
        lo, hi = (100 * x for x in row["accuracy_ci95"])
        counts = ", ".join(f"{count}/{row['n']}" for count in row["correct_by_seed"])
        sd = "—" if row["seed_sd"] is None else f"{100 * row['seed_sd']:.2f}"
        lines.append(f"| {row['benchmark']} | {row['arm']} | {counts} | {100 * row['accuracy']:.2f} | "
                     f"{sd} | [{lo:.2f}, {hi:.2f}] |")
    lines.extend([
        "", "## Corrected versus comparators", "",
        "| Benchmark | Comparator | Mean delta (pp) | Paired 95% CI (pp) | Exact McNemar p (42, 43, 44) | Seed-majority p |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ])
    for row in comparisons:
        lo, hi = (100 * x for x in row["paired_delta_ci95"])
        p_values = ", ".join(f"{pair['p_value']:.6g}" for pair in row["per_seed"])
        majority_p = row["seed_majority_exact_mcnemar"]["p_value"]
        lines.append(f"| {row['benchmark']} | {row['comparator']} | {100 * row['delta']:+.2f} | "
                     f"[{lo:.2f}, {hi:.2f}] | {p_values} | {majority_p:.6g} |")
    lines.extend([
        "", "Bootstrap intervals resample matched item IDs with fitted seeds held fixed. Exact two-sided McNemar "
        "tests use matched items within a seed or seed-majority correctness. P values are unadjusted. "
        "The zero-shot base is evaluated once and reused for the paired comparisons.",
        "", "## Fifty held-out clinical questions", "",
        "| Arm | Seed | Token F1 (%) | ROUGE-L (%) | Keyword recall (%) | Automated completeness (1–5) | "
        "Automated factuality (1–5) | 512-token limits reached | Empty answers |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in clinical:
        seed = "zero-shot" if row["seed"] is None else row["seed"]
        lines.append(f"| {row['arm']} | {seed} | {100 * row['token_f1']:.2f} | {100 * row['rouge_l']:.2f} | "
                     f"{100 * row['clinical_keyword_recall']:.2f} | {row['completeness']:.2f} | {row['factuality']:.2f} | "
                     f"{row['generation_token_limit_hits']}/{row['n']} | {row['empty_answers']}/{row['n']} |")
    lines.extend([
        "", "Clinical scores are item-macro averages. Qwen/Qwen3-4B-Instruct-2507 supplied the blinded, "
        "random-order automated rubric scores against the archived references. Generation used full prompts "
        "and a 512-new-token safety limit. Answers that reached the limit are counted above.", "",
    ])
    TABLE.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="Verify Stage E1 input provenance before training")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pools, benchmarks, clinical, biliary, keywords, audit = load_frozen_inputs(cfg["protocol"])
    if args.audit_only:
        return
    env = downstream.environment()
    model_dir, base = model_snapshot(cfg["model"], allow_download=True)
    judge_dir, judge = model_snapshot(cfg["evaluation"]["judge"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.eos_token = cfg["protocol"]["eos_token"]
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    source_hashes = {path.name: sha_file(path) for path in
                     (Path(__file__), Path(e1.__file__), Path(downstream.__file__))}
    signature = sha_object([cfg, base, env, audit, source_hashes])
    signatures = stage_signatures(cfg, base, env, pools, benchmarks, clinical, keywords)
    training = train_adapters(model_dir, tokenizer, pools, cfg, signatures["training"])
    runs, answers = evaluate_runs(model_dir, tokenizer, cfg, signatures, training, benchmarks, clinical, keywords, biliary)
    scores = automated_rubric(judge_dir, cfg, judge, clinical, answers, env)
    if (len(training) != 9 or len(runs) != 10 or len(answers) != 4
            or any(len(rows) != 50 for rows in answers.values()) or len(scores) != 400):
        raise ValueError("Stage E3 run grid or clinical rubric is incomplete")
    per_seed, aggregate, comparisons, clinical_summary = summarize(runs, answers, scores, cfg)
    export_tables(per_seed, aggregate, comparisons, clinical_summary)
    write_json(OUT / "summary.json", {
        "status": "complete", "signature": signature, "model": base, "automated_rubric_judge": judge,
        "environment": env, "config_sha256": sha_file(CONFIG), "config": cfg, "source_sha256": source_hashes,
        "stage_signatures": signatures,
        "data_audit": "data_audit.json", "training_sizes": {arm: len(rows) for arm, rows in pools.items()},
        "training": training, "per_seed_cmb": per_seed, "cmb_aggregates": aggregate,
        "paired_comparisons": comparisons, "clinical_qa": clinical_summary,
        "methods": {
            "sft": "Only assistant answer and final EOS contribute to loss. Source MCQ keys and correct-option "
                   "texts are retained. Each update averages loss across its assistant tokens.",
            "cmb": "Next-token log-probability over valid A–E labels. One zero-shot run and three matched training seeds.",
            "bootstrap": "Percentile 95% interval with paired item IDs and fixed trained seeds.",
            "mcnemar": "Exact two-sided discordant-pair binomial test, unadjusted, by seed and seed-majority correctness.",
            "clinical": "Greedy with full question prompts, a 512-new-token budget and EOS/section stops. "
                        "Stage E1 lexical definitions, fixed keyword aliases, and blinded randomized automated rubric.",
        },
    })
    log("Stage E3 complete: nine adapters, ten CMB runs, 200 clinical answers and 400 automated rubric scores")


if __name__ == "__main__":
    main()
