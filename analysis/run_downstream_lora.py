"""Run Stage B with the archived data, pinned CMB-Exam test items and Qwen3."""

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
import unicodedata

import numpy as np
import requests
import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/lora_config.yaml"
RESULTS = ROOT / "results"
DOWNSTREAM = RESULTS / "downstream"
BENCHMARKS = RESULTS / "benchmarks"
ARMS = ("base_qwen3_4b", "naive_data_lora", "uncorrected_pre_lora", "corrected_post_lora")
SUBSETS = ("hepatobiliary", "general_regression")
LETTERS = "ABCDEF"


def log(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_object(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def normalize_stem(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if c.isalnum())


def loads_archived(cfg):
    source = Path(cfg["source_root"])
    pools = {}
    files = {}
    for arm, dirname, count in ((ARMS[2], cfg["pre_dir"], 289), (ARMS[3], cfg["post_dir"], 204)):
        pools[arm] = []
        for path in sorted((source / dirname).glob("*.json")):
            rel = path.relative_to(source).as_posix()
            files[rel] = sha_file(path)
            for index, item in enumerate(read_json(path)):
                question = item["question"].strip()
                answer = item["answer"].strip()
                if not question or not answer:
                    raise ValueError(f"Missing question/answer in {rel} at row {index}")
                pools[arm].append({
                    "id": f"{rel}:{index}", "question": question, "answer": answer,
                    "options": item.get("options", {}), "question_type": item["question_type"],
                })
        if len(pools[arm]) != count:
            raise ValueError(f"{arm}: expected {count}, found {len(pools[arm])}")
    chunks = source / cfg["chunks_file"]
    files[cfg["chunks_file"]] = sha_file(chunks)
    records = read_json(chunks)
    if len({row["source_file"] for row in records}) != 1:
        raise ValueError("The configured guideline chunks must describe one source document")
    text = "\n".join(row["text"] for row in sorted(records, key=lambda row: row["id"]))
    return pools, text, {"root": str(source), "sha256_by_relative_path": files}


def prepare_benchmarks(cfg, pools):
    from collections import Counter

    path = Path(hf_hub_download(cfg["dataset_id"], cfg["questions_file"], revision=cfg["revision"], repo_type="dataset"))
    questions = read_json(path)
    answers_path = BENCHMARKS / "cmb_official_answers.json"
    if not answers_path.exists():
        response = requests.get(cfg["answers_url"], timeout=60)
        response.raise_for_status()
        BENCHMARKS.mkdir(parents=True, exist_ok=True)
        tmp = answers_path.with_suffix(".tmp")
        tmp.write_bytes(response.content)
        tmp.replace(answers_path)
    answers = read_json(answers_path)
    by_id = {item["id"]: item for item in answers}
    if len(by_id) != len(answers) or len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate source ID in CMB question or answer file")
    if set(by_id) != {q["id"] for q in questions}:
        raise ValueError("Official CMB question and answer ID sets differ")

    arch_stems = {normalize_stem(row["question"]) for pool in pools.values() for row in pool}
    keyword = re.compile("|".join(map(re.escape, cfg["keywords"])), re.IGNORECASE)
    visual = re.compile(r"(?:如下图|见下图|见图|如图所示|为下图|下图为|如下表|见下表|见表|下表为)")
    pools_by_subset = {key: [] for key in SUBSETS}
    reasons = Counter()
    seen = set()
    match_fields = ("exam_type", "exam_class", "exam_subject", "question_type")
    for q in sorted(questions, key=lambda item: item["id"]):
        key = by_id[q["id"]]
        if q["question_type"] != "单项选择题":
            reasons["not_single_choice"] += 1
            continue
        if any(q[field] != key[field] for field in match_fields):
            reasons["answer_metadata_mismatch"] += 1
            continue
        option = {label: text.strip() for label, text in q["option"].items() if text and text.strip()}
        option = dict(sorted(option.items()))
        answer = key["answer"].strip()
        stem = q["question"].strip()
        if not stem or list(option) != list(LETTERS[:len(option)]) or not 4 <= len(option) <= 6 or answer not in option:
            reasons["invalid_options_or_answer"] += 1
            continue
        if visual.search(stem):
            reasons["references_figure_or_table"] += 1
            continue
        norm = normalize_stem(stem)
        if norm in arch_stems:
            reasons["exact_archived_training_stem"] += 1
            continue
        signature = (norm, tuple(sorted(normalize_stem(text) for text in option.values())))
        if signature in seen:
            reasons["duplicate_stem_and_options"] += 1
            continue
        seen.add(signature)
        match = sorted(set(keyword.findall(stem)))
        if match:
            subset = SUBSETS[0]
        elif any(keyword.search(text) for text in option.values()):
            reasons["keywords_only_in_options"] += 1
            continue
        else:
            subset = SUBSETS[1]
        pools_by_subset[subset].append({
            "id": q["id"], "question": stem, "options": option, "answer": answer,
            "keyword_matches": match, **{field: q[field] for field in match_fields},
        })

    selected = {}
    metadata = {
        "dataset_id": cfg["dataset_id"], "dataset_commit": cfg["revision"],
        "split": "CMB-Exam test", "questions_file": cfg["questions_file"],
        "questions_sha256": sha_file(path), "answers_url": cfg["answers_url"],
        "answers_sha256": sha_file(answers_path), "source_question_count": len(questions),
        "question_types": dict(Counter(q["question_type"] for q in questions)),
        "keywords": cfg["keywords"], "excluded": dict(reasons),
        "classification": "Case-insensitive keyword match on stem for hepatobiliary. General requires no keyword in stem or options. No broad unqualified surgery keyword.",
        "objective_rule": "Official single choice with matching question/answer metadata, contiguous original A–D/E/F nonempty options, and one official answer among them. Excludes figure/table references, archived exact normalized stem matches and duplicate normalized stem plus unordered options.",
        "visual_reference_pattern": visual.pattern,
        "selection": "Sort each eligible pool by source ID, independently sample without replacement with Python random.Random(seed), then sort selected items by ID.",
        "seed": cfg["seed"], "subsets": {},
    }
    for subset, count_key in zip(SUBSETS, ("hepatobiliary_count", "general_count")):
        eligible = pools_by_subset[subset]
        n = cfg[count_key]
        if len(eligible) < n:
            raise ValueError(f"Only {len(eligible)} eligible items in {subset}; requested {n}")
        selected[subset] = sorted(random.Random(cfg["seed"]).sample(eligible, n), key=lambda row: row["id"])
        out = BENCHMARKS / f"cmb_{subset}.json"
        write_json(out, selected[subset])
        metadata["subsets"][subset] = {
            "eligible": len(eligible), "selected": n, "file": out.name, "sha256": sha_file(out),
            "ids": [row["id"] for row in selected[subset]],
            "exam_types": dict(Counter(row["exam_type"] for row in selected[subset])),
        }
    write_json(BENCHMARKS / "cmb_manifest.json", metadata)
    log(f"CMB prepared, eligible pools {[len(x) for x in pools_by_subset.values()]}, selected {[len(x) for x in selected.values()]}")
    return selected, metadata


def resolve_model(cfg):
    repo, revision = cfg["id"], cfg["revision"]
    patterns = ["*.safetensors", "*.json", "*.jinja", "*.txt"]
    try:
        model_dir = snapshot_download(repo, revision=revision, allow_patterns=patterns, local_files_only=True)
        index = Path(model_dir) / "model.safetensors.index.json"
        if not index.exists() or not all((Path(model_dir) / shard).exists() for shard in read_json(index)["weight_map"].values()):
            model_dir = snapshot_download(repo, revision=revision, allow_patterns=patterns, max_workers=3)
    except RepositoryNotFoundError:
        repo = cfg["fallback_id"]
        revision = HfApi().model_info(repo).sha
        model_dir = snapshot_download(repo, revision=revision, allow_patterns=patterns, max_workers=3)
    except FileNotFoundError:
        model_dir = snapshot_download(repo, revision=revision, allow_patterns=patterns, max_workers=3)
    return model_dir, {"id": repo, "revision": revision}


def load_base(model_dir, cfg):
    quant = BitsAndBytesConfig(
        load_in_4bit=cfg["load_in_4bit"], bnb_4bit_quant_type=cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, cfg["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=cfg["bnb_4bit_use_double_quant"],
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, quantization_config=quant, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation=cfg["attn_implementation"], local_files_only=True,
    )
    if not model.is_loaded_in_4bit:
        raise RuntimeError("Unexpected model precision: NF4 load did not occur")
    return model


def prompt_ids(tokenizer, user):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False,
    )


def cuda_batch(sequences, pad_id):
    length = max(map(len, sequences))
    tokens = [[pad_id] * (length - len(row)) + row for row in sequences]
    masks = [[0] * (length - len(row)) + [1] * len(row) for row in sequences]
    return {
        "input_ids": torch.tensor(tokens, dtype=torch.long, device="cuda"),
        "attention_mask": torch.tensor(masks, dtype=torch.long, device="cuda"),
    }


def naive_tasks(text, cfg):
    size = cfg["window_chars"]
    windows = [text[i:i + size] for i in range(0, len(text), size)]
    each, extra = divmod(cfg["naive_count"], len(windows))
    tasks = []
    for i, window in enumerate(windows):
        count = each + (i < extra)
        for j in range(count):
            start, end = j * len(window) // count, (j + 1) * len(window) // count
            tasks.append((i * size, window, start, end))
    return tasks


def parse_naive_generation(raw):
    match = re.search(r"问题\s*[：:]\s*([^\n]+)\s*\n+\s*答案\s*[：:]\s*([^\n]+)", raw)
    if match:
        question, answer = (part.strip() for part in match.groups())
        if question and answer:
            return question, answer
    return None


def make_naive(model, tokenizer, text, cfg, model_source, source_hash):
    data_path = DOWNSTREAM / "naive_train_data.json"
    meta_path = DOWNSTREAM / "naive_train_manifest.json"
    signature = sha_object([model_source, cfg, source_hash])
    if data_path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if meta["signature"] == signature and meta["sha256"] == sha_file(data_path):
            return read_json(data_path), meta

    set_seed(42)
    model.eval()
    tasks = naive_tasks(text, cfg)
    prompts = []
    for _, window, start, end in tasks:
        prompt = (
            "根据原文，围绕指定片段生成一条简短、独立、可用原文回答的中文问答。"
            "问题应说明讨论对象。答案应保留原文事实。若片段为参考文献，可就引文信息提问。"
            "使用两行，分别以“问题：”和“答案：”开头，每行最多35字。\n"
            f"原文：\n{window}\n\n指定片段：\n{window[start:end]}"
        )
        prompts.append(prompt_ids(tokenizer, prompt))

    rows = []
    batch_size = cfg["naive_generation_batch_size"]
    started = time.monotonic()
    while len(rows) < len(tasks):
        first = len(rows)
        batch = cuda_batch(prompts[first:first + batch_size], tokenizer.pad_token_id)
        try:
            with torch.inference_mode():
                generated = model.generate(
                    **batch, do_sample=False, max_new_tokens=cfg["naive_max_new_tokens"],
                    temperature=None, top_p=None, top_k=None, use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            suffix = generated[:, batch["input_ids"].shape[1]:].cpu()
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            suffix = None
        del batch
        if suffix is None:
            gc.collect()
            torch.cuda.empty_cache()
            log(f"Retrying naive generation with batch size {batch_size}")
            continue
        for position, raw in enumerate(tokenizer.batch_decode(suffix, skip_special_tokens=True), first):
            offset, window, start, end = tasks[position]
            formatted = parse_naive_generation(raw)
            method = "qwen_greedy_qa"
            if formatted is None:
                method = "verbatim_fixed_span_fallback"
                fragment = window[start:end].strip()
                anchor, remainder = fragment[:min(20, len(fragment) // 2)], fragment[min(20, len(fragment) // 2):]
                formatted = (f"指南原文中的固定片段以「{anchor}」开头，后续原文是什么？", remainder)
            question, answer = formatted
            if not question.strip() or not answer.strip():
                raise ValueError(f"Empty naive question/answer at position {position}")
            rows.append({
                "id": f"naive:{position:03d}", "question": question, "answer": answer,
                "window_start": offset, "window_end": offset + len(window),
                "anchor_start": offset + start, "anchor_end": offset + end,
                "anchor_text": window[start:end], "format": method, "raw_generation": raw,
            })
        if first == 0 or (first // batch_size) % 5 == 0 or len(rows) == len(tasks):
            log(f"Naive generation {len(rows)}/{len(tasks)}, {time.monotonic() - started:.0f}s")

    write_json(data_path, rows)
    meta = {
        "signature": signature, "sha256": sha_file(data_path), "count": len(rows),
        "model": model_source, "source_file": cfg["chunks_file"], "source_sha256": source_hash,
        "window_chars": cfg["window_chars"], "window_count": len({row["window_start"] for row in rows}),
        "windowing": "Concatenate original texts by chunk ID with one newline at each boundary. Slice non-overlapping windows by Python Unicode code point, retaining the final short window. Use equal-width anchors to allocate all 204 items.",
        "generated_count": sum(row["format"] == "qwen_greedy_qa" for row in rows),
        "verbatim_fallback_count": sum(row["format"] == "verbatim_fixed_span_fallback" for row in rows),
        "distinct_normalized_stems": len({normalize_stem(row["question"]) for row in rows}),
        "max_new_tokens": cfg["naive_max_new_tokens"], "effective_batch_size": batch_size,
    }
    write_json(meta_path, meta)
    return rows, meta


def training_examples(tokenizer, rows, max_length):
    examples = []
    truncated = 0
    for row in rows:
        user = row["question"]
        if row.get("options"):
            user += "\n" + "\n".join(f"{label}. {option}" for label, option in sorted(row["options"].items()))
        prefix = prompt_ids(tokenizer, user)
        answer = tokenizer.encode(row["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(answer) >= max_length:
            raise ValueError(f"Answer exceeds context budget in {row['id']}")
        if len(prefix) + len(answer) > max_length:
            truncated += 1
            prefix = prefix[-(max_length - len(answer)):]
        examples.append((torch.tensor(prefix + answer, dtype=torch.long), len(prefix)))
    lengths = [ids.numel() for ids, _ in examples]
    metadata = {
        "items": len(rows), "truncated_prompts": truncated, "min_tokens": min(lengths),
        "mean_tokens": statistics.mean(lengths), "max_tokens": max(lengths),
        "assistant_tokens_per_epoch": sum(ids.numel() - prefix for ids, prefix in examples),
    }
    return examples, metadata


def train_adapter(model, examples, cfg, arm, seed, run_dir, signature, model_source):
    set_seed(seed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"], task_type="CAUSAL_LM", bias="none",
    ))
    model.peft_config["default"].base_model_name_or_path = model_source["id"]
    model.peft_config["default"].revision = model_source["revision"]
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    accumulation = cfg["grad_accum"]
    per_epoch = math.ceil(len(examples) / accumulation)
    total = cfg["epochs"] * per_epoch
    warmup = math.ceil(cfg["warmup_ratio"] * total)

    def lr_multiplier(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    checkpoint = run_dir / "epoch_checkpoint.pt"
    completed = 0
    epoch_rows = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError(f"Checkpoint inputs changed for {arm}/{seed}: {checkpoint}")
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        completed = state["completed_epochs"]
        epoch_rows = state["epochs"]
        del state
        log(f"{arm}/{seed} resuming after epoch {completed}")

    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(completed, cfg["epochs"]):
        order = list(range(len(examples)))
        random.Random(f"{seed}:{epoch}").shuffle(order)
        epoch_losses = []
        epoch_tokens = 0
        epoch_started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        for batch_number, start in enumerate(range(0, len(order), accumulation), 1):
            group = [examples[index] for index in order[start:start + accumulation]]
            token_count = sum(ids.numel() - prefix for ids, prefix in group)
            group_loss = torch.zeros((), device="cuda")
            for input_ids, prefix in group:
                inputs = input_ids.to("cuda").unsqueeze(0)
                # Positions immediately preceding each assistant target, including the EOS token.
                positions = torch.arange(prefix - 1, inputs.shape[1] - 1, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["bf16"]):
                    output = model(input_ids=inputs, use_cache=False, logits_to_keep=positions)
                    targets = inputs[0, prefix:]
                    loss_sum = F.cross_entropy(output.logits[0], targets, reduction="sum")
                (loss_sum / token_count).backward()
                group_loss += loss_sum.detach()
                del output, loss_sum

            torch.nn.utils.clip_grad_norm_(trainable, cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            epoch_losses.append(group_loss.item())
            epoch_tokens += token_count
            if batch_number == 1 or batch_number % 10 == 0 or batch_number == per_epoch:
                log(f"{arm}/{seed} epoch {epoch + 1}/{cfg['epochs']} update {batch_number}/{per_epoch} "
                    f"loss={epoch_losses[-1] / token_count:.5f} elapsed={time.monotonic() - epoch_started:.1f}s "
                    f"peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB")

        epoch_rows.append({
            "epoch": epoch + 1, "optimizer_updates": per_epoch, "examples": len(examples),
            "assistant_tokens": epoch_tokens, "mean_assistant_token_loss": sum(epoch_losses) / epoch_tokens,
            "wall_seconds": time.monotonic() - epoch_started,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        })
        tmp = checkpoint.with_suffix(".tmp")
        torch.save({
            "signature": signature, "adapter": get_peft_model_state_dict(model),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "completed_epochs": epoch + 1, "epochs": epoch_rows,
        }, tmp)
        tmp.replace(checkpoint)

    model.save_pretrained(run_dir / "adapter")
    return model, {
        "seed": seed, "trainable_parameters": sum(p.numel() for p in trainable),
        "optimizer_steps": total, "warmup_steps": warmup,
        "epochs": epoch_rows, "total_epoch_seconds": sum(row["wall_seconds"] for row in epoch_rows),
        "session_wall_seconds": time.monotonic() - started,
    }


def benchmark_prompts(tokenizer, benchmarks):
    result = {}
    for subset, rows in benchmarks.items():
        result[subset] = []
        for row in rows:
            choices = "\n".join(f"{letter}. {text}" for letter, text in row["options"].items())
            prompt = "请回答下面的医学单项选择题。只输出一个大写选项字母。\n\n" + row["question"] + "\n" + choices
            result[subset].append(prompt_ids(tokenizer, prompt))
    return result


@torch.inference_mode()
def evaluate(model, tokenizer, benchmarks, encodings, batch_size):
    model.eval()
    labels = {letter: tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS}
    if any(len(ids) != 1 for ids in labels.values()) or len({ids[0] for ids in labels.values()}) != len(labels):
        raise ValueError("Benchmark labels must map to unique, single tokens")
    indices = torch.tensor([ids[0] for ids in labels.values()], device="cuda")
    predictions = {}
    for subset, rows in benchmarks.items():
        predictions[subset] = []
        start = 0
        while start < len(rows):
            batch = cuda_batch(encodings[subset][start:start + batch_size], tokenizer.pad_token_id)
            try:
                outputs = model(**batch, use_cache=False, logits_to_keep=1).logits[:, 0].float()
                logprobs = F.log_softmax(outputs, dim=-1).index_select(-1, indices).tolist()
                del outputs
            except torch.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                logprobs = None
            del batch
            if logprobs is None:
                torch.cuda.empty_cache()
                log(f"Retrying benchmark scoring with batch size {batch_size}")
                continue
            for row, values in zip(rows[start:], logprobs):
                scores = {letter: values[LETTERS.index(letter)] for letter in row["options"]}
                prediction = max(scores, key=scores.get)
                predictions[subset].append({
                    "id": row["id"], "answer": row["answer"], "prediction": prediction,
                    "correct": prediction == row["answer"], "option_logprobs": scores,
                })
            start += len(logprobs)
    return predictions, {"label_token_ids": {k: v[0] for k, v in labels.items()}, "final_batch_size": batch_size}


def verify_predictions(benchmark, predictions):
    if predictions.keys() != benchmark.keys():
        raise ValueError("Prediction subset mismatch")
    for subset, items in benchmark.items():
        scored = predictions[subset]
        if [row["id"] for row in scored] != [row["id"] for row in items]:
            raise ValueError(f"Prediction ID mismatch in {subset}")
        for q, output in zip(items, scored):
            scores = output["option_logprobs"]
            if (q["answer"] != output["answer"] or scores.keys() != q["options"].keys()
                    or not all(math.isfinite(value) for value in scores.values())
                    or output["prediction"] != max(scores, key=scores.get)
                    or output["correct"] != (output["prediction"] == q["answer"])):
                raise ValueError(f"Invalid prediction for item {output['id']}")


def seed_metrics(predictions):
    return {
        subset: {"correct": sum(p["correct"] for p in rows), "n": len(rows),
                 "accuracy": sum(p["correct"] for p in rows) / len(rows)}
        for subset, rows in predictions.items()
    }


def evaluate_run(model, tokenizer, benchmark, encodings, cfg, arm, seed, signature, training):
    path = DOWNSTREAM / "predictions" / arm / (f"seed_{seed}.json" if seed is not None else "zero_shot.json")
    if path.exists():
        data = read_json(path)
        if data["signature"] != signature:
            raise ValueError(f"Prediction inputs changed: {path}")
        verify_predictions(benchmark, data["predictions"])
        if seed_metrics(data["predictions"]) != data["metrics"]:
            raise ValueError(f"Cached metrics mismatch: {path}")
        log(f"{arm}/{seed} verified saved results {data['metrics']}")
        return data
    if model is None:
        raise ValueError(f"Missing model for {path}")
    predictions, scorer = evaluate(model, tokenizer, benchmark, encodings, cfg["batch_size"])
    verify_predictions(benchmark, predictions)
    result = {
        "arm": arm, "seed": seed, "signature": signature, "scorer": scorer,
        "training": training, "predictions": predictions, "metrics": seed_metrics(predictions),
    }
    write_json(path, result)
    log(f"{arm}/{seed} results {result['metrics']}")
    return result


def paired_mcnemar(corrected, comparator):
    better = int(np.count_nonzero(corrected & ~comparator))
    worse = int(np.count_nonzero(~corrected & comparator))
    return {
        "n": int(corrected.size), "corrected_only_correct": better, "comparator_only_correct": worse,
        "p_value": float(binomtest(better, better + worse, p=0.5).pvalue) if better + worse else 1.0,
    }


def interval(values, indices):
    low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return [float(low), float(high)]


def aggregate(runs, cfg, training_cfg):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    comparisons = {}
    metrics = {arm: {} for arm in ARMS}
    for subset in SUBSETS:
        correctness = {
            arm: np.asarray([[row["correct"] for row in r["predictions"][subset]] for r in runs[arm]], dtype=bool)
            for arm in ARMS
        }
        n = correctness[ARMS[0]].shape[1]
        indices = rng.integers(0, n, size=(cfg["bootstrap_replicates"], n))
        for arm, values in correctness.items():
            accuracy = values.mean(axis=1)
            metrics[arm][subset] = {
                "n": n, "runs": len(accuracy), "mean_accuracy": float(accuracy.mean()),
                "seed_sd": float(accuracy.std(ddof=1)) if len(accuracy) > 1 else None,
                "accuracy_ci95_item_bootstrap": interval(values.mean(axis=0), indices),
                "per_seed": [{"seed": r["seed"], **r["metrics"][subset]} for r in runs[arm]],
            }
        corrected = correctness[ARMS[3]]
        comparisons[subset] = {}
        for arm in ARMS[:3]:
            comparator = correctness[arm]
            # Matched item resampling preserves correlation across seeds and arms.
            differences = (corrected.astype(float) - comparator).mean(axis=0)
            paired = []
            for j, seed in enumerate(training_cfg["seeds"]):
                reference = comparator[0] if arm == ARMS[0] else comparator[j]
                seed_diff = corrected[j].astype(float) - reference
                paired.append({
                    "corrected_seed": seed, "comparator_seed": None if arm == ARMS[0] else seed,
                    "accuracy_delta": float(seed_diff.mean()),
                    "accuracy_delta_ci95_paired_bootstrap": interval(seed_diff, indices),
                    **paired_mcnemar(corrected[j], reference),
                })
            comparisons[subset][f"corrected_vs_{arm}"] = {
                "mean_accuracy_delta": float(differences.mean()),
                "mean_accuracy_delta_ci95_paired_bootstrap": interval(differences, indices),
                "per_seed_exact_mcnemar": paired,
                "majority_correctness_exact_mcnemar": paired_mcnemar(corrected.mean(axis=0) > 0.5, comparator.mean(axis=0) > 0.5),
            }
    return metrics, comparisons


def export_tables(metrics, comparisons):
    folder = RESULTS / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "downstream_objective_benchmarks.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "benchmark", "row_type", "seed", "correct", "n", "accuracy", "seed_sd", "ci95_low", "ci95_high"])
        for arm in ARMS:
            for subset, metric in metrics[arm].items():
                mean, sd = metric["mean_accuracy"], metric["seed_sd"]
                writer.writerow([arm, subset, "aggregate", "", "", metric["n"], mean, sd, *metric["accuracy_ci95_item_bootstrap"]])
                for item in metric["per_seed"]:
                    writer.writerow([arm, subset, "run", item["seed"], item["correct"], item["n"], item["accuracy"], "", "", ""])

    def ci_text(bounds):
        return f"[{100 * bounds[0]:.2f}, {100 * bounds[1]:.2f}]"

    lines = [
        "# Stage B objective benchmarks", "",
        "| Arm | CMB-Exam subset | Correct / n by seed | Mean accuracy (%) | Seed SD (pp) | Accuracy 95% CI (%) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        for subset, metric in metrics[arm].items():
            scores = ", ".join(f"{x['seed'] if x['seed'] is not None else 'zero-shot'}: {x['correct']}/{x['n']}" for x in metric["per_seed"])
            sd = f"{metric['seed_sd'] * 100:.2f}" if metric["seed_sd"] is not None else "—"
            lines.append(f"| {arm} | {subset} | {scores} | {100 * metric['mean_accuracy']:.2f} | {sd} | {ci_text(metric['accuracy_ci95_item_bootstrap'])} |")

    lines += [
        "", "## Paired comparisons", "",
        "| CMB-Exam subset | Corrected versus | Mean Δ (pp) | Paired 95% CI (pp) | Exact McNemar p (seeds 42, 43, 44) | Majority correctness p |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]
    for subset, pairs in comparisons.items():
        for name, pair in pairs.items():
            p_values = ", ".join(f"{p['p_value']:.6g}" for p in pair["per_seed_exact_mcnemar"])
            majority = pair["majority_correctness_exact_mcnemar"]["p_value"]
            lines.append(f"| {subset} | {name.removeprefix('corrected_vs_')} | {100 * pair['mean_accuracy_delta']:+.2f} | "
                         f"{ci_text(pair['mean_accuracy_delta_ci95_paired_bootstrap'])} | {p_values} | {majority:.6g} |")
    lines += [
        "", "Confidence intervals use percentile bootstrap resampling of question IDs, conditional on the fitted seeds. "
        "Each test uses paired outcomes on the same items. The majority analysis defines success as correctness for at least two of the three seeds. It uses the deterministic base outcome once per item. P-values are unadjusted.",
        "", "The uncorrected arm uses 289 archived items. Each other trained arm uses 204 items. "
        "The comparison of uncorrected and corrected arms therefore includes differences in training set size and optimizer updates.", "",
    ]
    (folder / "downstream_objective_benchmarks.md").write_text("\n".join(lines), encoding="utf-8")


def environment():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 are required for this experiment")
    packages = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "huggingface_hub", "numpy", "scipy")
    return {
        "gpu": torch.cuda.get_device_name(0), "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "cuda": torch.version.cuda, "packages": {name: importlib.metadata.version(name) for name in packages},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Materialize pinned benchmark subsets without loading a model")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data_cfg, bench_cfg, train_cfg = (cfg[k] for k in ("data", "benchmark", "training"))
    if train_cfg["batch_size"] != 1 or not train_cfg["gradient_checkpointing"] or cfg["model"]["enable_thinking"]:
        raise ValueError("Stage B requires microbatch size 1, gradient checkpointing and non-thinking chat format")
    pools, guideline, sources = loads_archived(data_cfg)
    log(f"Archived real pools: {len(pools[ARMS[2]])} pre and {len(pools[ARMS[3]])} post")
    benchmark, benchmark_meta = prepare_benchmarks(bench_cfg, pools)
    if args.prepare_only:
        return

    env = environment()
    model_dir, model_source = resolve_model(cfg["model"])
    log(f"Pinned model {model_source}; {env}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    encodings = benchmark_prompts(tokenizer, benchmark)
    shared = {"configuration": cfg, "model": model_source, "benchmark": benchmark_meta, "environment": env}
    model = load_base(model_dir, cfg["model"])
    runs = {arm: [] for arm in ARMS}
    runs[ARMS[0]].append(evaluate_run(
        model, tokenizer, benchmark, encodings, bench_cfg, ARMS[0], None, sha_object(shared), None,
    ))
    pools[ARMS[1]], naive_meta = make_naive(
        model, tokenizer, guideline, data_cfg, model_source, sources["sha256_by_relative_path"][data_cfg["chunks_file"]],
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Naive data: {naive_meta['generated_count']} Qwen-generated, {naive_meta['verbatim_fallback_count']} verbatim fallbacks")
    examples_meta = {}
    for arm in ARMS[1:]:
        examples, examples_meta[arm] = training_examples(tokenizer, pools[arm], train_cfg["max_seq_len"])
        log(f"{arm} training tokenization: {examples_meta[arm]}")
        for seed in train_cfg["seeds"]:
            signature = sha_object([shared, arm, seed, pools[arm]])
            run_dir = DOWNSTREAM / "runs" / arm / f"seed_{seed}"
            saved_predictions = DOWNSTREAM / "predictions" / arm / f"seed_{seed}.json"
            model, training = None, None
            if not saved_predictions.exists():
                log(f"Starting {arm}/{seed} on CUDA")
                model = load_base(model_dir, cfg["model"])
                model, training = train_adapter(model, examples, train_cfg, arm, seed, run_dir, signature, model_source)
            run = evaluate_run(model, tokenizer, benchmark, encodings, bench_cfg, arm, seed, signature, training)
            runs[arm].append(run)
            del model
            gc.collect()
            torch.cuda.empty_cache()

    metrics, comparisons = aggregate(runs, bench_cfg, train_cfg)
    naive_stems = {normalize_stem(row["question"]) for row in pools[ARMS[1]]}
    summary = {
        "status": "complete", "model": model_source, "environment": env, "config": cfg,
        "sources": sources, "naive_data": naive_meta, "benchmark": benchmark_meta,
        "benchmark_scoring": "Compute the full-vocabulary log probability of the next token at the start of the assistant response. Choose the highest score among the original choice letters, using letter order for ties. Use the Qwen chat template with thinking disabled. Benchmark answers are used only for scoring.",
        "training_method": "Causal loss on assistant answer and EOS, normalized by the number of supervised tokens in each gradient-accumulation group. BF16 embeddings, BF16 head and NF4 linear weights remain frozen. Train float32 LoRA weights with BF16 autocast. Use non-reentrant checkpointing, shuffle each epoch and retain final-epoch adapters.",
        "uncertainty": "Sample SD across three seeds. Item percentile bootstrap conditional on the trained seeds, with a common resampled item index across compared arms and seeds. Exact two-sided McNemar per paired seed and seed-majority correctness. Unadjusted p-values.",
        "training_tokenization": examples_meta,
        "run_details": {arm: [{k: r[k] for k in ("arm", "seed", "signature", "training", "scorer", "metrics")} for r in runs[arm]] for arm in ARMS},
        "accuracy": metrics, "comparisons": comparisons,
        "regression_check_corrected_vs_base_delta": comparisons[SUBSETS[1]][f"corrected_vs_{ARMS[0]}"],
        "naive_exact_normalized_stem_overlap_ids": {
            name: [q["id"] for q in items if normalize_stem(q["question"]) in naive_stems] for name, items in benchmark.items()
        },
    }
    export_tables(metrics, comparisons)
    write_json(DOWNSTREAM / "downstream_summary.json", summary)
    log("Stage B complete: verified 10 model runs, predictions for both subsets and final tables")


if __name__ == "__main__":
    main()
