"""Matched generation pools, filter masks, and objective metrics for Stage C."""
import json
import re
import time
import unicodedata
from collections import Counter
from contextlib import contextmanager, nullcontext
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

from run_stageC_experiments import (
    DIMS, METRICS, TYPES, common_prefix_length, log, rate_items, read_json, sha, write_json,
)
from run_downstream_lora import cuda_batch

ARMS = (
    ("direct_prompting", "direct", False, False),
    ("fixed_chunk_2000", "fixed", False, False),
    ("fixed_chunk_plus_filters", "fixed", True, True),
    ("full_framework", "semantic", True, True),
    ("ablation_no_chunk_filter", "semantic", False, True),
    ("ablation_no_score_filter", "semantic", True, False),
    ("ablation_no_both_filters", "semantic", False, False),
)

BACK_MATTER = re.compile(
    r"通信作者|通讯作者|编审委员|编委会|成员名单|利益冲突|致谢|基金项目|基金资助|"
    r"参考文献|收稿日期|本文引用格式|刊登于|发表.*期刊|(?:期刊|杂志).{0,6}(?:卷|期|页)|"
    r"\bdoi\b|引用格式|主要执笔|执笔者|第\s*[0-9０-９]+\s*篇文献",
    re.IGNORECASE,
)
TOKEN = re.compile(r"[\u3400-\u9fff]|[a-z]+|\d+(?:\.\d+)?|%", re.IGNORECASE)


def source_blocks(chunks, width):
    doc = "\n".join(c["text"] for c in chunks)
    body = "\n".join(c["text"] for c in chunks[:5])
    back = doc[len(body) + 1:]
    semantic = []
    start = 0
    for chunk in chunks:
        stop = start + len(chunk["text"])
        semantic.append(block(f'chunk-{chunk["id"]:02d}', doc, start, stop, len(body)))
        start = stop + 1
    fixed = [
        block(f"window-{start // width + 1:02d}", doc, start, min(start + width, len(doc)), len(body))
        for start in range(0, len(doc), width)
    ]
    return doc, body, back, {
        "direct": [block("document", doc, 0, len(doc), len(body))],
        "fixed": fixed,
        "semantic": semantic,
    }


def block(key, doc, start, stop, body_end):
    return {
        "block_id": key, "start_char": start, "end_char": stop, "text": doc[start:stop],
        "back_matter_fraction": max(0, stop - max(start, body_end + 1)) / (stop - start),
    }


def requests(blocks, count):
    per_request = 3
    if count % per_request or count // per_request < len(blocks):
        raise ValueError("Generation budget must fit three slots per request and cover every block")
    # Allocate at least one request per block; distribute the remainder by length.
    remaining = count // per_request - len(blocks)
    weights = np.array([len(b["text"]) for b in blocks])
    ideal = remaining * weights / weights.sum()
    alloc = np.floor(ideal).astype(int)
    rank = np.argsort(-(ideal - alloc), kind="stable")
    alloc[rank[:remaining - sum(alloc)]] += 1
    result = {}
    for b, n in zip(blocks, alloc + 1):
        for j in range(n):
            pos = len(result) * per_request
            types = [TYPES[k % len(TYPES)] for k in range(pos, pos + per_request)]
            key = f"{b['block_id']}-set-{j + 1:02d}"
            result[key] = {**b, "requested_types": types, "variant": j + 1}
    return result


def generation_prompt(request):
    types = "、".join(request["requested_types"])
    return (
        "你正在根据给定指南材料编制医学学习题目。题目应独立可理解，答案必须能在材料内核验。"
        "整组题覆盖不同内容，避免同义重复。判断题的答案只能为正确或错误，填空题用____表示空格。"
        "选择题必须包含 options 对象（A、B、C、D）和一个正确选项字母作为 answer。"
        "其余题型的 options 为{}。简答题的答案使用精炼文字。"
        "参考材料如下。\n\n<source>\n" + request["text"] + "\n</source>\n\n"
        f"按顺序生成三题，题型为{types}。这是同一材料的第{request['variant']}组，"
        "优先覆盖此前组次可能较少涉及的内容。"
        "只输出三行，每行一个独立 JSON 对象，包含 question_type、question、answer、options 四个字段。"
        "不用 Markdown、序号、数组或解释。"
    )


def grouped_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Evaluate independent query heads that share K/V without copying K/V."""
    from torch.nn.functional import scaled_dot_product_attention
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    batch, query_heads, qlen, width = query.shape
    kv_heads = key.shape[1]
    repeat = query_heads // kv_heads
    if attention_mask is None and qlen > 1:
        return sdpa_attention_forward(module, query, key, value, None, dropout, scaling, **kwargs)
    folded = query.reshape(batch, kv_heads, repeat * qlen, width)
    mask = None
    if attention_mask is not None:
        mask = attention_mask[..., :key.shape[-2]].repeat(1, 1, repeat, 1)
    result = scaled_dot_product_attention(
        folded, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling, is_causal=False,
    )
    return result.reshape(batch, query_heads, qlen, width).transpose(1, 2).contiguous(), None


@contextmanager
def grouped_attention(inference):
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    backend = "stagec_grouped_sdpa"
    ALL_ATTENTION_FUNCTIONS.register(backend, grouped_sdpa)
    ALL_MASK_ATTENTION_FUNCTIONS.register(backend, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    previous = inference.model.config._attn_implementation
    inference.model.config._attn_implementation = backend
    try:
        yield
    finally:
        inference.model.config._attn_implementation = previous


def generate_static(inference, encoded, prefix, prefix_len, max_tokens, stop_ids):
    # The logical cursor resets to the shared prefix for each request.
    # The causal mask excludes slots at future positions, including stale KV entries.
    torch = inference.torch
    continuation = []
    with torch.inference_mode():
        token_ids = torch.tensor([encoded[prefix_len:]], device="cuda")
        positions = torch.arange(prefix_len, len(encoded) + max_tokens, device="cuda")
        width = token_ids.shape[1]
        indices = positions[:width]
        for i in range(max_tokens):
            out = inference.model(
                input_ids=token_ids, cache_position=indices, past_key_values=prefix,
                use_cache=True, logits_to_keep=1,
            )
            chosen = out.logits[:, -1, :].argmax(-1)
            token = chosen.item()
            continuation.append(token)
            if token in stop_ids:
                break
            token_ids = chosen[:, None]
            indices = positions[width + i:width + i + 1]
    return continuation


def generate(inference, request_map, name, path, cfg):
    torch = inference.torch
    done = read_json(path) if path.exists() else {}
    pending = []
    for key, request in request_map.items():
        prompt = generation_prompt(request)
        if key in done:
            if done[key]["prompt_sha256"] != sha(prompt):
                raise ValueError(f"Generation prompt changed for {name}/{key}")
        else:
            pending.append((key, prompt, inference.encode(prompt)))
    pending.sort(key=lambda task: len(task[2]))
    batch_size = 1 if name == "direct" else cfg["generation_batch_size"]
    shared_len = common_prefix_length([ids for _, _, ids in pending]) if name == "direct" else 0
    if name == "direct" and len(pending) == 1:
        shared_len = len(pending[0][2]) - 1
    if shared_len:
        log(f"{path.stem}: prefill {shared_len} tokens in one causal cache")
    max_tokens = cfg["generation_max_new_tokens"]
    capacity = max(len(ids) for _, _, ids in pending) + max_tokens if shared_len else 0
    prefix = inference.prefill(pending[0][2][:shared_len], capacity) if shared_len else None
    stop_ids = inference.model.generation_config.eos_token_id
    stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
    for start in range(0, len(pending), batch_size):
        group = pending[start:start + batch_size]
        wall = time.perf_counter()
        if prefix is not None:
            sequences = [generate_static(inference, group[0][2], prefix, shared_len, max_tokens, stop_ids)]
        else:
            batch = cuda_batch([ids for _, _, ids in group], inference.pad)
            with torch.inference_mode():
                outputs = inference.model.generate(
                    **batch, do_sample=False, max_new_tokens=max_tokens,
                    pad_token_id=inference.pad, temperature=None, top_p=None, top_k=None,
                    logits_to_keep=1, repetition_penalty=1.0,
                )
            sequences = outputs[:, batch["input_ids"].shape[1]:].tolist()
        responses = inference.tokenizer.batch_decode(sequences, skip_special_tokens=True)
        for (key, prompt, ids), response, output in zip(group, responses, sequences):
            active = next((i + 1 for i, token in enumerate(output) if token in stop_ids), len(output))
            done[key] = {
                "prompt": prompt, "prompt_sha256": sha(prompt), "raw": response,
                "input_tokens": len(ids), "generated_tokens_including_eos": active,
                "shared_prefix_tokens": shared_len,
                "attention_backend": inference.model.config._attn_implementation,
                "eos_reached": any(token in stop_ids for token in output),
            }
        write_json(path, done)
        log(f"{path.stem}: {len(done)}/{len(request_map)}, last batch {time.perf_counter() - wall:.1f}s")
    del prefix
    if done.keys() != request_map.keys():
        raise ValueError(f"Generation checkpoint keys differ for {name}")
    return done


def response_records(raw):
    # Accept complete JSON objects, arrays, and whitespace-delimited JSON
    # objects. The untouched response remains in the generation checkpoint.
    stripped = raw.strip()
    if not stripped:
        return [], []
    lines = stripped.splitlines()
    markdown = lines[0].strip() in ("```", "```json") and lines[-1].strip() == "```"
    payload = "\n".join(lines[1:-1]).strip() if markdown else stripped
    flags = ["markdown_fence"] if markdown else []
    decoder = json.JSONDecoder()
    records = []
    index = 0
    while index < len(payload):
        try:
            value, end = decoder.raw_decode(payload, index)
        except json.JSONDecodeError:
            next_object = re.search(r"(?m)^[{\[]", payload[index + 1:])
            end = index + 1 + next_object.start() if next_object else len(payload)
            flags.append("non_json_segment")
            records.append((payload[index:end].strip(), None))
        else:
            if isinstance(value, list):
                records.extend((json.dumps(item, ensure_ascii=False), item) for item in value)
            else:
                records.append((payload[index:end], value))
        index = end
        while index < len(payload) and payload[index].isspace():
            index += 1
    return records, flags


def validate_payload(row):
    if not isinstance(row, dict):
        return None
    required = ("question_type", "question", "answer")
    if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
        return None
    kind = row["question_type"]
    options = row.get("options", {})
    if kind not in TYPES or not isinstance(options, dict):
        return None
    if kind == "选择题":
        if set(options) != set("ABCD") or row["answer"] not in options:
            return None
        if any(not isinstance(value, str) or not value.strip() for value in options.values()):
            return None
    elif options or (kind == "判断题" and row["answer"] not in ("正确", "错误")):
        return None
    elif kind == "填空题" and "____" not in row["question"]:
        return None
    return {**row, "options": options}


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?<=\d)[ \t]+(?=\d)", "", text)
    return TOKEN.findall(text)


def normalize(text):
    return "".join(tokenize(text))


def evidence_text(row):
    kind = row["question_type"]
    if kind == "判断题":
        return row["question"]
    if kind == "选择题":
        options = row.get("options") or {}
        letters = re.findall(r"[A-Z]", row["answer"].upper())
        values = [options[letter] for letter in letters if letter in options]
        return " ".join(values) if values else row["answer"]
    return row["answer"]


@lru_cache(maxsize=64)
def evidence_spans(source):
    # Restrict comparison to nearby evidence so long windows do not lower
    # lexical recall merely by adding unrelated paragraphs.
    sentences = re.split(r"(?<=[。！？；!?;])\s*|\n+", source)
    sentences = [s.strip() for s in sentences if tokenize(s)]
    spans = sentences + [" ".join(sentences[i:i + 2]) for i in range(len(sentences) - 1)]
    return tuple((text, tokenize(text), Counter(tokenize(text))) for text in spans)


def lcs_length(query, candidate):
    # Bit-parallel exact longest common subsequence.
    positions = {}
    for i, value in enumerate(query):
        positions[value] = positions.get(value, 0) | (1 << i)
    state = 0
    for value in candidate:
        slots = positions.get(value, 0) | state
        state = slots & ~(slots - ((state << 1) | 1))
    return state.bit_count() if hasattr(state, "bit_count") else bin(state).count("1")


def lexical(query, source):
    query_tokens = tokenize(query)
    if not query_tokens:
        return {"f1": 0.0, "rouge_l": 0.0, "precision": 0.0, "recall": 0.0, "evidence": ""}
    counts = Counter(query_tokens)
    best, best_span, best_tokens, best_shared = 0.0, "", [], 0
    for span, tokens, span_counts in evidence_spans(source):
        shared = sum((counts & span_counts).values())
        f1 = 2 * shared / (len(tokens) + len(query_tokens))
        if f1 > best:
            best, best_span, best_tokens, best_shared = f1, span, tokens, shared
    return {
        "f1": best, "rouge_l": 2 * lcs_length(query_tokens, best_tokens) / (len(best_tokens) + len(query_tokens)),
        "precision": best_shared / len(query_tokens),
        "recall": best_shared / len(best_tokens) if best_tokens else 0.0,
        "evidence": best_span,
    }


def contamination(row, body, back, cfg):
    payload = row["question"] + " " + evidence_text(row)
    body_f1 = lexical(payload, body)["f1"]
    back_f1 = lexical(payload, back)["f1"]
    marker = BACK_MATTER.search(payload)
    return {
        "flag": bool(marker or (
            back_f1 >= cfg["back_matter_f1_min"] and back_f1 - body_f1 >= cfg["back_matter_f1_margin"]
        )),
        "marker": marker.group() if marker else None,
        "body_overlap_f1": body_f1, "back_matter_overlap_f1": back_f1,
    }


def pool_rows(name, tasks, completed, body, back, cfg):
    rows = []
    for key, request in tasks.items():
        raw = completed[key]["raw"]
        records, response_flags = response_records(raw)
        for slot in range(max(len(records), 3)):
            line, parsed = records[slot] if slot < len(records) else (None, None)
            budgeted = slot < 3
            item = validate_payload(parsed)
            valid = item is not None
            planned = request["requested_types"][slot] if budgeted else None
            rows.append({
                "record": f"{name}/{key}/{slot + 1}", "request": key, "slot": slot + 1,
                "block_id": request["block_id"], "source_start": request["start_char"],
                "source_end": request["end_char"], "source_sha256": sha(request["text"]),
                "back_matter_fraction": request["back_matter_fraction"], "budgeted": budgeted,
                "planned_type": planned, "raw_line": line, "json_object_valid": isinstance(parsed, dict),
                "response_format_flags": response_flags,
                "valid": valid, "item": item,
                "type_matches": item["question_type"] == planned if valid and budgeted else None,
                "lexical": lexical(evidence_text(item), request["text"]) if valid and budgeted else None,
                "contamination": contamination(item, body, back, cfg) if valid and budgeted else None,
            })
    return rows


def duplicate_flags(rows, cutoff):
    # Compare each retained item with earlier retained items in request order.
    items = [r["item"] for r in rows]
    signatures = [
        (
            item["question_type"], normalize(item["question"]), normalize(item["answer"]),
            tuple((key, normalize(value)) for key, value in sorted(item["options"].items())),
        )
        for item in items
    ]
    strings = [
        normalize(item["question"]) + "|" + normalize(
            item["answer"] if item["question_type"] == "???" else evidence_text(item)
        )
        for item in items
    ]
    flags = []
    for i, current in enumerate(strings):
        exact = signatures[i] in signatures[:i]
        near = not exact and any(
            SequenceMatcher(None, current, prev, autojunk=False).ratio() >= cutoff for prev in strings[:i]
        )
        flags.append((exact, near))
    return flags


def apply_arm(pool, chunk_filter, score_filter, cfg):
    rows = []
    for candidate in pool:
        if not candidate["budgeted"]:
            continue
        score = candidate.get("qwen_scores")
        if candidate["raw_line"] is None:
            status = "missing"
        elif chunk_filter and candidate["back_matter_fraction"] > 0.5:
            status = "chunk_excluded"
        elif not candidate["valid"]:
            status = "format_invalid"
        elif score_filter and score["score"] < cfg["score_keep_min"]:
            status = "score_excluded"
        else:
            status = "retained"
        rows.append({**candidate, "status": status, "exact_duplicate": None, "near_duplicate": None})
    retained = [row for row in rows if row["status"] == "retained"]
    flags = duplicate_flags(retained, cfg["duplicate_similarity"])
    for row, (exact, near) in zip(retained, flags):
        row.update(exact_duplicate=exact, near_duplicate=near)
    return rows


def run_ablations(inference, chunks, out, cfg):
    started = time.perf_counter()
    _, body, back, blocks = source_blocks(chunks, cfg["window_chars"])
    pools = {}
    prior_checkpoints = {}
    for name, source in blocks.items():
        tasks = requests(source, cfg["ablation_items_per_arm"])
        generation_path = out / f"generation_{name}.json"
        prior_checkpoints[name] = len(read_json(generation_path)) if generation_path.exists() else 0
        with grouped_attention(inference) if name == "direct" else nullcontext():
            completed = generate(inference, tasks, name, generation_path, cfg)
            rows = pool_rows(name, tasks, completed, body, back, cfg)
            prompts = {
                row["record"]: {**row["item"], "text": tasks[row["request"]]["text"]}
                for row in rows if row["valid"] and row["budgeted"]
            }
            scores = rate_items(inference, prompts, out / f"ablation_ratings_{name}.json")
        for row in rows:
            if row["record"] in scores:
                row["qwen_scores"] = dict(zip((*DIMS, METRICS[0]), scores[row["record"]]["choices"]))
        pools[name] = rows
        write_json(out / f"ablation_pool_{name}.json", rows)
    for name, pool, chunk_filter, score_filter in ARMS:
        write_json(out / f"arm_{name}.json", apply_arm(pools[pool], chunk_filter, score_filter, cfg))
    write_json(out / "ablation_runtime.json", {
        "wall_seconds_this_invocation": time.perf_counter() - started,
        "requested_slots_per_arm": cfg["ablation_items_per_arm"],
        "distinct_runtime_generated_pools": list(pools),
        "generation_requests_already_checkpointed": prior_checkpoints,
    })

