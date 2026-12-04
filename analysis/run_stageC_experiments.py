"""Stage C inference against archived StrongConstruct inputs."""
import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from copy import copy
from pathlib import Path

from real_reanalysis import DIMS, METRICS, TYPES, item_ref, load_questions
from run_downstream_lora import cuda_batch, load_base, prompt_ids, write_json

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = Path("D:/.work/Archived/tigerconstruct_revision/02_论文数据_真实逐题评分")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
INITIAL_CONFIG = ROOT / "configs/stageC_config.json"
PROMPTS = ROOT / "prompts"
if not PROMPTS.is_dir():
    PROMPTS = ROOT.parent / "repo_release/prompts"

HOLISTIC = (PROMPTS / "prompt6.txt").read_text(encoding="utf-8-sig").split(
    "请仅依据以下内容进行判断：", 1
)[0].strip()
RUBRIC_ORDER = (*DIMS, "score")
ORIGINAL = tuple(
    (PROMPTS / f"prompt{dimension}.txt").read_text(encoding="utf-8-sig").split(
        "【医学原文】\n{text}", 1
    )[0].strip()
    for dimension in DIMS
)
RUBRIC = {"original": ORIGINAL}
for name, text in json.loads((PROMPTS / "stageC_paraphrases.json").read_text(encoding="utf-8-sig")).items():
    intro, *dimensions = text.splitlines()
    if len(dimensions) != len(DIMS):
        raise ValueError(f"Each paraphrase must contain five independent rubric sections: {name}")
    RUBRIC[name] = tuple(f"{intro}\n{dimension}" for dimension in dimensions)
GROUNDING = """依据给定指南原文判断题目和标注答案。只考虑材料能够证实的内容，不使用外部知识。
判断题需核验题干命题及正确/错误标注，多选题需核验选中的选项及题干所问条件。
若题目要求选错误的陈述，核验该选项确实不符合原文。填空题将答案代入后核验。
1 = supported（原文支持答案全部关键主张或判断）；
2 = partial（有原文支持的关键内容，但至少还有一项关键主张无证据或有误）；
3 = unsupported（原文不支持主要答案、原文与主要答案矛盾，或无法从原文判定）。
近似措辞可以构成支持，词语重复本身不能证明支持。"""
LABELS = ("supported", "partial", "unsupported")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def load_inputs(root):
    pre = load_questions(root / "校正前", "SFTquestionscore", METRICS)
    post = load_questions(root / "校正后", "SFTquestionscore校正", METRICS)
    chunks = read_json(root / "分块记录/chunksmerge.json")
    if (len(pre), len(post), [c["id"] for c in chunks]) != (289, 204, list(range(1, 11))):
        raise ValueError("Unexpected input populations or source chunk order")
    if len({c["source_file"] for c in chunks} | {r["source_file"] for r in pre + post}) != 1:
        raise ValueError("Expected one shared guideline")
    return pre, post, chunks


def stringify_item(row):
    options = row.get("options") or {}
    answer = row["answer"]
    if options and isinstance(answer, str):
        letters = re.findall(r"[A-Z]", answer.upper())
        if letters and all(letter in options for letter in letters):
            answer = "、".join(f"{letter}（{options[letter]}）" for letter in letters)
    return (
        f'题型：{row["question_type"]}\n问题：{row["question"]}\n'
        f'选项：{json.dumps(options, ensure_ascii=False)}\n参考答案：{answer}'
    )


def judge_prompt(row, variant, metric):
    if metric == "score":
        rubric = HOLISTIC.replace("{domain}", "肝胆外科")
    else:
        rubric = RUBRIC[variant][DIMS.index(metric)]
    return (
        f'<source>\n{row["text"]}\n</source>\n{stringify_item(row)}\n\n'
        f'{rubric}\n\n请仅输出一个整数（1–5）。'
    )


def grounding_prompt(row, source):
    return (
        f"{GROUNDING}\n\n<source>\n{source}\n</source>\n{stringify_item(row)}\n\n"
        "只输出一个数字：1 表示 supported，2 表示 partial，3 表示 unsupported。"
    )


def common_prefix_length(sequences):
    if len(sequences) < 2:
        return 0
    first, last = min(sequences), max(sequences)
    for i, (left, right) in enumerate(zip(first[:-1], last)):
        if left != right:
            return i
    return min(len(first), len(last)) - 1


class Inference:
    def __init__(self, cfg):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        self.torch = torch
        torch.manual_seed(cfg["seed"])
        snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = load_base(snapshot, cfg["model"])
        self.model.eval()
        self.batch_size = cfg["judge_batch_size"]
        self.max_batch_tokens = cfg["judge_max_batch_tokens"]
        self.pad = self.tokenizer.pad_token_id
        self.digits = [self.tokenizer.encode(str(d), add_special_tokens=False) for d in range(1, 6)]
        if any(len(tokens) != 1 for tokens in self.digits):
            raise ValueError("Expected single-token digits")
        self.device_digits = torch.tensor([tokens[0] for tokens in self.digits], device="cuda")

    def encode(self, prompt):
        return prompt_ids(self.tokenizer, prompt)

    def prefill(self, tokens, capacity=0):
        from transformers.cache_utils import StaticCache

        torch = self.torch
        cache = StaticCache(self.model.config, max_cache_len=capacity) if capacity else None
        # Bound the SDPA workspace for a long sequence. The single growing KV
        # cache preserves all earlier prompt tokens and their causal positions.
        step = 256 if len(tokens) > 4096 else len(tokens)
        with torch.inference_mode():
            for start in range(0, len(tokens), step):
                result = self.model(
                    input_ids=torch.tensor([tokens[start:start + step]], device="cuda"),
                    cache_position=torch.arange(start, min(start + step, len(tokens)), device="cuda"),
                    past_key_values=cache, use_cache=True, logits_to_keep=1,
                )
                cache = result.past_key_values
        return cache

    @staticmethod
    def clone_cache(prefix, batch_size):
        result = copy(prefix)
        result.layers = [copy(layer) for layer in prefix.layers]
        if batch_size > 1:
            result.batch_repeat_interleave(batch_size)
        return result

    def classify_batch(self, encoded, width, nchoices, prefix=None, prefix_len=0, static=False):
        torch = self.torch
        batch = cuda_batch(encoded, self.pad)
        mask = batch["attention_mask"]
        input_ids = batch["input_ids"]
        cache = None
        if prefix is not None:
            cache = prefix if len(encoded) == 1 else self.clone_cache(prefix, len(encoded))
            mask = torch.cat((mask.new_ones((len(encoded), prefix_len)), mask), dim=-1)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)[:, -input_ids.shape[1]:]
        decisions, probabilities = [], []
        choices = self.device_digits[:nchoices]
        position_arg = {}
        if static:
            position_arg = {"cache_position": torch.arange(
                prefix_len, prefix_len + input_ids.shape[1], device="cuda",
            )}
        with torch.inference_mode():
            for _ in range(width):
                out = self.model(
                    input_ids=input_ids, attention_mask=mask, position_ids=positions,
                    past_key_values=cache, use_cache=True, logits_to_keep=1, **position_arg,
                )
                logits = out.logits[:, -1, choices].float()
                selected = logits.argmax(-1)
                decisions.append(selected + 1)
                probabilities.append(logits.softmax(-1))
                cache = out.past_key_values
                input_ids = choices[selected][:, None]
                positions = mask.sum(-1, keepdim=True)
                mask = torch.cat((mask, torch.ones_like(input_ids)), dim=-1)
                if static:
                    position_arg["cache_position"] = position_arg["cache_position"][-1:] + 1
        if prefix is not None and len(encoded) == 1 and not static:
            prefix.crop(prefix_len)
        return zip(torch.stack(decisions, 1).tolist(), torch.stack(probabilities, 1).tolist())

    def classify(self, prompts, path, width, nchoices):
        # Questions with the same rubric and source use one exact token prefix.
        # Per-item suffixes and six autoregressive choices remain independent.
        done = read_json(path) if path.exists() else {}
        groups = defaultdict(list)
        for key, prompt in prompts.items():
            if key in done:
                if done[key]["prompt_sha256"] != sha(prompt):
                    raise ValueError(f"Prompt changed for {key} in {path}")
            else:
                groups[prompt.rsplit("\n题型：", 1)[0]].append((key, self.encode(prompt)))
        next_log = len(done) + 24
        for group in groups.values():
            group.sort(key=lambda item: len(item[1]))
            length = common_prefix_length([tokens for _, tokens in group])
            if len(group) == 1 and len(group[0][1]) > 4096:
                length = len(group[0][1]) - 1
            static = length > 4096
            capacity = max(len(tokens) for _, tokens in group) + width if static else 0
            prefix = self.prefill(group[0][1][:length], capacity) if length else None
            offset = 0
            while offset < len(group):
                end = offset + 1
                while (
                    end < min(len(group), offset + self.batch_size)
                    and (end - offset + 1) * len(group[end][1]) + length <= self.max_batch_tokens
                ):
                    end += 1
                batch = group[offset:end]
                output = self.classify_batch(
                    [tokens[length:] for _, tokens in batch], width, nchoices, prefix, length, static,
                )
                for (key, tokens), (scores, probabilities) in zip(batch, output):
                    prompt = prompts[key]
                    done[key] = {
                        "prompt_sha256": sha(prompt), "prompt": prompt, "input_tokens": len(tokens),
                        "shared_prefix_tokens": length, "batch_size": len(batch),
                        "raw_digits": "".join(map(str, scores)), "choices": scores,
                        "conditional_digit_probabilities": probabilities,
                    }
                offset = end
                if len(done) >= next_log or len(done) == len(prompts):
                    write_json(path, done)
                    log(f"{path.stem}: {len(done)}/{len(prompts)}")
                    next_log = len(done) + 60
            del prefix
            write_json(path, done)
        if done.keys() != prompts.keys():
            raise ValueError(f"Checkpoint keys differ from intended inputs in {path}")
        return done


def rate_items(inference, rows, path, variant="original", metrics=RUBRIC_ORDER):
    prompts = {
        f"{key}::{metric}": judge_prompt(row, variant, metric)
        for key, row in rows.items() for metric in metrics
    }
    raw_path = path.with_name(path.stem + "_single_metric_raw.json")
    raw = inference.classify(prompts, raw_path, 1, 5)
    result = {
        key: {
            "choices": [raw[f"{key}::{metric}"]["choices"][0] for metric in metrics],
            "metric_order": list(metrics),
            "raw_records": [f"{key}::{metric}" for metric in metrics],
        }
        for key in rows
    }
    write_json(path, result)
    return result


def run_archive(inference, pre, post, chunks, out, cfg):
    prompt_sets = {
        stage: {item_ref(row): row for row in rows}
        for stage, rows in (("pre", pre), ("post", post))
    }
    for stage, rows in prompt_sets.items():
        rate_items(inference, rows, out / f"judge_{stage}.json")
    for stage, rows in (("pre", pre), ("post", post)):
        sources = {chunk["id"]: chunk["text"] for chunk in chunks}
        prompts = {item_ref(row): grounding_prompt(row, sources[row["id"]]) for row in rows}
        inference.classify(prompts, out / f"grounding_{stage}.json", 1, 3)
    rng = random.Random(cfg["seed"])
    sample = [
        row for kind in TYPES
        for row in rng.sample([item for item in pre if item["question_type"] == kind], 15)
    ]
    write_json(out / "sensitivity_sample.json", [
        {"record": item_ref(row), "question_type": row["question_type"], "chunk_id": row["id"]}
        for row in sample
    ])
    for variant in ("paraphrase_1", "paraphrase_2"):
        rows = {item_ref(row): row for row in sample}
        rate_items(inference, rows, out / f"sensitivity_{variant}.json", variant, DIMS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=INITIAL_CONFIG)
    parser.add_argument("--only", choices=("archive", "ablations", "report"))
    args = parser.parse_args()
    cfg = read_json(args.config)
    source = args.source_root or (ROOT / "data/guideline_real" if (ROOT / "data/guideline_real").is_dir() else DEFAULT_ARCHIVE)
    pre, post, chunks = load_inputs(source)
    log(f"{len(pre)} pre, {len(post)} post; archived year 2019; model {MODEL} @ {REVISION}")
    out = args.results_dir / "stageC"
    inputs = [source / "分块记录/chunksmerge.json", *sorted(source.glob("校正?/*.json"))]
    write_json(out / "run_manifest.json", {
        "model": MODEL, "revision": REVISION, "decoding": "independent greedy restricted-digit argmax per rating",
        "config": cfg,
        "archive_sha256": {p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
    })
    if args.only != "report":
        inference = Inference(cfg)
        log(f"Loaded {inference.torch.cuda.get_device_name()}; NF4, bfloat16; local cache only")
        if args.only != "ablations":
            run_archive(inference, pre, post, chunks, out, cfg)
        if args.only != "archive":
            from stageC_ablations import run_ablations
            run_ablations(inference, chunks, out, cfg)
    if args.only in (None, "report"):
        from stageC_analysis import report
        report(pre, post, chunks, args.results_dir, cfg)


if __name__ == "__main__":
    main()

