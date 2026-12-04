"""Five-dimensional automated quality scoring."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from .llm import build_client, chat_json
from .schemas import DimensionScores


def _load_prompt(name: str) -> str:
    path = Path(__file__).resolve().parent.parent / "prompts" / name
    return path.read_text(encoding="utf-8")


def score_items(cfg: Dict[str, Any], input_name: str = "sft.jsonl", output_name: str = "sft_scored.jsonl") -> None:
    dataset = Path(cfg["output_path"]) / "datasets" / input_name
    out = Path(cfg["output_path"]) / "scores" / output_name
    out.parent.mkdir(parents=True, exist_ok=True)
    rubric = _load_prompt("scoring_rubric.md")
    client = build_client(cfg)
    with open(dataset, "r", encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in src:
            item = json.loads(line)
            prompt = (rubric.replace("{question}", item["question"])
                      .replace("{answer}", item["answer"])
                      .replace("{context}", item.get("context", "")))
            scores = chat_json(client, cfg, DimensionScores, [{"role": "user", "content": prompt}])
            item["scores"] = scores.model_dump()
            dst.write(json.dumps(item, ensure_ascii=False) + "\n")
