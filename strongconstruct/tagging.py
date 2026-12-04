"""Multi-dimensional tagging."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from pydantic import BaseModel

from .llm import build_client, chat_json
from .schemas import Labels


class TagBatch(BaseModel):
    labels: Labels


def tag_items(cfg: Dict[str, Any], input_name: str = "sft_scored.jsonl", output_name: str = "sft_tagged.jsonl") -> None:
    src_path = Path(cfg["output_path"]) / "datasets" / input_name
    out = Path(cfg["output_path"]) / "tags" / output_name
    out.parent.mkdir(parents=True, exist_ok=True)
    template = (Path(__file__).resolve().parent.parent / "prompts" / "tagging.md").read_text(encoding="utf-8")
    client = build_client(cfg)
    with open(src_path, "r", encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in src:
            item = json.loads(line)
            prompt = template.replace("{question}", item["question"]).replace("{answer}", item["answer"])
            labels = chat_json(client, cfg, TagBatch, [{"role": "user", "content": prompt}]).labels
            item["labels"] = labels.model_dump()
            dst.write(json.dumps(item, ensure_ascii=False) + "\n")
