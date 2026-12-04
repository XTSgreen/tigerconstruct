"""Schema-constrained dataset generation."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel

from .llm import build_client, chat_json
from .schemas import SFTItem


class SFTBatch(BaseModel):
    items: List[SFTItem]


def _load_prompt(name: str) -> str:
    path = Path(__file__).resolve().parent.parent / "prompts" / name
    return path.read_text(encoding="utf-8")


def generate_sft(cfg: Dict[str, Any]) -> None:
    chunks = json.loads((Path(cfg["output_path"]) / "chunks" / "chunks.json").read_text(encoding="utf-8"))
    client = build_client(cfg)
    template = _load_prompt("generation_sft.md")
    out = Path(cfg["output_path"]) / "datasets" / "sft.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for chunk in chunks:
            n_items = max(1, math.ceil(chunk["char_count"] / 200)) * int(cfg.get("questions_per_200_chars", 1))
            prompt = template.format(domain=cfg.get("domain", "medicine"), n_items=n_items, text=chunk["text"])
            batch = chat_json(client, cfg, SFTBatch,
                              [{"role": "user", "content": prompt}])
            for item in batch.items:
                record = item.model_dump()
                record.update({"source_file": "source", "chunk_id": chunk["chunk_id"],
                               "context": chunk["text"][:500]})
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
