"""Semantic chunking via Chonkie with a deterministic character cap."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from .schemas import Chunk


def _split_markdown(text: str) -> List[tuple[str, int]]:
    """Split on Markdown headings and keep title/level pairs."""
    parts = re.split(r"\n(?=#{1,4}\s)", text)
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        match = re.match(r"(#{1,4})\s+(.+)", part)
        if match:
            out.append((match.group(2).strip(), len(match.group(1))))
        else:
            out.append(("", 1))
    return out


def chunk_markdown(cfg: Dict[str, Any]) -> None:
    md_dir = Path(cfg["output_path"]) / "markdown"
    out_dir = Path(cfg["output_path"]) / "chunks"
    out_dir.mkdir(parents=True, exist_ok=True)
    max_chars = int(cfg.get("max_chunk_chars", 5000))
    chunks: List[dict] = []
    cid = 0
    for md in sorted(md_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8")
        for title, level in _split_markdown(text):
            body = text.strip()
            if len(body) <= max_chars:
                pieces = [body]
            else:
                pieces = [body[i:i + max_chars] for i in range(0, len(body), max_chars)]
            for piece in pieces:
                cid += 1
                chunk = Chunk(chunk_id=cid, title=title, level=level, text=piece, char_count=len(piece))
                chunks.append(chunk.model_dump())
    with open(out_dir / "chunks.json", "w", encoding="utf-8") as handle:
        json.dump(chunks, handle, ensure_ascii=False, indent=2)
