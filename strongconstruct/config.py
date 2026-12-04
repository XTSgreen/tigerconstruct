"""Configuration loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


DEFAULTS: Dict[str, Any] = {
    "base_url": "https://api.deepseek.com/v1",
    "model": "deepseek-v3.2",
    "input_path": "data/pdfs",
    "output_path": "output",
    "domain": "hepatobiliary surgery",
    "max_chunk_chars": 5000,
    "chunk_overlap": 0,
    "questions_per_200_chars": 1,
    "max_retries": 2,
    "score_threshold": 4,
}


def load_config(path: str | Path) -> Dict[str, Any]:
    cfg = dict(DEFAULTS)
    with open(path, "r", encoding="utf-8") as handle:
        cfg.update(json.load(handle))
    out = Path(cfg["output_path"])
    for sub in ("mineru", "markdown", "chunks", "datasets", "scores", "tags"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    return cfg
