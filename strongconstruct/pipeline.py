"""Command line orchestration."""
from __future__ import annotations

import argparse
from pathlib import Path

from .chunking import chunk_markdown
from .config import load_config
from .generation import generate_sft
from .parsing import parse_pdfs
from .scoring import score_items
from .tagging import tag_items


def main() -> None:
    parser = argparse.ArgumentParser(description="StrongConstruct pipeline")
    parser.add_argument("stage", choices=["parse", "chunk", "generate", "score", "tag"])
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    if args.stage == "parse":
        parse_pdfs(cfg)
    elif args.stage == "chunk":
        chunk_markdown(cfg)
    elif args.stage == "generate":
        generate_sft(cfg)
    elif args.stage == "score":
        score_items(cfg)
    elif args.stage == "tag":
        tag_items(cfg)


if __name__ == "__main__":
    main()
