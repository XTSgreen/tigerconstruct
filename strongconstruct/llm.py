"""OpenAI-compatible client factory with instructor structured output."""
from __future__ import annotations

from typing import Any, Dict

import instructor
from openai import OpenAI


def build_client(cfg: Dict[str, Any]):
    raw = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"])
    return instructor.from_openai(raw, mode=instructor.Mode.JSON)


def chat_json(client, cfg: Dict[str, Any], response_model, messages, temperature=None):
    kwargs = {"model": cfg["model"], "response_model": response_model, "messages": messages,
              "max_retries": cfg.get("max_retries", 2)}
    if temperature is not None:
        kwargs["temperature"] = temperature
    return client.chat.completions.create(**kwargs)
