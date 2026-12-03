"""LLM clients: local Qwen (mlx-vlm OpenAI-compatible server) for generation/VLM parsing."""

from __future__ import annotations

import os
from pathlib import Path

LOCAL_BASE_URL = os.environ.get("KRB_LOCAL_BASE_URL", "http://127.0.0.1:8080/v1")
LOCAL_KEY_FILE = Path(os.environ.get("KRB_LOCAL_KEY_FILE", "~/.config/llm-serving/api_key")).expanduser()
# mlx-vlm server treats `model` as a path relative to its cwd (~/ttyon/llm-serving); any other
# value makes it try to load/download that model.
LOCAL_MODEL = os.environ.get("KRB_LOCAL_MODEL", "models/Qwen3.8-27B-4bit")


def local_client(async_: bool = False):
    from openai import AsyncOpenAI, OpenAI

    key = LOCAL_KEY_FILE.read_text().strip()
    cls = AsyncOpenAI if async_ else OpenAI
    return cls(base_url=LOCAL_BASE_URL, api_key=key, timeout=600), LOCAL_MODEL
