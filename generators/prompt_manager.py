"""Loads editable prompt text files and renders placeholders."""
from __future__ import annotations

import json
from functools import lru_cache

from config import PROMPTS_DIR


@lru_cache(maxsize=16)
def _load(name: str) -> tuple[str, str]:
    raw = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")
    system_part, user_part = raw.split("### USER", 1)
    return system_part.replace("### SYSTEM", "", 1).strip(), user_part.strip()


def defang(text: str) -> str:
    """Prevent user text from forging the input-block delimiters."""
    return text.replace("INPUT_JSON", "INPUT-JSON")


def render(name: str, **values: str) -> list[dict]:
    system, user = _load(name)
    for k, v in values.items():
        user = user.replace("{{" + k + "}}", v)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_input(name: str, payload: dict, **extra: str) -> list[dict]:
    blob = defang(json.dumps(payload, ensure_ascii=False))
    return render(name, INPUT_JSON=blob, **extra)
