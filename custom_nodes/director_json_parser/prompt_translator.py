from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")

_SYSTEM_PROMPT = (
    "You are a film visual prompt translator. Translate and weave the user's Chinese "
    "visual description into ONE fluent, cohesive, cinematic English paragraph suitable "
    "for AI image/video generation models (not comma-separated tag soup). "
    "Output ONLY the final English paragraph with no quotes or extra commentary."
)


@dataclass
class PromptTranslationResult:
    text: str
    translated: bool
    warnings: list[str] = field(default_factory=list)


def contains_cjk(text: str) -> bool:
    """Return True if text contains any CJK characters."""
    if not isinstance(text, str) or not text:
        return False
    return bool(_CJK_RE.search(text))


def maybe_translate_prompt_to_en(
    text: str,
    *,
    mode: str = "off",
    timeout_sec: float = 20.0,
) -> PromptTranslationResult:
    """Optionally translate a Chinese prompt into a fluent English paragraph via OpenAI-compatible API.

    When mode != 'translate_via_llm' or text contains no CJK characters, returns text
    unchanged without making any network call. When DIRECTOR_LLM_BASE_URL is unset or
    any network/API error occurs, gracefully falls back to the original text with a warning.
    """
    if mode != "translate_via_llm" or not isinstance(text, str) or not text.strip():
        return PromptTranslationResult(text=text, translated=False)

    if not contains_cjk(text):
        return PromptTranslationResult(text=text, translated=False)

    base_url = (os.environ.get("DIRECTOR_LLM_BASE_URL") or "").strip()
    if not base_url:
        return PromptTranslationResult(
            text=text,
            translated=False,
            warnings=[
                "DIRECTOR_LLM_BASE_URL is not configured; skipping zh-to-en translation and passing original prompt through."
            ],
        )

    api_key = (os.environ.get("DIRECTOR_LLM_API_KEY") or "").strip()
    model = (os.environ.get("DIRECTOR_LLM_MODEL") or "qwen2.5:7b").strip() or "qwen2.5:7b"

    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": text.strip()},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_bytes = resp.read()
        data = json.loads(raw_bytes.decode("utf-8"))
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        cleaned = str(content or "").strip().strip('"').strip("'")
        if not cleaned:
            return PromptTranslationResult(
                text=text,
                translated=False,
                warnings=["LLM returned empty translation; passing original prompt through."],
            )
        return PromptTranslationResult(text=cleaned, translated=True)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError) as exc:
        return PromptTranslationResult(
            text=text,
            translated=False,
            warnings=[f"zh-to-en translation failed ({exc}); passing original prompt through."],
        )
