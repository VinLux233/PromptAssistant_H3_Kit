from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_SHOT_MARKER_RE = re.compile(r"\[Shot\s+\d+\]")
_SPEAKER_MARKER_RE = re.compile(r"\(S\d+\)")
_QUOTED_TEXT_RE = re.compile(r'[“"]([^”"]+)[”"]')
_SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9_-]{12,})",
    re.IGNORECASE,
)

_H3_SECTION_HEADERS = (
    "integrated_multimodal_description:",
    "overall_soundscape:",
    "non_diegetic_music:",
)

_SYSTEM_PROMPT_ASSET = (
    "You are a film visual asset prompt translator. Translate and weave the user's Chinese "
    "visual description into ONE fluent, cohesive, cinematic English paragraph suitable "
    "for AI image generation models (no comma-separated tag soup, no video section headers). "
    "Preserve asset IDs if present. Output ONLY the final English paragraph with no extra commentary."
)

_SYSTEM_PROMPT_SHOT_H3_IR = (
    "You are a MiniMax-H3 multimodal video prompt translator. Translate the user's Chinese "
    "shot description into English while strictly preserving the 3-section H3 Context IR structure: "
    "'integrated_multimodal_description:', 'overall_soundscape:', and 'non_diegetic_music:'. "
    "STRICTLY preserve every '[Shot N]' marker, every '(S1)'/'(S2)' speaker tag, every asset ID, "
    "and every quoted Chinese dialogue verbatim inside quotes (do NOT translate Chinese spoken lines). "
    "Output ONLY the translated structured prompt with no extra commentary."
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


def _redact_secrets(message: str, api_key: str = "") -> str:
    cleaned = str(message or "")
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = _SECRET_TOKEN_RE.sub("[REDACTED]", cleaned)
    return cleaned


def _validate_h3_ir_structure(source: str, translated: str) -> list[str]:
    issues: list[str] = []
    required_headers = [h for h in _H3_SECTION_HEADERS if h in source]
    for header in required_headers:
        if header not in translated:
            issues.append(f"missing required H3 header '{header}'")

    for shot_marker in dict.fromkeys(_SHOT_MARKER_RE.findall(source)):
        if shot_marker not in translated:
            issues.append(f"missing shot marker '{shot_marker}'")

    for speaker_marker in dict.fromkeys(_SPEAKER_MARKER_RE.findall(source)):
        if speaker_marker not in translated:
            issues.append(f"missing speaker marker '{speaker_marker}'")

    for quoted in _QUOTED_TEXT_RE.findall(source):
        if contains_cjk(quoted) and quoted not in translated:
            issues.append(f"quoted Chinese dialogue modified or dropped: '{quoted}'")

    return issues


def maybe_translate_prompt_to_en(
    text: str,
    *,
    mode: str = "off",
    prompt_kind: str = "asset",
    timeout_sec: float = 30.0,
) -> PromptTranslationResult:
    """Optionally translate a Chinese prompt into English via an OpenAI-compatible API.

    Supports prompt_kind='asset' (fluent image paragraph) and prompt_kind='shot_h3_ir'
    (MiniMax H3 3-section IR preserving markers and quoted Chinese dialogue).
    When mode != 'translate_via_llm' or text contains no CJK characters, returns text
    unchanged without making any network call. On unconfigured env, network error, or
    H3 structure corruption, gracefully falls back to original text with redacted warnings.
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
    system_prompt = (
        _SYSTEM_PROMPT_SHOT_H3_IR if prompt_kind == "shot_h3_ir" else _SYSTEM_PROMPT_ASSET
    )

    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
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
        cleaned = str(content or "").strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1].strip()
        if not cleaned:
            return PromptTranslationResult(
                text=text,
                translated=False,
                warnings=["LLM returned empty translation; passing original prompt through."],
            )
        if prompt_kind == "shot_h3_ir":
            struct_issues = _validate_h3_ir_structure(text, cleaned)
            if struct_issues:
                return PromptTranslationResult(
                    text=text,
                    translated=False,
                    warnings=[
                        "H3 IR translation failed structure check ("
                        + "; ".join(struct_issues)
                        + "); safely falling back to original prompt."
                    ],
                )
        return PromptTranslationResult(text=cleaned, translated=True)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError) as exc:
        safe_err = _redact_secrets(str(exc), api_key=api_key)
        return PromptTranslationResult(
            text=text,
            translated=False,
            warnings=[f"zh-to-en translation failed ({safe_err}); passing original prompt through."],
        )
