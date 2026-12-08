from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from ..config import settings
from ..db import record_usage


def _client():
    if not settings.openai_api_key:
        raise RuntimeError("مسار الدقة السحابي غير مهيأ. أضف OPENAI_API_KEY إلى .env ثم أعد تشغيل تدوين.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("حزمة OpenAI في Python غير مثبتة. نفّذ pip install -r requirements.txt.") from exc
    return OpenAI(api_key=settings.openai_api_key)


def _response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    output = getattr(response, "output", None) or []
    parts: list[str] = []
    for item in output:
        content = getattr(item, "content", None) or []
        for piece in content:
            value = getattr(piece, "text", None)
            if isinstance(value, str):
                parts.append(value)
    return "".join(parts).strip()


def _usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    return input_tokens, output_tokens


def parse_json_payload(text: str) -> dict[str, Any]:
    raw = re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.I)
    cleaned = re.sub(r"```(?:json)?", "", raw, flags=re.I).replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"أعاد النموذج بنية ملاحظات غير صالحة: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError("أعاد النموذج بنية ملاحظات غير متوقعة.")
    return data


def transcribe_chunk(
    audio_path: Path,
    *,
    project_id: str,
    languages: list[str],
    keywords: list[str],
    prompt: str,
    duration_seconds: float,
) -> tuple[str, str]:
    client = _client()
    with audio_path.open("rb") as audio_file:
        request: dict[str, Any] = {
            "model": settings.cloud_transcription_model,
            "file": audio_file,
        }
        if prompt:
            request["prompt"] = prompt[:6000]
        if languages:
            request["languages"] = languages[:8]
        if keywords:
            request["keywords"] = keywords[:100]
        response = client.audio.transcriptions.create(**request)

    text = str(getattr(response, "text", "") or "").strip()
    detected_languages = getattr(response, "languages", None) or []
    language = ""
    if detected_languages:
        first = detected_languages[0]
        language = str(getattr(first, "code", "") or (first.get("code") if isinstance(first, dict) else ""))
    cost = max(0.0, duration_seconds / 60.0) * settings.cloud_transcribe_per_minute_usd
    record_usage(
        project_id,
        "openai",
        settings.cloud_transcription_model,
        "transcription",
        duration_seconds / 60.0,
        0,
        cost,
        {"unit": "audio_minute", "filename": audio_path.name},
    )
    return text, language


def extract_handwriting(image_path: Path, *, project_id: str, language_hint: str = "Arabic and English") -> dict[str, Any]:
    client = _client()
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = f"""
You are performing high-precision Arabic-first handwritten note extraction. The page may contain {language_hint}, headings, lists, arrows, tables, formulas, margin notes, crossed-out text, Arabic calligraphy, Urdu, or English code-switching.

Return ONLY valid JSON with this structure:
{{
  "page_title": "short title if visible or inferred conservatively",
  "language": "detected language(s)",
  "faithful_text": "complete transcription preserving line order and visible punctuation",
  "blocks": [
    {{"type":"heading|paragraph|list|quote|table|formula|diagram_note|unclear", "text":"...", "confidence":0.0, "needs_review":false}}
  ],
  "review_notes": ["only genuinely uncertain readings"]
}}

Rules:
- Do not invent missing words.
- Mark unreadable text as [unclear] and set needs_review=true.
- Preserve Arabic harakat, shadda, tanween, hamza forms, Arabic punctuation, and line order when visibly written.
- Keep Quranic verses, hadith wording, names, book titles, and technical Arabic terms exactly as visible; never complete or correct them from memory.
- Keep the extraction faithful; organization happens in a later stage.
""".strip()
    response = client.responses.create(
        model=settings.cloud_vision_model,
        reasoning={"effort": "medium"},
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "original"},
                ],
            }
        ],
    )
    text = _response_text(response)
    data = parse_json_payload(text)
    input_tokens, output_tokens = _usage(response)
    cost = (input_tokens / 1_000_000) * settings.terra_input_per_million_usd + (output_tokens / 1_000_000) * settings.terra_output_per_million_usd
    record_usage(project_id, "openai", settings.cloud_vision_model, "handwriting_extraction", input_tokens, output_tokens, cost)
    return data


def generate_text(prompt: str, *, project_id: str, operation: str, model: str | None = None, effort: str = "medium") -> str:
    selected_model = model or settings.cloud_notes_model
    client = _client()
    response = client.responses.create(
        model=selected_model,
        reasoning={"effort": effort},
        input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
    )
    text = _response_text(response)
    input_tokens, output_tokens = _usage(response)
    if selected_model == settings.cloud_vision_model:
        in_rate = settings.terra_input_per_million_usd
        out_rate = settings.terra_output_per_million_usd
    else:
        in_rate = settings.sol_input_per_million_usd
        out_rate = settings.sol_output_per_million_usd
    cost = (input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate
    record_usage(project_id, "openai", selected_model, operation, input_tokens, output_tokens, cost)
    return text
