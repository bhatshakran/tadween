from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx

from ..config import settings
from ..db import record_usage
from .openai_service import parse_json_payload

_WHISPER_MODEL: Any | None = None


def _resolve_whisper_runtime() -> tuple[str, str]:
    device = settings.local_whisper_device
    compute_type = settings.local_whisper_compute_type
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def _whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("التفريغ المحلي غير مثبت. نفّذ pip install -r requirements.txt.") from exc
    device, compute_type = _resolve_whisper_runtime()
    _WHISPER_MODEL = WhisperModel(settings.local_whisper_model, device=device, compute_type=compute_type)
    return _WHISPER_MODEL


def transcribe_chunk(audio_path: Path, *, project_id: str, language: str | None, prompt: str) -> list[dict[str, Any]]:
    model = _whisper_model()
    segments, info = model.transcribe(
        str(audio_path),
        beam_size=5,
        language=language or None,
        initial_prompt=prompt[:1200] or None,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
        condition_on_previous_text=True,
    )
    result: list[dict[str, Any]] = []
    detected = str(getattr(info, "language", "") or "")
    for segment in segments:
        result.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": str(segment.text or "").strip(),
                "confidence": None,
                "language": detected,
            }
        )
    record_usage(project_id, "local", settings.local_whisper_model, "transcription", 0, 0, 0, {"device": _resolve_whisper_runtime()[0]})
    return result


def ollama_status() -> dict[str, Any]:
    try:
        response = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3.0)
        response.raise_for_status()
        models = [str(item.get("name") or item.get("model") or "") for item in response.json().get("models", [])]
        return {"reachable": True, "models": [m for m in models if m]}
    except Exception as exc:
        return {"reachable": False, "models": [], "error": str(exc)}


def ollama_chat(*, model: str, prompt: str, images: list[str] | None = None, json_mode: bool = False, timeout: float = 900.0) -> str:
    message: dict[str, Any] = {"role": "user", "content": prompt}
    if images:
        message["images"] = images
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [message],
        "options": {"temperature": 0.15, "num_ctx": 32768},
    }
    if json_mode:
        payload["format"] = "json"
    try:
        response = httpx.post(f"{settings.ollama_base_url}/api/chat", json=payload, timeout=timeout)
        response.raise_for_status()
    except Exception as exc:
        raise RuntimeError(
            f"تعذّر على Ollama تشغيل {model}. شغّل Ollama وثبّت النموذج المهيأ. التفاصيل: {exc}"
        ) from exc
    return str(response.json().get("message", {}).get("content") or "").strip()


def extract_handwriting(image_path: Path, *, project_id: str, language_hint: str = "Arabic and English") -> dict[str, Any]:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = f"""
Extract these handwritten notes faithfully with Arabic as a first-class script. Expected language: {language_hint}.
Return only JSON with keys: page_title, language, faithful_text, blocks, review_notes.
Each block must contain type, text, confidence, needs_review. Preserve Arabic harakat, shadda, tanween, hamza forms, punctuation, and right-to-left reading order when visible. Keep Quranic verses, hadith wording, names, book titles, and technical terms exactly as written. Never guess unreadable text; write [unclear].
""".strip()
    raw = ollama_chat(model=settings.local_vision_model, prompt=prompt, images=[encoded], json_mode=True)
    data = parse_json_payload(raw)
    record_usage(project_id, "local", settings.local_vision_model, "handwriting_extraction", 0, 0, 0)
    return data


def generate_text(prompt: str, *, project_id: str, operation: str, model: str | None = None) -> str:
    selected = model or settings.local_notes_model
    text = ollama_chat(model=selected, prompt=prompt, json_mode=False)
    record_usage(project_id, "local", selected, operation, 0, 0, 0)
    return text
