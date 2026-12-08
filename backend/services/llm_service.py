from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from ..config import settings
from ..db import record_usage

_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.I)

# Fallback USD per 1M tokens (input, output) for newer models before LiteLLM's local map updates
_FALLBACK_PRICES_PER_M: tuple[tuple[str, tuple[float, float]], ...] = (
    ("gemini-3.5-flash-lite", (0.30, 2.50)),
    ("gemini-3.8-flash", (0.75, 3.75)),
    ("gemini-2.5-flash", (0.30, 2.50)),
    ("gemini-2.5-pro", (1.25, 10.00)),
    ("gemini-4-hydrogen", (1.50, 7.50)),
    ("gemini-4-neon", (3.00, 15.00)),
    ("gemini-4-argon", (4.00, 20.00)),
    ("gemini-4-carbon", (4.00, 20.00)),
    ("gpt-6-luna", (0.10, 0.50)),
    ("gpt-6.1-terra", (1.00, 5.00)),
    ("gpt-6.2-sol", (2.00, 10.00)),
    ("deepseek-flash", (0.15, 0.60)),
    ("deepseek-v4-pro", (0.66, 1.98)),
    ("deepseek-chat", (0.28, 0.42)),
    ("deepseek-reasoner", (0.55, 2.19)),
    ("qwen3.5-flash", (0.10, 0.40)),
    ("qwen3.5-plus", (0.40, 2.40)),
)

_PROVIDER_KEY_ENVS: dict[str, tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "vertex_ai": ("GOOGLE_APPLICATION_CREDENTIALS", "GEMINI_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "xai": ("XAI_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "cohere": ("COHERE_API_KEY",),
    "together_ai": ("TOGETHERAI_API_KEY", "TOGETHER_API_KEY"),
    "dashscope": ("DASHSCOPE_API_KEY",),
    "ollama": (),
    "ollama_chat": (),
}

StreamProgressCallback = Callable[[int, float], None]


def normalize_model_name(model: str) -> str:
    """Ensure LiteLLM has an explicit provider prefix when users enter a bare model name."""
    raw = str(model or "").strip()
    if not raw:
        return "gemini/gemini-3.8-flash"
    if "/" in raw:
        return raw
    low = raw.lower()
    if low.startswith("gemini"):
        return f"gemini/{raw}"
    if low.startswith("claude"):
        return f"anthropic/{raw}"
    if low.startswith("deepseek"):
        return f"deepseek/{raw}"
    if low.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
        return f"openai/{raw}"
    if low.startswith("grok"):
        return f"xai/{raw}"
    return raw


def provider_for_model(model: str) -> str:
    norm = normalize_model_name(model)
    if "/" in norm:
        return norm.split("/", 1)[0].strip().lower()
    return "openai"


def _resolve_api_key_for_provider(provider: str) -> str:
    if settings.llm_api_key:
        return settings.llm_api_key
    for env_name in _PROVIDER_KEY_ENVS.get(provider, ()):
        val = str(os.getenv(env_name, "")).strip()
        if val:
            return val
    return ""


def is_litellm_installed() -> bool:
    try:
        import litellm  # noqa: F401

        return True
    except ImportError:
        return False


def is_model_configured(model: str) -> bool:
    provider = provider_for_model(model)
    if provider in {"ollama", "ollama_chat"}:
        return True
    if settings.llm_api_base and settings.llm_api_key:
        return True
    if _resolve_api_key_for_provider(provider):
        return True
    if provider == "openai" and settings.openai_api_key:
        return True
    return False


def use_local_asr_for_cloud() -> bool:
    """Whether Precision/Hybrid mode should use local Sirocco ASR instead of OpenAI audio API."""
    mode = str(settings.cloud_asr_mode or "local").strip().lower()
    if mode in {"local", "sirocco", "hybrid"}:
        return True
    if mode == "openai":
        return False
    return not bool(settings.openai_api_key)


def cloud_status() -> dict[str, Any]:
    notes_model = normalize_model_name(settings.cloud_notes_model)
    vision_model = normalize_model_name(settings.cloud_vision_model)
    edit_model = normalize_model_name(settings.cloud_edit_model)
    installed = is_litellm_installed()
    notes_ready = installed and is_model_configured(notes_model)
    vision_ready = installed and is_model_configured(vision_model)
    hybrid_asr = use_local_asr_for_cloud()
    transcription_label = (
        f"{settings.local_whisper_model} (local)"
        if hybrid_asr
        else settings.cloud_transcription_model
    )
    return {
        "ready": notes_ready,
        "litellmInstalled": installed,
        "provider": provider_for_model(notes_model),
        "hybridLocalAsr": hybrid_asr,
        "transcriptionModel": transcription_label,
        "visionModel": vision_model,
        "notesModel": notes_model,
        "editModel": edit_model,
        "visionReady": vision_ready,
    }


def parse_json_payload(text: str) -> dict[str, Any]:
    raw = _THINK_TAG_RE.sub("", str(text or ""))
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


def _extract_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        return ""
    first = choices[0]
    msg = getattr(first, "message", None) if not isinstance(first, dict) else first.get("message")
    if msg is None:
        return ""
    content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
    if isinstance(content, list):
        parts = []
        for piece in content:
            if isinstance(piece, dict) and piece.get("text"):
                parts.append(str(piece["text"]))
            elif isinstance(piece, str):
                parts.append(piece)
        content = "".join(parts)
    return _THINK_TAG_RE.sub("", str(content or "")).strip()


def _extract_delta_text(chunk: Any) -> str:
    choices = getattr(chunk, "choices", None)
    if not choices and isinstance(chunk, dict):
        choices = chunk.get("choices")
    if not choices:
        return ""
    first = choices[0]
    delta = getattr(first, "delta", None) if not isinstance(first, dict) else first.get("delta")
    if delta is None:
        return ""
    content = getattr(delta, "content", None) if not isinstance(delta, dict) else delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(p.get("text") or "") if isinstance(p, dict) else str(p or "")
            for p in content
        )
    return ""


def _extract_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        inp = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        out = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        return inp, out
    inp = int(getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0)
    out = int(getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0)
    return inp, out


def _estimate_cost_usd(response: Any, model_name: str, input_tokens: int, output_tokens: int) -> float:
    if response is not None:
        try:
            import litellm

            cost = litellm.completion_cost(completion_response=response)
            if isinstance(cost, (int, float)) and cost > 0:
                return float(cost)
        except Exception:
            pass

    low = model_name.lower()
    for token, (in_per_m, out_per_m) in _FALLBACK_PRICES_PER_M:
        if token in low:
            return (input_tokens / 1_000_000.0) * in_per_m + (output_tokens / 1_000_000.0) * out_per_m

    if "terra" in low:
        return (input_tokens / 1_000_000.0) * settings.terra_input_per_million_usd + (
            output_tokens / 1_000_000.0
        ) * settings.terra_output_per_million_usd
    if "sol" in low:
        return (input_tokens / 1_000_000.0) * settings.sol_input_per_million_usd + (
            output_tokens / 1_000_000.0
        ) * settings.sol_output_per_million_usd
    return 0.0


def _resolve_reasoning_effort(provider: str, norm_model: str, explicit_effort: str | None) -> str | None:
    pref = str(explicit_effort if explicit_effort is not None else settings.cloud_reasoning_effort or "").strip().lower()
    if not pref or pref in {"auto", "default"}:
        return None
    if pref in {"off", "none", "disable"}:
        # Gemini 2.5/3.x/4.x map reasoning_effort="none" or "minimal" cleanly via LiteLLM
        return "none" if provider in {"gemini", "vertex_ai", "openai"} else None
    if pref in {"minimal", "low", "medium", "high"}:
        # Apply to reasoning-capable families (Gemini 2.5/3/4, OpenAI o-series/GPT-5/6, Anthropic, DeepSeek, OpenRouter)
        low_m = norm_model.lower()
        if provider in {"gemini", "vertex_ai", "anthropic", "openrouter"} or any(
            tok in low_m for tok in ("o1", "o3", "o4", "gpt-5", "gpt-6", "reasoner", "r1", "thinking")
        ):
            return pref
    return None


def _call_litellm(
    *,
    model: str,
    messages: list[dict[str, Any]],
    json_mode: bool = False,
    temperature: float = 0.1,
    timeout: float = 240.0,
    effort: str | None = None,
    on_stream_progress: StreamProgressCallback | None = None,
) -> tuple[str, int, int, float, str]:
    try:
        import litellm
    except ImportError as exc:
        raise RuntimeError(
            "LiteLLM is not installed. Run: .venv/bin/pip install litellm"
        ) from exc

    litellm.drop_params = True

    if not os.getenv("GEMINI_API_KEY") and settings.gemini_api_key:
        os.environ["GEMINI_API_KEY"] = settings.gemini_api_key

    norm_model = normalize_model_name(model)
    provider = provider_for_model(norm_model)
    api_key = _resolve_api_key_for_provider(provider)

    if provider not in {"ollama", "ollama_chat"} and not api_key:
        expected = " or ".join(_PROVIDER_KEY_ENVS.get(provider, ("TADWEEN_LLM_API_KEY",)))
        raise RuntimeError(
            f"Missing API key for '{norm_model}'. Add {expected} to your .env file and restart Tadween."
        )

    use_stream = bool(settings.cloud_stream)
    reasoning = _resolve_reasoning_effort(provider, norm_model, effort)

    kwargs: dict[str, Any] = {
        "model": norm_model,
        "messages": messages,
        "temperature": temperature,
        "timeout": timeout,
        "num_retries": 1,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if settings.llm_api_base:
        kwargs["api_base"] = settings.llm_api_base
    elif provider in {"ollama", "ollama_chat"}:
        kwargs["api_base"] = settings.ollama_base_url

    if settings.cloud_max_tokens > 0:
        kwargs["max_tokens"] = settings.cloud_max_tokens
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if reasoning:
        kwargs["reasoning_effort"] = reasoning

    def _run_once(call_kwargs: dict[str, Any], *, stream_req: bool) -> tuple[str, int, int, Any]:
        t0 = time.perf_counter()
        if stream_req:
            stream_kw = dict(call_kwargs)
            stream_kw["stream"] = True
            stream_kw["stream_options"] = {"include_usage": True}
            try:
                stream_iter = litellm.completion(**stream_kw)
            except Exception as exc:
                err_l = str(exc).lower()
                if "stream_options" in err_l:
                    stream_kw.pop("stream_options", None)
                    stream_iter = litellm.completion(**stream_kw)
                else:
                    raise

            chunks: list[Any] = []
            parts: list[str] = []
            char_count = 0
            last_report = t0
            inp_tok = 0
            out_tok = 0

            for chunk in stream_iter:
                chunks.append(chunk)
                piece = _extract_delta_text(chunk)
                if piece:
                    parts.append(piece)
                    char_count += len(piece)
                c_in, c_out = _extract_usage(chunk)
                if c_in:
                    inp_tok = c_in
                if c_out:
                    out_tok = c_out

                now = time.perf_counter()
                if now - last_report >= 3.0:
                    last_report = now
                    elapsed = now - t0
                    print(
                        f"[Tadween LiteLLM] Streaming {norm_model}... {char_count:,} chars ({elapsed:.0f}s)",
                        flush=True,
                    )
                    if on_stream_progress:
                        try:
                            on_stream_progress(char_count, elapsed)
                        except Exception:
                            pass

            full_text = _THINK_TAG_RE.sub("", "".join(parts)).strip()
            built_resp: Any = None
            try:
                if chunks and hasattr(litellm, "stream_chunk_builder"):
                    built_resp = litellm.stream_chunk_builder(chunks, messages=messages)
                    b_in, b_out = _extract_usage(built_resp)
                    inp_tok = inp_tok or b_in
                    out_tok = out_tok or b_out
            except Exception:
                built_resp = None

            # Rough fallback token count if a streaming provider omitted usage metadata
            if not out_tok and full_text:
                out_tok = max(1, len(full_text) // 3)
            if not inp_tok:
                prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
                inp_tok = max(1, prompt_chars // 3)
            return full_text, inp_tok, out_tok, built_resp

        resp = litellm.completion(**call_kwargs)
        txt = _extract_content(resp)
        inp_tok, out_tok = _extract_usage(resp)
        return txt, inp_tok, out_tok, resp

    def _exec_with_fallback(call_kwargs: dict[str, Any], *, stream_req: bool) -> tuple[str, int, int, Any]:
        try:
            return _run_once(call_kwargs, stream_req=stream_req)
        except Exception as exc:
            err_l = str(exc).lower()
            retry_kw = dict(call_kwargs)
            retried = False
            next_stream = stream_req

            if "reasoning_effort" in retry_kw and ("reasoning" in err_l or "thinking" in err_l or "invalid" in err_l or "unsupported" in err_l):
                retry_kw.pop("reasoning_effort", None)
                retried = True
            if "max_tokens" in retry_kw and ("max_tokens" in err_l or "maximum" in err_l or "context" in err_l):
                retry_kw.pop("max_tokens", None)
                retried = True
            if "response_format" in retry_kw and ("response_format" in err_l or "json" in err_l):
                retry_kw.pop("response_format", None)
                retried = True
            if stream_req and ("stream" in err_l and "timed out" not in err_l):
                next_stream = False
                retried = True

            if retried:
                print(
                    f"[Tadween LiteLLM] Retrying {norm_model} with relaxed params (stream={next_stream}) after: {exc}",
                    flush=True,
                )
                return _run_once(retry_kw, stream_req=next_stream)
            raise

    print(
        f"[Tadween LiteLLM] Calling {norm_model} (stream={use_stream}, json_mode={json_mode}, reasoning={reasoning or 'default'})...",
        flush=True,
    )
    t_start = time.perf_counter()
    content, inp_tok, out_tok, response_obj = _exec_with_fallback(kwargs, stream_req=use_stream)

    if not content and json_mode:
        print(
            f"[Tadween LiteLLM] Empty content in json_mode from {norm_model}; retrying without response_format...",
            flush=True,
        )
        retry_kw = {k: v for k, v in kwargs.items() if k != "response_format"}
        content, inp_tok, out_tok, response_obj = _exec_with_fallback(retry_kw, stream_req=use_stream)

    if not content:
        raise RuntimeError(f"LiteLLM model '{norm_model}' returned empty content.")

    elapsed = time.perf_counter() - t_start
    cost = _estimate_cost_usd(response_obj, norm_model, inp_tok, out_tok)
    print(
        f"[Tadween LiteLLM] {norm_model} finished in {elapsed:.1f}s: in={inp_tok} tok, out={out_tok} tok, est=${cost:.4f}",
        flush=True,
    )
    return content, inp_tok, out_tok, cost, norm_model


def generate_text(
    prompt: str,
    *,
    project_id: str,
    operation: str,
    model: str | None = None,
    json_mode: bool = False,
    effort: str | None = None,
    on_stream_progress: StreamProgressCallback | None = None,
) -> str:
    target_model = model or settings.cloud_notes_model
    content, inp_tok, out_tok, cost, norm_model = _call_litellm(
        model=target_model,
        messages=[{"role": "user", "content": prompt}],
        json_mode=json_mode,
        effort=effort,
        on_stream_progress=on_stream_progress,
    )
    record_usage(
        project_id,
        "cloud",
        norm_model,
        operation,
        inp_tok,
        out_tok,
        cost,
        {"provider": provider_for_model(norm_model)},
    )
    return content


def extract_handwriting(
    image_path: Path,
    *,
    project_id: str,
    language_hint: str = "Arabic and English",
    model: str | None = None,
) -> dict[str, Any]:
    mime = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = f"""
Extract these handwritten notes faithfully with Arabic as a first-class script. Expected language: {language_hint}.
Return only JSON with keys: page_title, language, faithful_text, blocks, review_notes.
Each block must contain type, text, confidence, needs_review. Preserve Arabic harakat, shadda, tanween, hamza forms, punctuation, and right-to-left reading order when visible. Keep Quranic verses, hadith wording, names, book titles, and technical terms exactly as written. Never guess unreadable text; write [unclear].
""".strip()

    target_model = model or settings.cloud_vision_model
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            ],
        }
    ]
    content, inp_tok, out_tok, cost, norm_model = _call_litellm(
        model=target_model,
        messages=messages,
        json_mode=True,
    )
    data = parse_json_payload(content)
    record_usage(
        project_id,
        "cloud",
        norm_model,
        "handwriting_extraction",
        inp_tok,
        out_tok,
        cost,
        {"provider": provider_for_model(norm_model)},
    )
    return data
