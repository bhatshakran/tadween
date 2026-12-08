from __future__ import annotations

import base64
import gc
import inspect
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from ..config import settings
from ..db import record_usage
from . import media
from .openai_service import parse_json_payload

_WHISPER_MODEL: Any | None = None
_SIROCCO_MODEL_CACHE: dict[str, tuple[Any, str]] = {}
_MLX_AUDIO_MODEL_CACHE: dict[str, Any] = {}
_HF_SNAPSHOT_CACHE: dict[str, str] = {}
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", flags=re.I)


def _is_sirocco_model(model_name: str) -> bool:
    ml = str(model_name or "").lower()
    return "sirocco" in ml


def _is_mlx_audio_model(model_name: str) -> bool:
    ml = str(model_name or "").lower()
    return any(tok in ml for tok in ("qwen3-asr", "cohere-transcribe", "parakeet", "voxtral"))


def asr_runtime_available() -> tuple[bool, str]:
    """Check whether a local ASR runtime is installed for the configured local_whisper_model."""
    model_name = settings.local_whisper_model
    if _is_sirocco_model(model_name):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401

            return True, "sirocco-transformers"
        except ImportError:
            pass
    if _is_mlx_audio_model(model_name):
        try:
            import mlx_audio  # noqa: F401

            return True, "mlx-audio"
        except ImportError:
            pass
    try:
        import mlx_whisper  # noqa: F401

        return True, "mlx-whisper"
    except ImportError:
        pass
    try:
        import faster_whisper  # noqa: F401

        return True, "faster-whisper"
    except ImportError:
        pass
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True, "transformers"
    except ImportError:
        return False, "none"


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


def _whisper_model(on_status: Any | None = None):
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("التفريغ المحلي غير مثبت. نفّذ pip install -r requirements.txt.") from exc
    device, compute_type = _resolve_whisper_runtime()
    if on_status:
        on_status(
            "تحميل نموذج التفريغ",
            f"تجهيز {settings.local_whisper_model} ({device}/{compute_type}) — قد يستغرق التنزيل الأول بضع دقائق",
        )
    print(f"[Tadween Whisper] Loading {settings.local_whisper_model} on {device} ({compute_type})...", flush=True)
    _WHISPER_MODEL = WhisperModel(settings.local_whisper_model, device=device, compute_type=compute_type)
    print(f"[Tadween Whisper] Ready: {settings.local_whisper_model}", flush=True)
    return _WHISPER_MODEL


def _patch_pyav_metadata_errors() -> None:
    """Keep faster-whisper 1.2.x compatible with PyAV 19+ where metadata_errors was removed."""
    try:
        import av

        if getattr(av.open, "_tadween_patched", False):
            return
        sig = inspect.signature(av.open)
        if "metadata_errors" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return
        orig_open = av.open

        def _compat_open(*args: Any, **kwargs: Any):
            kwargs.pop("metadata_errors", None)
            return orig_open(*args, **kwargs)

        _compat_open._tadween_patched = True  # type: ignore[attr-defined]
        av.open = _compat_open
    except Exception:
        pass


def _decode_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio chunk directly to 16 kHz mono float32 PCM via FFmpeg (no PyAV dependency)."""
    ffmpeg = media.find_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"FFmpeg could not decode audio chunk: {res.stderr.decode('utf-8', errors='replace').strip()}")
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def _split_at_silence_valleys(
    samples: np.ndarray,
    sr: int = 16000,
    min_sec: int = 32,
    target_sec: int = 44,
    max_sec: int = 54,
) -> list[tuple[int, int]]:
    """Split long audio into natural windows at the quietest energy valley (never mid-word)."""
    total = len(samples)
    if total == 0:
        return []
    windows: list[tuple[int, int]] = []
    pos = 0
    step = int(0.1 * sr)  # 100 ms energy frames
    frame_len = int(0.25 * sr)  # 250 ms valley window

    while pos < total:
        remaining = total - pos
        if remaining <= max_sec * sr:
            windows.append((pos, total))
            break

        search_start = pos + min_sec * sr
        search_end = min(total, pos + max_sec * sr)
        best_cut = min(total, pos + target_sec * sr)
        best_energy = float("inf")

        cursor = search_start
        while cursor + frame_len <= search_end:
            seg = samples[cursor : cursor + frame_len]
            energy = float(np.mean(np.square(seg)))
            if energy < best_energy:
                best_energy = energy
                best_cut = cursor + frame_len // 2
            cursor += step

        windows.append((pos, best_cut))
        pos = best_cut

    return windows


def _clear_mlx_cache() -> None:
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def _clear_torch_cache() -> None:
    try:
        import torch

        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _unload_sirocco_models() -> None:
    """Release Sirocco weights from GPU/unified RAM so Ollama has full memory for note generation."""
    if not _SIROCCO_MODEL_CACHE:
        return
    _SIROCCO_MODEL_CACHE.clear()
    gc.collect()
    _clear_torch_cache()
    print("[Tadween Sirocco] Released ASR model from memory before note generation.", flush=True)


def unload_asr_models() -> None:
    """Release all cached local ASR models (Sirocco / MLX-Audio) and clear GPU caches."""
    released = False
    if _SIROCCO_MODEL_CACHE:
        _SIROCCO_MODEL_CACHE.clear()
        released = True
    if _MLX_AUDIO_MODEL_CACHE:
        _MLX_AUDIO_MODEL_CACHE.clear()
        released = True
    if released:
        gc.collect()
    _clear_torch_cache()
    _clear_mlx_cache()
    if released:
        print("[Tadween ASR] Released local ASR models from memory.", flush=True)


def _resolve_hf_snapshot_offline_first(repo: str, on_status: Any | None = None, size_hint: str = "") -> str:
    """Resolve a Hugging Face model repo to a local snapshot directory once; never hits network if cached."""
    if repo in _HF_SNAPSHOT_CACHE and Path(_HF_SNAPSHOT_CACHE[repo]).exists():
        return _HF_SNAPSHOT_CACHE[repo]
    if Path(repo).exists():
        _HF_SNAPSHOT_CACHE[repo] = repo
        return repo
    try:
        from huggingface_hub import snapshot_download

        try:
            local_dir = snapshot_download(repo_id=repo, local_files_only=True)
            if Path(local_dir).exists() and (
                any(Path(local_dir).glob("*.safetensors")) or any(Path(local_dir).glob("weights.*"))
            ):
                print(f"[Tadween HF] Using local cache: {local_dir}", flush=True)
                _HF_SNAPSHOT_CACHE[repo] = local_dir
                return local_dir
        except Exception:
            pass

        hint = f" ({size_hint})" if size_hint else ""
        if on_status:
            on_status("تحميل نموذج التفريغ", f"تنزيل {repo} مرة واحدة{hint} — تابع التقدم في الطرفية")
        print(f"[Tadween HF] Downloading {repo}{hint} (one-time)...", flush=True)
        local_dir = snapshot_download(repo_id=repo)
        _HF_SNAPSHOT_CACHE[repo] = local_dir
        return local_dir
    except Exception:
        return repo


def _resolve_torch_device() -> str:
    import torch

    pref = str(settings.local_whisper_device or "auto").lower()
    if pref in {"mps", "cuda", "cpu"}:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_sirocco_model(model_id: str, on_status: Any | None = None) -> tuple[Any, str]:
    if model_id in _SIROCCO_MODEL_CACHE:
        return _SIROCCO_MODEL_CACHE[model_id]

    import torch
    from transformers import AutoModelForSpeechSeq2Seq

    local_path = _resolve_hf_snapshot_offline_first(model_id, on_status=on_status, size_hint="4.3 GB")
    device = _resolve_torch_device()
    dtype = torch.float32 if device == "cpu" else torch.bfloat16

    if on_status:
        on_status("تحميل نموذج التفريغ", f"تجهيز Sirocco-ASR-v1 ({device}/{str(dtype).split('.')[-1]})")
    print(f"[Tadween Sirocco] Loading {model_id} on {device} ({dtype})...", flush=True)

    def _from_pretrained(req_dtype: Any) -> Any:
        try:
            return AutoModelForSpeechSeq2Seq.from_pretrained(
                local_path,
                trust_remote_code=True,
                dtype=req_dtype,
            )
        except TypeError:
            return AutoModelForSpeechSeq2Seq.from_pretrained(
                local_path,
                trust_remote_code=True,
                torch_dtype=req_dtype,
            )

    try:
        model = _from_pretrained(dtype)
        if device != "cpu":
            model = model.to(device)
    except Exception as exc:
        if device == "mps":
            print(f"[Tadween Sirocco] MPS bfloat16 load failed ({exc}); retrying in float32 on MPS...", flush=True)
            try:
                model = _from_pretrained(torch.float32).to("mps")
            except Exception as exc2:
                print(f"[Tadween Sirocco] MPS float32 failed ({exc2}); falling back to CPU float32...", flush=True)
                device = "cpu"
                model = _from_pretrained(torch.float32)
        else:
            raise

    model.eval()
    _SIROCCO_MODEL_CACHE[model_id] = (model, device)
    print(f"[Tadween Sirocco] Ready on {device}.", flush=True)
    return model, device


def _try_sirocco_asr_transcribe(
    samples: np.ndarray,
    *,
    project_id: str,
    language: str | None,
    on_status: Any | None = None,
    on_segment: Any | None = None,
    unload_after: bool = True,
) -> list[dict[str, Any]] | None:
    """Transcribe Arabic audio using AI71ai/Sirocco-ASR-v1 hybrid Attention+CTC decoder.

    Splits audio at natural quiet valleys into <= 33-second windows so every window stays
    strictly below Sirocco's 35s threshold and gets full hybrid CTC rescoring + anti-repetition.
    """
    model_id = str(settings.local_whisper_model or "").strip()
    if not _is_sirocco_model(model_id):
        return None
    if language == "en":
        print("[Tadween Sirocco] Source language is English; falling back to Whisper.", flush=True)
        return None

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Sirocco-ASR-v1 requires PyTorch & Transformers. Run: "
            ".venv/bin/pip install -U torch transformers accelerate soundfile"
        ) from exc

    model, device = _load_sirocco_model(model_id, on_status=on_status)

    sr = 16000
    total_samples = len(samples)
    if total_samples == 0:
        return []

    # Keep every window <= 33 seconds so Sirocco runs its full hybrid Attention+CTC rescoring decoder
    windows = _split_at_silence_valleys(samples, sr=sr, min_sec=18, target_sec=26, max_sec=33)
    num_windows = len(windows)
    result: list[dict[str, Any]] = []

    if on_status:
        on_status("تفريغ التسجيل", f"تشغيل Sirocco-ASR-v1 ({device.upper()})")
    print(
        f"[Tadween Sirocco] Transcribing {total_samples / sr:.1f}s across {num_windows} silence-valley windows on {device}...",
        flush=True,
    )

    try:
        for w_idx, (w_start, w_end) in enumerate(windows):
            w_audio = samples[w_start:w_end].astype(np.float32, copy=False)
            offset_sec = w_start / float(sr)
            end_sec = w_end / float(sr)

            rms = float(np.sqrt(np.mean(np.square(w_audio)))) if w_audio.size else 0.0
            if rms < 0.0015 or w_audio.size < int(0.3 * sr):
                print(
                    f"[Tadween Sirocco] Window {w_idx + 1}/{num_windows} ({int(offset_sec)}s-{int(end_sec)}s) silent, skipped",
                    flush=True,
                )
                if on_status:
                    on_status(
                        "تفريغ التسجيل",
                        f"تقدم التفريغ {int(end_sec)//60:02d}:{int(end_sec)%60:02d} / {int(total_samples/sr)//60:02d}:{int(total_samples/sr)%60:02d} ({len(result)} مقطع)",
                    )
                continue

            t0 = time.perf_counter()
            # Normalize clip peak only if clipped above 1.0
            peak = float(np.max(np.abs(w_audio))) if w_audio.size else 1.0
            if peak > 1.0:
                w_audio = w_audio / peak

            try:
                out = model.transcribe(w_audio, confidence=True)
            except TypeError:
                out = model.transcribe(w_audio)

            if isinstance(out, dict):
                txt = str(out.get("text") or "").strip()
                conf_val = out.get("confidence")
                confidence = float(conf_val) if isinstance(conf_val, (int, float)) else None
            elif isinstance(out, list) and out:
                first = out[0]
                if isinstance(first, dict):
                    txt = str(first.get("text") or "").strip()
                    conf_val = first.get("confidence")
                    confidence = float(conf_val) if isinstance(conf_val, (int, float)) else None
                else:
                    txt = str(first or "").strip()
                    confidence = None
            else:
                txt = str(out or "").strip()
                confidence = None

            txt = " ".join(txt.split()).strip()
            if txt:
                item = {
                    "start": offset_sec,
                    "end": end_sec,
                    "text": txt,
                    "confidence": confidence,
                    "language": "ar",
                }
                result.append(item)
                if on_segment:
                    on_segment(item)

            elapsed = time.perf_counter() - t0
            conf_str = f", conf={confidence:.2f}" if confidence is not None else ""
            print(
                f"[Tadween Sirocco] Window {w_idx + 1}/{num_windows} ({int(offset_sec)//60:02d}:{int(offset_sec)%60:02d}-{int(end_sec)//60:02d}:{int(end_sec)%60:02d}) -> {elapsed:.1f}s{conf_str}",
                flush=True,
            )
            if on_status:
                on_status(
                    "تفريغ التسجيل",
                    f"تقدم التفريغ {int(end_sec)//60:02d}:{int(end_sec)%60:02d} / {int(total_samples/sr)//60:02d}:{int(total_samples/sr)%60:02d} ({len(result)} مقطع)",
                )
    finally:
        if unload_after and settings.local_unload_asr:
            _unload_sirocco_models()
        else:
            _clear_torch_cache()

    record_usage(project_id, "local", model_id, "transcription", 0, 0, 0, {"device": f"sirocco-{device}"})
    print(f"[Tadween Sirocco] Finished all {num_windows} windows: {len(result)} segments", flush=True)
    return result


def _build_initial_prompt(prompt: str, keywords: list[str] | None, language: str | None) -> str:
    parts: list[str] = []
    if keywords:
        kw_str = "، ".join(k.strip() for k in keywords if k.strip())
        if kw_str:
            if language == "ar":
                parts.append(f"مصطلحات وكلمات الدرس: {kw_str}.")
            else:
                parts.append(f"Key terms: {kw_str}.")
    if prompt and prompt.strip():
        parts.append(prompt.strip()[-450:])
    return " ".join(parts).strip()[:750]


def _mlx_whisper_repo(model_name: str) -> str:
    clean = str(model_name or "large-v3-turbo").strip()
    if "/" in clean and not _is_sirocco_model(clean):
        return clean
    mapping = {
        "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
        "turbo": "mlx-community/whisper-large-v3-turbo",
        "large-v3": "mlx-community/whisper-large-v3-mlx",
        "medium": "mlx-community/whisper-medium-mlx",
        "small": "mlx-community/whisper-small-mlx",
        "base": "mlx-community/whisper-base-mlx",
        "tiny": "mlx-community/whisper-tiny-mlx",
    }
    return mapping.get(clean.lower(), "mlx-community/whisper-large-v3-turbo")


def _try_mlx_audio_transcribe(
    samples: np.ndarray,
    *,
    project_id: str,
    language: str | None,
    prompt: str,
    keywords: list[str] | None = None,
    on_status: Any | None = None,
    on_segment: Any | None = None,
    unload_after: bool = True,
) -> list[dict[str, Any]] | None:
    """Use mlx-audio for dedicated Arabic ASR models (Qwen3-ASR-1.7B-bf16, Cohere Transcribe Arabic)."""
    model_id = str(settings.local_whisper_model or "").strip()
    if not _is_mlx_audio_model(model_id):
        return None
    try:
        try:
            from mlx_audio.stt import load as mlx_load
        except ImportError:
            from mlx_audio.stt.utils import load_model as mlx_load
        import soundfile as sf
    except ImportError:
        return None

    if model_id not in _MLX_AUDIO_MODEL_CACHE:
        if on_status:
            on_status("تحميل نموذج التفريغ", f"تجهيز {model_id} عبر MLX Metal GPU")
        print(f"[Tadween MLX-Audio] Loading {model_id}...", flush=True)
        _MLX_AUDIO_MODEL_CACHE[model_id] = mlx_load(model_id)
    model = _MLX_AUDIO_MODEL_CACHE[model_id]

    sr = 16000
    total_samples = len(samples)
    if total_samples == 0:
        return []

    windows = _split_at_silence_valleys(samples, sr=sr, min_sec=14, target_sec=20, max_sec=28)
    context_str = _build_initial_prompt(prompt, keywords, language)
    is_qwen = "qwen3" in model_id.lower()
    lang_arg = ("Arabic" if language == "ar" else "English" if language == "en" else None) if is_qwen else language

    result: list[dict[str, Any]] = []
    for w_idx, (w_start, w_end) in enumerate(windows):
        w_audio = samples[w_start:w_end]
        offset_sec = w_start / float(sr)
        end_sec = w_end / float(sr)
        rms = float(np.sqrt(np.mean(np.square(w_audio)))) if w_audio.size else 0.0
        if rms < 0.0015 or w_audio.size < int(0.3 * sr):
            continue

        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            sf.write(tmp_path, w_audio, sr, subtype="PCM_16")
            kw_attempts: list[dict[str, Any]] = []
            if lang_arg and context_str:
                kw_attempts.append({"language": lang_arg, "context": context_str})
            if lang_arg:
                kw_attempts.append({"language": lang_arg})
            kw_attempts.append({})
            raw_out: Any = ""
            for kw in kw_attempts:
                try:
                    raw_out = model.generate(str(tmp_path), **kw)
                    break
                except TypeError:
                    continue
            txt = raw_out if isinstance(raw_out, str) else str(getattr(raw_out, "text", "") or "")
            txt = " ".join(txt.split()).strip()
        finally:
            tmp_path.unlink(missing_ok=True)

        if txt:
            item = {
                "start": offset_sec,
                "end": end_sec,
                "text": txt,
                "confidence": None,
                "language": language or "ar",
            }
            result.append(item)
            if on_segment:
                on_segment(item)
            context_str = _build_initial_prompt(txt, keywords, language)

        elapsed = time.perf_counter() - t0
        print(
            f"[Tadween MLX-Audio] Window {w_idx + 1}/{len(windows)} ({int(offset_sec)//60:02d}:{int(offset_sec)%60:02d}-{int(end_sec)//60:02d}:{int(end_sec)%60:02d}) -> {elapsed:.1f}s",
            flush=True,
        )
        if on_status:
            on_status(
                "تفريغ التسجيل",
                f"تقدم التفريغ {int(end_sec)//60:02d}:{int(end_sec)%60:02d} / {int(total_samples/sr)//60:02d}:{int(total_samples/sr)%60:02d} ({len(result)} مقطع)",
            )

    if unload_after and settings.local_unload_asr:
        _MLX_AUDIO_MODEL_CACHE.clear()
        gc.collect()
    _clear_mlx_cache()
    record_usage(project_id, "local", model_id, "transcription", 0, 0, 0, {"device": "apple-metal-mlx-audio"})
    return result


def _try_mlx_whisper_transcribe(
    audio_input: Any,
    *,
    project_id: str,
    language: str | None,
    prompt: str,
    keywords: list[str] | None = None,
    on_status: Any | None = None,
    on_segment: Any | None = None,
) -> list[dict[str, Any]] | None:
    """Use Apple Silicon Metal GPU via mlx_whisper with silence-valley windowing."""
    try:
        import mlx_whisper
    except ImportError:
        return None

    repo = _mlx_whisper_repo(settings.local_whisper_model)
    model_path = _resolve_hf_snapshot_offline_first(repo, on_status=on_status)
    if on_status:
        on_status("تفريغ التسجيل", f"تشغيل MLX Metal GPU ({repo})")
    print(f"[Tadween MLX-Whisper] Starting {repo} (lang={language or 'auto'})...", flush=True)

    if isinstance(audio_input, np.ndarray):
        samples = audio_input.astype(np.float32, copy=False)
    else:
        samples = _decode_audio_ffmpeg(Path(str(audio_input)), sample_rate=16000)

    sr = 16000
    total_samples = len(samples)
    if total_samples == 0:
        return []

    windows = _split_at_silence_valleys(samples, sr=sr, min_sec=32, target_sec=44, max_sec=54)
    num_windows = len(windows)

    result: list[dict[str, Any]] = []
    detected = language or ""
    prev_tail = prompt

    for w_idx, (w_start, w_end) in enumerate(windows):
        w_audio = samples[w_start:w_end]
        offset_sec = w_start / float(sr)
        end_sec = w_end / float(sr)

        rms = float(np.sqrt(np.mean(np.square(w_audio)))) if w_audio.size else 0.0
        if rms < 0.0015 or w_audio.size < int(0.3 * sr):
            print(
                f"[Tadween MLX-Whisper] Window {w_idx + 1}/{num_windows} ({int(offset_sec)}s-{int(end_sec)}s) silent (rms={rms:.5f}), skipped",
                flush=True,
            )
            if on_status:
                on_status(
                    "تفريغ التسجيل",
                    f"تقدم التفريغ {int(end_sec)//60:02d}:{int(end_sec)%60:02d} / {int(total_samples/sr)//60:02d}:{int(total_samples/sr)%60:02d} ({len(result)} مقطع)",
                )
            continue

        t0 = time.perf_counter()
        win_prompt = _build_initial_prompt(prev_tail, keywords, language)
        kwargs: dict[str, Any] = {
            "path_or_hf_repo": model_path,
            "condition_on_previous_text": False,
            "temperature": 0.0,
            "verbose": False,
        }
        if language:
            kwargs["language"] = language
        if win_prompt:
            kwargs["initial_prompt"] = win_prompt

        try:
            out = mlx_whisper.transcribe(w_audio, **kwargs)
        except TypeError:
            kwargs.pop("temperature", None)
            kwargs.pop("verbose", None)
            out = mlx_whisper.transcribe(w_audio, **kwargs)

        detected = str(out.get("language") or detected or "")
        win_segs = 0
        for seg in out.get("segments") or []:
            txt = str(seg.get("text") or "").strip()
            if not txt:
                continue
            item = {
                "start": offset_sec + float(seg.get("start", 0.0)),
                "end": offset_sec + float(seg.get("end", 0.0)),
                "text": txt,
                "confidence": None,
                "language": detected,
            }
            result.append(item)
            win_segs += 1
            if on_segment:
                on_segment(item)

        if result:
            prev_tail = " ".join(x["text"] for x in result[-3:])[-350:]

        elapsed = time.perf_counter() - t0
        print(
            f"[Tadween MLX-Whisper] Window {w_idx + 1}/{num_windows} ({int(offset_sec)//60:02d}:{int(offset_sec)%60:02d}-{int(end_sec)//60:02d}:{int(end_sec)%60:02d}) -> {elapsed:.1f}s ({win_segs} segs, total={len(result)})",
            flush=True,
        )
        if on_status:
            on_status(
                "تفريغ التسجيل",
                f"تقدم التفريغ {int(end_sec)//60:02d}:{int(end_sec)%60:02d} / {int(total_samples/sr)//60:02d}:{int(total_samples/sr)%60:02d} ({len(result)} مقطع)",
            )

    _clear_mlx_cache()
    record_usage(project_id, "local", repo, "transcription", 0, 0, 0, {"device": "apple-metal-mlx"})
    print(f"[Tadween MLX-Whisper] Finished all {num_windows} windows: {len(result)} segments", flush=True)
    return result


def transcribe_chunk(
    audio_path: Path,
    *,
    project_id: str,
    language: str | None,
    prompt: str,
    keywords: list[str] | None = None,
    on_status: Any | None = None,
    on_segment: Any | None = None,
    unload_after: bool = True,
) -> list[dict[str, Any]]:
    _patch_pyav_metadata_errors()
    try:
        audio_input: Any = _decode_audio_ffmpeg(audio_path, sample_rate=16000)
    except Exception:
        audio_input = str(audio_path)

    # 1. Sirocco-ASR-v1 (Top open Arabic ASR via Transformers Hybrid Attention+CTC)
    if isinstance(audio_input, np.ndarray):
        sirocco_res = _try_sirocco_asr_transcribe(
            audio_input,
            project_id=project_id,
            language=language,
            on_status=on_status,
            on_segment=on_segment,
            unload_after=unload_after,
        )
        if sirocco_res is not None:
            return sirocco_res

    # 2. Dedicated Arabic MLX-Audio models (Qwen3-ASR / Cohere Arabic) if configured
    if isinstance(audio_input, np.ndarray):
        mlx_audio_res = _try_mlx_audio_transcribe(
            audio_input,
            project_id=project_id,
            language=language,
            prompt=prompt,
            keywords=keywords,
            on_status=on_status,
            on_segment=on_segment,
            unload_after=unload_after,
        )
        if mlx_audio_res is not None:
            return mlx_audio_res

    # 3. Apple Silicon Metal GPU (mlx-whisper) if installed
    mlx_res = _try_mlx_whisper_transcribe(
        audio_input,
        project_id=project_id,
        language=language,
        prompt=prompt,
        keywords=keywords,
        on_status=on_status,
        on_segment=on_segment,
    )
    if mlx_res is not None:
        return mlx_res

    # 4. Fallback: faster-whisper
    model = _whisper_model(on_status=on_status)
    device, _ = _resolve_whisper_runtime()
    beam_size = settings.local_whisper_beam_size if settings.local_whisper_beam_size > 0 else (5 if device == "cuda" else 2)
    full_prompt = _build_initial_prompt(prompt, keywords, language)

    def _run_pass(use_vad: bool) -> tuple[list[dict[str, Any]], str]:
        segments_iter, info = model.transcribe(
            audio_input,
            beam_size=beam_size,
            language=language or None,
            initial_prompt=full_prompt or None,
            vad_filter=use_vad,
            vad_parameters={"min_silence_duration_ms": 500} if use_vad else None,
            word_timestamps=False,
            condition_on_previous_text=True,
        )
        detected = str(getattr(info, "language", "") or language or "")
        collected: list[dict[str, Any]] = []
        for segment in segments_iter:
            txt = str(segment.text or "").strip()
            if not txt:
                continue
            item = {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": txt,
                "confidence": None,
                "language": detected,
            }
            collected.append(item)
            if on_segment:
                on_segment(item)
        return collected, detected

    print(
        f"[Tadween Whisper] Transcribing {audio_path.name} (model={settings.local_whisper_model}, device={device}, beam={beam_size}, lang={language or 'auto'})...",
        flush=True,
    )
    result, _ = _run_pass(use_vad=True)
    if not result:
        print("[Tadween Whisper] VAD returned 0 segments; retrying without VAD filter...", flush=True)
        result, _ = _run_pass(use_vad=False)

    print(f"[Tadween Whisper] Finished {audio_path.name}: {len(result)} segments", flush=True)
    record_usage(project_id, "local", settings.local_whisper_model, "transcription", 0, 0, 0, {"device": device})
    return result


def ollama_status() -> dict[str, Any]:
    try:
        response = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3.0)
        response.raise_for_status()
        models = [str(item.get("name") or item.get("model") or "") for item in response.json().get("models", [])]
        return {"reachable": True, "models": [m for m in models if m]}
    except Exception as exc:
        return {"reachable": False, "models": [], "error": str(exc)}


def _model_matches(installed_name: str, target: str) -> bool:
    inst = installed_name.strip().lower()
    tgt = target.strip().lower()
    if not inst or not tgt:
        return False
    if inst == tgt:
        return True
    if ":" not in tgt and inst.startswith(f"{tgt}:"):
        return True
    if inst.startswith(f"{tgt}-"):
        return True
    return False


def resolve_ollama_model(preferred: str, *, vision: bool = False, installed_models: list[str] | None = None) -> tuple[str, bool]:
    """Resolve configured Ollama model against actually installed models."""
    models = installed_models if installed_models is not None else ollama_status().get("models", [])
    if not models:
        return preferred, False

    for m in models:
        if _model_matches(m, preferred):
            return m, True

    if not vision and settings.local_edit_model and settings.local_edit_model != preferred:
        for m in models:
            if _model_matches(m, settings.local_edit_model):
                return m, True

    if vision:
        vision_tokens = ("-vl", "vl:", "vision", "llava", "gemma3", "gemma4", "minicpm-v", "moondream", "qari")
        for m in models:
            ml = m.lower()
            if any(tok in ml for tok in vision_tokens) and "embed" not in ml:
                return m, True
        return preferred, False

    chat_candidates = [m for m in models if "embed" not in m.lower() and "ocr" not in m.lower()]
    non_vl = [m for m in chat_candidates if "-vl" not in m.lower() and "llava" not in m.lower()]
    pool = non_vl or chat_candidates
    if pool:
        for prefix in ("command-r7b-arabic", "command-r", "jais", "falcon", "qwen3:", "qwen2.5:", "gemma", "llama", "mistral"):
            for m in pool:
                if prefix in m.lower():
                    return m, True
        return pool[0], True

    return preferred, False


def _is_thinking_model(model: str) -> bool:
    ml = model.lower()
    return any(tok in ml for tok in ("qwen3", "deepseek-r1", "qwq", "gpt-oss"))


def ollama_chat(
    *,
    model: str,
    prompt: str,
    images: list[str] | None = None,
    json_mode: bool = False,
    timeout: float = 900.0,
) -> str:
    resolved_model, available = resolve_ollama_model(model, vision=bool(images))
    if not available:
        status = ollama_status()
        if not status.get("reachable"):
            raise RuntimeError(
                f"Cannot reach Ollama at {settings.ollama_base_url}. Start Ollama and try again."
            )
        installed = ", ".join(status.get("models") or []) or "none"
        raise RuntimeError(
            f"Ollama model '{model}' is not installed (installed: {installed}). "
            f"Run `ollama pull {model}` or set TADWEEN_LOCAL_NOTES_MODEL in .env."
        )
    if resolved_model != model:
        print(f"[Tadween] Ollama model '{model}' not found; using installed '{resolved_model}'", flush=True)

    message: dict[str, Any] = {"role": "user", "content": prompt}
    if images:
        message["images"] = images

    num_ctx = max(4096, int(settings.ollama_num_ctx or 8192))
    payload: dict[str, Any] = {
        "model": resolved_model,
        "stream": False,
        "messages": [message],
        "options": {
            "temperature": 0.1,
            "num_ctx": num_ctx,
            "num_predict": 4096,
            "repeat_penalty": 1.05,
        },
    }
    if settings.ollama_keep_alive:
        payload["keep_alive"] = settings.ollama_keep_alive
    if json_mode:
        payload["format"] = "json"
    if settings.ollama_disable_thinking and _is_thinking_model(resolved_model):
        payload["think"] = False

    def _send(req_payload: dict[str, Any]) -> dict[str, Any]:
        resp = httpx.post(f"{settings.ollama_base_url}/api/chat", json=req_payload, timeout=timeout)
        if resp.status_code == 400 and "think" in req_payload:
            fallback_payload = {k: v for k, v in req_payload.items() if k != "think"}
            resp = httpx.post(f"{settings.ollama_base_url}/api/chat", json=fallback_payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    try:
        data = _send(payload)
    except Exception as exc:
        raise RuntimeError(f"Ollama failed running '{resolved_model}': {exc}") from exc

    msg_obj = data.get("message") or {}
    content = str(msg_obj.get("content") or "")
    content = _THINK_TAG_RE.sub("", content).strip()

    if not content and json_mode:
        print(f"[Tadween] Empty response from '{resolved_model}' in json_mode; retrying without strict format...", flush=True)
        retry_payload = {k: v for k, v in payload.items() if k != "format"}
        try:
            data = _send(retry_payload)
            msg_obj = data.get("message") or {}
            content = _THINK_TAG_RE.sub("", str(msg_obj.get("content") or "")).strip()
        except Exception:
            pass

    if not content:
        thinking_len = len(str(msg_obj.get("thinking") or ""))
        done_reason = str(data.get("done_reason") or "unknown")
        raise RuntimeError(
            f"Ollama model '{resolved_model}' returned empty content (done_reason={done_reason}, thinking_chars={thinking_len})."
        )
    return content


def proofread_segments(
    segments: list[dict[str, Any]],
    *,
    project_id: str,
    source_language: str = "ar",
    keywords: list[str] | None = None,
    on_progress: Any | None = None,
) -> list[dict[str, Any]]:
    """Correct phonetic ASR mistakes across transcript segments via local Ollama while preserving timestamps."""
    if not segments:
        return segments

    resolved_model, available = resolve_ollama_model(settings.local_edit_model or settings.local_notes_model, vision=False)
    if not available:
        print("[Tadween Proofread] No Ollama chat model available; skipping transcript proofreading.", flush=True)
        return segments

    is_ar = source_language != "en"
    kw_line = ""
    if keywords:
        kw_line = (
            f"الكلمات والمصطلحات المتوقعة في الدرس: {'، '.join(keywords)}\n"
            if is_ar
            else f"Expected domain terms: {', '.join(keywords)}\n"
        )

    batch_size = 18
    total_batches = max(1, (len(segments) + batch_size - 1) // batch_size)
    cleaned: list[dict[str, Any]] = [dict(seg) for seg in segments]

    for b_idx in range(total_batches):
        lo = b_idx * batch_size
        hi = min(len(cleaned), lo + batch_size)
        batch_texts = [str(cleaned[i].get("text") or "").strip() for i in range(lo, hi)]
        prev_ctx = [str(cleaned[i].get("text") or "").strip() for i in range(max(0, lo - 2), lo)]

        if on_progress:
            on_progress(b_idx, total_batches)

        if is_ar:
            ctx_block = (
                "الجمل السابقة للسياق فقط (لا تُعدها في المخرجات):\n" + "\n".join(prev_ctx) + "\n\n"
                if prev_ctx
                else ""
            )
            prompt = (
                "أنت مصحح لغوي متخصص في تصحيح أخطاء التفريغ الصوتي الآلي للدروس العربية والشرعية.\n"
                "المهمة: صحح الأخطاء الصوتية والإملائية الواضحة فقط في كل مقطع دون تلخيص أو حذف أو دمج مقاطع.\n"
                "قواعد صارمة:\n"
                f"1) أرجع كائن JSON فقط بالشكل {{\"lines\": [...]}} يحتوي على {len(batch_texts)} عنصراً بالضبط بنفس الترتيب.\n"
                "2) حافظ على كلام المتحدث كما هو؛ لا تضف جملاً جديدة ولا تحذف مقاطع.\n"
                f"{kw_line}{ctx_block}"
                f"المقاطع ({len(batch_texts)}):\n"
                + json.dumps(batch_texts, ensure_ascii=False)
            )
        else:
            ctx_block = "Previous lines for context only:\n" + "\n".join(prev_ctx) + "\n\n" if prev_ctx else ""
            prompt = (
                "You are a transcript proofreader fixing obvious speech-to-text (ASR) phonetic and spelling mistakes.\n"
                f"Return ONLY a JSON object {{\"lines\": [...]}} with EXACTLY {len(batch_texts)} strings in the exact same order.\n"
                "Keep the speaker's words faithful; do not summarize, merge, or drop segments.\n"
                f"{kw_line}{ctx_block}"
                f"Segments ({len(batch_texts)}):\n"
                + json.dumps(batch_texts, ensure_ascii=False)
            )

        try:
            raw = ollama_chat(model=resolved_model, prompt=prompt, json_mode=True, timeout=180.0)
            parsed = parse_json_payload(raw)
            out_lines = parsed.get("lines")
            if isinstance(out_lines, list) and len(out_lines) == len(batch_texts):
                changed = 0
                for offset, new_txt in enumerate(out_lines):
                    val = str(new_txt or "").strip()
                    orig = batch_texts[offset]
                    if val and len(val) <= max(45, int(len(orig) * 2.5)):
                        if val != orig:
                            changed += 1
                        cleaned[lo + offset]["text"] = val
                print(
                    f"[Tadween Proofread] Batch {b_idx + 1}/{total_batches} ({lo + 1}-{hi}) via {resolved_model}: updated {changed}/{len(batch_texts)} lines",
                    flush=True,
                )
            else:
                print(f"[Tadween Proofread] Batch {b_idx + 1}/{total_batches} skipped (line count mismatch)", flush=True)
        except Exception as exc:
            print(f"[Tadween Proofread] Batch {b_idx + 1}/{total_batches} skipped: {exc}", flush=True)

    record_usage(project_id, "local", resolved_model, "transcript_proofread", 0, 0, 0)
    return cleaned


def extract_handwriting(image_path: Path, *, project_id: str, language_hint: str = "Arabic and English") -> dict[str, Any]:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = f"""
Extract these handwritten notes faithfully with Arabic as a first-class script. Expected language: {language_hint}.
Return only JSON with keys: page_title, language, faithful_text, blocks, review_notes.
Each block must contain type, text, confidence, needs_review. Preserve Arabic harakat, shadda, tanween, hamza forms, punctuation, and right-to-left reading order when visible. Keep Quranic verses, hadith wording, names, book titles, and technical terms exactly as written. Never guess unreadable text; write [unclear].
""".strip()
    resolved, _ = resolve_ollama_model(settings.local_vision_model, vision=True)
    raw = ollama_chat(model=resolved, prompt=prompt, images=[encoded], json_mode=True)
    data = parse_json_payload(raw)
    record_usage(project_id, "local", resolved, "handwriting_extraction", 0, 0, 0)
    return data


def generate_text(
    prompt: str,
    *,
    project_id: str,
    operation: str,
    model: str | None = None,
    json_mode: bool = False,
) -> str:
    requested = model or settings.local_notes_model
    resolved, _ = resolve_ollama_model(requested, vision=False)
    text = ollama_chat(model=resolved, prompt=prompt, json_mode=json_mode)
    record_usage(project_id, "local", resolved, operation, 0, 0, 0)
    return text
