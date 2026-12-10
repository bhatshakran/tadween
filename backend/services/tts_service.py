from __future__ import annotations

import asyncio
import gc
import hashlib
import html
import importlib.util
import inspect
import os
import re
import shutil
import subprocess
import tempfile
import threading
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from ..config import settings
from . import media

TTS_VOICES: list[dict[str, str]] = [
    {"id": "ar-SA-HamedNeural", "label_ar": "حامد (فصحى — رجل)", "label_en": "Hamed (MSA Male)", "lang": "ar"},
    {"id": "ar-SA-ZariyahNeural", "label_ar": "زارية (فصحى — امرأة)", "label_en": "Zariyah (MSA Female)", "lang": "ar"},
    {"id": "ar-SY-LaithNeural", "label_ar": "ليث (فصحى — رجل)", "label_en": "Laith (MSA Male)", "lang": "ar"},
    {"id": "ar-AE-HamdanNeural", "label_ar": "حمدان (عربي — رجل)", "label_en": "Hamdan (Arabic Male)", "lang": "ar"},
    {"id": "ar-EG-ShakirNeural", "label_ar": "شاكر (عربي — رجل)", "label_en": "Shakir (Arabic Male)", "lang": "ar"},
    {"id": "en-US-AndrewNeural", "label_ar": "Andrew (إنجليزي — رجل)", "label_en": "Andrew (English Male)", "lang": "en"},
    {"id": "en-US-AvaNeural", "label_ar": "Ava (إنجليزي — امرأة)", "label_en": "Ava (English Female)", "lang": "en"},
]

_BUILTIN_SILMA_SPECS: dict[str, dict[str, str]] = {
    "silma:ar_male": {
        "filename": "_builtin_ar_male.wav",
        "edge_voice": "ar-SA-HamedNeural",
        "ref_text": "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ، الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ.",
        "label_ar": "سلمى — قارئ فصحى (محلي)",
        "label_en": "SILMA — Arabic Male (Local)",
        "lang": "ar",
    },
    "silma:ar_female": {
        "filename": "_builtin_ar_female.wav",
        "edge_voice": "ar-SA-ZariyahNeural",
        "ref_text": "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ، الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ.",
        "label_ar": "سلمى — قارئة فصحى (محلي)",
        "label_en": "SILMA — Arabic Female (Local)",
        "lang": "ar",
    },
}

_VOICE_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
_VALID_VOICE_IDS = {v["id"] for v in TTS_VOICES}
_SYNTH_LOCKS_GUARD = threading.Lock()
_SYNTH_LOCKS: dict[str, threading.Lock] = {}

_SILMA_LOCK = threading.Lock()
_SILMA_MODEL: Any = None
_SILMA_DEVICE_ACTIVE: str = ""
_SILMA_IDLE_TIMER: threading.Timer | None = None

_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[–—-]\s*\d{1,2}:\d{2}(?::\d{2})?)?\b")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")


def _tts_cache_dir() -> Path:
    d = settings.data_dir / "cache" / "tts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _tts_voices_dir() -> Path:
    d = settings.data_dir / "tts_voices"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lock_for_key(key: str) -> threading.Lock:
    with _SYNTH_LOCKS_GUARD:
        lock = _SYNTH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SYNTH_LOCKS[key] = lock
        return lock


def _pkg_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _edge_tts_installed() -> bool:
    return _pkg_available("edge_tts")


def _silma_tts_installed() -> bool:
    return _pkg_available("silma_tts")


def _tts_arabic_installed() -> bool:
    return _pkg_available("tts_arabic")


def _mac_say_available() -> bool:
    return bool(shutil.which("say"))


def _list_silma_voices() -> list[dict[str, str]]:
    voices: list[dict[str, str]] = []
    vdir = _tts_voices_dir()

    # 1. User-configured reference voice in .env (if present)
    cfg_ref = str(settings.silma_ref_audio or "").strip()
    if cfg_ref and Path(cfg_ref).expanduser().exists():
        stem = Path(cfg_ref).stem
        voices.append({
            "id": "silma:configured",
            "label_ar": f"سلمى — {stem} (مخصص)",
            "label_en": f"SILMA — {stem} (Custom)",
            "lang": "ar",
        })

    # 2. Any custom 5–10s narrator voice clips dropped into data/tts_voices/
    for p in sorted(vdir.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.name.startswith("_builtin_"):
            continue
        if p.suffix.lower() not in _VOICE_AUDIO_EXTS:
            continue
        nice = re.sub(r"[_\-]+", " ", p.stem).strip() or p.stem
        voices.append({
            "id": f"silma:custom:{p.name}",
            "label_ar": f"سلمى — {nice}",
            "label_en": f"SILMA — {nice}",
            "lang": "ar",
        })

    # 3. Built-in zero-config MSA voices
    for vid, spec in _BUILTIN_SILMA_SPECS.items():
        voices.append({
            "id": vid,
            "label_ar": spec["label_ar"],
            "label_en": spec["label_en"],
            "lang": spec["lang"],
        })
    return voices


def tts_engine_status() -> dict[str, Any]:
    pref = str(settings.tts_engine or "edge").strip().lower()
    silma_ok = _silma_tts_installed()
    edge_ok = _edge_tts_installed()
    local_onnx_ok = _tts_arabic_installed()
    say_ok = _mac_say_available()

    if pref == "silma":
        if silma_ok:
            engine, ready = "silma", True
        elif edge_ok:
            engine, ready = "edge", True
        elif local_onnx_ok:
            engine, ready = "tts_arabic", True
        elif say_ok:
            engine, ready = "macos_say", True
        else:
            engine, ready = "none", False
    elif pref == "local":
        if silma_ok:
            engine, ready = "silma", True
        elif local_onnx_ok:
            engine, ready = "tts_arabic", True
        elif say_ok:
            engine, ready = "macos_say", True
        elif edge_ok:
            engine, ready = "edge", True
        else:
            engine, ready = "none", False
    else:
        if edge_ok:
            engine, ready = "edge", True
        elif silma_ok:
            engine, ready = "silma", True
        elif local_onnx_ok:
            engine, ready = "tts_arabic", True
        elif say_ok:
            engine, ready = "macos_say", True
        else:
            engine, ready = "none", False

    if engine == "silma":
        voices = _list_silma_voices()
        default_ar = voices[0]["id"] if voices else "silma:ar_male"
        default_en = default_ar
    else:
        voices = TTS_VOICES
        default_ar = settings.tts_voice_ar or "ar-SA-HamedNeural"
        default_en = settings.tts_voice_en or "en-US-AndrewNeural"

    return {
        "ready": ready,
        "engine": engine,
        "silmaInstalled": silma_ok,
        "edgeInstalled": edge_ok,
        "localArabicInstalled": local_onnx_ok,
        "voicesDir": str(_tts_voices_dir()),
        "defaultVoiceAr": default_ar,
        "defaultVoiceEn": default_en,
        "voices": voices,
    }


def resolve_voice(voice: str = "", *, text: str = "", language: str = "ar", engine: str = "edge") -> str:
    chosen = str(voice or "").strip()
    if engine == "silma":
        silma_voices = _list_silma_voices()
        valid_ids = {v["id"] for v in silma_voices}
        if chosen in valid_ids:
            return chosen
        return silma_voices[0]["id"] if silma_voices else "silma:ar_male"

    if chosen and (chosen in _VALID_VOICE_IDS or re.fullmatch(r"[a-z]{2}-[A-Z]{2}-[A-Za-z0-9]+Neural", chosen)):
        return chosen
    lang = str(language or "").strip().lower()
    if lang == "en":
        return settings.tts_voice_en or "en-US-AndrewNeural"
    if text and not _ARABIC_RE.search(text) and lang != "ar":
        return settings.tts_voice_en or "en-US-AndrewNeural"
    return settings.tts_voice_ar or "ar-SA-HamedNeural"


def normalize_rate(rate: str = "") -> str:
    r = str(rate or settings.tts_rate or "+0%").strip()
    if re.fullmatch(r"[+-]\d{1,3}%", r):
        return r
    return "+0%"


def _rate_to_speed_multiplier(rate: str) -> float:
    m = re.fullmatch(r"([+-])(\d{1,3})%", normalize_rate(rate))
    if not m:
        return 1.0
    sign = 1.0 if m.group(1) == "+" else -1.0
    pct = int(m.group(2)) / 100.0
    return max(0.6, min(1.8, 1.0 + sign * pct))


def prepare_speech_text(raw: str) -> str:
    """Clean study-note text into smooth spoken prose while preserving Arabic tashkeel."""
    text = html.unescape(str(raw or ""))
    # Strip timestamps & UI bullets/arrows that sound awkward when read aloud
    text = _TIMESTAMP_RE.sub(" ", text)
    text = text.replace("﴿", " ").replace("﴾", " ")
    text = text.replace("«", " ").replace("»", " ")
    text = text.replace("↓", " ، ثم ").replace("←", " ، ").replace("→", " ، ")
    text = re.sub(r"[•▪▸◆◇◈✦★☆※]+", " ", text)
    text = re.sub(r"\s*[\|]\s*", " ، ", text)
    text = re.sub(r"\[\s*\]", " ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip(" -–—•·\t\r\n")
    return text


class _StructuredSpeechExtractor(HTMLParser):
    """Extract clean, ordered speech blocks from Tadween structured notes HTML."""

    _SKIP_CLASSES = {
        "note-cover-page",
        "timestamp-link",
        "sec-num",
        "qa-badge",
        "chain-arrow",
        "note-kicker",
        "cover-kicker",
    }
    _BLOCK_BREAK_TAGS = {
        "h1", "h2", "h3", "h4", "p", "li", "blockquote", "aside", "figcaption", "dt", "dd", "div", "section", "article",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.segments: list[str] = []
        self._buf: list[str] = []
        self._skip_depth = 0
        self._stack: list[tuple[str, bool]] = []

    def _flush(self) -> None:
        raw = "".join(self._buf)
        self._buf.clear()
        cleaned = prepare_speech_text(raw)
        if cleaned and len(cleaned) >= 2:
            self.segments.append(cleaned)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        is_skip = bool(classes & self._SKIP_CLASSES) or t in {"script", "style", "svg", "button"}

        if t in self._BLOCK_BREAK_TAGS and self._skip_depth == 0:
            self._flush()

        if is_skip:
            self._skip_depth += 1
        self._stack.append((t, is_skip))

        # Add polite spoken separators for Q&A and tree notes
        if self._skip_depth == 0:
            if "qa-q" in classes:
                self._buf.append("سؤال: ")
            elif "qa-a" in classes:
                self._buf.append("الجواب: ")
            elif "tree-note" in classes and self._buf:
                self._buf.append(": ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._BLOCK_BREAK_TAGS and self._skip_depth == 0:
            self._flush()
        # Pop matching tag from stack safely
        for idx in range(len(self._stack) - 1, -1, -1):
            st_tag, was_skip = self._stack[idx]
            if st_tag == t:
                if was_skip and self._skip_depth > 0:
                    self._skip_depth -= 1
                del self._stack[idx]
                break

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if data:
            self._buf.append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def extract_spoken_segments_from_html(
    html_body: str,
    *,
    title: str = "",
    output_language: str = "ar",
) -> list[str]:
    parser = _StructuredSpeechExtractor()
    parser.feed(str(html_body or ""))
    parser.close()

    segs: list[str] = []
    seen_first = False
    clean_title = prepare_speech_text(title)
    for item in parser.segments:
        if not seen_first:
            seen_first = True
            if clean_title and clean_title not in item and item not in clean_title:
                segs.append(clean_title)
        segs.append(item)

    if not segs and clean_title:
        segs.append(clean_title)
    return segs


def _split_speech_chunks(text: str, max_chars: int = 2000) -> list[str]:
    clean = prepare_speech_text(text)
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    sentences = re.split(r"(?<=[.!؟؛\n])\s+", clean)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        if len(s) > max_chars:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            words = s.split()
            buf: list[str] = []
            blen = 0
            for w in words:
                if buf and blen + len(w) + 1 > max_chars:
                    chunks.append(" ".join(buf))
                    buf, blen = [], 0
                buf.append(w)
                blen += len(w) + 1
            if buf:
                chunks.append(" ".join(buf))
            continue
        if cur and cur_len + len(s) + 1 > max_chars:
            chunks.append(" ".join(cur))
            cur, cur_len = [], 0
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _run_coro(coro: Any) -> Any:
    """Safely run an async coroutine whether or not an event loop is already active on this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result: dict[str, Any] = {}
    err: dict[str, BaseException] = {}

    def _runner() -> None:
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:  # pragma: no cover
            err["exc"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if "exc" in err:
        raise err["exc"]
    return result.get("value")


async def _edge_save_chunk(text: str, voice: str, rate: str, out_path: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_path))


def _concat_mp3_files(mp3_files: list[Path], out_path: Path, *, pause_ms: int = 350) -> None:
    """Concatenate MP3 clips cleanly with an optional subtle pause using FFmpeg, or raw MP3 fallback."""
    if len(mp3_files) == 1:
        shutil.copyfile(mp3_files[0], out_path)
        return

    ffmpeg_bin = ""
    try:
        ffmpeg_bin = media.find_ffmpeg()
    except Exception:
        ffmpeg_bin = ""

    if ffmpeg_bin and pause_ms > 0:
        with tempfile.TemporaryDirectory(prefix="tadween-tts-join-") as tmp_dir:
            tmp_p = Path(tmp_dir)
            silence_mp3 = tmp_p / "silence.mp3"
            sil_cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                "-t", f"{pause_ms / 1000.0:.3f}",
                "-c:a", "libmp3lame", "-b:a", "64k",
                str(silence_mp3),
            ]
            sil_proc = subprocess.run(sil_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if sil_proc.returncode == 0 and silence_mp3.exists():
                list_file = tmp_p / "concat.txt"
                lines: list[str] = []
                for idx, part in enumerate(mp3_files):
                    esc_part = str(part.resolve()).replace("'", "'\\''")
                    lines.append(f"file '{esc_part}'")
                    if idx < len(mp3_files) - 1:
                        esc_sil = str(silence_mp3.resolve()).replace("'", "'\\''")
                        lines.append(f"file '{esc_sil}'")
                list_file.write_text("\n".join(lines), encoding="utf-8")
                tmp_out = tmp_p / "merged.mp3"
                join_cmd = [
                    ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "concat", "-safe", "0", "-i", str(list_file),
                    "-ac", "1", "-ar", "24000", "-c:a", "libmp3lame", "-b:a", "64k",
                    str(tmp_out),
                ]
                j_proc = subprocess.run(join_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if j_proc.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 200:
                    os.replace(tmp_out, out_path)
                    return

    # Fallback: direct MP3 frame concatenation
    tmp_raw = out_path.with_suffix(".tmp.mp3")
    with tmp_raw.open("wb") as dst:
        for part in mp3_files:
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst)
    os.replace(tmp_raw, out_path)


def _synth_via_edge(chunks: list[str], *, voice: str, rate: str, out_path: Path, pause_ms: int = 350) -> None:
    with tempfile.TemporaryDirectory(prefix="tadween-edge-tts-") as tmp_dir:
        tmp_p = Path(tmp_dir)
        parts: list[Path] = []
        for idx, chunk in enumerate(chunks):
            part = tmp_p / f"part-{idx:04d}.mp3"
            _run_coro(_edge_save_chunk(chunk, voice=voice, rate=rate, out_path=part))
            if part.exists() and part.stat().st_size > 100:
                parts.append(part)
        if not parts:
            raise RuntimeError("Edge TTS returned empty audio.")
        _concat_mp3_files(parts, out_path, pause_ms=pause_ms)


# ==============================================================================
# Local SILMA-TTS v1 (150M Bilingual Arabic/English + Built-in CATT Diacritizer)
# ==============================================================================
def _find_bundled_silma_ref() -> tuple[Path | None, str]:
    """Check if the installed silma_tts package ships example reference audio files."""
    try:
        spec = importlib.util.find_spec("silma_tts")
        if not spec or not spec.origin:
            return None, ""
        pkg_root = Path(spec.origin).resolve().parent
        for ext in ("*.wav", "*.mp3", "*.flac"):
            for cand in sorted(pkg_root.rglob(ext)):
                if cand.stat().st_size > 2000:
                    sidecar = cand.with_suffix(".txt")
                    txt = sidecar.read_text(encoding="utf-8").strip() if sidecar.exists() else ""
                    return cand, txt
    except Exception:
        pass
    return None, ""


def _resolve_silma_reference(voice_id: str) -> tuple[Path, str]:
    """Return (reference_audio_path, reference_text) for SILMA voice cloning.

    Automatically bootstraps a clean 6-second vocalized Arabic WAV reference clip once
    if no custom voice file is provided, avoiding on-the-fly Whisper loading.
    """
    vid = str(voice_id or "").strip()

    # 1. Explicit .env reference audio
    if vid == "silma:configured" and settings.silma_ref_audio:
        p = Path(settings.silma_ref_audio).expanduser().resolve()
        if p.exists():
            ref_txt = str(settings.silma_ref_text or "").strip()
            if not ref_txt and p.with_suffix(".txt").exists():
                ref_txt = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
            return p, ref_txt

    # 2. Custom clip inside data/tts_voices/
    if vid.startswith("silma:custom:"):
        fname = Path(vid[len("silma:custom:"):]).name
        p = (_tts_voices_dir() / fname).resolve()
        if p.exists() and p.parent == _tts_voices_dir().resolve():
            sidecar = p.with_suffix(".txt")
            ref_txt = sidecar.read_text(encoding="utf-8").strip() if sidecar.exists() else ""
            return p, ref_txt

    # 3. Built-in zero-config MSA narrator voice
    spec = _BUILTIN_SILMA_SPECS.get(vid) or _BUILTIN_SILMA_SPECS["silma:ar_male"]
    target_wav = _tts_voices_dir() / spec["filename"]
    if target_wav.exists() and target_wav.stat().st_size > 4000:
        return target_wav, spec["ref_text"]

    # If user configured TADWEEN_SILMA_REF_AUDIO, prefer it before bootstrapping
    if settings.silma_ref_audio:
        p = Path(settings.silma_ref_audio).expanduser().resolve()
        if p.exists():
            ref_txt = str(settings.silma_ref_text or "").strip()
            if not ref_txt and p.with_suffix(".txt").exists():
                ref_txt = p.with_suffix(".txt").read_text(encoding="utf-8").strip()
            return p, ref_txt

    # Bootstrap clean 6s vocalized reference WAV once via edge-tts + FFmpeg (offline-safe fallback below)
    if _edge_tts_installed():
        try:
            ffmpeg_bin = media.find_ffmpeg()
            with tempfile.TemporaryDirectory(prefix="tadween-silma-ref-") as tmp_dir:
                tmp_mp3 = Path(tmp_dir) / "ref.mp3"
                tmp_wav = target_wav.with_suffix(".tmp.wav")
                _run_coro(_edge_save_chunk(spec["ref_text"], voice=spec["edge_voice"], rate="+0%", out_path=tmp_mp3))
                if tmp_mp3.exists() and tmp_mp3.stat().st_size > 200:
                    proc = subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(tmp_mp3), "-ac", "1", "-ar", "24000", "-f", "wav", str(tmp_wav),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                    if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 4000:
                        os.replace(tmp_wav, target_wav)
                        target_wav.with_suffix(".txt").write_text(spec["ref_text"], encoding="utf-8")
                        print(f"[Tadween SILMA] Bootstrapped reference voice clip: {target_wav}", flush=True)
                        return target_wav, spec["ref_text"]
        except Exception as exc:
            print(f"[Tadween SILMA] Bootstrap ref clip skipped ({exc}); checking bundled package audio...", flush=True)

    # Fallback: bundled example audio inside silma_tts package
    bundled_path, bundled_txt = _find_bundled_silma_ref()
    if bundled_path is not None:
        return bundled_path, bundled_txt

    raise RuntimeError(
        f"SILMA TTS needs a 5–10 second reference voice clip. Drop any clean Arabic .wav/.mp3 into '{_tts_voices_dir()}' "
        "or set TADWEEN_SILMA_REF_AUDIO in .env."
    )


def _select_silma_device() -> str:
    pref = str(settings.silma_device or "auto").strip().lower()
    if pref in {"cpu", "mps", "cuda"}:
        return pref
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _schedule_silma_idle_unload() -> None:
    global _SILMA_IDLE_TIMER
    delay = float(settings.silma_idle_unload_seconds or 0.0)
    if _SILMA_IDLE_TIMER is not None:
        _SILMA_IDLE_TIMER.cancel()
        _SILMA_IDLE_TIMER = None
    if delay <= 0.0:
        return
    timer = threading.Timer(delay, unload_silma_model)
    timer.daemon = True
    timer.start()
    _SILMA_IDLE_TIMER = timer


def unload_silma_model() -> None:
    """Release local SILMA TTS weights from RAM/MPS so MacBook stays cool and local ASR gets full memory."""
    global _SILMA_MODEL, _SILMA_DEVICE_ACTIVE, _SILMA_IDLE_TIMER
    with _SILMA_LOCK:
        if _SILMA_IDLE_TIMER is not None:
            _SILMA_IDLE_TIMER.cancel()
            _SILMA_IDLE_TIMER = None
        if _SILMA_MODEL is None:
            return
        _SILMA_MODEL = None
        was_dev = _SILMA_DEVICE_ACTIVE
        _SILMA_DEVICE_ACTIVE = ""
    gc.collect()
    try:
        import torch

        if was_dev == "mps" and getattr(torch, "mps", None):
            torch.mps.empty_cache()
        elif was_dev == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    print("[Tadween SILMA] Unloaded local TTS weights to save RAM & thermals", flush=True)


def _construct_silma(device: str) -> Any:
    from silma_tts.api import SilmaTTS

    sig = inspect.signature(SilmaTTS.__init__)
    kwargs: dict[str, Any] = {}
    if "device" in sig.parameters:
        kwargs["device"] = device
    return SilmaTTS(**kwargs)


def _get_silma_model(*, force_cpu: bool = False) -> Any:
    global _SILMA_MODEL, _SILMA_DEVICE_ACTIVE
    if _SILMA_MODEL is not None and (not force_cpu or _SILMA_DEVICE_ACTIVE == "cpu"):
        return _SILMA_MODEL

    dev = "cpu" if force_cpu else _select_silma_device()
    print(f"[Tadween SILMA] Loading local 150M SILMA-TTS model on device={dev}...", flush=True)
    try:
        _SILMA_MODEL = _construct_silma(dev)
        _SILMA_DEVICE_ACTIVE = dev
    except Exception as exc:
        if dev != "cpu":
            print(f"[Tadween SILMA] Failed on {dev} ({exc}); falling back to CPU...", flush=True)
            _SILMA_MODEL = _construct_silma("cpu")
            _SILMA_DEVICE_ACTIVE = "cpu"
        else:
            raise
    return _SILMA_MODEL


def _run_silma_infer_once(
    model: Any,
    *,
    ref_file: Path,
    ref_text: str,
    gen_text: str,
    out_wav: Path,
    speed: float,
) -> None:
    sig = inspect.signature(model.infer)
    params = sig.parameters
    kwargs: dict[str, Any] = {
        "ref_file": str(ref_file),
        "ref_text": ref_text if ref_text else None,
        "gen_text": gen_text,
    }
    if "file_wave" in params:
        kwargs["file_wave"] = str(out_wav)
    if "speed" in params:
        kwargs["speed"] = float(speed)
    if "nfe_step" in params:
        kwargs["nfe_step"] = int(settings.silma_nfe_step)
    if "remove_silence" in params:
        kwargs["remove_silence"] = False

    res = model.infer(**kwargs)
    if out_wav.exists() and out_wav.stat().st_size > 200:
        return

    # Fallback if infer() returned (wav_array, sample_rate, ...) without writing file_wave
    if isinstance(res, tuple) and len(res) >= 2:
        wav_data, sr = res[0], int(res[1] or 24000)
        import soundfile as sf

        sf.write(str(out_wav), wav_data, sr)


def _synth_via_silma(
    text: str,
    *,
    voice: str,
    rate: str,
    out_path: Path,
    pause_ms: int = 300,
) -> None:
    ref_path, ref_text = _resolve_silma_reference(voice)
    speed = _rate_to_speed_multiplier(rate)
    ffmpeg_bin = media.find_ffmpeg()
    chunks = _split_speech_chunks(text, max_chars=380)
    if not chunks:
        raise ValueError("No speakable text provided.")

    with _SILMA_LOCK:
        model = _get_silma_model(force_cpu=False)
        with tempfile.TemporaryDirectory(prefix="tadween-silma-tts-") as tmp_dir:
            tmp_p = Path(tmp_dir)
            mp3_parts: list[Path] = []
            for idx, chunk in enumerate(chunks):
                part_wav = tmp_p / f"part-{idx:04d}.wav"
                part_mp3 = tmp_p / f"part-{idx:04d}.mp3"
                try:
                    _run_silma_infer_once(
                        model,
                        ref_file=ref_path,
                        ref_text=ref_text,
                        gen_text=chunk,
                        out_wav=part_wav,
                        speed=speed,
                    )
                except Exception as exc:
                    if _SILMA_DEVICE_ACTIVE != "cpu":
                        print(f"[Tadween SILMA] Inference error on {_SILMA_DEVICE_ACTIVE} ({exc}); retrying on CPU...", flush=True)
                        model = _get_silma_model(force_cpu=True)
                        _run_silma_infer_once(
                            model,
                            ref_file=ref_path,
                            ref_text=ref_text,
                            gen_text=chunk,
                            out_wav=part_wav,
                            speed=speed,
                        )
                    else:
                        raise

                if not part_wav.exists() or part_wav.stat().st_size < 200:
                    continue
                conv = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(part_wav), "-ac", "1", "-ar", "24000",
                        "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", str(part_mp3),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if conv.returncode != 0 or not part_mp3.exists():
                    raise RuntimeError(f"FFmpeg MP3 conversion failed: {conv.stderr[:240]}")
                mp3_parts.append(part_mp3)

            if not mp3_parts:
                raise RuntimeError("SILMA TTS returned empty audio.")
            _concat_mp3_files(mp3_parts, out_path, pause_ms=pause_ms)

        _schedule_silma_idle_unload()


def _synth_via_local_arabic(text: str, out_path: Path) -> None:
    import soundfile as sf
    import tts_arabic

    wave = tts_arabic.tts(text, speaker=0, pace=1.0, play=False)
    with tempfile.TemporaryDirectory(prefix="tadween-local-tts-") as tmp_dir:
        tmp_p = Path(tmp_dir)
        wav_path = tmp_p / "out.wav"
        sf.write(str(wav_path), wave, 22050)
        ffmpeg_bin = media.find_ffmpeg()
        proc = subprocess.run(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-ac", "1", "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", str(out_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg MP3 conversion failed: {proc.stderr[:240]}")


def _synth_via_macos_say(text: str, *, language: str, out_path: Path) -> None:
    say_bin = shutil.which("say")
    if not say_bin:
        raise RuntimeError("macOS 'say' binary not available.")
    ffmpeg_bin = media.find_ffmpeg()
    voice_name = "Majed" if language != "en" else "Samantha"
    with tempfile.TemporaryDirectory(prefix="tadween-say-tts-") as tmp_dir:
        tmp_p = Path(tmp_dir)
        aiff_path = tmp_p / "out.aiff"
        cmd = [say_bin, "-v", voice_name, "-o", str(aiff_path), text]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not aiff_path.exists():
            proc = subprocess.run([say_bin, "-o", str(aiff_path), text], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0 or not aiff_path.exists():
                raise RuntimeError(f"macOS say failed: {proc.stderr[:240]}")
        conv = subprocess.run(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(aiff_path), "-ac", "1", "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", str(out_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if conv.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg MP3 conversion failed: {conv.stderr[:240]}")


def _silma_cache_fingerprint(voice_id: str) -> str:
    try:
        ref_path, ref_text = _resolve_silma_reference(voice_id)
        mtime = int(ref_path.stat().st_mtime) if ref_path.exists() else 0
        return f"{ref_path.name}:{mtime}:{settings.silma_nfe_step}:{len(ref_text)}"
    except Exception:
        return f"{voice_id}:{settings.silma_nfe_step}"


def synthesize_text_to_mp3(
    text: str,
    *,
    voice: str = "",
    language: str = "ar",
    rate: str = "",
    pause_ms: int = 350,
) -> Path:
    """Synthesize text into a content-hash cached MP3 file (supports SILMA local 150M + Edge neural)."""
    clean_text = prepare_speech_text(text)
    if not clean_text:
        raise ValueError("No speakable text provided.")

    status = tts_engine_status()
    engine = str(status["engine"])
    if not status["ready"] or engine == "none":
        raise RuntimeError(
            "No TTS engine is installed. Install SILMA local Arabic TTS (`pip install silma-tts`) or `pip install edge-tts`."
        )

    resolved_voice = resolve_voice(voice, text=clean_text, language=language, engine=engine)
    resolved_rate = normalize_rate(rate)
    extra_sig = _silma_cache_fingerprint(resolved_voice) if engine == "silma" else ""
    cache_key = hashlib.sha256(
        f"v2|{engine}|{resolved_voice}|{extra_sig}|{resolved_rate}|{pause_ms}|{clean_text}".encode("utf-8")
    ).hexdigest()[:28]
    cached_mp3 = _tts_cache_dir() / f"{cache_key}.mp3"
    if cached_mp3.exists() and cached_mp3.stat().st_size > 200:
        return cached_mp3

    lock = _lock_for_key(cache_key)
    with lock:
        if cached_mp3.exists() and cached_mp3.stat().st_size > 200:
            return cached_mp3
        tmp_mp3 = cached_mp3.with_suffix(".tmp.mp3")
        try:
            if engine == "silma":
                _synth_via_silma(clean_text, voice=resolved_voice, rate=resolved_rate, out_path=tmp_mp3, pause_ms=pause_ms)
            elif engine == "edge":
                chunks = _split_speech_chunks(clean_text, max_chars=2000)
                _synth_via_edge(chunks, voice=resolved_voice, rate=resolved_rate, out_path=tmp_mp3, pause_ms=pause_ms)
            elif engine == "tts_arabic":
                _synth_via_local_arabic(clean_text, tmp_mp3)
            elif engine == "macos_say":
                _synth_via_macos_say(clean_text, language=language, out_path=tmp_mp3)
            else:
                raise RuntimeError("No TTS engine available.")

            if not tmp_mp3.exists() or tmp_mp3.stat().st_size < 100:
                raise RuntimeError("TTS engine produced an empty MP3 file.")
            os.replace(tmp_mp3, cached_mp3)
        finally:
            tmp_mp3.unlink(missing_ok=True)
    return cached_mp3


def synthesize_document_to_mp3(
    html_body: str,
    *,
    title: str = "",
    output_language: str = "ar",
    voice: str = "",
    rate: str = "",
) -> Path:
    """Compile a structured Tadween notes document into a single cached MP3 audio study guide."""
    segments = extract_spoken_segments_from_html(html_body, title=title, output_language=output_language)
    if not segments:
        raise ValueError("No readable notes text found to convert to audio.")

    status = tts_engine_status()
    engine = str(status["engine"])
    if not status["ready"] or engine == "none":
        raise RuntimeError(
            "No TTS engine is installed. Install SILMA local Arabic TTS (`pip install silma-tts`) or `pip install edge-tts`."
        )

    lang = "en" if str(output_language or "ar").strip().lower() == "en" else "ar"
    # Use smaller narrative groups for SILMA (~700 chars) vs Edge (~1800 chars) for crisp cadence & cache reuse
    group_limit = 700 if engine == "silma" else 1800
    grouped_blocks: list[str] = []
    buf: list[str] = []
    blen = 0
    for seg in segments:
        if buf and blen + len(seg) + 2 > group_limit:
            grouped_blocks.append(".\n".join(buf))
            buf, blen = [], 0
        buf.append(seg)
        blen += len(seg) + 2
    if buf:
        grouped_blocks.append(".\n".join(buf))

    resolved_voice = resolve_voice(voice, text=grouped_blocks[0], language=lang, engine=engine)
    resolved_rate = normalize_rate(rate)
    extra_sig = _silma_cache_fingerprint(resolved_voice) if engine == "silma" else ""
    full_sig = "\n---\n".join(grouped_blocks)
    cache_key = hashlib.sha256(
        f"doc-v2|{engine}|{resolved_voice}|{extra_sig}|{resolved_rate}|{full_sig}".encode("utf-8")
    ).hexdigest()[:28]
    cached_mp3 = _tts_cache_dir() / f"doc-{cache_key}.mp3"
    if cached_mp3.exists() and cached_mp3.stat().st_size > 200:
        return cached_mp3

    lock = _lock_for_key(f"doc-{cache_key}")
    with lock:
        if cached_mp3.exists() and cached_mp3.stat().st_size > 200:
            return cached_mp3
        part_paths = [
            synthesize_text_to_mp3(blk, voice=resolved_voice, language=lang, rate=resolved_rate, pause_ms=260)
            for blk in grouped_blocks
        ]
        tmp_mp3 = cached_mp3.with_suffix(".tmp.mp3")
        try:
            _concat_mp3_files(part_paths, tmp_mp3, pause_ms=480)
            os.replace(tmp_mp3, cached_mp3)
        finally:
            tmp_mp3.unlink(missing_ok=True)
    return cached_mp3
