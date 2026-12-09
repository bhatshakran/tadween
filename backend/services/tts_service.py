from __future__ import annotations

import asyncio
import hashlib
import html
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

_VALID_VOICE_IDS = {v["id"] for v in TTS_VOICES}
_SYNTH_LOCKS_GUARD = threading.Lock()
_SYNTH_LOCKS: dict[str, threading.Lock] = {}

_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[–—-]\s*\d{1,2}:\d{2}(?::\d{2})?)?\b")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")


def _tts_cache_dir() -> Path:
    d = settings.data_dir / "cache" / "tts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _lock_for_key(key: str) -> threading.Lock:
    with _SYNTH_LOCKS_GUARD:
        lock = _SYNTH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SYNTH_LOCKS[key] = lock
        return lock


def _edge_tts_installed() -> bool:
    try:
        import edge_tts  # noqa: F401

        return True
    except Exception:
        return False


def _tts_arabic_installed() -> bool:
    try:
        import tts_arabic  # noqa: F401

        return True
    except Exception:
        return False


def _mac_say_available() -> bool:
    return bool(shutil.which("say"))


def tts_engine_status() -> dict[str, Any]:
    pref = str(settings.tts_engine or "edge").strip().lower()
    edge_ok = _edge_tts_installed()
    local_onnx_ok = _tts_arabic_installed()
    say_ok = _mac_say_available()

    if pref == "local":
        if local_onnx_ok:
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
        elif local_onnx_ok:
            engine, ready = "tts_arabic", True
        elif say_ok:
            engine, ready = "macos_say", True
        else:
            engine, ready = "none", False

    return {
        "ready": ready,
        "engine": engine,
        "edgeInstalled": edge_ok,
        "localArabicInstalled": local_onnx_ok,
        "defaultVoiceAr": settings.tts_voice_ar,
        "defaultVoiceEn": settings.tts_voice_en,
        "voices": TTS_VOICES,
    }


def resolve_voice(voice: str = "", *, text: str = "", language: str = "ar") -> str:
    chosen = str(voice or "").strip()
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
            # Hard split on Arabic/Latin comma or whitespace if a single sentence is huge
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
                "-c:a", "libmp3lame", "-b:a", "48k",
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
                    "-c", "copy", str(tmp_out),
                ]
                j_proc = subprocess.run(join_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if j_proc.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 200:
                    os.replace(tmp_out, out_path)
                    return

    # Fallback: direct MP3 frame concatenation (all edge-tts chunks share identical 24kHz/48kbps mono MPEG frames)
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
            # Retry with default system voice if Majed isn't downloaded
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


def synthesize_text_to_mp3(
    text: str,
    *,
    voice: str = "",
    language: str = "ar",
    rate: str = "",
    pause_ms: int = 350,
) -> Path:
    """Synthesize text into a content-hash cached MP3 file (zero-heat edge-tts default)."""
    clean_text = prepare_speech_text(text)
    if not clean_text:
        raise ValueError("No speakable text provided.")

    status = tts_engine_status()
    engine = str(status["engine"])
    if not status["ready"] or engine == "none":
        raise RuntimeError(
            "No TTS engine is installed. Install the zero-heat neural Arabic TTS package with: pip install edge-tts"
        )

    resolved_voice = resolve_voice(voice, text=clean_text, language=language)
    resolved_rate = normalize_rate(rate)
    cache_key = hashlib.sha256(
        f"v1|{engine}|{resolved_voice}|{resolved_rate}|{pause_ms}|{clean_text}".encode("utf-8")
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
            if engine == "edge":
                chunks = _split_speech_chunks(clean_text, max_chars=2000)
                _synth_via_edge(chunks, voice=resolved_voice, rate=resolved_rate, out_path=tmp_mp3, pause_ms=pause_ms)
            elif engine == "tts_arabic":
                _synth_via_local_arabic(clean_text, tmp_mp3)
            elif engine == "macos_say":
                _synth_via_macos_say(clean_text, language=language, out_path=tmp_mp3)
            else:
                raise RuntimeError("No TTS engine available. Run: pip install edge-tts")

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

    lang = "en" if str(output_language or "ar").strip().lower() == "en" else "ar"
    # Group into ~1,800-char narrative blocks so natural section pauses stay crisp while keeping API calls minimal
    grouped_blocks: list[str] = []
    buf: list[str] = []
    blen = 0
    for seg in segments:
        if buf and blen + len(seg) + 2 > 1800:
            grouped_blocks.append(".\n".join(buf))
            buf, blen = [], 0
        buf.append(seg)
        blen += len(seg) + 2
    if buf:
        grouped_blocks.append(".\n".join(buf))

    status = tts_engine_status()
    engine = str(status["engine"])
    if not status["ready"] or engine == "none":
        raise RuntimeError(
            "No TTS engine is installed. Install the zero-heat neural Arabic TTS package with: pip install edge-tts"
        )

    resolved_voice = resolve_voice(voice, text=grouped_blocks[0], language=lang)
    resolved_rate = normalize_rate(rate)
    full_sig = "\n---\n".join(grouped_blocks)
    cache_key = hashlib.sha256(
        f"doc-v1|{engine}|{resolved_voice}|{resolved_rate}|{full_sig}".encode("utf-8")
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
