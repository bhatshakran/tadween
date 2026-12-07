from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from ..config import settings

ProgressCallback = Callable[[float, str, str], None]


def find_ffmpeg() -> str:
    if settings.ffmpeg_path and Path(settings.ffmpeg_path).exists():
        return settings.ffmpeg_path
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "يلزم FFmpeg لمعالجة الصوت والفيديو. ثبّته أو عيّن FFMPEG_PATH."
        ) from exc


def find_ffprobe() -> str | None:
    ffmpeg = Path(find_ffmpeg())
    sibling = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
    if sibling.exists():
        return str(sibling)
    return shutil.which("ffprobe")


def probe_duration(path: Path) -> float:
    ffprobe = find_ffprobe()
    if ffprobe:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            try:
                return max(0.0, float(json.loads(result.stdout)["format"]["duration"]))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                pass

    ffmpeg = find_ffmpeg()
    result = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True, check=False)
    marker = "Duration: "
    text = result.stderr
    pos = text.find(marker)
    if pos >= 0:
        raw = text[pos + len(marker) : pos + len(marker) + 11]
        try:
            hh, mm, ss = raw.split(":")
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
        except ValueError:
            return 0.0
    return 0.0


def create_audio_chunks(source_path: Path, work_dir: Path, callback: ProgressCallback | None = None) -> tuple[list[Path], float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(source_path)
    if callback:
        callback(0.05, "تجهيز الوسائط", "استخراج مسار صوتي واضح باستخدام FFmpeg")

    ffmpeg = find_ffmpeg()
    output_pattern = work_dir / "chunk-%04d.flac"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "flac",
        "-f",
        "segment",
        "-segment_time",
        str(settings.segment_seconds),
        "-reset_timestamps",
        "1",
        str(output_pattern),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"تعذّر على FFmpeg تجهيز التسجيل: {result.stderr.strip() or 'خطأ غير معروف'}")

    chunks = sorted(work_dir.glob("chunk-*.flac"))
    if not chunks:
        raise RuntimeError("لم تُنشأ مقاطع صوتية من التسجيل المحدد.")
    return chunks, duration


def chunk_bounds(index: int, duration: float, total_chunks: int) -> tuple[float, float]:
    start = float(index * settings.segment_seconds)
    if duration > 0:
        end = min(duration, start + settings.segment_seconds)
    elif index == total_chunks - 1:
        end = start + settings.segment_seconds
    else:
        end = start + settings.segment_seconds
    return start, end
