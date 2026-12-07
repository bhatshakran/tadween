from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=False)


def _env(name: str, default: str = "") -> str:
    return str(os.getenv(name, default)).strip()


@dataclass(frozen=True, slots=True)
class Settings:
    root_dir: Path = ROOT_DIR
    data_dir: Path = Path(_env("TADWEEN_DATA_DIR", str(ROOT_DIR / "data"))).expanduser().resolve()
    database_path: Path = Path(_env("TADWEEN_DB_PATH", str(ROOT_DIR / "data" / "tadween.sqlite3"))).expanduser().resolve()

    host: str = _env("TADWEEN_HOST", "127.0.0.1")
    port: int = int(_env("TADWEEN_PORT", "8787") or "8787")
    max_upload_bytes: int = int(_env("TADWEEN_MAX_UPLOAD_BYTES", str(12 * 1024 * 1024 * 1024)))
    upload_chunk_bytes: int = int(_env("TADWEEN_UPLOAD_CHUNK_BYTES", str(8 * 1024 * 1024)))

    openai_api_key: str = _env("OPENAI_API_KEY")
    cloud_transcription_model: str = _env("TADWEEN_CLOUD_TRANSCRIPTION_MODEL", "gpt-transcribe")
    cloud_vision_model: str = _env("TADWEEN_CLOUD_VISION_MODEL", "gpt-6.1-terra")
    cloud_notes_model: str = _env("TADWEEN_CLOUD_NOTES_MODEL", "gpt-6.2-sol")
    cloud_edit_model: str = _env("TADWEEN_CLOUD_EDIT_MODEL", "gpt-6.1-terra")

    local_whisper_model: str = _env("TADWEEN_LOCAL_WHISPER_MODEL", "large-v3")
    local_whisper_device: str = _env("TADWEEN_LOCAL_WHISPER_DEVICE", "auto")
    local_whisper_compute_type: str = _env("TADWEEN_LOCAL_WHISPER_COMPUTE_TYPE", "auto")
    ollama_base_url: str = _env("TADWEEN_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    local_vision_model: str = _env("TADWEEN_LOCAL_VISION_MODEL", "qwen3-vl:8b")
    local_notes_model: str = _env("TADWEEN_LOCAL_NOTES_MODEL", "qwen3:14b")
    local_edit_model: str = _env("TADWEEN_LOCAL_EDIT_MODEL", "qwen3:8b")

    ffmpeg_path: str = _env("FFMPEG_PATH")
    segment_seconds: int = int(_env("TADWEEN_SEGMENT_SECONDS", "600") or "600")
    notes_chunk_chars: int = int(_env("TADWEEN_NOTES_CHUNK_CHARS", "18000") or "18000")
    retain_intermediate_audio: bool = _env("TADWEEN_RETAIN_INTERMEDIATE_AUDIO", "0").lower() in {"1", "true", "yes"}

    cloud_transcribe_per_minute_usd: float = float(_env("TADWEEN_GPT_TRANSCRIBE_USD_PER_MIN", "0.0045") or "0.0045")
    terra_input_per_million_usd: float = float(_env("TADWEEN_TERRA_INPUT_USD_PER_M", "1") or "1")
    terra_output_per_million_usd: float = float(_env("TADWEEN_TERRA_OUTPUT_USD_PER_M", "5") or "5")
    sol_input_per_million_usd: float = float(_env("TADWEEN_SOL_INPUT_USD_PER_M", "2") or "2")
    sol_output_per_million_usd: float = float(_env("TADWEEN_SOL_OUTPUT_USD_PER_M", "10") or "10")

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.data_dir / "uploads",
            self.data_dir / "chunks",
            self.data_dir / "exports",
            self.data_dir / "cache",
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
