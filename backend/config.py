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

    # Universal LLM provider keys (used automatically by LiteLLM)
    openai_api_key: str = _env("OPENAI_API_KEY")
    gemini_api_key: str = _env("GEMINI_API_KEY") or _env("GOOGLE_API_KEY")
    openrouter_api_key: str = _env("OPENROUTER_API_KEY")
    deepseek_api_key: str = _env("DEEPSEEK_API_KEY")
    anthropic_api_key: str = _env("ANTHROPIC_API_KEY")
    groq_api_key: str = _env("GROQ_API_KEY")
    xai_api_key: str = _env("XAI_API_KEY")
    llm_api_key: str = _env("TADWEEN_LLM_API_KEY")
    llm_api_base: str = _env("TADWEEN_LLM_API_BASE").rstrip("/")

    # Hybrid / Cloud pipeline settings (switch providers via model string + key in .env)
    # TADWEEN_CLOUD_ASR_MODE: "local" (Sirocco locally + Cloud LLM notes), "openai", or "auto"
    cloud_asr_mode: str = _env("TADWEEN_CLOUD_ASR_MODE", "local").lower()
    cloud_transcription_model: str = _env("TADWEEN_CLOUD_TRANSCRIPTION_MODEL", "gpt-transcribe")
    cloud_vision_model: str = _env("TADWEEN_CLOUD_VISION_MODEL", "gemini/gemini-3.8-flash")
    cloud_notes_model: str = _env("TADWEEN_CLOUD_NOTES_MODEL", "gemini/gemini-3.8-flash")
    cloud_edit_model: str = _env("TADWEEN_CLOUD_EDIT_MODEL", "gemini/gemini-3.8-flash")
    cloud_max_tokens: int = int(_env("TADWEEN_CLOUD_MAX_TOKENS", "65536") or "65536")
    cloud_reasoning_effort: str = _env("TADWEEN_CLOUD_REASONING_EFFORT", "low").lower()
    cloud_stream: bool = _env("TADWEEN_CLOUD_STREAM", "1").lower() not in {"0", "false", "no"}
    # Parallel cloud I/O workers (0% local GPU/CPU heat; local ASR stays strictly 1 worker)
    cloud_worker_concurrency: int = max(1, int(_env("TADWEEN_CLOUD_WORKERS", "2") or "2"))
    cloud_chunk_concurrency: int = max(1, int(_env("TADWEEN_CLOUD_CHUNK_CONCURRENCY", "3") or "3"))
    # Thermal breather (seconds) between consecutive local ASR lectures on fanless Macs
    asr_cooldown_seconds: float = max(0.0, float(_env("TADWEEN_ASR_COOLDOWN_SECONDS", "8") or "8"))

    local_whisper_model: str = _env("TADWEEN_LOCAL_WHISPER_MODEL", "AI71ai/Sirocco-ASR-v1")
    local_whisper_device: str = _env("TADWEEN_LOCAL_WHISPER_DEVICE", "auto")
    local_whisper_compute_type: str = _env("TADWEEN_LOCAL_WHISPER_COMPUTE_TYPE", "auto")
    local_whisper_beam_size: int = int(_env("TADWEEN_LOCAL_WHISPER_BEAM_SIZE", "0") or "0")
    local_unload_asr: bool = _env("TADWEEN_LOCAL_UNLOAD_ASR", "1").lower() not in {"0", "false", "no"}

    ollama_base_url: str = _env("TADWEEN_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    local_vision_model: str = _env("TADWEEN_LOCAL_VISION_MODEL", "qwen3-vl:8b")
    local_notes_model: str = _env("TADWEEN_LOCAL_NOTES_MODEL", "command-r7b-arabic")
    local_edit_model: str = _env("TADWEEN_LOCAL_EDIT_MODEL", "command-r7b-arabic")
    ollama_num_ctx: int = int(_env("TADWEEN_OLLAMA_NUM_CTX", "8192") or "8192")
    ollama_keep_alive: str = _env("TADWEEN_OLLAMA_KEEP_ALIVE", "30s")
    ollama_disable_thinking: bool = _env("TADWEEN_OLLAMA_THINK", "0").lower() not in {"1", "true", "yes"}
    local_proofread_transcript: bool = _env("TADWEEN_LOCAL_PROOFREAD", "0").lower() in {"1", "true", "yes"}
    local_refine_notes: bool = _env("TADWEEN_LOCAL_REFINE_NOTES", "1").lower() not in {"0", "false", "no"}
    local_quran_verify: bool = _env("TADWEEN_LOCAL_QURAN_VERIFY", "1").lower() not in {"0", "false", "no"}

    ffmpeg_path: str = _env("FFMPEG_PATH")
    chrome_path: str = _env("TADWEEN_CHROME_PATH")
    auto_export_pdf: bool = _env("TADWEEN_AUTO_EXPORT_PDF", "1").lower() not in {"0", "false", "no"}
    # Text-to-Speech (supports "silma" local 150M Arabic+CATT, "edge" zero-heat cloud, or "local")
    tts_engine: str = _env("TADWEEN_TTS_ENGINE", "edge").lower()
    tts_voice_ar: str = _env("TADWEEN_TTS_VOICE_AR", "ar-SA-HamedNeural")
    tts_voice_en: str = _env("TADWEEN_TTS_VOICE_EN", "en-US-AndrewNeural")
    tts_rate: str = _env("TADWEEN_TTS_RATE", "+0%")
    # Local SILMA-TTS v1 (150M bilingual Arabic/English + built-in CATT diacritizer)
    silma_ref_audio: str = _env("TADWEEN_SILMA_REF_AUDIO")
    silma_ref_text: str = _env("TADWEEN_SILMA_REF_TEXT")
    silma_device: str = _env("TADWEEN_SILMA_DEVICE", "auto").lower()
    silma_nfe_step: int = max(8, int(_env("TADWEEN_SILMA_NFE_STEP", "24") or "24"))
    silma_idle_unload_seconds: float = max(0.0, float(_env("TADWEEN_SILMA_IDLE_UNLOAD_SECONDS", "180") or "180"))
    segment_seconds: int = int(_env("TADWEEN_SEGMENT_SECONDS", "600") or "600")
    # 7,000 chars (~10-12 min of dense Arabic lecture per pass) prevents LLM self-compression; parts merge deterministically without re-summarizing
    notes_chunk_chars: int = int(_env("TADWEEN_NOTES_CHUNK_CHARS", "7000") or "7000")
    local_notes_chunk_chars: int = int(_env("TADWEEN_LOCAL_NOTES_CHUNK_CHARS", "4800") or "4800")
    retain_intermediate_audio: bool = _env("TADWEEN_RETAIN_INTERMEDIATE_AUDIO", "0").lower() in {"1", "true", "yes"}

    # Default prefilled Introduction / Cover Page template
    default_cover_topic: str = _env("TADWEEN_DEFAULT_COVER_TOPIC", "الناقض الثالث")
    default_cover_book: str = _env("TADWEEN_DEFAULT_COVER_BOOK", "نواقض الإسلام")
    default_cover_teacher: str = _env("TADWEEN_DEFAULT_COVER_TEACHER", "الأُسْتَاذ: أَبُو زُرْعَةَ خَلَفُ بْنُ أَحْمَدَ (حَفِظَهُ اللَّهُ)")
    default_cover_compiled_by: str = _env("TADWEEN_DEFAULT_COVER_COMPILED_BY", "شَقْرَان صَالِحٌ")
    default_cover_dua: str = _env(
        "TADWEEN_DEFAULT_COVER_DUA",
        "«اللَّهُمَّ انْفَعْنِي بِمَا عَلَّمْتَنِي، وَعَلِّمْنِي مَا يَنْفَعُنِي، وَزِدْنِي عِلْمًا، وَارْزُقْنِي فَهْمًا وَإِخْلَاصًا.»",
    )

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
            self.data_dir / "batches",
            self.data_dir / "cache",
            self.data_dir / "cache" / "tts",
            self.data_dir / "tts_voices",
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
