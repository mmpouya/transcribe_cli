"""Configuration defaults for the transcription pipeline."""

import os
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".m4a", ".wav", ".mp3", ".ogg", ".flac", ".webm"}
)

SUPPORTED_FORMATS: frozenset[str] = frozenset({"md", "json", "txt", "srt", "docx"})

SUPPORTED_ASR_BACKENDS: frozenset[str] = frozenset({"gemini", "quds"})

SUPPORTED_STEPS: frozenset[str] = frozenset({"all", "prepare", "transcribe"})

DEFAULT_API_BASE_URL: str = "http://80.191.92.187:8040"

QUDS_MODEL_ID: str = "hojreh/Quds-v4-onnx"

DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
)


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    cleaned = raw.strip().lower()
    if cleaned in ("1", "true", "yes", "on"):
        return True
    if cleaned in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r} (expected true/false).")


def _parse_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}.")
    return value


def _parse_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}.") from exc
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}.")
    return value


@dataclass(frozen=True, slots=True)
class EnhancerConfig:
    """Audio enhancement settings loaded from environment variables (.env)."""

    enabled: bool = True
    base_url: str = DEFAULT_API_BASE_URL
    timeout_sec: float = 300.0
    max_retries: int = 5


def load_enhancer_config_from_env() -> EnhancerConfig:
    """Read enhancer settings from environment variables (populated by load_dotenv)."""
    base_url = (os.getenv("ENHANCER_BASE_URL") or "").strip() or DEFAULT_API_BASE_URL
    return EnhancerConfig(
        enabled=_parse_env_bool("ENHANCER_ENABLED", True),
        base_url=base_url,
        timeout_sec=_parse_env_float("ENHANCER_TIMEOUT_SEC", 300.0),
        max_retries=_parse_env_int("ENHANCER_MAX_RETRIES", 5),
    )


@dataclass(slots=True)
class PipelineConfig:
    """Runtime settings for audio chunking, Gemini transcription, and output."""

    voices_dir: Path = Path("voices")
    output_dir: Path = Path("transcripts")
    cache_dir: Path = Path(".transcription_cache")
    model: str = "gemini-3.5-flash"
    fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS
    auto_model_fallback: bool = True
    discover_models: bool = True
    language: str = "auto"
    extra_instructions: str | None = None
    formats: tuple[str, ...] = ("md", "json")
    chunk_minutes: float = 8.0
    silence_window_sec: float = 30.0
    overlap_sec: float = 10.0
    silence_noise_db: float = -35.0
    silence_min_duration_sec: float = 0.6
    sample_rate: int = 16000
    audio_bitrate: str = "64k"
    concurrency: int = 3
    max_retries: int = 5
    keep_cache: bool = False
    force: bool = False
    file_filter: str | None = None
    dry_run: bool = False
    asr_backend: str = "gemini"
    api_base_url: str = DEFAULT_API_BASE_URL
    enhance_audio: bool = True
    api_timeout_sec: float = 300.0
    enhancer_base_url: str | None = None
    enhancer_timeout_sec: float | None = None
    enhancer_max_retries: int | None = None
    step: str = "all"

    @property
    def resolved_enhancer_base_url(self) -> str:
        return self.enhancer_base_url or self.api_base_url

    @property
    def resolved_enhancer_timeout_sec(self) -> float:
        return (
            self.enhancer_timeout_sec
            if self.enhancer_timeout_sec is not None
            else self.api_timeout_sec
        )

    @property
    def resolved_enhancer_max_retries(self) -> int:
        return (
            self.enhancer_max_retries
            if self.enhancer_max_retries is not None
            else self.max_retries
        )

    @property
    def target_chunk_sec(self) -> float:
        """Target chunk length in seconds."""
        return self.chunk_minutes * 60.0

    @property
    def effective_window_sec(self) -> float:
        """Silence search window clamped proportionally for very short chunks."""
        return min(self.silence_window_sec, self.target_chunk_sec * 0.25)

    @property
    def effective_overlap_sec(self) -> float:
        """Fallback overlap clamped proportionally for very short chunks."""
        return min(self.overlap_sec, self.target_chunk_sec * 0.2)
