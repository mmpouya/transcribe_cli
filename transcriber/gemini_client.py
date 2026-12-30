"""Gemini Files API audio transcription client with dynamic model fallback."""

from __future__ import annotations

import os
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from transcriber.config import DEFAULT_FALLBACK_MODELS

_EXCLUDED_MODEL_MARKERS = (
    "-image",
    "nano-banana",
    "deep-research",
    "embedding",
    "tts",
    "robotics",
    "computer-use",
)


def build_transcription_prompt(
    language: str = "auto",
    extra_instructions: str | None = None,
) -> str:
    """Build a language-aware verbatim transcription prompt."""
    lang = language.strip() or "auto"
    if lang.lower() == "auto":
        lang_rule = (
            "1. Transcribe speech in the spoken language(s) using their native script and natural punctuation. "
            "If technical terms, acronyms, library names, or commands are spoken in English/Latin, keep them in Latin script."
        )
    else:
        lang_rule = (
            f"1. Primary spoken language: {lang}. Write speech cleanly in the appropriate native script "
            "with natural punctuation, keeping English/Latin technical terms, acronyms, and code identifiers in Latin script."
        )

    prompt = (
        "Transcribe this audio recording verbatim and accurately.\n\n"
        "Requirements:\n"
        f"{lang_rule}\n"
        "2. Do NOT summarize, paraphrase, translate, skip spoken content, or stop early before the end of the audio file. "
        "Transcribe completely from the first second through the final second.\n"
        "3. Provide timestamps (`start_time`, `end_time`) in `MM:SS` or `HH:MM:SS` format strictly relative to the start of THIS audio file (`00:00`).\n"
        "4. Group speech into natural sentence or thought segments (roughly 5-30 seconds each).\n"
        '5. Label speakers consistently within this clip (e.g. "Speaker 1", "Speaker 2") when distinct speakers are audible; otherwise use "Speaker 1".\n'
        "6. If a section is silent or purely noise with no intelligible speech, skip it rather than inventing or repeating text."
    )
    if extra_instructions and extra_instructions.strip():
        prompt += f"\n\nAdditional instructions:\n{extra_instructions.strip()}"
    return prompt


TRANSCRIPTION_PROMPT = build_transcription_prompt()

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)

_NETWORK_ERRORS: tuple[type[Exception], ...] = (TimeoutError, ConnectionError, OSError)
try:
    import httpx2 as _httpx2

    _NETWORK_ERRORS = (*_NETWORK_ERRORS, _httpx2.TransportError)
except ImportError:
    pass
try:
    import httpcore2 as _httpcore2

    _NETWORK_ERRORS = (*_NETWORK_ERRORS, _httpcore2.ProtocolError)
except ImportError:
    pass


def list_audio_capable_models(client: object) -> list[str]:
    """Return available Gemini multimodal model names supporting generateContent."""
    discovered: list[str] = []
    for item in client.models.list():
        actions = getattr(item, "supported_actions", None) or []
        if "generateContent" not in actions:
            continue
        raw_name = getattr(item, "name", "") or ""
        short_name = raw_name.removeprefix("models/")
        lowered = short_name.lower()
        if not lowered.startswith("gemini-"):
            continue
        if any(marker in lowered for marker in _EXCLUDED_MODEL_MARKERS):
            continue
        if short_name not in discovered:
            discovered.append(short_name)
    return discovered


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True if a 429 error represents daily/zero quota rather than short RPM burst."""
    code = getattr(exc, "code", None)
    if code != 429:
        return False
    msg = str(exc)
    lowered = msg.lower()
    if any(
        marker in lowered
        for marker in ("perday", "per day", "freetier", "limit: 0", "'quotavalue': '0'", '"quotavalue": "0"')
    ):
        return True
    if match := _RETRY_DELAY_RE.search(msg):
        if float(match.group(1)) >= 120.0:
            return True
    return False


def is_model_unavailable_error(exc: Exception) -> bool:
    """Return True if the error indicates the model is deprecated, missing, or unsupported."""
    code = getattr(exc, "code", None)
    if code == 404:
        return True
    if code == 400:
        lowered = str(exc).lower()
        return any(term in lowered for term in ("model", "not found", "not supported", "deprecated"))
    return False


class TranscriptSegment(BaseModel):
    """Single timestamped segment returned by Gemini for an audio chunk."""

    start_time: str = Field(
        description="Segment start timestamp relative to chunk start (MM:SS or HH:MM:SS)."
    )
    end_time: str = Field(
        description="Segment end timestamp relative to chunk start (MM:SS or HH:MM:SS)."
    )
    speaker: str | None = Field(
        default=None,
        description="Speaker label such as 'Speaker 1' or 'Speaker 2'.",
    )
    text: str = Field(
        description="Verbatim transcription in the spoken language, preserving Latin technical terms."
    )


class ChunkTranscript(BaseModel):
    """Structured transcription payload for a single audio chunk."""

    segments: list[TranscriptSegment] = Field(default_factory=list)


class GeminiTranscriber:
    """Uploads audio chunks to Gemini Files API and auto-switches models on quota/404."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash",
        fallback_models: Sequence[str] = DEFAULT_FALLBACK_MODELS,
        auto_model_fallback: bool = True,
        discover_models: bool = True,
        language: str = "auto",
        extra_instructions: str | None = None,
        max_retries: int = 4,
        on_model_switch: Callable[[str, str, str], None] | None = None,
        client: object | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not resolved_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key from "
                    "https://aistudio.google.com/apikey (or set the GEMINI_API_KEY environment variable)."
                )
            self._client = genai.Client(api_key=resolved_key)

        if auto_model_fallback:
            ordered = [model, *[m for m in fallback_models if m != model]]
        else:
            ordered = [model]
        self.models: list[str] = list(dict.fromkeys(ordered))
        self.auto_model_fallback = auto_model_fallback
        self.discover_models = discover_models
        self.prompt = build_transcription_prompt(language=language, extra_instructions=extra_instructions)
        self.max_retries = max_retries
        self.on_model_switch = on_model_switch
        self._lock = threading.Lock()
        self._exhausted: set[str] = set()
        self._discovered_extra = False

    @property
    def model(self) -> str:
        """Currently active model name."""
        with self._lock:
            for candidate in self.models:
                if candidate not in self._exhausted:
                    return candidate
            return self.models[-1]

    def _next_available_model(self) -> str | None:
        with self._lock:
            for candidate in self.models:
                if candidate not in self._exhausted:
                    return candidate
            if self.auto_model_fallback and self.discover_models and not self._discovered_extra:
                self._discovered_extra = True
                try:
                    for extra in list_audio_capable_models(self._client):
                        if extra not in self.models:
                            self.models.append(extra)
                except Exception:
                    pass
                for candidate in self.models:
                    if candidate not in self._exhausted:
                        return candidate
            return None

    def _mark_exhausted(self, failed_model: str, reason: str) -> str | None:
        notify: tuple[str, str, str] | None = None
        next_model: str | None = None
        with self._lock:
            already = failed_model in self._exhausted
            self._exhausted.add(failed_model)
            for candidate in self.models:
                if candidate not in self._exhausted:
                    next_model = candidate
                    break
            if (
                next_model is None
                and self.auto_model_fallback
                and self.discover_models
                and not self._discovered_extra
            ):
                self._discovered_extra = True
                try:
                    for extra in list_audio_capable_models(self._client):
                        if extra not in self.models:
                            self.models.append(extra)
                except Exception:
                    pass
                for candidate in self.models:
                    if candidate not in self._exhausted:
                        next_model = candidate
                        break
            if not already and next_model is not None:
                notify = (failed_model, next_model, reason)

        if notify and self.on_model_switch:
            self.on_model_switch(*notify)
        return next_model

    def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript:
        """Transcribe one audio chunk and return its ChunkTranscript."""
        transcript, _ = self.transcribe_chunk_with_model(audio_path)
        return transcript

    def transcribe_chunk_with_model(self, audio_path: Path) -> tuple[ChunkTranscript, str]:
        """Upload one chunk once and transcribe, switching models on quota or 404."""
        uploaded = self._upload_with_retries(audio_path)
        try:
            attempt_on_current = 0
            last_error: Exception | None = None

            while True:
                active_model = self._next_available_model()
                if active_model is None:
                    raise RuntimeError(
                        f"All configured Gemini models exhausted or unavailable ({', '.join(self.models)}). "
                        f"Last error: {last_error}"
                    )

                try:
                    response = self._client.models.generate_content(
                        model=active_model,
                        contents=[uploaded, self.prompt],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ChunkTranscript,
                            temperature=0.1,
                            max_output_tokens=65536,
                        ),
                    )
                    if response.parsed is not None and isinstance(response.parsed, ChunkTranscript):
                        return response.parsed, active_model
                    if response.text:
                        return ChunkTranscript.model_validate_json(response.text), active_model
                    raise RuntimeError(f"Empty response from Gemini ({active_model}) for {audio_path.name}")

                except genai_errors.APIError as exc:
                    last_error = exc
                    if is_model_unavailable_error(exc):
                        nxt = self._mark_exhausted(active_model, f"model unavailable ({exc.code})")
                        attempt_on_current = 0
                        if nxt is None:
                            raise
                        continue
                    if is_daily_quota_error(exc):
                        nxt = self._mark_exhausted(active_model, "daily/free-tier quota exhausted")
                        attempt_on_current = 0
                        if nxt is None:
                            raise
                        continue
                    if exc.code in _RETRYABLE_STATUS_CODES:
                        if attempt_on_current < self.max_retries:
                            delay = min(45.0, (2.0**attempt_on_current) + random.uniform(0.2, 1.2))
                            attempt_on_current += 1
                            time.sleep(delay)
                            continue
                        if exc.code == 429:
                            nxt = self._mark_exhausted(active_model, "rate limit persisted after retries")
                            attempt_on_current = 0
                            if nxt is None:
                                raise
                            continue
                    raise

                except (*_NETWORK_ERRORS, ValueError, RuntimeError) as exc:
                    last_error = exc
                    if attempt_on_current < self.max_retries:
                        delay = min(30.0, (2.0**attempt_on_current) + random.uniform(0.2, 1.0))
                        attempt_on_current += 1
                        time.sleep(delay)
                        continue
                    raise
        finally:
            if uploaded is not None and getattr(uploaded, "name", None):
                try:
                    self._client.files.delete(name=uploaded.name)
                except Exception:
                    pass

    def _upload_with_retries(self, audio_path: Path):
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                uploaded = self._client.files.upload(file=str(audio_path))
                self._wait_for_active(uploaded.name)
                return uploaded
            except (genai_errors.APIError, *_NETWORK_ERRORS, RuntimeError) as exc:
                last_error = exc
                if isinstance(exc, genai_errors.APIError) and exc.code not in _RETRYABLE_STATUS_CODES:
                    raise
                if attempt >= self.max_retries:
                    raise
                time.sleep(min(30.0, (2.0**attempt) + random.uniform(0.2, 1.0)))
        raise RuntimeError(f"Upload failed for {audio_path}: {last_error}")

    def _wait_for_active(self, file_name: str, timeout_sec: float = 120.0) -> None:
        """Poll Gemini Files API until an uploaded file is ACTIVE."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            info = self._client.files.get(name=file_name)
            state_name = getattr(getattr(info, "state", None), "name", None) or str(
                getattr(info, "state", "")
            )
            if state_name == "ACTIVE" or state_name == "":
                return
            if state_name == "FAILED":
                raise RuntimeError(f"Gemini file processing failed for {file_name}")
            time.sleep(2.0)
        raise TimeoutError(f"Timed out waiting for Gemini file {file_name} to become ACTIVE")
