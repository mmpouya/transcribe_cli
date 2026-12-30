"""HTTP clients for audio enhancement (/enhance/) and Quds ASR (/api/v1/asr)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from transcriber.config import DEFAULT_API_BASE_URL, QUDS_MODEL_ID
from transcriber.formatter import format_timestamp, parse_timestamp_seconds
from transcriber.gemini_client import ChunkTranscript, TranscriptSegment

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

_MIME_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".mp4": "video/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def _audio_mime_type(path: Path) -> str:
    return _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _proxy_hint(base_url: str, status_code: int, body: bytes) -> str:
    if status_code == 503 and not body.strip():
        has_proxy = bool(os.getenv("HTTP_PROXY") or os.getenv("http_proxy"))
        host = urlparse(base_url).hostname or base_url
        if has_proxy:
            return f" (empty 503; if using a VPN/proxy, try setting NO_PROXY={host})"
    return ""


def normalize_api_language(language: str) -> str:
    """Convert CLI language hints into the ISO code expected by /api/v1/asr."""
    cleaned = (language or "").strip().lower()
    if not cleaned or cleaned == "auto":
        return "fa"
    if any(token in cleaned for token in ("persian", "farsi", "فارسی")):
        return "fa"
    if "english" in cleaned:
        return "en"
    if "arabic" in cleaned:
        return "ar"
    if "turkish" in cleaned:
        return "tr"
    if len(cleaned) <= 5 and cleaned.replace("-", "").isalpha():
        return cleaned
    return "fa"


def _coerce_timestamp(value: Any) -> str:
    if value is None:
        return "00:00"
    if isinstance(value, (int, float)):
        return format_timestamp(float(value))
    text = str(value).strip()
    if not text:
        return "00:00"
    try:
        return format_timestamp(parse_timestamp_seconds(text))
    except ValueError:
        return "00:00"


def _parse_quds_response(payload: dict[str, Any]) -> ChunkTranscript:
    """Convert the /api/v1/asr JSON envelope into a ChunkTranscript."""
    if not payload.get("success", False):
        err = payload.get("error") or payload.get("detail") or "Unknown API error"
        raise RuntimeError(f"Quds ASR request failed: {err}")

    data = payload.get("data")
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected Quds ASR response shape (missing 'data'): {payload!r}")

    if data.get("error"):
        raise RuntimeError(f"Quds ASR returned error: {data['error']}")

    result = data.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(f"Unexpected Quds ASR response shape (missing 'data.result'): {payload!r}")

    raw_segments = result.get("segments") or []
    segments: list[TranscriptSegment] = []
    if isinstance(raw_segments, list):
        for item in raw_segments:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    segments.append(
                        TranscriptSegment(
                            start_time="00:00",
                            end_time="00:00",
                            speaker=None,
                            text=text,
                        )
                    )
                continue
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or item.get("transcript") or "").strip()
            if not text:
                continue
            start_raw = (
                item.get("start")
                if "start" in item
                else item.get("start_time", item.get("start_seconds"))
            )
            end_raw = (
                item.get("end")
                if "end" in item
                else item.get("end_time", item.get("end_seconds"))
            )
            speaker_raw = item.get("speaker")
            speaker = str(speaker_raw).strip() if speaker_raw is not None and str(speaker_raw).strip() else None
            segments.append(
                TranscriptSegment(
                    start_time=_coerce_timestamp(start_raw),
                    end_time=_coerce_timestamp(end_raw),
                    speaker=speaker,
                    text=text,
                )
            )

    if not segments:
        full_text = str(result.get("text") or "").strip()
        if full_text:
            segments.append(
                TranscriptSegment(
                    start_time="00:00",
                    end_time="00:00",
                    speaker=None,
                    text=full_text,
                )
            )

    return ChunkTranscript(segments=segments)


def _parse_quds_sse(body: str) -> ChunkTranscript:
    """Parse SSE output from /api/v1/asr?stream=true into timestamped segments."""
    segments: list[TranscriptSegment] = []
    fallback_text: str | None = None

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        try:
            event = json.loads(payload_str)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("error"):
            raise RuntimeError(f"Quds ASR stream error: {event['error']}")

        text = str(event.get("text") or "").strip()
        if not text:
            continue

        # Aggregate final event (when last_segment=true) has chunk_count without timestamps.
        if "chunk_count" in event and "index" not in event and "start_time" not in event:
            fallback_text = text
            continue

        start_raw = event.get("start_seconds") if "start_seconds" in event else event.get("start_time")
        end_raw = event.get("end_seconds") if "end_seconds" in event else event.get("end_time")
        segments.append(
            TranscriptSegment(
                start_time=_coerce_timestamp(start_raw),
                end_time=_coerce_timestamp(end_raw),
                speaker=None,
                text=text,
            )
        )

    if not segments and fallback_text:
        segments.append(
            TranscriptSegment(
                start_time="00:00",
                end_time="00:00",
                speaker=None,
                text=fallback_text,
            )
        )

    return ChunkTranscript(segments=segments)


def _transcode_wav_to_mp3(
    wav_path: Path,
    mp3_path: Path,
    sample_rate: int = 16000,
    bitrate: str = "64k",
) -> None:
    """Downsample enhanced 48 kHz WAV to compact mono MP3 for fast ASR upload."""
    tmp_mp3 = mp3_path.with_suffix(".tmp.mp3")
    if tmp_mp3.exists():
        tmp_mp3.unlink()
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(tmp_mp3),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not tmp_mp3.exists() or tmp_mp3.stat().st_size == 0:
        if tmp_mp3.exists():
            tmp_mp3.unlink()
        raise RuntimeError(f"ffmpeg transcode failed for enhanced audio {wav_path.name}: {proc.stderr.strip()}")
    tmp_mp3.replace(mp3_path)


class AudioEnhancer:
    """Enhances extracted audio chunks via POST /enhance/ (DeepFilterNet2)."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_BASE_URL,
        timeout_sec: float = 300.0,
        max_retries: int = 5,
        sample_rate: int = 16000,
        bitrate: str = "64k",
        session: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.sample_rate = sample_rate
        self.bitrate = bitrate
        self._session = session or requests.Session()

    def enhance_chunk(self, audio_path: Path, out_path: Path) -> Path:
        """Enhance audio_path into a cached WAV or compact MP3 file at out_path."""
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path

        out_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"{self.base_url}/enhance/"
        mime = _audio_mime_type(audio_path)
        want_mp3 = out_path.suffix.lower() == ".mp3"
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                with audio_path.open("rb") as fh:
                    resp = self._session.post(
                        url,
                        files={"file": (audio_path.name, fh, mime)},
                        timeout=self.timeout_sec,
                    )
                if resp.status_code == 200:
                    content = resp.content
                    if not content:
                        raise RuntimeError(f"Audio enhancement returned empty body for {audio_path.name}")
                    content_type = (resp.headers.get("content-type") or "").lower()
                    if content_type and not any(
                        token in content_type for token in ("audio/", "application/octet-stream")
                    ):
                        raise RuntimeError(
                            f"Audio enhancement returned unexpected content-type {content_type!r} "
                            f"for {audio_path.name}"
                        )
                    tmp_wav = out_path.with_suffix(".tmp.wav")
                    tmp_wav.write_bytes(content)
                    if want_mp3:
                        try:
                            _transcode_wav_to_mp3(
                                tmp_wav,
                                out_path,
                                sample_rate=self.sample_rate,
                                bitrate=self.bitrate,
                            )
                        finally:
                            if tmp_wav.exists():
                                tmp_wav.unlink()
                    else:
                        tmp_wav.replace(out_path)
                    return out_path

                hint = _proxy_hint(self.base_url, resp.status_code, resp.content)
                snippet = resp.text[:300].strip() if resp.text else ""
                detail = f": {snippet}" if snippet else ""
                err = RuntimeError(
                    f"Audio enhancement failed ({resp.status_code}) for {audio_path.name}{detail}{hint}"
                )
                last_error = err
                if resp.status_code not in _RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                    raise err
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Audio enhancement request failed for {audio_path.name}: {exc}"
                    ) from exc
            except RuntimeError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise

            time.sleep(min(30.0, (2.0**attempt) + random.uniform(0.2, 1.0)))

        raise RuntimeError(f"Audio enhancement failed for {audio_path.name}: {last_error}")


class QudsTranscriber:
    """Transcribes audio chunks via POST /api/v1/asr using hojreh/Quds-v4-onnx only."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_BASE_URL,
        model: str = QUDS_MODEL_ID,
        language: str = "fa",
        timeout_sec: float = 300.0,
        max_retries: int = 5,
        stream: bool = True,
        session: Any | None = None,
    ) -> None:
        if model != QUDS_MODEL_ID:
            raise ValueError(
                f"Only model {QUDS_MODEL_ID!r} is allowed for the Quds ASR backend, got {model!r}."
            )
        self.base_url = base_url.rstrip("/")
        self.model = QUDS_MODEL_ID
        self.language = normalize_api_language(language)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.stream = stream
        self._session = session or requests.Session()

    def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript:
        """Transcribe one audio chunk and return its ChunkTranscript."""
        transcript, _ = self.transcribe_chunk_with_model(audio_path)
        return transcript

    def transcribe_chunk_with_model(self, audio_path: Path) -> tuple[ChunkTranscript, str]:
        """Upload one audio chunk to /api/v1/asr using hojreh/Quds-v4-onnx."""
        url = f"{self.base_url}/api/v1/asr"
        mime = _audio_mime_type(audio_path)
        form_data = {
            "model": QUDS_MODEL_ID,
            "language": self.language,
            "stream": "true" if self.stream else "false",
            "last_segment": "false",
        }
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                with audio_path.open("rb") as fh:
                    resp = self._session.post(
                        url,
                        files={"file": (audio_path.name, fh, mime)},
                        data=form_data,
                        timeout=self.timeout_sec,
                    )
                if resp.status_code == 200:
                    content_type = (resp.headers.get("content-type") or "").lower()
                    if self.stream and ("text/event-stream" in content_type or resp.text.lstrip().startswith("data:")):
                        return _parse_quds_sse(resp.text), self.model
                    try:
                        payload = resp.json()
                    except ValueError as exc:
                        raise RuntimeError(
                            f"Invalid JSON from Quds ASR for {audio_path.name}: {resp.text[:300]}"
                        ) from exc
                    if not isinstance(payload, dict):
                        raise RuntimeError(f"Unexpected JSON payload from Quds ASR: {payload!r}")
                    return _parse_quds_response(payload), self.model

                hint = _proxy_hint(self.base_url, resp.status_code, resp.content)
                snippet = resp.text[:300].strip() if resp.text else ""
                detail = f": {snippet}" if snippet else ""
                err = RuntimeError(
                    f"Quds ASR failed ({resp.status_code}) for {audio_path.name}{detail}{hint}"
                )
                last_error = err
                if resp.status_code not in _RETRYABLE_STATUS_CODES or attempt >= self.max_retries:
                    raise err
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Quds ASR request failed for {audio_path.name}: {exc}"
                    ) from exc

            time.sleep(min(30.0, (2.0**attempt) + random.uniform(0.2, 1.0)))

        raise RuntimeError(f"Quds ASR failed for {audio_path.name}: {last_error}")
