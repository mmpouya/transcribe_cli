"""Audio inspection, silence detection, and ffmpeg chunking utilities."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")


def ensure_ffmpeg_installed() -> None:
    """Verify ffmpeg and ffprobe are available on PATH with actionable guidance."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Required tool(s) not found on PATH: {joined}. "
            "Install FFmpeg first (e.g. `winget install Gyan.FFmpeg` on Windows, "
            "`brew install ffmpeg` on macOS, or `sudo apt install ffmpeg` on Linux)."
        )


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """Describes one time-bounded chunk extracted from a source media file."""

    index: int
    start_sec: float
    end_sec: float
    overlap_with_prev: float = 0.0

    @property
    def duration_sec(self) -> float:
        """Length of the chunk in seconds."""
        return max(0.0, self.end_sec - self.start_sec)


def probe_duration(path: Path) -> float:
    """Return media duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    raw = proc.stdout.strip()
    try:
        duration = float(raw)
    except ValueError as exc:
        raise RuntimeError(f"Invalid duration from ffprobe for {path}: {raw!r}") from exc
    if duration <= 0:
        raise RuntimeError(f"Non-positive duration for {path}: {duration}")
    return duration


def detect_silences(
    path: Path,
    noise_db: float = -35.0,
    min_duration: float = 0.6,
) -> list[tuple[float, float]]:
    """Detect silence intervals (start_sec, end_sec) via ffmpeg silencedetect."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-vn",
        "-i",
        str(path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_duration}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg silencedetect failed for {path}: {proc.stderr.strip()}")

    silences: list[tuple[float, float]] = []
    pending_start: float | None = None
    for line in proc.stderr.splitlines():
        if m_start := _SILENCE_START_RE.search(line):
            pending_start = float(m_start.group(1))
        elif (m_end := _SILENCE_END_RE.search(line)) and pending_start is not None:
            end = float(m_end.group(1))
            if end > pending_start:
                silences.append((pending_start, end))
            pending_start = None
    return silences


def plan_chunks(
    duration: float,
    silences: list[tuple[float, float]],
    target_sec: float = 900.0,
    window_sec: float = 45.0,
    overlap_sec: float = 15.0,
) -> list[ChunkSpec]:
    """Plan ~target_sec chunks, preferring silence midpoints to avoid mid-word cuts."""
    if duration <= 0:
        raise ValueError(f"Duration must be positive, got {duration}")
    if target_sec <= 0:
        raise ValueError(f"target_sec must be positive, got {target_sec}")
    if overlap_sec < 0 or overlap_sec >= target_sec:
        raise ValueError(f"overlap_sec must be in [0, target_sec), got {overlap_sec}")

    if duration <= target_sec + window_sec:
        return [ChunkSpec(index=0, start_sec=0.0, end_sec=duration, overlap_with_prev=0.0)]

    chunks: list[ChunkSpec] = []
    cursor = 0.0
    next_overlap = 0.0
    idx = 0

    while cursor < duration:
        if duration - cursor <= target_sec + window_sec:
            chunks.append(
                ChunkSpec(
                    index=idx,
                    start_sec=round(cursor, 3),
                    end_sec=round(duration, 3),
                    overlap_with_prev=round(next_overlap, 3),
                )
            )
            break

        ideal_cut = cursor + target_sec
        win_low = max(cursor + 1.0, ideal_cut - window_sec)
        win_high = min(duration - 1.0, ideal_cut + window_sec)

        best_mid: float | None = None
        best_dist = float("inf")
        for s_start, s_end in silences:
            mid = (s_start + s_end) / 2.0
            if win_low <= mid <= win_high:
                dist = abs(mid - ideal_cut)
                if dist < best_dist:
                    best_dist = dist
                    best_mid = mid

        if best_mid is not None:
            end_sec = best_mid
            upcoming_cursor = best_mid
            upcoming_overlap = 0.0
        else:
            end_sec = ideal_cut
            upcoming_cursor = ideal_cut - overlap_sec
            upcoming_overlap = overlap_sec

        if upcoming_cursor <= cursor:
            raise ValueError(f"Chunk planner failed to advance past {cursor}")

        chunks.append(
            ChunkSpec(
                index=idx,
                start_sec=round(cursor, 3),
                end_sec=round(end_sec, 3),
                overlap_with_prev=round(next_overlap, 3),
            )
        )
        cursor = upcoming_cursor
        next_overlap = upcoming_overlap
        idx += 1

    return chunks


def extract_chunk(
    source: Path,
    spec: ChunkSpec,
    out_path: Path,
    sample_rate: int = 16000,
    bitrate: str = "64k",
) -> Path:
    """Extract and transcode one 16kHz mono MP3 chunk via ffmpeg, reusing valid cache."""
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp3")
    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{spec.start_sec:.3f}",
        "-i",
        str(source),
        "-t",
        f"{spec.duration_sec:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-reset_timestamps",
        "1",
        str(tmp_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"ffmpeg chunk extraction failed for {source} chunk {spec.index}: {proc.stderr.strip()}"
        )

    tmp_path.replace(out_path)
    return out_path
