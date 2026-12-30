"""Resumable batch transcription pipeline orchestration."""

from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from transcriber.asr_api_client import AudioEnhancer, QudsTranscriber
from transcriber.audio import (
    ChunkSpec,
    detect_silences,
    ensure_ffmpeg_installed,
    extract_chunk,
    plan_chunks,
    probe_duration,
)
from transcriber.config import (
    QUDS_MODEL_ID,
    SUPPORTED_ASR_BACKENDS,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_FORMATS,
    SUPPORTED_STEPS,
    PipelineConfig,
)
from transcriber.formatter import (
    MergedSegment,
    TranscriptSummary,
    format_timestamp,
    load_transcript_json,
    merge_chunk_results,
    parse_timestamp_seconds,
    write_docx_transcript,
    write_index_markdown,
    write_json_transcript,
    write_markdown_transcript,
    write_srt_transcript,
    write_text_transcript,
)
from transcriber.gemini_client import ChunkTranscript, GeminiTranscriber, TranscriptSegment


class ChunkTranscriber(Protocol):
    """Protocol for transcribing one audio chunk (allows testing with mocks)."""

    model: str

    def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript: ...


class ChunkEnhancer(Protocol):
    """Protocol for enhancing one extracted audio chunk before ASR."""

    def enhance_chunk(self, audio_path: Path, out_path: Path) -> Path: ...


def discover_media_files(voices_dir: Path, file_filter: str | None = None) -> list[Path]:
    """Return sorted media files under voices_dir, optionally filtered by substring."""
    if not voices_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {voices_dir}. "
            "Pass --input <dir> or place audio/video files in ./voices."
        )

    files = [
        p
        for p in voices_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort(key=lambda p: p.relative_to(voices_dir).as_posix())

    if file_filter:
        needle = file_filter.replace("\\", "/").lower()
        files = [
            p for p in files if needle in p.relative_to(voices_dir).as_posix().lower()
        ]
    return files


def _validate_formats(formats: tuple[str, ...]) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(fmt.strip().lower() for fmt in formats if fmt.strip()))
    if not normalized:
        raise ValueError("At least one output format must be specified (e.g. md,json).")
    invalid = [fmt for fmt in normalized if fmt not in SUPPORTED_FORMATS]
    if invalid:
        raise ValueError(
            f"Unsupported format(s): {', '.join(invalid)}. "
            f"Choose from: {', '.join(sorted(SUPPORTED_FORMATS))}."
        )
    return normalized


def _validate_asr_backend(backend: str) -> str:
    normalized = (backend or "").strip().lower()
    if normalized not in SUPPORTED_ASR_BACKENDS:
        raise ValueError(
            f"Unsupported ASR backend: {backend!r}. "
            f"Choose from: {', '.join(sorted(SUPPORTED_ASR_BACKENDS))}."
        )
    return normalized


def _validate_step(step: str) -> str:
    normalized = (step or "all").strip().lower()
    if normalized not in SUPPORTED_STEPS:
        raise ValueError(
            f"Unsupported pipeline step: {step!r}. "
            f"Choose from: {', '.join(sorted(SUPPORTED_STEPS))}."
        )
    return normalized


def _manifest_path(file_cache: Path) -> Path:
    return file_cache / "manifest.json"


def _write_manifest(
    file_cache: Path,
    rel_path: Path,
    duration: float,
    chunk_minutes: float,
    enhanced: bool,
    entries: list[dict],
) -> Path:
    file_cache.mkdir(parents=True, exist_ok=True)
    ordered = sorted(entries, key=lambda item: int(item["index"]))
    payload = {
        "source_file": rel_path.as_posix(),
        "duration_seconds": round(duration, 3),
        "chunk_minutes": chunk_minutes,
        "enhanced": enhanced,
        "chunks": ordered,
    }
    out = _manifest_path(file_cache)
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    return out


def _load_manifest(
    file_cache: Path,
) -> tuple[float, float, bool, list[tuple[ChunkSpec, Path, bool]]] | None:
    path = _manifest_path(file_cache)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        duration = float(raw["duration_seconds"])
        chunk_minutes = float(raw.get("chunk_minutes", 0.0))
        manifest_enhanced = bool(raw.get("enhanced", False))
        raw_chunks = raw["chunks"]
        if not isinstance(raw_chunks, list) or not raw_chunks:
            return None
        loaded: list[tuple[ChunkSpec, Path, bool]] = []
        for item in raw_chunks:
            spec = ChunkSpec(
                index=int(item["index"]),
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                overlap_with_prev=float(item.get("overlap_with_prev", 0.0)),
            )
            audio_path = file_cache / str(item["audio"])
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                return None
            loaded.append((spec, audio_path, bool(item.get("enhanced", manifest_enhanced))))
        loaded.sort(key=lambda item: item[0].index)
        return duration, chunk_minutes, manifest_enhanced, loaded
    except Exception:
        return None


def _file_cache_dir(cache_dir: Path, rel_path: Path) -> Path:
    digest = hashlib.sha1(rel_path.as_posix().encode("utf-8")).hexdigest()[:12]
    return cache_dir / digest


def _load_cached_chunk(
    checkpoint_path: Path,
    spec: ChunkSpec,
    model: str,
    allow_any_model: bool = True,
    enhanced: bool = False,
) -> tuple[ChunkTranscript, str] | None:
    if not checkpoint_path.exists():
        return None
    try:
        raw = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        cached_model = str(raw.get("model") or "")
        cached_enhanced = bool(raw.get("enhanced", False))
        if (
            (allow_any_model or cached_model == model)
            and cached_enhanced == enhanced
            and raw.get("start_sec") == spec.start_sec
            and raw.get("end_sec") == spec.end_sec
        ):
            return ChunkTranscript.model_validate(raw["transcript"]), cached_model or model
    except Exception:
        return None
    return None


def _save_cached_chunk(
    checkpoint_path: Path,
    spec: ChunkSpec,
    model: str,
    transcript: ChunkTranscript,
    enhanced: bool = False,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "enhanced": enhanced,
        "start_sec": spec.start_sec,
        "end_sec": spec.end_sec,
        "overlap_with_prev": spec.overlap_with_prev,
        "transcript": transcript.model_dump(),
    }
    tmp = checkpoint_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(checkpoint_path)


def _format_paths(output_dir: Path, rel_path: Path, formats: tuple[str, ...]) -> dict[str, Path]:
    base = output_dir / rel_path
    return {fmt: base.with_suffix(f".{fmt}") for fmt in formats}


def _build_summary(
    rel_path: Path,
    duration_seconds: float,
    segment_count: int,
    out_paths: dict[str, Path],
    output_dir: Path,
) -> TranscriptSummary:
    def _rel(fmt: str) -> str | None:
        return out_paths[fmt].relative_to(output_dir).as_posix() if fmt in out_paths else None

    return TranscriptSummary(
        source_rel_path=rel_path.as_posix(),
        duration_seconds=duration_seconds,
        segment_count=segment_count,
        json_rel_path=_rel("json"),
        md_rel_path=_rel("md"),
        txt_rel_path=_rel("txt"),
        srt_rel_path=_rel("srt"),
        docx_rel_path=_rel("docx"),
    )


def _write_transcript_outputs(
    out_paths: dict[str, Path],
    source_rel_path: str,
    duration_seconds: float,
    model: str,
    segments: list[MergedSegment],
    language: str,
    only_missing: bool = False,
) -> list[Path]:
    written: list[Path] = []
    for fmt, out_path in out_paths.items():
        if only_missing and out_path.exists() and out_path.stat().st_size > 0:
            continue
        if fmt == "json":
            write_json_transcript(
                out_path=out_path,
                source_rel_path=source_rel_path,
                duration_seconds=duration_seconds,
                model=model,
                segments=segments,
                language=language,
            )
        elif fmt == "md":
            write_markdown_transcript(
                out_path=out_path,
                source_rel_path=source_rel_path,
                duration_seconds=duration_seconds,
                model=model,
                segments=segments,
                language=language,
            )
        elif fmt == "txt":
            write_text_transcript(out_path=out_path, segments=segments)
        elif fmt == "srt":
            write_srt_transcript(out_path=out_path, segments=segments)
        elif fmt == "docx":
            write_docx_transcript(
                out_path=out_path,
                source_rel_path=source_rel_path,
                duration_seconds=duration_seconds,
                model=model,
                segments=segments,
                language=language,
            )
        written.append(out_path)
    return written


def _read_existing_summary(
    src_path: Path,
    rel_path: Path,
    out_paths: dict[str, Path],
    output_dir: Path,
) -> TranscriptSummary | None:
    if not all(p.exists() and p.stat().st_size > 0 for p in out_paths.values()):
        return None

    duration_seconds = 0.0
    segment_count = 0
    json_path = out_paths.get("json") or (output_dir / rel_path).with_suffix(".json")
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            duration_seconds = float(data["duration_seconds"])
            segment_count = int(data["segment_count"])
        except Exception:
            return None
    else:
        duration_seconds = probe_duration(src_path)

    return _build_summary(
        rel_path=rel_path,
        duration_seconds=duration_seconds,
        segment_count=segment_count,
        out_paths=out_paths,
        output_dir=output_dir,
    )


def _max_segment_end(transcript: ChunkTranscript, max_seconds: float) -> float:
    latest = 0.0
    for seg in transcript.segments:
        try:
            end_val = parse_timestamp_seconds(seg.end_time, max_seconds=max_seconds)
        except ValueError:
            continue
        if end_val > latest:
            latest = end_val
    return latest


def _call_transcriber(
    transcriber: ChunkTranscriber,
    audio_path: Path,
) -> tuple[ChunkTranscript, str]:
    fn = getattr(transcriber, "transcribe_chunk_with_model", None)
    if callable(fn):
        return fn(audio_path)
    return transcriber.transcribe_chunk(audio_path), transcriber.model


def _fill_chunk_tail(
    source_path: Path,
    spec: ChunkSpec,
    file_cache: Path,
    config: PipelineConfig,
    transcriber: ChunkTranscriber,
    transcript: ChunkTranscript,
    enhancer: ChunkEnhancer | None = None,
    tail_threshold_sec: float = 45.0,
) -> ChunkTranscript:
    """If a chunk ended well before its duration, transcribe the remaining tail slice."""
    chunk_dur = spec.duration_sec
    if chunk_dur <= 90.0 or not transcript.segments:
        return transcript

    last_end = _max_segment_end(transcript, max_seconds=chunk_dur)
    if last_end <= 0.0 or chunk_dur - last_end <= tail_threshold_sec:
        return transcript

    tail_overlap = 5.0
    rel_tail_start = max(0.0, last_end - tail_overlap)
    tail_spec = ChunkSpec(
        index=spec.index,
        start_sec=round(spec.start_sec + rel_tail_start, 3),
        end_sec=spec.end_sec,
        overlap_with_prev=0.0,
    )
    if tail_spec.duration_sec <= 10.0:
        return transcript

    tail_audio = file_cache / (
        f"chunk_{spec.index:04d}_{int(round(spec.start_sec))}_{int(round(spec.end_sec))}_tail.mp3"
    )
    extract_chunk(
        source=source_path,
        spec=tail_spec,
        out_path=tail_audio,
        sample_rate=config.sample_rate,
        bitrate=config.audio_bitrate,
    )
    if enhancer is not None:
        tail_asr_audio = enhancer.enhance_chunk(
            tail_audio,
            tail_audio.with_name(f"{tail_audio.stem}_enhanced.mp3"),
        )
    else:
        tail_asr_audio = tail_audio
    tail_transcript, _ = _call_transcriber(transcriber, tail_asr_audio)
    if not tail_transcript.segments:
        return transcript

    combined: list[TranscriptSegment] = list(transcript.segments)
    for seg in tail_transcript.segments:
        text = seg.text.strip()
        if not text:
            continue
        try:
            rel_s = parse_timestamp_seconds(seg.start_time, max_seconds=tail_spec.duration_sec)
            rel_e = parse_timestamp_seconds(seg.end_time, max_seconds=tail_spec.duration_sec)
        except ValueError:
            continue
        if rel_e < rel_s:
            rel_e = rel_s
        chunk_s = rel_tail_start + rel_s
        chunk_e = rel_tail_start + rel_e
        if (chunk_s + chunk_e) * 0.5 <= last_end:
            continue
        combined.append(
            TranscriptSegment(
                start_time=format_timestamp(chunk_s),
                end_time=format_timestamp(chunk_e),
                speaker=seg.speaker,
                text=text,
            )
        )
    return ChunkTranscript(segments=combined)


def _prepare_chunk(
    source_path: Path,
    spec: ChunkSpec,
    file_cache: Path,
    config: PipelineConfig,
    enhancer: ChunkEnhancer | None = None,
) -> dict:
    stem = f"chunk_{spec.index:04d}_{int(round(spec.start_sec))}_{int(round(spec.end_sec))}"
    raw_audio = file_cache / f"{stem}.mp3"
    enhanced_audio = file_cache / f"{stem}_enhanced.mp3"
    if config.force:
        if raw_audio.exists():
            raw_audio.unlink()
        if enhanced_audio.exists():
            enhanced_audio.unlink()
    extract_chunk(
        source=source_path,
        spec=spec,
        out_path=raw_audio,
        sample_rate=config.sample_rate,
        bitrate=config.audio_bitrate,
    )
    if enhancer is not None:
        asr_audio = enhancer.enhance_chunk(raw_audio, enhanced_audio)
        is_enhanced = True
    else:
        asr_audio = raw_audio
        is_enhanced = False
    return {
        "index": spec.index,
        "start_sec": spec.start_sec,
        "end_sec": spec.end_sec,
        "overlap_with_prev": spec.overlap_with_prev,
        "raw_audio": raw_audio.name,
        "audio": asr_audio.name,
        "enhanced": is_enhanced,
    }


def _transcribe_prepared_chunk(
    source_path: Path,
    spec: ChunkSpec,
    asr_audio: Path,
    is_enhanced: bool,
    file_cache: Path,
    config: PipelineConfig,
    transcriber: ChunkTranscriber,
) -> tuple[ChunkSpec, ChunkTranscript, str]:
    stem = f"chunk_{spec.index:04d}_{int(round(spec.start_sec))}_{int(round(spec.end_sec))}"
    checkpoint_path = file_cache / f"{stem}.json"
    allow_any_model = config.auto_model_fallback and config.asr_backend == "gemini"
    if not config.force:
        cached = _load_cached_chunk(
            checkpoint_path,
            spec,
            transcriber.model,
            allow_any_model=allow_any_model,
            enhanced=is_enhanced,
        )
        if cached is not None:
            return spec, cached[0], cached[1]

    transcript, used_model = _call_transcriber(transcriber, asr_audio)
    transcript = _fill_chunk_tail(
        source_path=source_path,
        spec=spec,
        file_cache=file_cache,
        config=config,
        transcriber=transcriber,
        transcript=transcript,
        enhancer=None,
    )
    _save_cached_chunk(checkpoint_path, spec, used_model, transcript, enhanced=is_enhanced)
    return spec, transcript, used_model


def _process_chunk(
    source_path: Path,
    spec: ChunkSpec,
    file_cache: Path,
    config: PipelineConfig,
    transcriber: ChunkTranscriber,
    enhancer: ChunkEnhancer | None = None,
) -> tuple[ChunkSpec, ChunkTranscript, str]:
    stem = f"chunk_{spec.index:04d}_{int(round(spec.start_sec))}_{int(round(spec.end_sec))}"
    checkpoint_path = file_cache / f"{stem}.json"
    is_enhanced = enhancer is not None
    allow_any_model = config.auto_model_fallback and config.asr_backend == "gemini"
    if not config.force:
        cached = _load_cached_chunk(
            checkpoint_path,
            spec,
            transcriber.model,
            allow_any_model=allow_any_model,
            enhanced=is_enhanced,
        )
        if cached is not None:
            return spec, cached[0], cached[1]

    chunk_audio = file_cache / f"{stem}.mp3"
    extract_chunk(
        source=source_path,
        spec=spec,
        out_path=chunk_audio,
        sample_rate=config.sample_rate,
        bitrate=config.audio_bitrate,
    )
    if enhancer is not None:
        asr_audio = enhancer.enhance_chunk(chunk_audio, file_cache / f"{stem}_enhanced.mp3")
    else:
        asr_audio = chunk_audio
    transcript, used_model = _call_transcriber(transcriber, asr_audio)
    transcript = _fill_chunk_tail(
        source_path=source_path,
        spec=spec,
        file_cache=file_cache,
        config=config,
        transcriber=transcriber,
        transcript=transcript,
        enhancer=enhancer,
    )
    _save_cached_chunk(checkpoint_path, spec, used_model, transcript, enhanced=is_enhanced)
    return spec, transcript, used_model


def run_pipeline(
    config: PipelineConfig,
    transcriber: ChunkTranscriber | None = None,
    enhancer: ChunkEnhancer | None = None,
    console: Console | None = None,
) -> list[TranscriptSummary]:
    """Discover all media files in voices_dir and prepare, transcribe, or dry-run them."""
    con = console or Console()
    step = _validate_step(config.step)
    formats = _validate_formats(config.formats) if step != "prepare" else config.formats
    asr_backend = _validate_asr_backend(config.asr_backend)

    files = discover_media_files(config.voices_dir, config.file_filter)
    if not files:
        con.print(f"[yellow]No matching media files found in {config.voices_dir}.[/yellow]")
        return []

    ffmpeg_checked = transcriber is not None

    def _ensure_ffmpeg_once() -> None:
        nonlocal ffmpeg_checked
        if not ffmpeg_checked:
            ensure_ffmpeg_installed()
            ffmpeg_checked = True

    if config.dry_run:
        _ensure_ffmpeg_once()
        return _run_dry_plan(files, config, con)

    client: ChunkTranscriber | None = transcriber
    active_enhancer: ChunkEnhancer | None = enhancer
    if step == "transcribe":
        active_enhancer = None
    elif step == "prepare":
        if active_enhancer is None and config.enhance_audio:
            active_enhancer = AudioEnhancer(
                base_url=config.resolved_enhancer_base_url,
                timeout_sec=config.resolved_enhancer_timeout_sec,
                max_retries=config.resolved_enhancer_max_retries,
                sample_rate=config.sample_rate,
                bitrate=config.audio_bitrate,
            )
    elif active_enhancer is None and config.enhance_audio and transcriber is None:
        active_enhancer = AudioEnhancer(
            base_url=config.resolved_enhancer_base_url,
            timeout_sec=config.resolved_enhancer_timeout_sec,
            max_retries=config.resolved_enhancer_max_retries,
            sample_rate=config.sample_rate,
            bitrate=config.audio_bitrate,
        )

    def _get_client() -> ChunkTranscriber:
        nonlocal client
        if client is None:
            if asr_backend == "quds":
                selected_model = (
                    QUDS_MODEL_ID if config.model == "gemini-3.5-flash" else config.model
                )
                client = QudsTranscriber(
                    base_url=config.api_base_url,
                    model=selected_model,
                    language=config.language,
                    timeout_sec=config.api_timeout_sec,
                    max_retries=config.max_retries,
                )
            else:
                client = GeminiTranscriber(
                    model=config.model,
                    fallback_models=config.fallback_models,
                    auto_model_fallback=config.auto_model_fallback,
                    discover_models=config.discover_models,
                    language=config.language,
                    extra_instructions=config.extra_instructions,
                    max_retries=config.max_retries,
                    on_model_switch=lambda old_m, new_m, reason: con.print(
                        f"[yellow]Switching model:[/yellow] {old_m} -> {new_m} ({reason})"
                    ),
                )
        return client

    summaries: list[TranscriptSummary] = []

    for file_idx, src_path in enumerate(files, start=1):
        rel_path = src_path.relative_to(config.voices_dir)
        file_cache = _file_cache_dir(config.cache_dir, rel_path)

        if step == "prepare":
            want_enhanced = active_enhancer is not None
            if not config.force:
                existing_manifest = _load_manifest(file_cache)
                if (
                    existing_manifest is not None
                    and existing_manifest[2] == want_enhanced
                    and abs(existing_manifest[1] - config.chunk_minutes) < 1e-6
                ):
                    dur, _, _, items = existing_manifest
                    con.print(
                        f"[cyan][{file_idx}/{len(files)}] Skipping prepared:[/cyan] "
                        f"{rel_path.as_posix()} ({len(items)} chunks)"
                    )
                    summaries.append(
                        TranscriptSummary(
                            source_rel_path=rel_path.as_posix(),
                            duration_seconds=dur,
                            segment_count=len(items),
                        )
                    )
                    continue

            _ensure_ffmpeg_once()
            con.print(
                f"[bold][{file_idx}/{len(files)}] Preparing chunks:[/bold] {rel_path.as_posix()}"
            )
            duration = probe_duration(src_path)
            silences = detect_silences(
                src_path,
                noise_db=config.silence_noise_db,
                min_duration=config.silence_min_duration_sec,
            )
            specs = plan_chunks(
                duration=duration,
                silences=silences,
                target_sec=config.target_chunk_sec,
                window_sec=config.effective_window_sec,
                overlap_sec=config.effective_overlap_sec,
            )
            entries: list[dict] = []
            task_label = "Enhancing" if want_enhanced else "Chunking"
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=con,
            ) as progress:
                task_id = progress.add_task(
                    f"{task_label} {rel_path.name}",
                    total=len(specs),
                )
                workers = max(1, min(config.concurrency, len(specs)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(
                            _prepare_chunk,
                            src_path,
                            spec,
                            file_cache,
                            config,
                            active_enhancer,
                        ): spec
                        for spec in specs
                    }
                    for fut in as_completed(futures):
                        entries.append(fut.result())
                        progress.advance(task_id)

            manifest = _write_manifest(
                file_cache=file_cache,
                rel_path=rel_path,
                duration=duration,
                chunk_minutes=config.chunk_minutes,
                enhanced=want_enhanced,
                entries=entries,
            )
            summaries.append(
                TranscriptSummary(
                    source_rel_path=rel_path.as_posix(),
                    duration_seconds=duration,
                    segment_count=len(entries),
                )
            )
            mode_label = "enhanced" if want_enhanced else "raw"
            con.print(
                f"[green]Prepared:[/green] {rel_path.as_posix()} "
                f"({len(entries)} {mode_label} chunks -> {manifest.as_posix()})"
            )
            continue

        out_paths = _format_paths(config.output_dir, rel_path, formats)

        if not config.force:
            existing = _read_existing_summary(src_path, rel_path, out_paths, config.output_dir)
            if existing is not None:
                con.print(
                    f"[cyan][{file_idx}/{len(files)}] Skipping existing:[/cyan] {rel_path.as_posix()}"
                )
                summaries.append(existing)
                continue

            existing_json_path = (config.output_dir / rel_path).with_suffix(".json")
            existing_data = load_transcript_json(
                existing_json_path,
                default_source_rel_path=rel_path.as_posix(),
            )
            if existing_data is not None:
                written = _write_transcript_outputs(
                    out_paths=out_paths,
                    source_rel_path=existing_data.source_rel_path,
                    duration_seconds=existing_data.duration_seconds,
                    model=existing_data.model,
                    segments=existing_data.segments,
                    language=existing_data.language,
                    only_missing=True,
                )
                summaries.append(
                    _build_summary(
                        rel_path=rel_path,
                        duration_seconds=existing_data.duration_seconds,
                        segment_count=len(existing_data.segments),
                        out_paths=out_paths,
                        output_dir=config.output_dir,
                    )
                )
                written_list = ", ".join(p.as_posix() for p in written)
                con.print(
                    f"[cyan][{file_idx}/{len(files)}] Exported from existing JSON:[/cyan] {written_list}"
                )
                continue

        _ensure_ffmpeg_once()
        active_client = _get_client()

        chunk_results: list[tuple[ChunkSpec, ChunkTranscript]] = []
        used_models: list[str] = []

        if step == "transcribe":
            loaded = _load_manifest(file_cache)
            if loaded is None:
                raise FileNotFoundError(
                    f"No prepared chunks found for '{rel_path.as_posix()}' in {file_cache}. "
                    "Run 'python main.py prepare' first (or run without a subcommand for the full pipeline)."
                )
            duration, _, _, prepared_items = loaded
            con.print(
                f"[bold][{file_idx}/{len(files)}] Transcribing prepared chunks:[/bold] "
                f"{rel_path.as_posix()} ({len(prepared_items)} chunks)"
            )
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=con,
            ) as progress:
                task_id = progress.add_task(
                    f"Transcribing {rel_path.name}",
                    total=len(prepared_items),
                )
                workers = max(1, min(config.concurrency, len(prepared_items)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(
                            _transcribe_prepared_chunk,
                            src_path,
                            spec,
                            audio_path,
                            is_enhanced,
                            file_cache,
                            config,
                            active_client,
                        ): spec
                        for spec, audio_path, is_enhanced in prepared_items
                    }
                    for fut in as_completed(futures):
                        spec, transcript, used_model = fut.result()
                        chunk_results.append((spec, transcript))
                        if used_model not in used_models:
                            used_models.append(used_model)
                        progress.advance(task_id)
        else:
            con.print(
                f"[bold][{file_idx}/{len(files)}] Planning chunks:[/bold] {rel_path.as_posix()}"
            )
            duration = probe_duration(src_path)
            silences = detect_silences(
                src_path,
                noise_db=config.silence_noise_db,
                min_duration=config.silence_min_duration_sec,
            )
            specs = plan_chunks(
                duration=duration,
                silences=silences,
                target_sec=config.target_chunk_sec,
                window_sec=config.effective_window_sec,
                overlap_sec=config.effective_overlap_sec,
            )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
                console=con,
            ) as progress:
                task_id = progress.add_task(
                    f"Transcribing {rel_path.name}",
                    total=len(specs),
                )
                workers = max(1, min(config.concurrency, len(specs)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(
                            _process_chunk,
                            src_path,
                            spec,
                            file_cache,
                            config,
                            active_client,
                            active_enhancer,
                        ): spec
                        for spec in specs
                    }
                    for fut in as_completed(futures):
                        spec, transcript, used_model = fut.result()
                        chunk_results.append((spec, transcript))
                        if used_model not in used_models:
                            used_models.append(used_model)
                        progress.advance(task_id)

        model_label = ", ".join(used_models) if used_models else active_client.model
        merged = merge_chunk_results(chunk_results)

        _write_transcript_outputs(
            out_paths=out_paths,
            source_rel_path=rel_path.as_posix(),
            duration_seconds=duration,
            model=model_label,
            segments=merged,
            language=config.language,
        )

        if step == "all" and not config.keep_cache and file_cache.exists():
            shutil.rmtree(file_cache, ignore_errors=True)

        summaries.append(
            _build_summary(
                rel_path=rel_path,
                duration_seconds=duration,
                segment_count=len(merged),
                out_paths=out_paths,
                output_dir=config.output_dir,
            )
        )
        written_list = ", ".join(p.as_posix() for p in out_paths.values())
        con.print(f"[green]Completed:[/green] {written_list} ({len(merged)} segments)")

    if step != "prepare" and config.file_filter is None:
        default_index_model = QUDS_MODEL_ID if asr_backend == "quds" else config.model
        index_model = client.model if client is not None else default_index_model
        write_index_markdown(config.output_dir / "index.md", summaries, model=index_model)
    return summaries


def _run_dry_plan(
    files: list[Path],
    config: PipelineConfig,
    console: Console,
) -> list[TranscriptSummary]:
    table = Table(title="Dry-Run Transcription Plan")
    table.add_column("File", overflow="fold")
    table.add_column("Duration", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("Overlap Cuts", justify="right")
    table.add_column("Est. Audio Tokens", justify="right")

    total_duration = 0.0
    total_chunks = 0
    summaries: list[TranscriptSummary] = []

    for src_path in files:
        rel_path = src_path.relative_to(config.voices_dir)
        duration = probe_duration(src_path)
        silences = detect_silences(
            src_path,
            noise_db=config.silence_noise_db,
            min_duration=config.silence_min_duration_sec,
        )
        specs = plan_chunks(
            duration=duration,
            silences=silences,
            target_sec=config.target_chunk_sec,
            window_sec=config.effective_window_sec,
            overlap_sec=config.effective_overlap_sec,
        )
        overlap_cuts = sum(1 for s in specs if s.overlap_with_prev > 0)
        est_tokens = int(duration * 25)
        total_duration += duration
        total_chunks += len(specs)

        table.add_row(
            rel_path.as_posix(),
            format_timestamp(duration),
            str(len(specs)),
            str(overlap_cuts),
            f"{est_tokens:,}",
        )
        summaries.append(
            TranscriptSummary(
                source_rel_path=rel_path.as_posix(),
                duration_seconds=duration,
                segment_count=len(specs),
                json_rel_path=rel_path.with_suffix(".json").as_posix(),
                md_rel_path=rel_path.with_suffix(".md").as_posix(),
            )
        )

    console.print(table)
    console.print(
        f"[bold]Total:[/bold] {len(files)} files, "
        f"{format_timestamp(total_duration)} ({total_duration / 60.0:.1f} min), "
        f"{total_chunks} chunks, ~{int(total_duration * 25):,} input audio tokens."
    )
    return summaries
