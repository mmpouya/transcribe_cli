"""CLI entrypoint for the batch audio transcription pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from rich.console import Console
from rich.prompt import Confirm
from rich.table import Table

from transcriber.config import (
    DEFAULT_API_BASE_URL,
    DEFAULT_FALLBACK_MODELS,
    QUDS_MODEL_ID,
    PipelineConfig,
    load_enhancer_config_from_env,
)
from transcriber.gemini_client import list_audio_capable_models
from transcriber.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="gemini-transcribe",
        description=(
            "Transcribe long audio and video files with silence-aware chunking, optional "
            "audio enhancement (/enhance/), tail recovery, and checkpoint resume.\n"
            "Commands:\n"
            "  prepare     Chunk and enhance audio only (writes manifest.json in cache)\n"
            "  transcribe  Transcribe already-prepared chunks only (skips enhancement)\n"
            "  run         Run both steps together (default when omitted)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("prepare", "transcribe", "run"),
        default="run",
        help="Pipeline command: 'prepare' (chunk + enhance), 'transcribe' (ASR only), or 'run' (both, default).",
    )
    parser.add_argument(
        "-i",
        "--input",
        "--voices-dir",
        dest="voices_dir",
        type=Path,
        default=Path("voices"),
        help="Input directory containing audio/video files (default: voices).",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--output-dir",
        dest="output_dir",
        type=Path,
        default=Path("transcripts"),
        help="Output directory for generated transcripts (default: transcripts).",
    )
    parser.add_argument(
        "--asr-backend",
        choices=("gemini", "quds"),
        default="gemini",
        help=(
            "ASR backend to use: 'gemini' (Gemini Files API, default) or "
            f"'quds' (self-hosted /api/v1/asr with {QUDS_MODEL_ID} only)."
        ),
    )
    parser.add_argument(
        "--api-base-url",
        default=None,
        help=(
            "Base URL for Quds ASR API and default enhancer URL "
            f"(overrides ENHANCER_BASE_URL; default: {DEFAULT_API_BASE_URL})."
        ),
    )
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="Skip enhancing each audio chunk via /enhance/ before ASR (overrides ENHANCER_ENABLED).",
    )
    parser.add_argument(
        "--api-timeout",
        type=float,
        default=None,
        help=(
            "HTTP timeout in seconds for enhancement and Quds ASR API calls "
            "(overrides ENHANCER_TIMEOUT_SEC; default: 300)."
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=(
            "Primary model name (default: gemini-3.5-flash for gemini, "
            f"{QUDS_MODEL_ID} for quds)."
        ),
    )
    parser.add_argument(
        "-l",
        "--language",
        default="auto",
        help="Spoken language hint (e.g. 'auto', 'Persian with English terms', 'English').",
    )
    parser.add_argument(
        "--instructions",
        default=None,
        help="Optional extra instructions or terminology hints appended to the transcription prompt.",
    )
    parser.add_argument(
        "--formats",
        default=None,
        help="Comma-separated output formats from {md,json,txt,srt,docx} (default: md,json).",
    )
    parser.add_argument(
        "--docx",
        action="store_true",
        help="Also generate Word (.docx) transcript output.",
    )
    parser.add_argument(
        "--fallback-models",
        default=None,
        help="Comma-separated fallback Gemini models when quota/404 occurs.",
    )
    parser.add_argument(
        "--no-auto-fallback",
        action="store_true",
        help="Disable automatic model switching on quota or 404 errors.",
    )
    parser.add_argument(
        "--no-discover-models",
        action="store_true",
        help="Do not query the Gemini API for extra fallback models if curated ones exhaust.",
    )
    parser.add_argument(
        "--chunk-minutes",
        type=float,
        default=8.0,
        help="Target chunk duration in minutes (default: 8).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Maximum parallel Gemini chunk requests per file (default: 3).",
    )
    parser.add_argument(
        "-f",
        "--file",
        dest="file_filter",
        default=None,
        help="Optional substring filter to transcribe matching file(s) only.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List compatible Gemini models available for your GEMINI_API_KEY and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe durations and print chunk plan without calling Gemini API.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe files and ignore cached chunk checkpoints.",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep extracted MP3 chunks and checkpoints in .transcription_cache after completion.",
    )
    return parser


def _print_available_models(console: Console) -> None:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key from "
            "https://aistudio.google.com/apikey."
        )
    client = genai.Client(api_key=api_key)
    models = list_audio_capable_models(client)
    table = Table(title="Available Gemini Models for Transcription")
    table.add_column("Model Name")
    table.add_column("In Default Fallback Chain", justify="center")
    curated = set(DEFAULT_FALLBACK_MODELS)
    for name in models:
        table.add_row(name, "yes" if name in curated else "-")
    console.print(table)


def _resolve_formats(args: argparse.Namespace, console: Console) -> tuple[str, ...]:
    """Resolve output formats from CLI flags or an interactive docx prompt."""
    if args.formats is not None:
        formats = [fmt.strip().lower() for fmt in args.formats.split(",") if fmt.strip()]
    else:
        formats = ["md", "json"]
        if (
            not args.docx
            and not args.dry_run
            and sys.stdin is not None
            and sys.stdin.isatty()
        ):
            if Confirm.ask(
                "Also export Word (.docx) transcript?",
                default=False,
                console=console,
            ):
                formats.append("docx")

    if args.docx and "docx" not in formats:
        formats.append("docx")

    return tuple(dict.fromkeys(formats))


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, load .env, and run the transcription pipeline."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    load_dotenv()
    args = build_parser().parse_args(argv)
    console = Console()

    try:
        if args.list_models:
            _print_available_models(console)
            return 0

        if args.asr_backend == "quds":
            if args.model is not None and args.model != QUDS_MODEL_ID:
                raise ValueError(
                    f"Only model {QUDS_MODEL_ID!r} is allowed when using --asr-backend quds."
                )
            resolved_model = QUDS_MODEL_ID
        else:
            resolved_model = args.model or "gemini-3.5-flash"

        fallback_models = (
            tuple(m.strip() for m in args.fallback_models.split(",") if m.strip())
            if args.fallback_models
            else DEFAULT_FALLBACK_MODELS
        )
        enhancer_env = load_enhancer_config_from_env()
        api_base_url = args.api_base_url or DEFAULT_API_BASE_URL
        enhancer_base_url = args.api_base_url or enhancer_env.base_url
        api_timeout_sec = args.api_timeout if args.api_timeout is not None else 300.0
        enhancer_timeout_sec = (
            args.api_timeout if args.api_timeout is not None else enhancer_env.timeout_sec
        )
        enhance_audio = (not args.no_enhance) and enhancer_env.enabled

        step = "all" if args.command == "run" else args.command
        if step == "prepare":
            formats = ("md", "json")
        else:
            formats = _resolve_formats(args, console)
        config = PipelineConfig(
            voices_dir=args.voices_dir,
            output_dir=args.output_dir,
            model=resolved_model,
            fallback_models=fallback_models,
            auto_model_fallback=not args.no_auto_fallback,
            discover_models=not args.no_discover_models,
            language=args.language,
            extra_instructions=args.instructions,
            formats=formats,
            chunk_minutes=args.chunk_minutes,
            concurrency=args.concurrency,
            file_filter=args.file_filter,
            dry_run=args.dry_run,
            force=args.force,
            keep_cache=args.keep_cache,
            asr_backend=args.asr_backend,
            api_base_url=api_base_url,
            enhance_audio=enhance_audio,
            api_timeout_sec=api_timeout_sec,
            enhancer_base_url=enhancer_base_url,
            enhancer_timeout_sec=enhancer_timeout_sec,
            enhancer_max_retries=enhancer_env.max_retries,
            step=step,
        )
        run_pipeline(config=config, console=console)
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
