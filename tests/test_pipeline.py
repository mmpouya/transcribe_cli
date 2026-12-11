"""Tests for batch pipeline discovery, checkpoint caching, and resume behavior."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from transcriber import pipeline
from transcriber.config import PipelineConfig
from transcriber.gemini_client import ChunkTranscript, TranscriptSegment


class FakeTranscriber:
    """In-memory mock transcriber counting chunk calls."""

    def __init__(self, model: str = "gemini-3.5-flash") -> None:
        self.model = model
        self.calls: list[Path] = []

    def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript:
        self.calls.append(audio_path)
        return ChunkTranscript(
            segments=[
                TranscriptSegment(
                    start_time="00:00",
                    end_time="07:00",
                    speaker="Speaker 1",
                    text=f"متن نمونه برای {audio_path.stem}",
                )
            ]
        )


def _patch_ffmpeg(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 900.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda path, **kw: [(480.0, 482.0)])

    def fake_extract(source: Path, spec, out_path: Path, **kw) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-mp3-data")
        return out_path

    monkeypatch.setattr(pipeline, "extract_chunk", fake_extract)


def test_pipeline_resumes_from_chunk_checkpoint(tmp_path: Path, monkeypatch) -> None:
    _patch_ffmpeg(monkeypatch)
    voices_dir = tmp_path / "voices"
    (voices_dir / "جلسه 1").mkdir(parents=True)
    audio_file = voices_dir / "جلسه 1" / "صدا.m4a"
    audio_file.write_bytes(b"dummy")

    out_dir = tmp_path / "transcripts"
    cache_dir = tmp_path / ".cache"

    # Pre-seed chunk 0 checkpoint
    rel_path = audio_file.relative_to(voices_dir)
    file_cache = pipeline._file_cache_dir(cache_dir, rel_path)
    file_cache.mkdir(parents=True)
    (file_cache / "chunk_0000_0_481.json").write_text(
        json.dumps(
            {
                "model": "gemini-3.5-flash",
                "start_sec": 0.0,
                "end_sec": 481.0,
                "overlap_with_prev": 0.0,
                "transcript": {
                    "segments": [
                        {
                            "start_time": "00:00",
                            "end_time": "00:05",
                            "speaker": "Speaker 1",
                            "text": "از کش خوانده شد",
                        }
                    ]
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    fake = FakeTranscriber()
    cfg = PipelineConfig(
        voices_dir=voices_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        concurrency=2,
    )
    summaries = pipeline.run_pipeline(cfg, transcriber=fake, console=Console(quiet=True))

    assert len(summaries) == 1
    assert len(fake.calls) == 1  # chunk 0 came from checkpoint, only chunk 1 called
    assert fake.calls[0].name == "chunk_0001_481_900.mp3"

    out_json = out_dir / "جلسه 1" / "صدا.json"
    out_md = out_dir / "جلسه 1" / "صدا.md"
    index_md = out_dir / "index.md"
    assert out_json.exists()
    assert out_md.exists()
    assert index_md.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert [s["text"] for s in data["segments"]] == [
        "از کش خوانده شد",
        "متن نمونه برای chunk_0001_481_900",
    ]

    # Second run skips already-completed file completely
    fake2 = FakeTranscriber()
    pipeline.run_pipeline(cfg, transcriber=fake2, console=Console(quiet=True))
    assert fake2.calls == []


def test_pipeline_recovers_truncated_chunk_tail(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 400.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda path, **kw: [])

    def fake_extract(source: Path, spec, out_path: Path, **kw) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-mp3-data")
        return out_path

    monkeypatch.setattr(pipeline, "extract_chunk", fake_extract)

    class TailTranscriber:
        model = "gemini-3.5-flash"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript:
            self.calls.append(audio_path.name)
            if audio_path.name.endswith("_tail.mp3"):
                return ChunkTranscript(
                    segments=[
                        TranscriptSegment(
                            start_time="00:06",
                            end_time="01:15",
                            speaker="Speaker 1",
                            text="بخش جاافتاده انتهای فایل",
                        )
                    ]
                )
            return ChunkTranscript(
                segments=[
                    TranscriptSegment(
                        start_time="00:00",
                        end_time="05:20",
                        speaker="Speaker 1",
                        text="بخش اول فایل",
                    )
                ]
            )

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "sample.m4a").write_bytes(b"dummy")
    out_dir = tmp_path / "transcripts"
    cache_dir = tmp_path / ".cache"

    t = TailTranscriber()
    cfg = PipelineConfig(voices_dir=voices_dir, output_dir=out_dir, cache_dir=cache_dir)
    pipeline.run_pipeline(cfg, transcriber=t, console=Console(quiet=True))

    assert len(t.calls) == 2
    assert t.calls[1].endswith("_tail.mp3")
    data = json.loads((out_dir / "sample.json").read_text(encoding="utf-8"))
    assert [s["text"] for s in data["segments"]] == [
        "بخش اول فایل",
        "بخش جاافتاده انتهای فایل",
    ]
    assert data["segments"][1]["start_seconds"] == 321.0
    assert data["segments"][1]["end_seconds"] == 390.0


def test_gemini_transcriber_auto_switches_models_on_quota_and_404(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from google.genai import errors as genai_errors

    from transcriber.gemini_client import GeminiTranscriber

    audio_file = tmp_path / "chunk.mp3"
    audio_file.write_bytes(b"mp3")

    calls: list[str] = []
    deleted: list[str] = []
    uploads = 0
    switches: list[tuple[str, str]] = []

    class FakeFiles:
        def upload(self, file: str):
            nonlocal uploads
            uploads += 1
            return SimpleNamespace(name="files/abc123", state=SimpleNamespace(name="ACTIVE"))

        def get(self, name: str):
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def delete(self, name: str):
            deleted.append(name)

    class FakeModels:
        def generate_content(self, model: str, contents, config):
            calls.append(model)
            if model == "gemini-3.5-flash":
                raise genai_errors.APIError(
                    429,
                    {"error": {"code": 429, "message": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}},
                )
            if model == "gemini-3.8-flash":
                raise genai_errors.APIError(
                    404,
                    {"error": {"code": 404, "message": "Model not found"}},
                )
            parsed = ChunkTranscript(
                segments=[
                    TranscriptSegment(
                        start_time="00:00",
                        end_time="00:10",
                        speaker="Speaker 1",
                        text="موفق روی مدل جایگزین",
                    )
                ]
            )
            return SimpleNamespace(parsed=parsed, text=None)

    fake_client = SimpleNamespace(files=FakeFiles(), models=FakeModels())
    transcriber = GeminiTranscriber(
        model="gemini-3.5-flash",
        fallback_models=("gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash"),
        auto_model_fallback=True,
        on_model_switch=lambda old_m, new_m, reason: switches.append((old_m, new_m)),
        client=fake_client,
    )

    transcript, used_model = transcriber.transcribe_chunk_with_model(audio_file)
    assert used_model == "gemini-3.7-flash"
    assert transcriber.model == "gemini-3.7-flash"
    assert calls == ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.7-flash"]
    assert switches == [
        ("gemini-3.5-flash", "gemini-3.8-flash"),
        ("gemini-3.8-flash", "gemini-3.7-flash"),
    ]
    assert uploads == 1
    assert deleted == ["files/abc123"]
    assert transcript.segments[0].text == "موفق روی مدل جایگزین"


def test_dynamic_prompt_and_model_discovery(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from google.genai import errors as genai_errors

    from transcriber.gemini_client import GeminiTranscriber, build_transcription_prompt

    prompt = build_transcription_prompt(
        language="English",
        extra_instructions="Spell 'PyTorch' cleanly.",
    )
    assert "Primary spoken language: English" in prompt
    assert "Spell 'PyTorch' cleanly." in prompt

    audio_file = tmp_path / "chunk.mp3"
    audio_file.write_bytes(b"mp3")

    class FakeFiles:
        def upload(self, file: str):
            return SimpleNamespace(name="files/dyn1", state=SimpleNamespace(name="ACTIVE"))

        def get(self, name: str):
            return SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))

        def delete(self, name: str):
            pass

    class FakeModels:
        def list(self):
            return [
                SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.1-flash-image", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-9-experimental", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemma-4-31b-it", supported_actions=["generateContent"]),
            ]

        def generate_content(self, model: str, contents, config):
            if model == "gemini-3.5-flash":
                raise genai_errors.APIError(429, {"error": {"code": 429, "message": "PerDay limit"}})
            return SimpleNamespace(
                parsed=ChunkTranscript(
                    segments=[
                        TranscriptSegment(start_time="00:00", end_time="00:05", text="Dynamic ok")
                    ]
                ),
                text=None,
            )

    t = GeminiTranscriber(
        model="gemini-3.5-flash",
        fallback_models=("gemini-3.5-flash",),
        auto_model_fallback=True,
        discover_models=True,
        client=SimpleNamespace(files=FakeFiles(), models=FakeModels()),
    )
    _, used = t.transcribe_chunk_with_model(audio_file)
    assert used == "gemini-9-experimental"


def test_pipeline_exports_docx_from_existing_json_without_gemini(tmp_path: Path, monkeypatch) -> None:
    from docx import Document

    voices_dir = tmp_path / "voices"
    (voices_dir / "جلسه 8").mkdir(parents=True)
    (voices_dir / "جلسه 8" / "صدا.m4a").write_bytes(b"dummy")

    out_dir = tmp_path / "transcripts"
    (out_dir / "جلسه 8").mkdir(parents=True)
    json_path = out_dir / "جلسه 8" / "صدا.json"
    json_path.write_text(
        json.dumps(
            {
                "source_file": "جلسه 8/صدا.m4a",
                "duration_seconds": 125.0,
                "duration_formatted": "00:02:05",
                "language": "Persian",
                "model": "gemini-3.5-flash",
                "segment_count": 1,
                "segments": [
                    {
                        "id": 1,
                        "start_seconds": 0.0,
                        "end_seconds": 15.0,
                        "start_timestamp": "00:00:00",
                        "end_timestamp": "00:00:15",
                        "speaker": "Speaker 1",
                        "text": "خروجی از فایل جیسون قبلی ساخته شد.",
                    }
                ],
                "full_text": "خروجی از فایل جیسون قبلی ساخته شد.",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pipeline,
        "ensure_ffmpeg_installed",
        lambda: (_ for _ in ()).throw(AssertionError("ffmpeg should not be required")),
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    cfg = PipelineConfig(
        voices_dir=voices_dir,
        output_dir=out_dir,
        formats=("md", "json", "docx"),
    )
    summaries = pipeline.run_pipeline(cfg, transcriber=None, console=Console(quiet=True))

    assert len(summaries) == 1
    assert summaries[0].docx_rel_path == "جلسه 8/صدا.docx"
    docx_path = out_dir / "جلسه 8" / "صدا.docx"
    assert docx_path.exists()
    doc = Document(docx_path)
    assert "خروجی از فایل جیسون قبلی ساخته شد." in "\n".join(p.text for p in doc.paragraphs)
    assert "[DOCX](جلسه 8/صدا.docx)" in (out_dir / "index.md").read_text(encoding="utf-8")


def test_cli_resolve_formats_prompt_and_flags(monkeypatch) -> None:
    import main as cli_main

    parser = cli_main.build_parser()
    console = Console(quiet=True)

    # --docx flag avoids interactive prompt and appends docx
    assert cli_main._resolve_formats(parser.parse_args(["--docx"]), console) == ("md", "json", "docx")
    # Explicit --formats skips prompt
    assert cli_main._resolve_formats(parser.parse_args(["--formats", "txt,docx"]), console) == ("txt", "docx")

    # Interactive TTY prompts user when neither --formats nor --docx is passed
    monkeypatch.setattr(cli_main.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli_main.Confirm, "ask", lambda *a, **kw: True)
    assert cli_main._resolve_formats(parser.parse_args([]), console) == ("md", "json", "docx")

    monkeypatch.setattr(cli_main.Confirm, "ask", lambda *a, **kw: False)
    assert cli_main._resolve_formats(parser.parse_args([]), console) == ("md", "json")

    # Non-TTY defaults cleanly without prompting
    monkeypatch.setattr(cli_main.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(
        cli_main.Confirm,
        "ask",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not prompt non-TTY")),
    )
    assert cli_main._resolve_formats(parser.parse_args([]), console) == ("md", "json")
