"""Unit tests for audio enhancement (/enhance/), Quds ASR (/api/v1/asr), and pipeline integration."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

import main as cli_main
from transcriber import asr_api_client, pipeline
from transcriber.asr_api_client import AudioEnhancer, QudsTranscriber, normalize_api_language
from transcriber.config import QUDS_MODEL_ID, PipelineConfig
from transcriber.gemini_client import ChunkTranscript, TranscriptSegment


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
        json_data: dict | None = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self._json_data = json_data
        self.text = text or content.decode("utf-8", errors="replace")

    def json(self):
        if self._json_data is None:
            raise ValueError("not json")
        return self._json_data


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def post(self, url: str, files=None, data=None, headers=None, timeout=None):
        file_tuple = files["file"] if files else None
        payload_bytes = file_tuple[1].read() if file_tuple is not None else b""
        self.calls.append(
            {
                "url": url,
                "filename": file_tuple[0] if file_tuple else None,
                "mime": file_tuple[2] if file_tuple else None,
                "bytes": payload_bytes,
                "data": dict(data) if data else None,
                "headers": headers,
                "timeout": timeout,
            }
        )
        return self._responses.pop(0)


def test_normalize_api_language() -> None:
    assert normalize_api_language("auto") == "fa"
    assert normalize_api_language("Persian with English terms") == "fa"
    assert normalize_api_language("English") == "en"
    assert normalize_api_language("ar") == "ar"


def test_audio_enhancer_retries_and_caches_wav(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(asr_api_client.time, "sleep", lambda _s: None)
    src = tmp_path / "chunk.mp3"
    src.write_bytes(b"mp3-bytes")
    out = tmp_path / "chunk_enhanced.wav"

    session = _FakeSession(
        [
            _FakeResponse(status_code=503, content=b"", text=""),
            _FakeResponse(
                status_code=200,
                content=b"RIFFenhanced-wav",
                headers={"content-type": "audio/wav"},
            ),
        ]
    )
    enhancer = AudioEnhancer(base_url="http://example.test:8040/", session=session, max_retries=2)
    result = enhancer.enhance_chunk(src, out)

    assert result == out
    assert out.read_bytes() == b"RIFFenhanced-wav"
    assert len(session.calls) == 2
    assert session.calls[0]["url"] == "http://example.test:8040/enhance/"
    assert session.calls[0]["mime"] == "audio/mpeg"
    assert session.calls[0]["bytes"] == b"mp3-bytes"

    # Second call reuses cached WAV without making another request
    assert enhancer.enhance_chunk(src, out) == out
    assert len(session.calls) == 2


def test_audio_enhancer_rejects_non_audio_content_type(tmp_path: Path) -> None:
    src = tmp_path / "chunk.mp3"
    src.write_bytes(b"mp3")
    out = tmp_path / "out.wav"
    session = _FakeSession(
        [
            _FakeResponse(
                status_code=200,
                content=b'{"error":"bad"}',
                headers={"content-type": "application/json"},
            )
        ]
    )
    enhancer = AudioEnhancer(base_url="http://example.test:8040", session=session, max_retries=0)
    with pytest.raises(RuntimeError, match="unexpected content-type"):
        enhancer.enhance_chunk(src, out)
    assert not out.exists()


def test_quds_transcriber_enforces_exact_model_id() -> None:
    with pytest.raises(ValueError, match=QUDS_MODEL_ID):
        QudsTranscriber(model="quds")
    with pytest.raises(ValueError, match=QUDS_MODEL_ID):
        QudsTranscriber(model="google/gemini-3-flash-preview")


def test_quds_transcriber_parses_segments_and_fallback_text(tmp_path: Path) -> None:
    wav = tmp_path / "chunk_enhanced.wav"
    wav.write_bytes(b"RIFFwav")

    session = _FakeSession(
        [
            _FakeResponse(
                status_code=200,
                json_data={
                    "success": True,
                    "error": {},
                    "data": {
                        "request_id": "r1",
                        "status": "success",
                        "service": "asr",
                        "model": {"name": QUDS_MODEL_ID, "version": "1.0"},
                        "result": {
                            "segments": [
                                {"start": 0.0, "end": 4.2, "text": "سلام دنیا", "speaker": "Speaker 1"},
                                {"start_time": "00:05", "end_time": "00:12", "text": "ادامه بحث"},
                            ],
                            "text": "سلام دنیا ادامه بحث",
                        },
                        "error": None,
                    },
                },
            ),
            _FakeResponse(
                status_code=200,
                json_data={
                    "success": True,
                    "error": {},
                    "data": {
                        "result": {
                            "segments": [],
                            "text": "متن بدون تایم‌استمپ",
                        },
                        "error": None,
                    },
                },
            ),
        ]
    )

    t = QudsTranscriber(
        base_url="http://example.test:8040",
        language="Persian with English terms",
        stream=False,
        session=session,
    )
    transcript, used_model = t.transcribe_chunk_with_model(wav)
    assert used_model == QUDS_MODEL_ID
    assert session.calls[0]["url"] == "http://example.test:8040/api/v1/asr"
    assert session.calls[0]["data"] == {
        "model": QUDS_MODEL_ID,
        "language": "fa",
        "stream": "false",
        "last_segment": "false",
    }
    assert session.calls[0]["headers"] is None
    assert session.calls[0]["mime"] == "audio/wav"
    assert [(s.start_time, s.end_time, s.speaker, s.text) for s in transcript.segments] == [
        ("00:00:00", "00:00:04", "Speaker 1", "سلام دنیا"),
        ("00:00:05", "00:00:12", None, "ادامه بحث"),
    ]

    fallback_transcript = t.transcribe_chunk(wav)
    assert [(s.start_time, s.end_time, s.text) for s in fallback_transcript.segments] == [
        ("00:00", "00:00", "متن بدون تایم‌استمپ")
    ]


def test_quds_transcriber_parses_string_segments_and_sse(tmp_path: Path) -> None:
    mp3 = tmp_path / "chunk_enhanced.mp3"
    mp3.write_bytes(b"mp3")

    sse_body = (
        'data: {"index": 0, "text": "بخش اول", "start_time": "00:00:00.252", "end_time": "00:00:15.000", '
        '"start_seconds": 0.252, "end_seconds": 15.0}\n\n'
        'data: {"text": "بخش اول", "chunk_count": 1}\n\n'
    )
    session = _FakeSession(
        [
            _FakeResponse(
                status_code=200,
                content=sse_body.encode("utf-8"),
                headers={"content-type": "text/event-stream"},
                text=sse_body,
            ),
            _FakeResponse(
                status_code=200,
                json_data={
                    "success": True,
                    "error": {},
                    "data": {
                        "result": {
                            "segments": ["جمله اول", "جمله دوم"],
                            "text": "جمله اول جمله دوم",
                        },
                        "error": None,
                    },
                },
            ),
        ]
    )
    t = QudsTranscriber(base_url="http://example.test:8040", stream=True, session=session)
    sse_transcript = t.transcribe_chunk(mp3)
    assert session.calls[0]["data"] == {
        "model": QUDS_MODEL_ID,
        "language": "fa",
        "stream": "true",
        "last_segment": "false",
    }
    assert [(s.start_time, s.end_time, s.text) for s in sse_transcript.segments] == [
        ("00:00:00", "00:00:15", "بخش اول"),
    ]

    t_json = QudsTranscriber(base_url="http://example.test:8040", stream=False, session=session)
    str_transcript = t_json.transcribe_chunk(mp3)
    assert [s.text for s in str_transcript.segments] == ["جمله اول", "جمله دوم"]


def test_quds_transcriber_raises_on_api_error_envelope(tmp_path: Path) -> None:
    wav = tmp_path / "chunk.wav"
    wav.write_bytes(b"RIFF")
    session = _FakeSession(
        [
            _FakeResponse(
                status_code=200,
                json_data={"success": False, "error": {"message": "boom"}, "data": None},
            )
        ]
    )
    t = QudsTranscriber(base_url="http://example.test:8040", session=session, max_retries=0)
    with pytest.raises(RuntimeError, match="boom"):
        t.transcribe_chunk(wav)


def test_pipeline_enhances_chunks_and_tail_before_asr(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 400.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda path, **kw: [])

    def fake_extract(source: Path, spec, out_path: Path, **kw) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"raw-mp3")
        return out_path

    monkeypatch.setattr(pipeline, "extract_chunk", fake_extract)

    class FakeEnhancer:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def enhance_chunk(self, audio_path: Path, out_path: Path) -> Path:
            self.calls.append((audio_path.name, out_path.name))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"enhanced-wav")
            return out_path

    class FakeQuds:
        model = QUDS_MODEL_ID

        def __init__(self) -> None:
            self.calls: list[str] = []

        def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript:
            self.calls.append(audio_path.name)
            if "_tail_enhanced.mp3" in audio_path.name:
                return ChunkTranscript(
                    segments=[
                        TranscriptSegment(
                            start_time="00:06",
                            end_time="01:15",
                            text="بخش پایانی",
                        )
                    ]
                )
            return ChunkTranscript(
                segments=[
                    TranscriptSegment(
                        start_time="00:00",
                        end_time="05:20",
                        text="بخش ابتدایی",
                    )
                ]
            )

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "lecture.m4a").write_bytes(b"dummy")
    out_dir = tmp_path / "transcripts"
    cache_dir = tmp_path / ".cache"

    # Pre-seed an un-enhanced Gemini checkpoint to ensure it is NOT reused for enhanced Quds
    rel_path = Path("lecture.m4a")
    file_cache = pipeline._file_cache_dir(cache_dir, rel_path)
    file_cache.mkdir(parents=True)
    (file_cache / "chunk_0000_0_400.json").write_text(
        json.dumps(
            {
                "model": QUDS_MODEL_ID,
                "enhanced": False,
                "start_sec": 0.0,
                "end_sec": 400.0,
                "overlap_with_prev": 0.0,
                "transcript": {"segments": [{"start_time": "00:00", "end_time": "06:40", "text": "old"}]},
            }
        ),
        encoding="utf-8",
    )

    enhancer = FakeEnhancer()
    quds = FakeQuds()
    cfg = PipelineConfig(
        voices_dir=voices_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        asr_backend="quds",
        model=QUDS_MODEL_ID,
        enhance_audio=True,
    )
    pipeline.run_pipeline(cfg, transcriber=quds, enhancer=enhancer, console=Console(quiet=True))

    assert enhancer.calls == [
        ("chunk_0000_0_400.mp3", "chunk_0000_0_400_enhanced.mp3"),
        ("chunk_0000_0_400_tail.mp3", "chunk_0000_0_400_tail_enhanced.mp3"),
    ]
    assert quds.calls == [
        "chunk_0000_0_400_enhanced.mp3",
        "chunk_0000_0_400_tail_enhanced.mp3",
    ]
    data = json.loads((out_dir / "lecture.json").read_text(encoding="utf-8"))
    assert data["model"] == QUDS_MODEL_ID
    assert [s["text"] for s in data["segments"]] == ["بخش ابتدایی", "بخش پایانی"]


def test_cli_quds_backend_enforces_model_and_flags(monkeypatch) -> None:
    captured: list[PipelineConfig] = []

    def fake_run_pipeline(config: PipelineConfig, console=None):
        captured.append(config)
        return []

    monkeypatch.setattr(cli_main, "run_pipeline", fake_run_pipeline)

    # Default model resolves to Quds model ID when --asr-backend quds
    rc = cli_main.main(["--asr-backend", "quds", "--formats", "md,json"])
    assert rc == 0
    assert captured[-1].asr_backend == "quds"
    assert captured[-1].model == QUDS_MODEL_ID
    assert captured[-1].enhance_audio is True

    # --no-enhance and custom --api-base-url pass through
    rc = cli_main.main(
        [
            "--asr-backend",
            "quds",
            "--no-enhance",
            "--api-base-url",
            "http://custom:9000",
            "--formats",
            "json",
        ]
    )
    assert rc == 0
    assert captured[-1].enhance_audio is False
    assert captured[-1].api_base_url == "http://custom:9000"

    # Rejects any non-Quds model when --asr-backend quds
    rc = cli_main.main(["--asr-backend", "quds", "-m", "gemini-3.5-flash", "--formats", "json"])
    assert rc == 1


def test_split_prepare_and_transcribe_commands(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "probe_duration", lambda path: 900.0)
    monkeypatch.setattr(pipeline, "detect_silences", lambda path, **kw: [(480.0, 482.0)])

    extract_calls: list[str] = []

    def fake_extract(source: Path, spec, out_path: Path, **kw) -> Path:
        extract_calls.append(out_path.name)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"raw-mp3")
        return out_path

    monkeypatch.setattr(pipeline, "extract_chunk", fake_extract)

    class FakeEnhancer:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def enhance_chunk(self, audio_path: Path, out_path: Path) -> Path:
            self.calls.append((audio_path.name, out_path.name))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"enhanced-mp3")
            return out_path

    class FakeQuds:
        model = QUDS_MODEL_ID

        def __init__(self) -> None:
            self.calls: list[str] = []

        def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript:
            self.calls.append(audio_path.name)
            return ChunkTranscript(
                segments=[
                    TranscriptSegment(
                        start_time="00:00",
                        end_time="07:50",
                        text=f"متن {audio_path.stem}",
                    )
                ]
            )

    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "session.m4a").write_bytes(b"dummy")
    out_dir = tmp_path / "transcripts"
    cache_dir = tmp_path / ".cache"

    # Step 1: prepare (chunk + enhance only; no transcriber, no transcripts, no index.md)
    enhancer = FakeEnhancer()
    prepare_cfg = PipelineConfig(
        voices_dir=voices_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        step="prepare",
        enhance_audio=True,
    )
    pipeline.run_pipeline(prepare_cfg, transcriber=None, enhancer=enhancer, console=Console(quiet=True))
    assert len(extract_calls) == 2
    assert len(enhancer.calls) == 2
    assert not (out_dir / "session.json").exists()
    assert not (out_dir / "index.md").exists()

    file_cache = pipeline._file_cache_dir(cache_dir, Path("session.m4a"))
    manifest = file_cache / "manifest.json"
    assert manifest.exists()
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    assert manifest_data["enhanced"] is True
    assert [c["audio"] for c in manifest_data["chunks"]] == [
        "chunk_0000_0_481_enhanced.mp3",
        "chunk_0001_481_900_enhanced.mp3",
    ]

    # Running prepare again skips already-prepared file
    pipeline.run_pipeline(prepare_cfg, transcriber=None, enhancer=enhancer, console=Console(quiet=True))
    assert len(enhancer.calls) == 2

    # Step 2: transcribe (uses manifest only; never calls enhancer or extract_chunk)
    extract_calls.clear()
    quds = FakeQuds()
    transcribe_cfg = PipelineConfig(
        voices_dir=voices_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        step="transcribe",
        asr_backend="quds",
        model=QUDS_MODEL_ID,
        enhance_audio=True,  # must still NOT call enhancer in transcribe step
    )
    pipeline.run_pipeline(transcribe_cfg, transcriber=quds, enhancer=enhancer, console=Console(quiet=True))
    assert extract_calls == []
    assert len(enhancer.calls) == 2  # untouched
    assert quds.calls == [
        "chunk_0000_0_481_enhanced.mp3",
        "chunk_0001_481_900_enhanced.mp3",
    ]
    assert (out_dir / "session.json").exists()
    assert (out_dir / "index.md").exists()
    assert manifest.exists()  # kept intact for re-transcribing with another backend


def test_transcribe_step_requires_prepared_manifest(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "unprepared.m4a").write_bytes(b"dummy")

    class DummyTranscriber:
        model = QUDS_MODEL_ID

        def transcribe_chunk(self, audio_path: Path) -> ChunkTranscript:
            return ChunkTranscript()

    cfg = PipelineConfig(
        voices_dir=voices_dir,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / ".cache",
        step="transcribe",
        asr_backend="quds",
        model=QUDS_MODEL_ID,
    )
    with pytest.raises(FileNotFoundError, match="prepare"):
        pipeline.run_pipeline(cfg, transcriber=DummyTranscriber(), console=Console(quiet=True))


def test_cli_prepare_and_transcribe_subcommands(monkeypatch) -> None:
    captured: list[PipelineConfig] = []

    def fake_run_pipeline(config: PipelineConfig, console=None):
        captured.append(config)
        return []

    monkeypatch.setattr(cli_main, "run_pipeline", fake_run_pipeline)

    assert cli_main.main(["prepare", "-f", "session9", "--chunk-minutes", "0.25"]) == 0
    assert captured[-1].step == "prepare"
    assert captured[-1].chunk_minutes == 0.25
    assert captured[-1].effective_overlap_sec == 3.0
    assert captured[-1].effective_window_sec == 3.75

    assert cli_main.main(["transcribe", "-f", "session9", "--asr-backend", "quds", "--formats", "md,json"]) == 0
    assert captured[-1].step == "transcribe"
    assert captured[-1].asr_backend == "quds"
    assert captured[-1].model == QUDS_MODEL_ID

    assert cli_main.main(["--formats", "md,json"]) == 0
    assert captured[-1].step == "all"
    assert captured[-1].effective_overlap_sec == 10.0
    assert captured[-1].effective_window_sec == 30.0


def test_enhancer_config_loaded_from_env_and_overridden_by_cli(monkeypatch) -> None:
    from transcriber.config import load_enhancer_config_from_env

    monkeypatch.setenv("ENHANCER_ENABLED", "false")
    monkeypatch.setenv("ENHANCER_BASE_URL", "http://enhancer-env:9100")
    monkeypatch.setenv("ENHANCER_TIMEOUT_SEC", "120")
    monkeypatch.setenv("ENHANCER_MAX_RETRIES", "2")

    env_cfg = load_enhancer_config_from_env()
    assert env_cfg.enabled is False
    assert env_cfg.base_url == "http://enhancer-env:9100"
    assert env_cfg.timeout_sec == 120.0
    assert env_cfg.max_retries == 2

    captured: list[PipelineConfig] = []
    monkeypatch.setattr(cli_main, "run_pipeline", lambda config, console=None: captured.append(config) or [])

    assert cli_main.main(["prepare"]) == 0
    assert captured[-1].enhance_audio is False
    assert captured[-1].resolved_enhancer_base_url == "http://enhancer-env:9100"
    assert captured[-1].resolved_enhancer_timeout_sec == 120.0
    assert captured[-1].resolved_enhancer_max_retries == 2

    # CLI flags override .env base URL and timeout
    assert cli_main.main(["prepare", "--api-base-url", "http://cli:9999", "--api-timeout", "45"]) == 0
    assert captured[-1].resolved_enhancer_base_url == "http://cli:9999"
    assert captured[-1].resolved_enhancer_timeout_sec == 45.0

    # Invalid values fail loudly
    monkeypatch.setenv("ENHANCER_ENABLED", "maybe")
    with pytest.raises(ValueError, match="ENHANCER_ENABLED"):
        load_enhancer_config_from_env()
