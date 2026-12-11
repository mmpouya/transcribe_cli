"""Unit tests for audio chunk planning and transcript merging/formatting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docx import Document
from docx.oxml.ns import qn

from transcriber.audio import ChunkSpec, plan_chunks
from transcriber.formatter import (
    TranscriptSummary,
    format_srt_timestamp,
    format_timestamp,
    merge_chunk_results,
    parse_timestamp_seconds,
    write_docx_transcript,
    write_index_markdown,
    write_json_transcript,
    write_markdown_transcript,
    write_srt_transcript,
    write_text_transcript,
)
from transcriber.gemini_client import ChunkTranscript, TranscriptSegment


def test_plan_chunks_short_file_single_chunk() -> None:
    chunks = plan_chunks(duration=600.0, silences=[], target_sec=900.0, window_sec=45.0)
    assert chunks == [ChunkSpec(index=0, start_sec=0.0, end_sec=600.0, overlap_with_prev=0.0)]


def test_plan_chunks_uses_nearest_silence_without_overlap() -> None:
    silences = [(880.0, 882.0), (910.0, 912.0)]
    chunks = plan_chunks(
        duration=1700.0,
        silences=silences,
        target_sec=900.0,
        window_sec=45.0,
        overlap_sec=15.0,
    )
    assert len(chunks) == 2
    assert chunks[0] == ChunkSpec(index=0, start_sec=0.0, end_sec=911.0, overlap_with_prev=0.0)
    assert chunks[1] == ChunkSpec(index=1, start_sec=911.0, end_sec=1700.0, overlap_with_prev=0.0)


def test_plan_chunks_falls_back_to_overlap_when_no_silence_in_window() -> None:
    silences = [(100.0, 102.0), (1500.0, 1502.0)]
    chunks = plan_chunks(
        duration=1700.0,
        silences=silences,
        target_sec=900.0,
        window_sec=45.0,
        overlap_sec=15.0,
    )
    assert len(chunks) == 2
    assert chunks[0] == ChunkSpec(index=0, start_sec=0.0, end_sec=900.0, overlap_with_prev=0.0)
    assert chunks[1] == ChunkSpec(index=1, start_sec=885.0, end_sec=1700.0, overlap_with_prev=15.0)


def test_parse_and_format_timestamps() -> None:
    assert parse_timestamp_seconds("02:15") == 135.0
    assert parse_timestamp_seconds("01:02:03.5") == 3723.5
    assert parse_timestamp_seconds("99:00", max_seconds=900.0) == 900.0
    assert format_timestamp(3723.4) == "01:02:03"
    with pytest.raises(ValueError):
        parse_timestamp_seconds("")


def test_merge_chunk_results_offsets_and_deduplicates_overlap() -> None:
    chunk0 = ChunkSpec(index=0, start_sec=0.0, end_sec=900.0, overlap_with_prev=0.0)
    chunk1 = ChunkSpec(index=1, start_sec=885.0, end_sec=1500.0, overlap_with_prev=15.0)
    # Overlap midpoint is 885 + 7.5 = 892.5s
    t0 = ChunkTranscript(
        segments=[
            TranscriptSegment(start_time="00:10", end_time="00:25", speaker="Speaker 1", text="سلام"),
            # Midpoint 890.0 < 892.5 -> kept from chunk 0
            TranscriptSegment(start_time="14:46", end_time="14:54", speaker="Speaker 1", text="بخش اول"),
            # Midpoint 897.5 >= 892.5 -> dropped in favor of chunk 1
            TranscriptSegment(start_time="14:55", end_time="15:00", speaker="Speaker 1", text="تکراری"),
        ]
    )
    t1 = ChunkTranscript(
        segments=[
            # Relative 00:01..00:05 => abs 886..890, midpoint 888 < 892.5 -> dropped
            TranscriptSegment(start_time="00:01", end_time="00:05", speaker="Speaker 1", text="بخش اول"),
            # Relative 00:10..00:20 => abs 895..905, midpoint 900 >= 892.5 -> kept
            TranscriptSegment(start_time="00:10", end_time="00:20", speaker="Speaker 1", text="ادامه با Docker"),
        ]
    )

    merged = merge_chunk_results([(chunk1, t1), (chunk0, t0)])
    assert [seg.text for seg in merged] == ["سلام", "بخش اول", "ادامه با Docker"]
    assert merged[2].start_seconds == 895.0
    assert merged[2].end_seconds == 905.0
    assert merged[2].start_timestamp == "00:14:55"


def test_write_json_and_markdown_unicode_persian(tmp_path: Path) -> None:
    chunk = ChunkSpec(index=0, start_sec=0.0, end_sec=120.0, overlap_with_prev=0.0)
    merged = merge_chunk_results(
        [
            (
                chunk,
                ChunkTranscript(
                    segments=[
                        TranscriptSegment(
                            start_time="00:00",
                            end_time="00:12",
                            speaker="Speaker 1",
                            text="امروز درباره FastAPI صحبت می‌کنیم.",
                        )
                    ]
                ),
            )
        ]
    )

    json_path = tmp_path / "صوت جلسه 7" / "تست.json"
    md_path = tmp_path / "صوت جلسه 7" / "تست.md"
    write_json_transcript(json_path, "صوت جلسه 7/تست.m4a", 120.0, "gemini-2.5-flash", merged)
    write_markdown_transcript(md_path, "صوت جلسه 7/تست.m4a", 120.0, "gemini-2.5-flash", merged)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["segment_count"] == 1
    assert "FastAPI" in data["full_text"]
    assert "صحبت می‌کنیم" in md_path.read_text(encoding="utf-8")


def test_write_txt_and_srt_outputs(tmp_path: Path) -> None:
    chunk = ChunkSpec(index=0, start_sec=0.0, end_sec=120.0, overlap_with_prev=0.0)
    merged = merge_chunk_results(
        [
            (
                chunk,
                ChunkTranscript(
                    segments=[
                        TranscriptSegment(
                            start_time="00:01.25",
                            end_time="00:05.50",
                            speaker="Speaker 1",
                            text="First line.",
                        ),
                        TranscriptSegment(
                            start_time="00:06",
                            end_time="00:10",
                            speaker="Speaker 2",
                            text="Second line.",
                        ),
                    ]
                ),
            )
        ]
    )

    txt_path = tmp_path / "out.txt"
    srt_path = tmp_path / "out.srt"
    write_text_transcript(txt_path, merged)
    write_srt_transcript(srt_path, merged)

    txt = txt_path.read_text(encoding="utf-8")
    assert "Speaker 1: First line." in txt
    assert "Speaker 2: Second line." in txt

    srt = srt_path.read_text(encoding="utf-8")
    assert format_srt_timestamp(1.25) == "00:00:01,250"
    assert "00:00:01,250 --> 00:00:05,500" in srt
    assert "[Speaker 1] First line." in srt


def test_write_docx_transcript_persian_rtl_and_english_ltr(tmp_path: Path) -> None:
    segments = merge_chunk_results(
        [
            (
                ChunkSpec(index=0, start_sec=0.0, end_sec=120.0, overlap_with_prev=0.0),
                ChunkTranscript(
                    segments=[
                        TranscriptSegment(
                            start_time="00:00",
                            end_time="00:12",
                            speaker="Speaker 1",
                            text="امروز درباره FastAPI صحبت می‌کنیم.",
                        ),
                        TranscriptSegment(
                            start_time="00:12",
                            end_time="00:20",
                            speaker="Speaker 2",
                            text="English only segment.",
                        ),
                    ]
                ),
            )
        ]
    )

    docx_path = tmp_path / "صوت جلسه 7" / "تست.docx"
    write_docx_transcript(
        out_path=docx_path,
        source_rel_path="صوت جلسه 7/تست.m4a",
        duration_seconds=120.0,
        model="gemini-3.5-flash",
        segments=segments,
        language="Persian with English terms",
    )

    assert docx_path.exists()
    doc = Document(docx_path)
    all_text = "\n".join(p.text for p in doc.paragraphs)
    assert "تست" in all_text
    assert "Source: صوت جلسه 7/تست.m4a" in all_text
    assert "[00:00:00 - 00:00:12] (Speaker 1): امروز درباره FastAPI صحبت می‌کنیم." in all_text
    assert "[00:00:12 - 00:00:20] (Speaker 2): English only segment." in all_text

    persian_p = next(p for p in doc.paragraphs if "FastAPI" in p.text)
    english_p = next(p for p in doc.paragraphs if "English only segment." in p.text)
    assert persian_p._p.pPr is not None and persian_p._p.pPr.find(qn("w:bidi")) is not None
    assert english_p._p.pPr is None or english_p._p.pPr.find(qn("w:bidi")) is None


def test_write_index_markdown_includes_docx(tmp_path: Path) -> None:
    index_path = tmp_path / "index.md"
    write_index_markdown(
        index_path,
        [
            TranscriptSummary(
                source_rel_path="جلسه 1/صدا.m4a",
                duration_seconds=65.0,
                segment_count=2,
                md_rel_path="جلسه 1/صدا.md",
                json_rel_path="جلسه 1/صدا.json",
                docx_rel_path="جلسه 1/صدا.docx",
            )
        ],
        model="gemini-3.5-flash",
    )
    content = index_path.read_text(encoding="utf-8")
    assert "[DOCX](جلسه 1/صدا.docx)" in content
