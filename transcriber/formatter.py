"""Timestamp offsetting, overlap merging, and JSON/Markdown/TXT/SRT/DOCX transcript writers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

from transcriber.audio import ChunkSpec
from transcriber.gemini_client import ChunkTranscript


@dataclass(slots=True)
class MergedSegment:
    """Final timestamped transcript segment in master audio timeline."""

    id: int
    start_seconds: float
    end_seconds: float
    start_timestamp: str
    end_timestamp: str
    speaker: str | None
    text: str


@dataclass(frozen=True, slots=True)
class ExistingTranscript:
    """Parsed payload loaded from an existing JSON transcript file."""

    source_rel_path: str
    duration_seconds: float
    model: str
    language: str
    segments: list[MergedSegment]


@dataclass(frozen=True, slots=True)
class TranscriptSummary:
    """Metadata summary for one completed file used in index.md."""

    source_rel_path: str
    duration_seconds: float
    segment_count: int
    json_rel_path: str | None = None
    md_rel_path: str | None = None
    txt_rel_path: str | None = None
    srt_rel_path: str | None = None
    docx_rel_path: str | None = None
    extra_links: dict[str, str] = field(default_factory=dict)


def parse_timestamp_seconds(ts: str, max_seconds: float | None = None) -> float:
    """Parse MM:SS, HH:MM:SS, or raw seconds string into non-negative float seconds."""
    cleaned = ts.strip()
    if not cleaned:
        raise ValueError("Empty timestamp string")

    parts = cleaned.split(":")
    try:
        if len(parts) == 1:
            value = float(parts[0])
        elif len(parts) == 2:
            minutes, seconds = float(parts[0]), float(parts[1])
            value = minutes * 60.0 + seconds
        elif len(parts) == 3:
            hours, minutes, seconds = float(parts[0]), float(parts[1]), float(parts[2])
            value = hours * 3600.0 + minutes * 60.0 + seconds
        else:
            raise ValueError(f"Unsupported timestamp format: {ts!r}")
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp string: {ts!r}") from exc

    value = max(0.0, value)
    if max_seconds is not None:
        value = min(value, max_seconds)
    return round(value, 3)


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SubRip (.srt) subtitles."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _safe_parse_ts(ts: str, max_seconds: float) -> float:
    try:
        return parse_timestamp_seconds(ts, max_seconds=max_seconds)
    except ValueError:
        return 0.0


def merge_chunk_results(
    chunks: list[tuple[ChunkSpec, ChunkTranscript]],
) -> list[MergedSegment]:
    """Offset relative chunk timestamps and deduplicate fallback overlap boundaries."""
    ordered = sorted(chunks, key=lambda item: item[0].index)
    merged: list[MergedSegment] = []

    for pos, (spec, transcript) in enumerate(ordered):
        lower_cutoff: float | None = None
        if spec.overlap_with_prev > 0:
            lower_cutoff = spec.start_sec + spec.overlap_with_prev * 0.5

        upper_cutoff: float | None = None
        if pos + 1 < len(ordered):
            next_spec = ordered[pos + 1][0]
            if next_spec.overlap_with_prev > 0:
                upper_cutoff = next_spec.start_sec + next_spec.overlap_with_prev * 0.5

        chunk_dur = spec.duration_sec
        for seg in transcript.segments:
            text = seg.text.strip()
            if not text:
                continue

            rel_start = _safe_parse_ts(seg.start_time, max_seconds=chunk_dur)
            rel_end = _safe_parse_ts(seg.end_time, max_seconds=chunk_dur)
            if rel_end < rel_start:
                rel_end = rel_start

            abs_start = round(spec.start_sec + rel_start, 3)
            abs_end = round(spec.start_sec + rel_end, 3)
            midpoint = (abs_start + abs_end) * 0.5

            if lower_cutoff is not None and midpoint < lower_cutoff:
                continue
            if upper_cutoff is not None and midpoint >= upper_cutoff:
                continue

            speaker = seg.speaker.strip() if seg.speaker else None
            merged.append(
                MergedSegment(
                    id=len(merged) + 1,
                    start_seconds=abs_start,
                    end_seconds=abs_end,
                    start_timestamp=format_timestamp(abs_start),
                    end_timestamp=format_timestamp(abs_end),
                    speaker=speaker or None,
                    text=text,
                )
            )

    return merged


def write_json_transcript(
    out_path: Path,
    source_rel_path: str,
    duration_seconds: float,
    model: str,
    segments: list[MergedSegment],
    language: str = "auto",
) -> None:
    """Write structured JSON transcript with metadata, segments, and full_text."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_file": source_rel_path,
        "duration_seconds": round(duration_seconds, 3),
        "duration_formatted": format_timestamp(duration_seconds),
        "language": language,
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "segment_count": len(segments),
        "segments": [asdict(seg) for seg in segments],
        "full_text": "\n".join(seg.text for seg in segments),
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_markdown_transcript(
    out_path: Path,
    source_rel_path: str,
    duration_seconds: float,
    model: str,
    segments: list[MergedSegment],
    language: str = "auto",
) -> None:
    """Write human-readable Markdown transcript with timestamps and speaker tags."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {Path(source_rel_path).stem}",
        "",
        f"- **Source**: `{source_rel_path}`",
        f"- **Duration**: `{format_timestamp(duration_seconds)}`",
        f"- **Language**: `{language}`",
        f"- **Model**: `{model}`",
        f"- **Segments**: {len(segments)}",
        "",
        "---",
        "",
    ]
    for seg in segments:
        ts = f"**[{seg.start_timestamp} - {seg.end_timestamp}]**"
        speaker_part = f" *({seg.speaker})*" if seg.speaker else ""
        lines.append(f"{ts}{speaker_part}: {seg.text}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_text_transcript(
    out_path: Path,
    segments: list[MergedSegment],
) -> None:
    """Write clean plain-text transcript."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    speakers = {seg.speaker for seg in segments if seg.speaker}
    include_speaker = len(speakers) > 1
    lines: list[str] = []
    for seg in segments:
        if include_speaker and seg.speaker:
            lines.append(f"{seg.speaker}: {seg.text}")
        else:
            lines.append(seg.text)
    out_path.write_text("\n\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_srt_transcript(
    out_path: Path,
    segments: list[MergedSegment],
) -> None:
    """Write standard SubRip (.srt) subtitle file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    speakers = {seg.speaker for seg in segments if seg.speaker}
    include_speaker = len(speakers) > 1
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start_srt = format_srt_timestamp(seg.start_seconds)
        end_secs = max(seg.end_seconds, seg.start_seconds + 0.5)
        end_srt = format_srt_timestamp(end_secs)
        body = f"[{seg.speaker}] {seg.text}" if (include_speaker and seg.speaker) else seg.text
        blocks.append(f"{idx}\n{start_srt} --> {end_srt}\n{body}")
    out_path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


_RTL_CHAR_RE = re.compile(r"[\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF\u200F\u061C]")


def _contains_rtl(text: str) -> bool:
    return bool(_RTL_CHAR_RE.search(text))


def _set_paragraph_rtl(paragraph) -> None:
    """Mark a Word paragraph as right-to-left (bidi) and right-aligned."""
    p_pr = paragraph._p.get_or_add_pPr()
    if p_pr.find(qn("w:bidi")) is None:
        p_pr.append(OxmlElement("w:bidi"))
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT


def write_docx_transcript(
    out_path: Path,
    source_rel_path: str,
    duration_seconds: float,
    model: str,
    segments: list[MergedSegment],
    language: str = "auto",
) -> None:
    """Write formatted Microsoft Word (.docx) transcript with RTL support."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)
    r_pr = normal_style.element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:cs"), "Tahoma")

    title_text = Path(source_rel_path).stem
    heading = doc.add_heading(title_text, level=1)
    if _contains_rtl(title_text):
        _set_paragraph_rtl(heading)

    metadata_rows = [
        ("Source", source_rel_path),
        ("Duration", format_timestamp(duration_seconds)),
        ("Language", language),
        ("Model", model),
        ("Segments", str(len(segments))),
    ]
    for label, value in metadata_rows:
        meta_p = doc.add_paragraph()
        meta_p.paragraph_format.space_before = Pt(0)
        meta_p.paragraph_format.space_after = Pt(2)
        key_run = meta_p.add_run(f"{label}: ")
        key_run.bold = True
        key_run.font.size = Pt(10)
        val_run = meta_p.add_run(value)
        val_run.font.size = Pt(10)
        val_run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    divider = doc.add_paragraph()
    divider.paragraph_format.space_before = Pt(4)
    divider.paragraph_format.space_after = Pt(8)
    div_p_pr = divider._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "CBD5E1")
    p_bdr.append(bottom)
    div_p_pr.append(p_bdr)

    for seg in segments:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        if _contains_rtl(seg.text):
            _set_paragraph_rtl(p)

        ts_run = p.add_run(f"[{seg.start_timestamp} - {seg.end_timestamp}]")
        ts_run.bold = True
        ts_run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

        if seg.speaker:
            sp_run = p.add_run(f" ({seg.speaker})")
            sp_run.italic = True
            sp_run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        p.add_run(f": {seg.text}")

    doc.save(out_path)


def load_transcript_json(json_path: Path, default_source_rel_path: str) -> ExistingTranscript | None:
    """Load an existing structured JSON transcript for exporting missing formats."""
    if not json_path.exists() or json_path.stat().st_size == 0:
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        raw_segments = data["segments"]
        if not isinstance(raw_segments, list):
            return None
        segments: list[MergedSegment] = []
        for idx, item in enumerate(raw_segments, start=1):
            start_sec = float(item["start_seconds"])
            end_sec = float(item["end_seconds"])
            segments.append(
                MergedSegment(
                    id=int(item.get("id", idx)),
                    start_seconds=start_sec,
                    end_seconds=end_sec,
                    start_timestamp=str(item.get("start_timestamp") or format_timestamp(start_sec)),
                    end_timestamp=str(item.get("end_timestamp") or format_timestamp(end_sec)),
                    speaker=item.get("speaker") or None,
                    text=str(item["text"]),
                )
            )
        return ExistingTranscript(
            source_rel_path=str(data.get("source_file") or default_source_rel_path),
            duration_seconds=float(data["duration_seconds"]),
            model=str(data.get("model") or "unknown"),
            language=str(data.get("language") or "auto"),
            segments=segments,
        )
    except Exception:
        return None


def write_index_markdown(
    out_path: Path,
    summaries: list[TranscriptSummary],
    model: str,
) -> None:
    """Write top-level transcripts/index.md summarizing all transcribed files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_dur = sum(item.duration_seconds for item in summaries)
    lines = [
        "# Transcripts Index",
        "",
        f"- **Files transcribed**: {len(summaries)}",
        f"- **Total duration**: `{format_timestamp(total_dur)}`",
        f"- **Default model**: `{model}`",
        "",
        "| Source File | Duration | Segments | Outputs |",
        "|---|---:|---:|---|",
    ]
    for item in summaries:
        links: list[str] = []
        format_pairs = [
            ("Markdown", item.md_rel_path),
            ("JSON", item.json_rel_path),
            ("TXT", item.txt_rel_path),
            ("SRT", item.srt_rel_path),
            ("DOCX", item.docx_rel_path),
        ]
        for label, rel in format_pairs:
            if rel:
                links.append(f"[{label}]({rel.replace(chr(92), '/')})")
        for label, rel in item.extra_links.items():
            links.append(f"[{label}]({rel.replace(chr(92), '/')})")
        outputs_col = " · ".join(links) if links else "-"
        lines.append(
            f"| `{item.source_rel_path}` | `{format_timestamp(item.duration_seconds)}` "
            f"| {item.segment_count} | {outputs_col} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
