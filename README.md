# gemini-transcribe

A resumable CLI for transcribing long audio and video recordings using FFmpeg and Google's Gemini API.

Built to handle real-world multi-hour recordings (lectures, meetings, interviews, `.mp4` videos, `.wav`, `.m4a`, etc.) without timing out, hitting the 2 GB file upload limit, or losing progress halfway through a batch.

## Why this exists

Sending a 2-hour recording or an 8 GB `.mp4` straight to an LLM usually runs into three problems:

1. **File size and timeout limits** — large videos waste bandwidth and fail uploads.
2. **Tail truncation and timestamp drift** — models often lose timestamp accuracy or stop early near the end of long single-shot audio.
3. **Free-tier rate limits** — hitting a daily per-model quota (`429`) mid-file normally wastes everything processed so far.

This tool fixes all three:

- **Audio extraction & silence-aware chunking**: Uses `ffmpeg` to extract 16 kHz mono MP3 audio and split recordings into ~8-minute chunks at natural pauses (falling back to a short overlap if no pause is found).
- **Audio enhancement before ASR**: Enhances each extracted chunk via `POST /enhance/` (DeepFilterNet2) at `http://80.191.92.187:8040` before sending it to ASR (use `--no-enhance` to skip).
- **Dual ASR backends**: Use Google Gemini (default) or the self-hosted Quds ONNX model (`hojreh/Quds-v4-onnx`) via `--asr-backend quds` (no Gemini API key required).
- **Automatic tail recovery**: If a model stops early before the end of a chunk, the missing tail is automatically extracted, enhanced, transcribed, and stitched back in.
- **Checkpoint caching**: Every finished chunk is saved under `.transcription_cache/`. Interrupted runs pick up right where they left off.
- **Automatic model fallback**: When a model hits a daily/free-tier quota (`429`) or returns `404`, it automatically switches to the next available Gemini model and keeps going without re-uploading completed chunks.
- **Multiple output formats**: Generates Markdown (`.md`), structured JSON (`.json`), plain text (`.txt`), SubRip subtitles (`.srt`), and Word documents (`.docx`) with RTL support, plus an `index.md` summary.

---

## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **FFmpeg & FFprobe** installed and available on `PATH`:
  - Windows: `winget install Gyan.FFmpeg`
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
- A **Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey)

---

## Quick Start

1. **Clone and install dependencies**
   ```bash
   git clone <your-repo-url>
   cd transcription_project
   uv sync
   ```

2. **Configure your API key**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and paste your key:
   ```dotenv
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

3. **Add your audio/video files**

   Drop files into `./voices` (subfolders are preserved in `./transcripts`). Supported extensions: `.mp4`, `.m4a`, `.wav`, `.mp3`, `.ogg`, `.flac`, `.webm`.

4. **Preview the chunk plan (no API calls)**
   ```bash
   uv run python main.py --dry-run
   ```

5. **Run transcription**
   ```bash
   uv run python main.py
   ```

---

## Common Usage Examples

```bash
# Transcribe a single matching file first
uv run python main.py -f "lecture-01"

# Specify language and extra domain hints
uv run python main.py -l "Persian with English technical terms" --instructions "Speakers are discussing FastAPI and Docker."

# Export all supported formats (Markdown, JSON, plain text, SRT subtitles, Word DOCX)
uv run python main.py --formats md,json,txt,srt,docx

# Or add Word (.docx) output alongside the default formats (also exported from existing JSON without re-transcribing)
uv run python main.py --docx

# Use custom input/output directories
uv run python main.py -i ./recordings -o ./out

# List Gemini models available to your API key
uv run python main.py --list-models

# Stick strictly to one model without automatic fallback
uv run python main.py -m gemini-3.5-flash --no-auto-fallback

# Use self-hosted Quds ASR (hojreh/Quds-v4-onnx only) instead of Gemini
uv run python main.py --asr-backend quds

# Split chunking+enhancing and transcribing into two separate steps:
# 1) Chunk and enhance only (writes manifest.json in .transcription_cache/; no ASR key needed)
uv run python main.py prepare -f "lecture-01" --chunk-minutes 0.5
# 2) Transcribe already-prepared chunks only (skips /enhance/, keeps cache for re-transcription)
uv run python main.py transcribe -f "lecture-01" --asr-backend quds --formats md,json,docx

# Skip audio enhancement before ASR
uv run python main.py --no-enhance
```

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `-i`, `--input` | `voices` | Input directory containing media files (`--voices-dir` also accepted) |
| `-o`, `--output` | `transcripts` | Output directory mirroring input folders (`--output-dir` also accepted) |
| `-m`, `--model` | `gemini-3.5-flash` (Gemini) / `hojreh/Quds-v4-onnx` (Quds) | Primary model name (`quds` backend allows `hojreh/Quds-v4-onnx` only) |
| `--asr-backend` | `gemini` | ASR backend: `gemini` or `quds` (`/api/v1/asr`) |
| `--api-base-url` | `http://80.191.92.187:8040` | Base URL for `/enhance/` and `/api/v1/asr` |
| `--no-enhance` | `false` | Skip audio enhancement via `/enhance/` before ASR |
| `--api-timeout` | `300.0` | HTTP timeout (seconds) for enhancement and Quds ASR requests |
| `-l`, `--language` | `auto` | Spoken language hint (`auto` detects language automatically) |
| `--instructions` | `None` | Extra prompt notes (speaker names, glossary, formatting hints) |
| `--formats` | `md,json` | Comma-separated outputs from `md,json,txt,srt,docx` (when omitted interactively, prompts whether to also export `.docx`) |
| `--docx` | `false` | Also generate Word (`.docx`) transcript output |
| `--fallback-models` | Curated list | Custom comma-separated fallback model chain |
| `--no-auto-fallback` | `false` | Disable automatic model switching on `429`/`404` |
| `--no-discover-models` | `false` | Skip querying the API for extra models if curated ones exhaust |
| `--chunk-minutes` | `8.0` | Target chunk length in minutes |
| `--concurrency` | `3` | Max parallel chunk requests per file |
| `-f`, `--file` | `None` | Substring filter on relative file paths |
| `--list-models` | `false` | Show compatible Gemini models for your key and exit |
| `--dry-run` | `false` | Probe durations and print the chunk plan without calling Gemini |
| `--force` | `false` | Ignore cached checkpoints and existing outputs |
| `--keep-cache` | `false` | Keep extracted MP3 chunks in `.transcription_cache/` after completion |

---

## Output Formats

- **Markdown (`.md`)**: Session metadata plus timestamped lines (`**[HH:MM:SS - HH:MM:SS]** *(Speaker)*: ...`).
- **JSON (`.json`)**: Full metadata, `segments` array (`id`, `start_seconds`, `end_seconds`, `start_timestamp`, `end_timestamp`, `speaker`, `text`), and `full_text`.
- **Plain text (`.txt`)**: Clean readable text without timestamps.
- **Subtitles (`.srt`)**: Standard SubRip timestamps (`HH:MM:SS,mmm --> HH:MM:SS,mmm`) ready for video players.
- **Word Document (`.docx`)**: Formatted Microsoft Word transcript with metadata header, timestamps, speaker labels, and automatic RTL paragraph direction for Persian/Arabic text. If `.json` already exists, `.docx` is generated directly without re-calling Gemini.
- **`index.md`**: Top-level summary table linking all transcribed files in the output directory.

---

## Development

Run the test suite:
```bash
uv run pytest -v
```

---

## License

Released under the [MIT License](LICENSE).
