"""Multilingual Audio & Transcript Ingestor (`faster-whisper` int8 + Cloud APIs + `.srt/.vtt/.txt`).

VRAM & Memory Safety Rules for 6 GB GPUs and 30–60 Minute Audio:
  - Audio is decoded via FFmpeg into bounded 10-minute (`600s`) 16 kHz mono WAV chunks (avoids PyAV bugs
    and caps host RAM to < 40 MB per chunk).
  - `faster-whisper` runs in `int8` quantization (GPU if safe, automatic CPU fallback) and explicitly
    unloads model weights + calls `gc.collect()` and `torch.cuda.empty_cache()` in `finally:`.
  - Optional Cloud Transcription (`gemini` via `google-genai` or `openai` Whisper REST API).
  - Supports multi-language inputs (Telugu, Hindi, Tamil, English, 99+ Whisper languages) + optional translation.
"""
from __future__ import annotations

import gc
import os
import re
import subprocess
import tempfile
from pathlib import Path

import requests
import soundfile as sf

from .language_utils import detect_language_safe, normalize_unicode, translate_text

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4", ".webm", ".aac"}
TRANSCRIPT_EXTS = {".txt", ".srt", ".vtt"}

TIME_ARROW_RE = re.compile(
    r"(\d{1,2}:)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d{1,2}:)?(\d{2}):(\d{2})[.,](\d{3})"
)


def _to_sec(h: str | None, m: str, s: str, ms: str) -> float:
    hrs = int(h.rstrip(":")) if h else 0
    return round(hrs * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0, 3)


def _read_text_any_encoding(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_subtitle_or_text(path: Path) -> list[dict]:
    """Parse `.srt`, `.vtt`, or `.txt` in any language into timestamped segments."""
    content = normalize_unicode(_read_text_any_encoding(path))
    ext = path.suffix.lower()

    if ext in (".srt", ".vtt"):
        segments: list[dict] = []
        blocks = re.split(r"\n\s*\n", content)
        for blk in blocks:
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if not lines or lines[0].upper().startswith("WEBVTT"):
                continue
            m = None
            txt_start_idx = 0
            for idx, ln in enumerate(lines[:3]):
                m = TIME_ARROW_RE.search(ln)
                if m:
                    txt_start_idx = idx + 1
                    break
            if not m:
                continue
            st = _to_sec(m.group(1), m.group(2), m.group(3), m.group(4))
            en = _to_sec(m.group(5), m.group(6), m.group(7), m.group(8))
            txt = re.sub(r"<[^>]+>", "", " ".join(lines[txt_start_idx:])).strip()
            if txt:
                segments.append({"start": st, "end": max(st + 0.2, en), "text": txt, "words": []})
        if segments:
            return segments

    # Plain `.txt` fallback: split cleanly by paragraph / sentence with estimated reading timestamps
    paras = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]
    if not paras and content:
        paras = [content]
    cursor = 0.0
    out: list[dict] = []
    for p in paras:
        est_dur = max(3.0, round(len(p.split()) / 2.3, 2))
        out.append({"start": round(cursor, 2), "end": round(cursor + est_dur, 2), "text": p, "words": []})
        cursor += est_dur
    return out


def _probe_audio_duration(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip() or 0.0)


def _transcribe_faster_whisper(
    audio_path: Path,
    source_language: str | None = None,
    model_size: str = "small",
    prefer_gpu: bool = False,
) -> tuple[list[dict], str]:
    """Chunked 16kHz int8 faster-whisper transcription with guaranteed VRAM/RAM teardown."""
    from faster_whisper import WhisperModel

    total_dur = max(0.1, _probe_audio_duration(audio_path))
    lang_arg = None if (not source_language or source_language == "auto") else source_language.split("-")[0]

    device = "cpu"
    if prefer_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                if free_b > 2_200_000_000:
                    device = "cuda"
        except Exception:
            device = "cpu"

    model = None
    segments_all: list[dict] = []
    detected_lang = lang_arg or "en"
    chunk_sec = 600.0  # 10-minute bounded memory windows

    try:
        try:
            model = WhisperModel(model_size, device=device, compute_type="int8", cpu_threads=4)
        except Exception:
            device = "cpu"
            model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=4)

        with tempfile.TemporaryDirectory() as tmp:
            offset = 0.0
            chunk_idx = 0
            while offset < total_dur:
                wav_chunk = Path(tmp) / f"chunk_{chunk_idx:03d}.wav"
                subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", f"{offset:.3f}", "-t", f"{chunk_sec:.3f}",
                        "-i", str(audio_path), "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                        str(wav_chunk),
                    ],
                    check=True,
                )
                audio_arr, _ = sf.read(str(wav_chunk), dtype="float32")
                if len(audio_arr) > 800:
                    segs, info = model.transcribe(
                        audio_arr,
                        language=lang_arg,
                        beam_size=3,
                        vad_filter=True,
                        word_timestamps=True,
                    )
                    if chunk_idx == 0 and getattr(info, "language", None):
                        detected_lang = info.language
                    for s in segs:
                        txt = normalize_unicode(s.text)
                        if not txt:
                            continue
                        words = [
                            {
                                "word": w.word.strip(),
                                "start": round(offset + float(w.start), 3),
                                "end": round(offset + float(w.end), 3),
                            }
                            for w in (s.words or [])
                            if w.word and w.word.strip()
                        ]
                        segments_all.append({
                            "start": round(offset + float(s.start), 3),
                            "end": round(offset + float(s.end), 3),
                            "text": txt,
                            "words": words,
                        })
                del audio_arr
                offset += chunk_sec
                chunk_idx += 1
    finally:
        # Strict 6 GB VRAM & RAM unload immediately after transcription
        del model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return segments_all, detected_lang


def _transcribe_cloud(audio_path: Path, provider: str, source_language: str | None) -> tuple[list[dict], str]:
    """Optional fast cloud transcription via OpenAI Whisper API or Gemini Audio API."""
    if provider == "openai" and os.environ.get("OPENAI_API_KEY"):
        key = os.environ["OPENAI_API_KEY"].strip()
        with open(audio_path, "rb") as fh:
            data = {"model": "whisper-1", "response_format": "verbose_json"}
            if source_language and source_language != "auto":
                data["language"] = source_language.split("-")[0]
            resp = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {key}"},
                files={"file": (audio_path.name, fh)},
                data=data,
                timeout=300,
            )
            resp.raise_for_status()
            payload = resp.json()
        segs = [
            {
                "start": round(float(s.get("start", 0.0)), 3),
                "end": round(float(s.get("end", 0.0)), 3),
                "text": normalize_unicode(s.get("text", "")),
                "words": [],
            }
            for s in payload.get("segments", [])
            if s.get("text", "").strip()
        ]
        return segs, payload.get("language", source_language or "en")

    if provider == "gemini" and os.environ.get("GEMINI_API_KEY"):
        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
        up = client.files.upload(file=str(audio_path))
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                up,
                "Transcribe this audio accurately in its original spoken language using SRT format with timestamps.",
            ],
        )
        with tempfile.NamedTemporaryFile("w", suffix=".srt", encoding="utf-8", delete=False) as tf:
            tf.write(resp.text or "")
            tmp_srt = Path(tf.name)
        try:
            segs = parse_subtitle_or_text(tmp_srt)
        finally:
            tmp_srt.unlink(missing_ok=True)
        joined = " ".join(s["text"] for s in segs[:10])
        return segs, detect_language_safe(joined, default=source_language or "en")

    return _transcribe_faster_whisper(audio_path, source_language=source_language)


def ingest_audio_or_transcript(
    file_path: str | Path,
    backend: str = "faster_whisper",
    source_language: str | None = "auto",
    target_language: str | None = None,
    whisper_model_size: str = "small",
    prefer_gpu: bool = False,
) -> dict:
    """Ingest audio (`.mp3/.wav/.m4a/.ogg/.flac/.mp4`) or transcript (`.txt/.srt/.vtt`) in any language."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    ext = path.suffix.lower()
    if ext in TRANSCRIPT_EXTS:
        segments = parse_subtitle_or_text(path)
        sample_txt = " ".join(s["text"] for s in segments[:15])
        detected_lang = detect_language_safe(sample_txt, default="en")
        source_kind = "transcript"
        duration_sec = round(max((s["end"] for s in segments), default=0.0), 2)
    elif ext in AUDIO_EXTS:
        duration_sec = round(_probe_audio_duration(path), 2)
        if backend in ("gemini", "openai"):
            segments, detected_lang = _transcribe_cloud(path, backend, source_language)
        else:
            segments, detected_lang = _transcribe_faster_whisper(
                path, source_language=source_language, model_size=whisper_model_size, prefer_gpu=prefer_gpu
            )
        source_kind = "audio"
    else:
        raise ValueError(f"Unsupported audio/transcript extension: {ext}")

    translated_any = False
    if target_language and target_language.lower() not in ("auto", "same", detected_lang):
        for seg in segments:
            orig = seg["text"]
            tr = translate_text(orig, target_language, source_lang=detected_lang)
            if tr != orig:
                seg["original_text"] = orig
                seg["text"] = tr
                translated_any = True

    return {
        "source_type": source_kind,
        "source_file": path.name,
        "source_path": str(path.resolve()),
        "duration_sec": duration_sec,
        "detected_language": detected_lang,
        "target_language": target_language if translated_any else detected_lang,
        "segments_count": len(segments),
        "segments": segments,
    }
