"""Audio-First Dynamic Timing & Multilingual Broadcast Mastering (`-14 LUFS` + `sidechaincompress`).

Supports:
  - `edge_tts`: 75+ languages natively (Telugu, Hindi, Tamil, English, Arabic, Japanese, Spanish, etc.).
  - `elevenlabs`: ElevenLabs `eleven_multilingual_v2` REST API when `ELEVENLABS_API_KEY` is set.
  - `kokoro`: Local `kokoro-onnx` synthesis with automatic fallback to `edge_tts`.
  - `synthetic`: Fast offline cadence-envelope tone for deterministic unit/dry-run testing without network.

Zero-Drift Sync Rule:
  Every scene WAV is padded with a natural breath pause (`0.3s–0.5s`) and measured with `ffprobe`
  so `scene.locked_audio_duration_sec` dictates the exact visual render length before visuals render.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from config import count_spoken_units, get_language_spec

HUMAN_VO_FILTER_CONFIG: dict[str, float | int] = {
    "highpass_hz": 75,
    "denoise_nf_db": -28,
    "denoise_nr_db": 6,
    "warmth_eq_hz": 220,
    "warmth_eq_gain_db": 1.5,
    "presence_eq_hz": 3200,
    "presence_eq_gain_db": 1.0,
    "comp_threshold_db": -22,
    "comp_ratio": 2.0,
    "comp_attack_ms": 15,
    "comp_release_ms": 120,
    "comp_knee_db": 6,
    "target_lufs": -16.0,
    "target_tp_db": -1.0,
    "target_lra": 11,
}


def build_human_vo_filter_chain(config: dict | None = None) -> str:
    """Build gentle human-preserving FFmpeg vocal mastering chain (~75Hz HPF, light denoise,
    warmth EQ, soft compression, -16 LUFS / -1.0 dBTP) preserving breath and natural emotion.
    """
    cfg = {**HUMAN_VO_FILTER_CONFIG, **(config or {})}
    return (
        f"highpass=f={int(cfg['highpass_hz'])},"
        f"afftdn=nf={int(cfg['denoise_nf_db'])}:nr={int(cfg['denoise_nr_db'])},"
        f"equalizer=f={int(cfg['warmth_eq_hz'])}:t=q:w=1.2:g={float(cfg['warmth_eq_gain_db']):.1f},"
        f"equalizer=f={int(cfg['presence_eq_hz'])}:t=q:w=1.5:g={float(cfg['presence_eq_gain_db']):.1f},"
        f"acompressor=threshold={int(cfg['comp_threshold_db'])}dB:ratio={float(cfg['comp_ratio']):.1f}"
        f":attack={int(cfg['comp_attack_ms'])}:release={int(cfg['comp_release_ms'])}:knee={int(cfg['comp_knee_db'])},"
        f"loudnorm=I={float(cfg['target_lufs']):.1f}:TP={float(cfg['target_tp_db']):.1f}:LRA={int(cfg['target_lra'])}"
    )


def validate_human_vo_filter(filter_chain: str) -> dict:
    """Regression guard rejecting harsh/robotic voiceover filters (aggressive denoise, brickwall ratio, high HPF)."""
    fc = (filter_chain or "").strip()
    issues: list[str] = []

    m_hp = re.search(r"highpass=f=(\d+(?:\.\d+)?)", fc)
    if m_hp:
        hp = float(m_hp.group(1))
        if hp > 130.0:
            issues.append(f"High-pass too aggressive ({hp} Hz > 130 Hz) — strips vocal chest warmth.")
    else:
        issues.append("Missing gentle high-pass rumble filter (~75 Hz).")

    m_nr = re.search(r"afftdn=[^\s,]*nr=(\d+(?:\.\d+)?)", fc)
    if m_nr:
        nr = float(m_nr.group(1))
        if nr > 11.0:
            issues.append(f"Noise reduction too heavy (nr={nr} > 11) — introduces metallic/robotic artifacts.")

    m_ratio = re.search(r"acompressor=[^\s,]*ratio=(\d+(?:\.\d+)?)", fc)
    if m_ratio:
        ratio = float(m_ratio.group(1))
        if ratio > 3.5:
            issues.append(f"Compression ratio too steep ({ratio}:1 > 3.5:1) — crushes human breath dynamics.")

    if any(tok in fc.lower() for tok in ("asetrate", "rubberband", "agate")):
        issues.append("Robotic pitch/gate filter detected — unsafe for natural human narration.")

    m_ln = re.search(r"loudnorm=I=(-?\d+(?:\.\d+)?):TP=(-?\d+(?:\.\d+)?)", fc)
    if not m_ln:
        issues.append("Missing -16 LUFS / -1.0 dBTP broadcast loudnorm target.")
    else:
        lufs, tp = float(m_ln.group(1)), float(m_ln.group(2))
        if not (-18.0 <= lufs <= -13.0) or tp > -0.5:
            issues.append(f"Loudnorm target out of range (I={lufs}, TP={tp}).")

    return {"ok": len(issues) == 0, "issues": issues}


def probe_media_duration(path: str | Path) -> float:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return round(float(r.stdout.strip() or 0.0), 3)


def _generate_offline_cadence_wav(text: str, lang: str, out_wav: Path, sr: int = 48000) -> None:
    """Deterministic spoken-cadence pleasant voice-band envelope when offline or running dry-run tests."""
    spec = get_language_spec(lang)
    units = max(2, count_spoken_units(text, lang))
    dur = max(1.8, round((units / max(70, spec.wpm)) * 60.0, 2))
    n = int(dur * sr)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    # Soft syllabic amplitude modulation @ ~3.8 Hz so sidechaincompress & loudnorm see realistic speech dynamics
    env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 3.8 * t)
    sig = (0.12 * env * (np.sin(2.0 * math.pi * 195.0 * t) + 0.4 * np.sin(2.0 * math.pi * 390.0 * t))).astype(np.float32)
    fade = min(int(0.05 * sr), n // 6)
    if fade > 0:
        sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    sf.write(str(out_wav), sig, sr, subtype="PCM_16")


def _tts_elevenlabs(text: str, raw_audio_out: Path) -> bool:
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        return False
    voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb").strip()
    try:
        resp = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            json={"text": text, "model_id": "eleven_multilingual_v2"},
            timeout=90,
        )
        if resp.status_code == 200 and len(resp.content) > 500:
            raw_audio_out.write_bytes(resp.content)
            return True
    except Exception:
        pass
    return False


def _tts_edge(text: str, lang: str, voice_gender: str, raw_audio_out: Path) -> bool:
    """Synthesize neural TTS via `edge-tts --file` (safe for quotes/hyphens/Indic scripts) with 3x retry."""
    spec = get_language_spec(lang)
    voice = spec.edge_voice_male if voice_gender == "male" else spec.edge_voice_female
    clean_txt = (text or "").strip()
    if not clean_txt:
        return False
    txt_file = raw_audio_out.with_suffix(".tts_in.txt")
    txt_file.write_text(clean_txt, encoding="utf-8")
    try:
        for attempt in range(3):
            try:
                r = subprocess.run(
                    [
                        sys.executable, "-m", "edge_tts",
                        "--voice", voice,
                        "--file", str(txt_file),
                        "--write-media", str(raw_audio_out),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=75,
                )
                if r.returncode == 0 and raw_audio_out.exists() and raw_audio_out.stat().st_size > 400:
                    return True
            except Exception:
                pass
            if attempt < 2:
                import time as _t
                _t.sleep(1.5 * (attempt + 1))
        return False
    finally:
        txt_file.unlink(missing_ok=True)


def _tts_kokoro_local(text: str, lang: str, raw_audio_out: Path) -> bool:
    """Use local Kokoro-82M ONNX if local model weights exist on disk (English)."""
    if lang.split("-")[0] != "en":
        return False
    try:
        from kokoro_onnx import Kokoro

        for cand_dir in (Path.home() / ".cache" / "kokoro", Path("models") / "kokoro"):
            m_p = cand_dir / "kokoro-v1.0.onnx"
            v_p = cand_dir / "voices-v1.0.bin"
            if m_p.exists() and v_p.exists():
                kokoro = Kokoro(str(m_p), str(v_p))
                samples, sr = kokoro.create(text, voice="af_heart", speed=1.0, lang="en-us")
                sf.write(str(raw_audio_out), samples, sr)
                return True
    except Exception:
        pass
    return False


def synthesize_scene_audio(
    text: str,
    output_wav: str | Path,
    language: str = "en",
    tts_provider: str = "edge_tts",
    voice_gender: str = "female",
    breath_pause_sec: float = 0.35,
    uploaded_clip_slice: tuple[str, float, float] | None = None,
) -> float:
    """Synthesize (or slice uploaded) scene narration, append `breath_pause_sec`, and return exact `ffprobe` duration."""
    out_p = Path(output_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pause = max(0.0, min(1.5, float(breath_pause_sec)))

    with tempfile.TemporaryDirectory() as tmp:
        raw_media = Path(tmp) / "raw_scene.mp3"
        raw_wav = Path(tmp) / "raw_scene.wav"
        ok = False

        if uploaded_clip_slice is not None:
            src_media, ss, to = uploaded_clip_slice
            vo_af = build_human_vo_filter_chain()
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", f"{ss:.3f}", "-to", f"{to:.3f}", "-i", src_media,
                    "-af", vo_af,
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(raw_wav),
                ],
                check=True,
            )
            ok = raw_wav.exists() and raw_wav.stat().st_size > 400
            src_for_pad = raw_wav
        else:
            if tts_provider == "synthetic":
                _generate_offline_cadence_wav(text, language, raw_wav)
                ok = True
                src_for_pad = raw_wav
            else:
                if tts_provider == "elevenlabs":
                    ok = _tts_elevenlabs(text, raw_media)
                elif tts_provider == "kokoro":
                    ok = _tts_kokoro_local(text, language, raw_wav)
                    if ok:
                        raw_media = raw_wav
                if not ok:
                    ok = _tts_edge(text, language, voice_gender, raw_media)
                if not ok:
                    _generate_offline_cadence_wav(text, language, raw_wav)
                    src_for_pad = raw_wav
                else:
                    src_for_pad = raw_media

        # Normalize sample rate/channels and pad exact breathing pause cleanly via FFmpeg
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(src_for_pad),
                "-af", f"apad=pad_dur={pause:.3f}",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(out_p),
            ],
            check=True,
        )

    return probe_media_duration(out_p)


def master_project_audio(
    scene_wavs: list[str | Path],
    output_m4a: str | Path,
    music_bed_path: str | Path | None = None,
    music_volume: float = 0.22,
    target_lufs: float = -14.0,
) -> dict:
    """Concatenate unlimited scene WAVs via streaming FFmpeg (0 RAM bloat for 30+ min),
    apply optional `sidechaincompress` music ducking, and normalize to `-14 LUFS`.
    """
    out_p = Path(output_m4a)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        concat_txt = Path(tmp) / "audio_concat.txt"
        lines = []
        for w in scene_wavs:
            safe_w = str(Path(w).resolve()).replace("\\", "/")
            lines.append(f"file '{safe_w}'")
        concat_txt.write_text("\n".join(lines), encoding="utf-8")

        voice_concat = Path(tmp) / "voice_concat.wav"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(voice_concat),
            ],
            check=True,
        )
        total_dur = probe_media_duration(voice_concat)

        has_music = bool(music_bed_path and Path(music_bed_path).exists() and music_volume > 0.0)
        if has_music:
            # Trim looped music bed to exact `total_dur` BEFORE sidechaincompress + loudnorm so infinite `-stream_loop -1` never blocks!
            fo_st = max(0.0, total_dur - 2.2)
            fc = (
                f"[0:a]asplit=2[v_main][v_sc];"
                f"[1:a]atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS,volume={music_volume:.3f},lowpass=f=10500,"
                f"afade=t=in:st=0:d=1.5,afade=t=out:st={fo_st:.2f}:d=2.2[m_bed];"
                f"[m_bed][v_sc]sidechaincompress=threshold=0.025:ratio=5:attack=45:release=650[m_duck];"
                f"[v_main][m_duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[aout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(voice_concat),
                    "-stream_loop", "-1", "-i", str(music_bed_path),
                    "-filter_complex", fc,
                    "-map", "[aout]",
                    "-t", f"{total_dur:.3f}",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
                    str(out_p),
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(voice_concat),
                    "-af", f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11",
                    "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
                    str(out_p),
                ],
                check=True,
            )

    final_dur = probe_media_duration(out_p)
    return {"output": str(out_p), "duration_sec": final_dur, "target_lufs": target_lufs}


def _fmt_srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def split_audio_into_n_breath_windows(audio_path: str | Path, n_scenes: int) -> list[tuple[float, float]]:
    """Divide `audio_path` into `n_scenes` contiguous `[t_start, t_end]` windows snapped to real speech breath pauses."""
    total_dur = max(1.0, probe_media_duration(audio_path))
    if n_scenes <= 1:
        return [(0.0, total_dur)]

    with tempfile.TemporaryDirectory() as tmp:
        mono_wav = Path(tmp) / "env.wav"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(audio_path), "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                str(mono_wav),
            ],
            check=True,
        )
        y, sr = sf.read(str(mono_wav), dtype="float32")

    hop = int(0.02 * sr)  # 20ms frames
    nf = max(1, len(y) // hop)
    rms = np.sqrt(np.mean(y[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-10)
    quiet_thresh = float(np.percentile(rms, 28))

    # Collect pause midpoints (>= 0.24s quiet stretches)
    pauses: list[float] = []
    in_q = False
    q0 = 0
    for idx, val in enumerate(rms):
        if val <= quiet_thresh and not in_q:
            in_q, q0 = True, idx
        elif val > quiet_thresh and in_q:
            in_q = False
            if (idx - q0) * 0.02 >= 0.24:
                pauses.append(round(((q0 + idx) * 0.5) * 0.02, 2))

    cuts = [0.0]
    ideal_step = total_dur / n_scenes
    search_radius = min(3.0, ideal_step * 0.38)
    for k in range(1, n_scenes):
        ideal_t = k * ideal_step
        prev_t = cuts[-1] + 1.2
        max_t = total_dur - (n_scenes - k) * 1.2
        cands = [p for p in pauses if max(prev_t, ideal_t - search_radius) <= p <= min(max_t, ideal_t + search_radius)]
        chosen = min(cands, key=lambda p: abs(p - ideal_t)) if cands else round(min(max_t, max(prev_t, ideal_t)), 2)
        cuts.append(chosen)
    cuts.append(round(total_dur, 3))
    return [(cuts[i], cuts[i + 1]) for i in range(n_scenes)]


def build_srt_from_locked_scenes(scenes: list, output_srt: str | Path) -> str:
    """Write zero-drift readable `.srt` subtitle cues synced proportionally to `locked_audio_duration_sec`."""
    out_p = Path(output_srt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cursor = 0.0
    blocks: list[str] = []
    cue_idx = 1
    for sc in scenes:
        dur = max(0.5, float(getattr(sc, "locked_audio_duration_sec", None) or getattr(sc, "estimated_duration_sec", 4.0)))
        txt = getattr(sc, "narration", "").strip()
        words = txt.split()
        if len(words) > 12:
            chunk_sz = 10
            chunks = [" ".join(words[i : i + chunk_sz]) for i in range(0, len(words), chunk_sz)]
            total_w = max(1, len(words))
            sub_cursor = cursor
            for chunk_str in chunks:
                cw = max(1, len(chunk_str.split()))
                c_dur = dur * (cw / total_w)
                en_c = sub_cursor + c_dur
                blocks.append(f"{cue_idx}\n{_fmt_srt_ts(sub_cursor)} --> {_fmt_srt_ts(max(sub_cursor + 0.2, en_c - 0.06))}\n{chunk_str}\n")
                cue_idx += 1
                sub_cursor = en_c
        else:
            st, en = cursor, cursor + dur
            blocks.append(f"{cue_idx}\n{_fmt_srt_ts(st)} --> {_fmt_srt_ts(max(st + 0.2, en - 0.1))}\n{txt}\n")
            cue_idx += 1
        cursor += dur
    out_p.write_text("\n".join(blocks), encoding="utf-8")
    return str(out_p)


def extract_speech_phrase_windows(
    audio_path: str | Path,
    min_sec: float = 3.0,
    max_sec: float = 5.0,
) -> list[tuple[float, float]]:
    """Partition `audio_path` into contiguous `[start, end]` speech phrase windows capped at `min_sec..max_sec`
    for dynamic 3-5s micro-shot pacing synced to natural speech breaths.
    """
    import math

    total_dur = max(0.25, probe_media_duration(audio_path))
    min_d = max(1.0, float(min_sec))
    max_d = max(min_d, float(max_sec))
    if total_dur <= max_d:
        return [(0.0, round(total_dur, 3))]

    pauses: list[float] = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mono_wav = Path(tmp) / "phrase_env.wav"
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(audio_path), "-vn", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                    str(mono_wav),
                ],
                check=True,
            )
            y, sr = sf.read(str(mono_wav), dtype="float32")
        hop = max(1, int(0.02 * sr))
        nf = max(1, len(y) // hop)
        rms = np.sqrt(np.mean(y[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-10)
        quiet_thresh = float(np.percentile(rms, 28))
        in_q, q0 = False, 0
        for idx, val in enumerate(rms):
            if val <= quiet_thresh and not in_q:
                in_q, q0 = True, idx
            elif val > quiet_thresh and in_q:
                in_q = False
                if (idx - q0) * 0.02 >= 0.14:
                    pauses.append(round(((q0 + idx) * 0.5) * 0.02, 3))
    except Exception:
        pauses = []

    windows: list[tuple[float, float]] = []
    cursor = 0.0
    target_mid = (min_d + max_d) * 0.5
    while cursor < total_dur - 0.15:
        rem = total_dur - cursor
        if rem <= max_d:
            windows.append((round(cursor, 3), round(total_dur, 3)))
            break
        hi = min(total_dur - 0.5, cursor + max_d)
        lo = min(hi, cursor + min_d)
        cands = [p for p in pauses if lo <= p <= hi]
        if cands:
            next_cut = min(cands, key=lambda p: abs(p - (cursor + target_mid)))
        else:
            n_rem = max(2, int(math.ceil(rem / max_d)))
            next_cut = round(cursor + (rem / n_rem), 3)
        next_cut = min(round(total_dur, 3), max(round(cursor + 0.5, 3), next_cut))
        windows.append((round(cursor, 3), next_cut))
        cursor = next_cut
    return windows


def refine_human_voiceover_file(
    input_audio: str | Path,
    output_wav: str | Path,
    config: dict | None = None,
    min_phrase_sec: float = 3.0,
    max_phrase_sec: float = 5.0,
) -> dict:
    """Refine uploaded human voiceover (`.wav/.mp3/.m4a/.ogg`) with non-robotic mastering
    (`highpass=75Hz`, light `afftdn`, warmth EQ, soft compression, `-16 LUFS / -1.0 dBTP`)
    while preserving natural breath & emotion, and extract 3-5s phrase windows.
    """
    src_p = Path(input_audio)
    out_p = Path(output_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not src_p.exists():
        raise FileNotFoundError(f"Voiceover file not found: {src_p}")

    filter_chain = build_human_vo_filter_chain(config)
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src_p),
            "-vn",
            "-af", filter_chain,
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(out_p),
        ],
        check=True,
    )
    dur = probe_media_duration(out_p)
    phrases = extract_speech_phrase_windows(out_p, min_sec=min_phrase_sec, max_sec=max_phrase_sec)
    return {
        "raw_path": str(src_p),
        "refined_path": str(out_p),
        "duration_sec": dur,
        "filter_chain": filter_chain,
        "sample_rate": 48000,
        "channels": 2,
        "phrase_windows": phrases,
    }
