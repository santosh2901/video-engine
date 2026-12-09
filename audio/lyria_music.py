"""Lyria Adaptive Background Score Generator & -22 to -26 LUFS Voiceover Ducking Mixer."""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

from config import get_colab_config, is_cloud_api_allowed
from .tts_pipeline import probe_media_duration

DEFAULT_LYRIA_NEGATIVE_PROMPT = "vocals, singing, speech, lyrics, harsh distortion, clipping"

BEAT_MOOD_PRESETS: dict[str, dict] = {
    "Hook": {
        "mood_prompt": "intriguing acoustic strings and soft mallet pulse, warm storytelling tension, instrumental only",
        "tempo_bpm": 108,
        "roots_hz": (146.83, 174.61, 220.00, 196.00),
    },
    "Setup": {
        "mood_prompt": "gentle bansuri flute, tanpura drone, warm wooden marimba, serene evening atmosphere, instrumental only",
        "tempo_bpm": 84,
        "roots_hz": (130.81, 164.81, 196.00, 146.83),
    },
    "Plan": {
        "mood_prompt": "playful pizzicato strings, light tabla tap, clever mischievous groove, instrumental only",
        "tempo_bpm": 116,
        "roots_hz": (164.81, 196.00, 246.94, 220.00),
    },
    "Action": {
        "mood_prompt": "driving rhythmic percussion, acoustic guitar ostinato, rising brass swell, cinematic adventure, instrumental only",
        "tempo_bpm": 128,
        "roots_hz": (146.83, 196.00, 220.00, 261.63),
    },
    "Reveal": {
        "mood_prompt": "bright uplifting bells, sweeping chamber strings, triumphant sunrise cadence, instrumental only",
        "tempo_bpm": 112,
        "roots_hz": (196.00, 246.94, 293.66, 261.63),
    },
    "Moral": {
        "mood_prompt": "warm acoustic guitar, soft cello sustain, peaceful resolution chord, instrumental only",
        "tempo_bpm": 76,
        "roots_hz": (130.81, 146.83, 164.81, 130.81),
    },
}


def _synthesize_local_instrumental(
    output_wav: Path,
    duration_sec: float,
    beat_stage: str,
    tempo_bpm: int,
    seed: int,
    sr: int = 48000,
) -> None:
    """Deterministic warm instrumental pad + gentle plucked rhythm when offline or running tests."""
    preset = BEAT_MOOD_PRESETS.get(beat_stage, BEAT_MOOD_PRESETS["Setup"])
    chords = preset["roots_hz"]
    dur = max(1.0, float(duration_sec))
    n = int(dur * sr)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    phase_jit = float(rng.uniform(0.0, math.pi * 0.5))

    beat_sec = 60.0 / max(50, int(tempo_bpm))
    chord_idx = (np.floor(t / (beat_sec * 2.0)).astype(np.int32)) % len(chords)
    root_freq = np.array([chords[i] for i in chord_idx], dtype=np.float32)

    # Warm stereo pad (fundamental + fifth + octave gentle shimmer)
    l_pad = 0.055 * np.sin(2.0 * math.pi * root_freq * t + phase_jit) + 0.032 * np.sin(
        2.0 * math.pi * (root_freq * 1.498) * t
    )
    r_pad = 0.055 * np.sin(2.0 * math.pi * root_freq * t + phase_jit + 0.35) + 0.030 * np.sin(
        2.0 * math.pi * (root_freq * 2.0) * t
    )

    # Subtle rhythmic pluck envelope timed to tempo_bpm
    beat_phase = (t % beat_sec) / beat_sec
    pluck_env = np.exp(-6.5 * beat_phase).astype(np.float32)
    pluck = 0.035 * pluck_env * np.sin(2.0 * math.pi * (root_freq * 2.0) * t)

    stereo = np.stack([l_pad + pluck * 0.9, r_pad + pluck * 1.1], axis=1).astype(np.float32)
    fade = min(int(0.25 * sr), n // 6)
    if fade > 0:
        ramp_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        ramp_out = np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
        stereo[:fade] *= ramp_in
        stereo[-fade:] *= ramp_out

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), stereo, sr, subtype="PCM_16")


class LyriaMusicGenerator:
    """Adaptive instrumental score generator (Colab / Cloud Lyria + deterministic local synth fallback)."""

    def __init__(
        self,
        provider: str = "auto",
        colab_url: str | None = None,
        colab_api_key: str | None = None,
    ):
        ccfg = get_colab_config()
        self.provider = (provider or "auto").strip().lower()
        self.colab_url = (colab_url if colab_url is not None else ccfg["url"]).strip().rstrip("/")
        self.colab_api_key = (colab_api_key if colab_api_key is not None else ccfg["api_key"]).strip()

    @staticmethod
    def build_prompt(
        beat_stage: str = "Setup",
        custom_mood: str = "",
        tempo_bpm: int | None = None,
        negative_prompt: str = DEFAULT_LYRIA_NEGATIVE_PROMPT,
    ) -> dict:
        preset = BEAT_MOOD_PRESETS.get(beat_stage, BEAT_MOOD_PRESETS["Setup"])
        bpm = int(tempo_bpm or preset["tempo_bpm"])
        mood = (custom_mood or preset["mood_prompt"]).strip()
        neg = (negative_prompt or DEFAULT_LYRIA_NEGATIVE_PROMPT).strip()
        return {
            "beat_stage": beat_stage,
            "mood_prompt": f"{mood}, {bpm} BPM",
            "tempo_bpm": bpm,
            "negative_prompt": neg,
        }

    def generate_score(
        self,
        output_path: str | Path,
        duration_sec: float = 12.0,
        beat_stage: str = "Setup",
        mood_prompt: str = "",
        tempo_bpm: int | None = None,
        seed: int = 42,
        negative_prompt: str = DEFAULT_LYRIA_NEGATIVE_PROMPT,
    ) -> dict:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        meta = self.build_prompt(beat_stage, custom_mood=mood_prompt, tempo_bpm=tempo_bpm, negative_prompt=negative_prompt)
        dur = max(1.0, float(duration_sec))
        provider_used = "local_synth"

        if self.provider in ("auto", "colab") and self.colab_url:
            try:
                hdrs = {"Content-Type": "application/json"}
                if self.colab_api_key:
                    hdrs["Authorization"] = f"Bearer {self.colab_api_key}"
                resp = requests.post(
                    f"{self.colab_url}/generate_music",
                    headers=hdrs,
                    json={
                        "prompt": meta["mood_prompt"],
                        "negative_prompt": meta["negative_prompt"],
                        "tempo_bpm": meta["tempo_bpm"],
                        "duration_sec": dur,
                        "seed": int(seed),
                    },
                    timeout=35,
                )
                if resp.status_code == 200 and len(resp.content) > 2000:
                    out_p.write_bytes(resp.content)
                    provider_used = "colab_lyria"
            except Exception:
                provider_used = "local_synth"

        if provider_used == "local_synth":
            if self.provider == "lyria_api" and is_cloud_api_allowed() and os.environ.get("GEMINI_API_KEY", "").strip():
                # Cloud Lyria hook placeholder when live Lyria endpoint is opted in; deterministic fallback always ready
                provider_used = "local_synth"
            _synthesize_local_instrumental(
                output_wav=out_p,
                duration_sec=dur,
                beat_stage=beat_stage,
                tempo_bpm=meta["tempo_bpm"],
                seed=seed,
            )

        actual_dur = probe_media_duration(out_p)
        return {
            "output_path": str(out_p),
            "duration_sec": actual_dur,
            "seed": int(seed),
            "tempo_bpm": meta["tempo_bpm"],
            "beat_stage": beat_stage,
            "mood_prompt": meta["mood_prompt"],
            "negative_prompt": meta["negative_prompt"],
            "provider_used": provider_used,
        }


def mix_vo_with_lyria_ducking(
    vo_wav: str | Path,
    music_wav: str | Path,
    output_path: str | Path,
    music_target_lufs: float = -24.0,
    vo_target_lufs: float = -16.0,
) -> dict:
    """Cleanly auto-duck Lyria music bed (-22 to -26 LUFS) underneath human voiceover (-16 LUFS)."""
    vo_p = Path(vo_wav)
    mu_p = Path(music_wav)
    out_p = Path(output_path)
    if not vo_p.exists():
        raise FileNotFoundError(f"Voiceover WAV missing: {vo_p}")
    if not mu_p.exists():
        raise FileNotFoundError(f"Music WAV missing: {mu_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    clamped_music_lufs = max(-26.0, min(-22.0, float(music_target_lufs)))
    vo_dur = max(0.5, probe_media_duration(vo_p))
    fade_out = max(0.0, vo_dur - 1.5)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        music_norm = tmp_p / "music_norm.wav"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-stream_loop", "-1", "-i", str(mu_p),
                "-t", f"{vo_dur:.3f}",
                "-af", f"loudnorm=I={clamped_music_lufs:.1f}:TP=-3.0:LRA=9,afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out:.2f}:d=1.5",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                str(music_norm),
            ],
            check=True,
        )

        fc = (
            "[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[v_main][v_sc];"
            "[1:a]aformat=sample_rates=48000:channel_layouts=stereo[m_bed];"
            "[m_bed][v_sc]sidechaincompress=threshold=0.02:ratio=4.5:attack=25:release=450[m_duck];"
            f"[v_main][m_duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"loudnorm=I={float(vo_target_lufs):.1f}:TP=-1.0:LRA=11[aout]"
        )
        codec_args = ["-c:a", "aac", "-b:a", "256k"] if out_p.suffix.lower() in (".m4a", ".mp4") else ["-c:a", "pcm_s16le"]
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(vo_p),
                "-i", str(music_norm),
                "-filter_complex", fc,
                "-map", "[aout]",
                "-t", f"{vo_dur:.3f}",
                "-ar", "48000", "-ac", "2",
                *codec_args,
                str(out_p),
            ],
            check=True,
        )

    return {
        "output_path": str(out_p),
        "duration_sec": probe_media_duration(out_p),
        "vo_lufs": float(vo_target_lufs),
        "music_lufs": clamped_music_lufs,
        "ducking_enabled": True,
    }
