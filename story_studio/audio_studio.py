"""Studio Voice Refinement & Sidechain-Ducked Music Mastering (Option 2 Local Audio Engine).

Refines raw phone/WhatsApp/mic recordings (Telugu, English, Hindi, or any language) to warm
broadcast quality via FFmpeg + SciPy and optionally layers seamlessly looped background music
with voice-triggered ducking. Zero GPU usage — runs smoothly on CPU in seconds.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

SR = 48000


def _peaking_eq_sos(f0: float, gain_db: float, q: float, sr: int = SR) -> np.ndarray:
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / sr
    alpha = math.sin(w0) / (2.0 * q)
    cw = math.cos(w0)
    b0 = 1.0 + alpha * amp
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * amp
    a0 = 1.0 + alpha / amp
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _make_warm_studio_ir(sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    ln = int(0.30 * sr)
    rng = np.random.default_rng(108)
    t = np.arange(ln, dtype=np.float32) / sr
    decay = np.exp(-t * 15.0)
    ir_l = rng.standard_normal(ln).astype(np.float32) * decay * 0.14
    ir_r = rng.standard_normal(ln).astype(np.float32) * decay * 0.14
    for ms_l, ms_r, amp in [(9.0, 11.2, 0.28), (16.5, 14.4, 0.20), (26.0, 29.8, 0.12)]:
        ir_l[int(ms_l * 0.001 * sr)] += amp
        ir_r[int(ms_r * 0.001 * sr)] += amp * 0.96
    sos = butter(2, 4000.0, btype="low", fs=sr, output="sos")
    return sosfilt(sos, ir_l).astype(np.float32), sosfilt(sos, ir_r).astype(np.float32)


def _tile_music_seamlessly(music_stereo: np.ndarray, target_samples: int, xfade_sec: float = 4.5) -> np.ndarray:
    n_src = music_stereo.shape[0]
    xf = min(int(xfade_sec * SR), max(1, n_src // 4))
    if n_src >= target_samples:
        out = music_stereo[:target_samples].copy()
    else:
        chunks = [music_stereo]
        total = n_src
        while total < target_samples + xf:
            chunks.append(music_stereo)
            total += n_src - xf
        out = np.zeros((total, 2), dtype=np.float32)
        fade_in = np.sin(np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32))[:, None]
        fade_out = np.cos(np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float32))[:, None]
        pos = 0
        for idx, ch in enumerate(chunks):
            ch_len = ch.shape[0]
            if idx == 0:
                out[:ch_len] = ch
                pos = ch_len - xf
            else:
                out[pos : pos + xf] = out[pos : pos + xf] * fade_out + ch[:xf] * fade_in
                end = pos + ch_len
                out[pos + xf : end] = ch[xf:]
                pos = end - xf
        out = out[:target_samples]
    fi = min(int(1.8 * SR), max(1, target_samples // 4))
    fo = min(int(3.2 * SR), max(1, target_samples // 4))
    out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
    return out


def _compute_smooth_ducking(
    voice_mono: np.ndarray, sr: int = SR, duck_gain: float = 0.34, open_gain: float = 0.88
) -> np.ndarray:
    hop = 480
    n = len(voice_mono)
    nf = (n + hop - 1) // hop
    pad = np.pad(voice_mono, (0, nf * hop - n))
    rms_f = np.sqrt(np.mean(pad.reshape(nf, hop) ** 2, axis=1) + 1e-10)
    speech = np.clip((rms_f - 0.010) / 0.032, 0.0, 1.0)
    env = np.zeros_like(speech)
    aa = math.exp(-0.010 / 0.065)
    ar = math.exp(-0.010 / 0.680)
    cur = 0.0
    for i, val in enumerate(speech):
        cur = (aa * cur + (1.0 - aa) * val) if val > cur else (ar * cur + (1.0 - ar) * val)
        env[i] = cur
    gain_f = open_gain * (1.0 - env) + duck_gain * env
    return np.interp(np.arange(n, dtype=np.float32), np.arange(nf, dtype=np.float32) * hop, gain_f).astype(np.float32)


def refine_and_master_voice(
    input_media: str,
    output_m4a: str,
    music_path: str | None = None,
    music_volume: float = 1.0,
    trim_silence: bool = True,
) -> dict:
    """Refine any uploaded audio/video narration and optionally mix with ducked music."""
    t0 = time.time()
    if not os.path.exists(input_media):
        raise FileNotFoundError(f"Input audio not found: {input_media}")

    os.makedirs(os.path.dirname(os.path.abspath(output_m4a)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_wav = os.path.join(tmp, "raw.wav")
        voice_wav = os.path.join(tmp, "voice_refined.wav")
        master_wav = os.path.join(tmp, "master.wav")

        # Extract mono 48 kHz PCM from any container (.mp4, .m4a, .mp3, .wav, .ogg)
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_media, "-vn", "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", raw_wav],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        raw, sr_in = sf.read(raw_wav, dtype="float32")
        raw_dur = len(raw) / sr_in

        trim_start, trim_end = 0.0, raw_dur
        if trim_silence and raw_dur > 3.0:
            hop = int(0.02 * sr_in)
            nf = len(raw) // hop
            rms_f = np.sqrt(np.mean(raw[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-10)
            active = np.where(rms_f > 0.012)[0]
            if len(active):
                trim_start = max(0.0, float(active[0] * 0.02) - 0.5)
                trim_end = min(raw_dur, float(active[-1] * 0.02) + 1.5)

        af = ",".join([
            "highpass=f=85",
            "afftdn=nf=-28:nr=12:tn=1",
            "equalizer=f=185:t=q:w=1.2:g=2.4",
            "equalizer=f=430:t=q:w=1.4:g=-2.2",
            "equalizer=f=3100:t=q:w=1.3:g=2.0",
            "equalizer=f=7000:t=q:w=2.0:g=-2.2",
            "acompressor=threshold=-21dB:ratio=2.8:attack=12:release=140:makeup=5",
            "alimiter=limit=0.88:attack=5:release=60",
        ])
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-ss", f"{trim_start:.3f}", "-to", f"{trim_end:.3f}",
                "-i", raw_wav, "-af", af,
                "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le",
                voice_wav,
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        v_mono, _ = sf.read(voice_wav, dtype="float32")
        fi = min(max(1, len(v_mono) // 8), int(0.08 * SR))
        fo = min(max(1, len(v_mono) // 8), int(0.20 * SR))
        v_mono[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
        v_mono[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

        v_rms = float(np.sqrt(np.mean(v_mono ** 2) + 1e-8))
        v_mono = v_mono * (0.115 / max(v_rms, 0.02))

        total_samples = len(v_mono)
        ir_l, ir_r = _make_warm_studio_ir(SR)
        wet_l = fftconvolve(v_mono, ir_l, mode="full")[:total_samples].astype(np.float32)
        wet_r = fftconvolve(v_mono, ir_r, mode="full")[:total_samples].astype(np.float32)
        mix = np.stack([v_mono + 0.065 * wet_l, v_mono + 0.065 * wet_r], axis=1)

        if music_path and os.path.exists(music_path) and music_volume > 0.0:
            m_raw, sr_m = sf.read(music_path, dtype="float32")
            if m_raw.ndim == 1:
                m_raw = np.stack([m_raw, m_raw], axis=1)
            if sr_m != SR:
                m_raw = np.stack(
                    [resample_poly(m_raw[:, 0], SR, sr_m), resample_poly(m_raw[:, 1], SR, sr_m)], axis=1
                ).astype(np.float32)
            if m_raw.shape[0] > int(80 * SR):
                m_raw = m_raw[int(4 * SR) : int(78 * SR)]
            m_rms = float(np.sqrt(np.mean(m_raw ** 2) + 1e-8))
            m_norm = m_raw * ((0.065 * music_volume) / max(m_rms, 1e-4))
            sos_carve = _peaking_eq_sos(2400.0, -3.2, 1.0)
            sos_lp = butter(2, 10500.0, btype="low", fs=SR, output="sos")
            m_norm[:, 0] = sosfilt(sos_lp, sosfilt(sos_carve, m_norm[:, 0])).astype(np.float32)
            m_norm[:, 1] = sosfilt(sos_lp, sosfilt(sos_carve, m_norm[:, 1])).astype(np.float32)
            music_bed = _tile_music_seamlessly(m_norm, total_samples, xfade_sec=4.5)
            duck = _compute_smooth_ducking(v_mono, SR, duck_gain=0.34, open_gain=0.88)
            mix = mix + music_bed * duck[:, None]

        peak = float(np.max(np.abs(mix)))
        if peak > 0.84:
            mix = np.tanh(mix / (peak * 1.05)) * 0.84
        elif peak > 1e-5:
            mix = mix * (0.84 / max(peak, 0.40)) * 0.95

        sf.write(master_wav, mix.astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-i", master_wav, "-c:a", "aac", "-b:a", "256k", "-ar", str(SR), output_m4a],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        peak_db = round(20.0 * math.log10(float(np.max(np.abs(mix))) + 1e-9), 2)
        rms_db = round(20.0 * math.log10(float(np.sqrt(np.mean(mix ** 2))) + 1e-9), 2)
        dur = round(total_samples / SR, 2)
        return {
            "output": output_m4a,
            "duration": dur,
            "peak_dbfs": peak_db,
            "rms_dbfs": rms_db,
            "elapsed": round(time.time() - t0, 1),
        }


def main():
    ap = argparse.ArgumentParser(description="Refine uploaded voice recording and mix with ducked music")
    ap.add_argument("--input", required=True, help="Raw voice file (.mp4/.m4a/.wav/.mp3)")
    ap.add_argument("--output", required=True, help="Output mastered .m4a path")
    ap.add_argument("--music", help="Optional background music track (.wav/.mp3/.m4a)")
    ap.add_argument("--music-volume", type=float, default=1.0, help="Relative music volume (default 1.0)")
    ap.add_argument("--no-trim", action="store_true", help="Disable leading/trailing silence trim")
    args = ap.parse_args()
    res = refine_and_master_voice(
        args.input, args.output, music_path=args.music, music_volume=args.music_volume, trim_silence=not args.no_trim
    )
    print(f"DONE -> {res['output']} ({res['duration']}s | peak {res['peak_dbfs']} dBFS | RMS {res['rms_dbfs']} dBFS)")


if __name__ == "__main__":
    main()
