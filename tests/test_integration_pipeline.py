"""Integration tests: Human VO + Lyria Ducking Score + Locked SRT + Phrase Slicing + Colab Dispatch + 1080p Mux."""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio import (
    LyriaMusicGenerator,
    extract_speech_phrase_windows,
    generate_locked_subtitles_srt,
    mix_vo_with_lyria_ducking,
    probe_media_duration,
    refine_human_voiceover_file,
)
from planning import SceneSpec, slice_scene_into_micro_shots
from render import ComputeRouter, render_25d_ken_burns_clip
from render.video_assembler import staged_concat_mp4s


def _write_synthetic_speech_wav(path: Path, dur_sec: float = 11.4, sr: int = 24000) -> Path:
    t = np.linspace(0.0, dur_sec, int(dur_sec * sr), endpoint=False, dtype=np.float32)
    env = np.ones_like(t)
    for pause_center in (3.6, 7.4):
        mask = np.abs(t - pause_center) < 0.18
        env[mask] = 0.02
    sig = 0.18 * env * (np.sin(2.0 * math.pi * 170.0 * t) + 0.45 * np.sin(2.0 * math.pi * 340.0 * t))
    sf.write(str(path), sig.astype(np.float32), sr, subtype="PCM_16")
    return path


def test_integration_vo_lyria_subtitles_slice_dispatch_and_1080p_mux():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        raw_vo = _write_synthetic_speech_wav(tmp_p / "human_vo_raw.wav", dur_sec=11.4)
        refined_vo = tmp_p / "human_vo_refined.wav"

        vo_res = refine_human_voiceover_file(raw_vo, refined_vo, min_phrase_sec=3.0, max_phrase_sec=5.0)
        assert refined_vo.exists() and vo_res["sample_rate"] == 48000 and vo_res["channels"] == 2

        windows = extract_speech_phrase_windows(refined_vo, min_sec=3.0, max_sec=5.0)
        assert len(windows) >= 3

        # Generate Lyria adaptive background score & duck cleanly beneath refined VO
        lyria = LyriaMusicGenerator(provider="local_synth")
        bgm_wav = tmp_p / "lyria_score.wav"
        lyria.generate_score(bgm_wav, duration_sec=vo_res["duration_sec"], beat_stage="Plan", seed=12)
        mixed_m4a = tmp_p / "mixed_master.m4a"
        mix_info = mix_vo_with_lyria_ducking(refined_vo, bgm_wav, mixed_m4a, music_target_lufs=-24.0, vo_target_lufs=-16.0)
        assert mixed_m4a.exists() and mix_info["ducking_enabled"] is True

        sc = SceneSpec(
            scene_id=1,
            chapter="Courtyard Plan",
            beat_stage="Plan",
            visual_tier="hero_video",
            narration="Aria carried the brass lantern carefully toward the garden well.",
            visual_prompt="Editorial Pixar 3D shot of Aria carrying brass lantern near moonlit stone well",
            motion_prompt="smooth tracking motion",
            estimated_duration_sec=vo_res["duration_sec"],
            locked_audio_duration_sec=vo_res["duration_sec"],
        )
        shots = slice_scene_into_micro_shots(sc, phrase_windows=windows, min_sec=3.0, max_sec=5.0)
        assert len(shots) == len(windows)

        # Generate language-locked Telugu Only SRT
        srt_res = generate_locked_subtitles_srt([sc], tmp_p / "locked_te.srt", mode="Telugu Only", target_lang="te")
        assert srt_res["language_lock_ok"] is True and Path(srt_res["srt_path"]).exists()

        kf = tmp_p / "kf.jpg"
        Image.new("RGB", (640, 360), (48, 42, 36)).save(str(kf))
        colab_clip = tmp_p / "colab_ret.mp4"
        render_25d_ken_burns_clip(kf, colab_clip, duration_sec=shots[0].duration_sec, resolution=(640, 360), fps=24, cinematic_fx=False, edge_fade=False)
        colab_bytes = colab_clip.read_bytes()

        router = ComputeRouter(colab_url="https://colab-worker.example.com", colab_api_key="tok")
        rendered_shots: list[Path] = []
        for idx, sh in enumerate(shots):
            out_sh = tmp_p / f"{sh.shot_id}.mp4"
            if idx == 0:
                mock_post = MagicMock(status_code=200, headers={"Content-Type": "video/mp4"}, content=colab_bytes)
                with patch("render.compute_router.requests.post", return_value=mock_post):
                    d_res = router.dispatch_shot_render(sh.model_dump(), out_sh, keyframe_path=kf, preferred="colab", upscale_1080p=True)
                assert d_res["backend_used"] == "colab"
            else:
                d_res = router.dispatch_shot_render(sh.model_dump(), out_sh, keyframe_path=kf, preferred="local_25d", upscale_1080p=True)
                assert d_res["backend_used"] == "local_25d"
            rendered_shots.append(out_sh)

        silent_vid = tmp_p / "silent_1080p.mp4"
        staged_concat_mp4s(rendered_shots, silent_vid)
        muxed_mp4 = tmp_p / "final_1080p_muxed.mp4"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(silent_vid), "-i", str(mixed_m4a),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "copy",
                "-shortest", "-movflags", "+faststart", str(muxed_mp4),
            ],
            check=True,
        )
        assert muxed_mp4.exists()
        assert abs(probe_media_duration(muxed_mp4) - vo_res["duration_sec"]) < 0.85
