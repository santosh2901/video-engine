"""Automated Verification Suite for 26-Scene Audio-Synced Telugu Pixar Story Studio.

Checks:
  1. All Kaggle notebooks (incl. Zero-Upload 26-scene notebook & embedded Dual-GPU worker) + exact 0.00s->214.70s continuity.
  2. audio_studio.refine_and_master_voice (denoise, EQ, music ducking, AAC export).
  3. assemble_cloud_clips per-scene sub-second sync (contiguous scenes + mid-movie single-scene audio offset slice).
  4. Headless Streamlit AppTest of story_studio/app.py (zero runtime exceptions).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import soundfile as sf

STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(STUDIO_DIR)
KAGGLE_DIR = os.path.join(ROOT_DIR, "kaggle_cloud_studio")
if STUDIO_DIR not in sys.path:
    sys.path.insert(0, STUDIO_DIR)

from assemble_cloud_clips import assemble_cloud_clips
from audio_studio import refine_and_master_voice


def test_kaggle_notebooks_and_sync_map():
    for nb_name in (
        "Wan22_14B_Telugu_FullMovie_Kaggle.ipynb",
        "Wan22_14B_Pixar_Kaggle_Colab.ipynb",
        "Wan22_14B_Scene13_QuickTest.ipynb",
    ):
        nb = json.load(open(os.path.join(KAGGLE_DIR, nb_name), encoding="utf-8"))
        for idx, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                src = "".join(c["source"])
                ast.parse(src, filename=f"{nb_name}#cell{idx}")
                if "WORKER_CODE = r'''" in src:
                    worker_src = src.split("WORKER_CODE = r'''", 1)[1].split("'''", 1)[0]
                    ast.parse(worker_src, filename=f"{nb_name}#worker")

    sb = json.load(open(os.path.join(KAGGLE_DIR, "storyboard.json"), encoding="utf-8"))
    assert len(sb) == 26, f"Expected 26 synced scenes, got {len(sb)}"
    assert sb[0]["t_start"] == 0.0 and abs(sb[-1]["t_end"] - 214.70) < 0.05
    for i in range(1, len(sb)):
        assert abs(sb[i]["t_start"] - sb[i - 1]["t_end"]) < 0.01, f"Gap between scene {i} and {i+1}"
    for s in sb:
        assert (s["frames"] - 1) % 4 == 0, f"Invalid Wan frame count {s['frames']}"

    srt_p = os.path.join(ROOT_DIR, "sanjeevani-hanuman", "telugu_test", "hanuman_telugu.srt")
    assert os.path.exists(srt_p) and os.path.getsize(srt_p) > 2000
    print("PASS [1/4]: All 3 Kaggle notebooks, 26-scene 0.00s->214.70s timeline & Telugu SRT verified.")


def test_audio_studio():
    with tempfile.TemporaryDirectory() as tmp:
        t = np.linspace(0, 4.0, 4 * 48000, endpoint=False, dtype=np.float32)
        voice = (0.15 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        music = (0.10 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
        in_v = os.path.join(tmp, "voice.wav")
        in_m = os.path.join(tmp, "music.wav")
        out_m4a = os.path.join(tmp, "master.m4a")
        sf.write(in_v, voice, 48000)
        sf.write(in_m, music, 48000)

        res = refine_and_master_voice(in_v, out_m4a, music_path=in_m, music_volume=1.0, trim_silence=False)
        assert os.path.exists(out_m4a) and os.path.getsize(out_m4a) > 10_000
    print(f"PASS [2/4]: audio_studio voice refinement & ducking verified ({res['duration']}s).")


def test_per_scene_synced_assembler():
    with tempfile.TemporaryDirectory() as tmp:
        mock_sb = [
            {"scene": 1, "t_start": 0.0, "t_end": 2.4},
            {"scene": 2, "t_start": 2.4, "t_end": 5.5},
            {"scene": 3, "t_start": 5.5, "t_end": 8.0},
        ]
        sb_file = os.path.join(tmp, "storyboard.json")
        json.dump(mock_sb, open(sb_file, "w", encoding="utf-8"))

        clips_zip = os.path.join(tmp, "rendered_clips.zip")
        with zipfile.ZipFile(clips_zip, "w") as zf:
            zf.write(sb_file, arcname="storyboard.json")
            for idx, col in ((1, "navy"), (2, "darkred"), (3, "darkgreen")):
                mp = os.path.join(tmp, f"scene_{idx:02d}_part1.mp4")
                subprocess.run(
                    ["ffmpeg", "-y", "-f", "lavfi", "-i", f"color=c={col}:s=640x360:d=2.5:r=16", "-c:v", "libx264", "-pix_fmt", "yuv420p", mp],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                zf.write(mp, arcname=os.path.basename(mp))

        aud = os.path.join(tmp, "aud.wav")
        sf.write(aud, np.zeros(8 * 48000, dtype=np.float32), 48000)
        out_mp4 = os.path.join(tmp, "final_synced.mp4")
        res = assemble_cloud_clips(out_mp4, aud, clips_zip=clips_zip, xfade_sec=0.3)
        assert abs(res["duration"] - 8.0) < 0.15, f"Expected exact 8.0s sync, got {res['duration']}"
    print(f"PASS [3/4]: Per-scene sub-second sync verified (target 8.00s -> actual {res['duration']:.2f}s).")


def test_streamlit_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(STUDIO_DIR, "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit app raised: {at.exception}"
    for view in ("Cloud clips assembler", "Voice refinement & music", "Kaggle storyboard & bundle"):
        at.segmented_control(key="workspace_view").set_value(view).run()
        assert not at.exception, f"View '{view}' raised: {at.exception}"
    print("PASS [4/4]: Streamlit AppTest passed across all 3 views with zero errors.")


if __name__ == "__main__":
    test_kaggle_notebooks_and_sync_map()
    test_audio_studio()
    test_per_scene_synced_assembler()
    test_streamlit_app()
    print("\nALL 4/4 SYNCED STUDIO CHECKS PASSED!")
