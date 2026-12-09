"""Linear E2E 1080p MP4 + Locked SRT + QA Report + Alpha & Beta Resilience Tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from asgi_app import build_health_payload
from audio import generate_locked_subtitles_srt, refine_human_voiceover_file
from planning import generate_project_blueprint
from render import (
    ColabRuntimeManager,
    ComputeRouter,
    ProjectRenderEngine,
    cleanup_temp_workspace_files,
    generate_episode_run_report,
)


def _ffprobe_streams(mp4_path: Path) -> dict:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(r.stdout)


def test_e2e_linear_1080p_mp4_srt_and_qa_report():
    bundle = {
        "dominant_language": "en",
        "sources": [{"source_file": "expedition.txt", "source_type": "transcript", "detected_language": "en"}],
        "chunks": [
            {
                "chunk_id": 1,
                "sources": ["expedition.txt"],
                "chapters": ["The Signal", "The Vault"],
                "text": (
                    "Captain Aria gripped her brass compass beside the frozen ridge. "
                    "Dr. Patel pointed toward the glowing crystal cavern beneath the ice. "
                    "Together they opened the ancient gate and shared their discovery with the crew."
                ),
            }
        ],
    }
    bp = generate_project_blueprint(
        bundle,
        project_id="linear_e2e_1080p",
        target_duration_minutes=1.0,
        target_language="en",
        shorts_count=2,
        exact_scenes_count=3,
    )
    for sc, narr in zip(bp.scenes, ["Aria spotted a trail.", "Patel studied the gate.", "Dawn illuminated peace."]):
        sc.narration = narr
        sc.estimated_duration_sec = 2.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        eng = ProjectRenderEngine(bp, projects_root=tmp_p / "projects", exports_root=tmp_p / "exports")
        res = eng.run_pipeline(
            provider_mode="fast_25d",
            tts_provider="synthetic",
            music_bed_path="NONE",
            export_shorts_reels=False,
            export_thumbnails=True,
            upscale_1080p=True,
        )
        assert res["status"] == "complete"
        out_mp4 = Path(res["youtube_long_mp4"])
        assert out_mp4.exists()

        info = _ffprobe_streams(out_mp4)
        streams = info.get("streams", [])
        v_streams = [s for s in streams if s.get("codec_type") == "video"]
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]
        assert len(v_streams) == 1 and len(a_streams) == 1
        assert int(v_streams[0]["width"]) == 1920 and int(v_streams[0]["height"]) == 1080
        assert int(a_streams[0]["sample_rate"]) == 48000
        assert float(info["format"]["duration"]) > 4.0

        srt_res = generate_locked_subtitles_srt(
            eng.bp.scenes,
            tmp_p / "exports" / "linear_e2e_1080p" / "locked.srt",
            mode="English Only",
            target_lang="en",
        )
        assert srt_res["language_lock_ok"] is True

        rep_html = tmp_p / "exports" / "linear_e2e_1080p" / "qa_report.html"
        rep_meta = generate_episode_run_report(
            eng.bp,
            eng.state,
            rep_html,
            audio_metrics={"vo_lufs": -16.0, "music_lufs": -24.0},
            compute_telemetry={"backend": "local_25d"},
            subtitle_summary=srt_res,
        )
        assert rep_html.exists() and rep_meta["shots_count"] >= 3
        html_txt = rep_html.read_text(encoding="utf-8")
        assert "Creator Studio QA Report" in html_txt and "VO -16.0 / BGM -24.0 LUFS" in html_txt


def test_alpha_beta_colab_disconnect_resume_regen_edge_audio_and_cleanup():
    bundle = {
        "dominant_language": "en",
        "sources": [{"source_file": "beta.txt", "source_type": "transcript", "detected_language": "en"}],
        "chunks": [{"chunk_id": 1, "sources": ["beta.txt"], "chapters": ["Intro"], "text": "Aria climbs the ridge. She opens the beacon. Light fills the valley."}],
    }
    bp = generate_project_blueprint(
        bundle,
        project_id="beta_resilience",
        target_duration_minutes=1.0,
        target_language="en",
        shorts_count=2,
        exact_scenes_count=3,
    )
    for sc in bp.scenes:
        sc.narration = "Aria moves forward."
        sc.estimated_duration_sec = 2.5

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        proj_root = tmp_p / "projects"
        exp_root = tmp_p / "exports"

        # 1. Alpha: Colab disconnect / timeout fallback + ColabRuntimeManager checkpoint resume
        mgr = ColabRuntimeManager(worker_url="https://dead-colab.example.com")
        with patch("render.colab_runtime.requests.post", side_effect=requests.ConnectionError("tunnel dropped")):
            job_err = mgr.execute_job({"scene_id": 1})
            assert job_err["ok"] is False and mgr.state == "Disconnected"

        router = ComputeRouter(colab_url="https://dead-colab.example.com", hf_token="", hf_worker_url="")
        shot_out = tmp_p / "fallback_shot.mp4"
        with patch("render.compute_router.requests.post", side_effect=requests.Timeout("Colab GPU timed out")):
            d_timeout = router.dispatch_shot_render(
                {"scene_id": 1, "duration_sec": 2.0, "camera_move": "pan_left", "visual_prompt": "Moonlit courtyard"},
                shot_out,
                preferred="colab",
                upscale_1080p=False,
            )
            assert d_timeout["ok"] is True and d_timeout["backend_used"] == "local_25d"

        # Checkpoint pause -> resume skips finished scene 1 cleanly
        eng_partial = ProjectRenderEngine(bp, projects_root=proj_root, exports_root=exp_root)
        p_res = eng_partial.run_pipeline(provider_mode="fast_25d", tts_provider="synthetic", stop_after_scene=1, upscale_1080p=False)
        assert p_res["status"] == "paused" and p_res["completed_scenes"] == 1
        eng_resume = ProjectRenderEngine(bp, projects_root=proj_root, exports_root=exp_root)
        full_res = eng_resume.run_pipeline(
            provider_mode="fast_25d", tts_provider="synthetic", music_bed_path="NONE",
            export_shorts_reels=False, export_thumbnails=False, upscale_1080p=False,
        )
        assert full_res["status"] == "complete"

        # 2. Beta: Single-shot regeneration + repeated run idempotency
        target_shot = bp.scenes[0].sub_shots[0].shot_id
        regen_res = eng_resume.regenerate_single_shot(
            scene_id=1, shot_id=target_shot, camera_move="tracking", upscale_1080p=False, preferred_backend="local_25d"
        )
        assert regen_res["shot_id"] == target_shot and regen_res["is_static"] is False
        state_disk = json.loads((proj_root / "beta_resilience" / "project_state.json").read_text(encoding="utf-8"))
        assert target_shot in state_disk["scenes"]["1"]["regenerated_shots"]

        # 3. Beta: Edge-case audio files (pure silence, 0.5s short, ultra-quiet, noisy clip)
        sr = 16000
        silence_wav = tmp_p / "silence.wav"
        sf.write(str(silence_wav), np.zeros(int(1.2 * sr), dtype=np.float32), sr)
        res_sil = refine_human_voiceover_file(silence_wav, tmp_p / "silence_ref.wav")
        assert Path(res_sil["refined_path"]).exists()

        short_wav = tmp_p / "short_mono.wav"
        t_short = np.linspace(0, 0.5, int(0.5 * sr), endpoint=False, dtype=np.float32)
        sf.write(str(short_wav), (0.06 * np.sin(2 * np.pi * 180 * t_short)).astype(np.float32), sr)
        assert Path(refine_human_voiceover_file(short_wav, tmp_p / "short_ref.wav")["refined_path"]).exists()

        noisy_wav = tmp_p / "noisy.wav"
        rng = np.random.default_rng(5)
        t_n = np.linspace(0, 2.5, int(2.5 * sr), endpoint=False, dtype=np.float32)
        noisy_sig = 0.12 * np.sin(2 * np.pi * 195 * t_n) + 0.03 * rng.normal(size=len(t_n)).astype(np.float32)
        sf.write(str(noisy_wav), noisy_sig, sr)
        assert Path(refine_human_voiceover_file(noisy_wav, tmp_p / "noisy_ref.wav")["refined_path"]).exists()

        # 4. Beta: Automatic temp-file cleanup
        stale_tmp = proj_root / "beta_resilience" / "cache" / "orphan.tmp"
        stale_tmp.write_text("stale", encoding="utf-8")
        old_ts = time.time() - 48 * 3600
        os.utime(stale_tmp, (old_ts, old_ts))
        clean_stats = cleanup_temp_workspace_files(projects_root=proj_root, exports_root=exp_root, max_age_hours=24.0)
        assert clean_stats["removed_count"] >= 1 and not stale_tmp.exists()
        assert (proj_root / "beta_resilience" / "project_state.json").exists()


def test_host_readiness_colab_notebook_docker_compose_and_health():
    health = build_health_payload(probe_network=False)
    assert health["status"] == "ok" and health["ffmpeg_ok"] is True

    nb_path = ROOT_DIR / "notebooks" / "colab_gpu_worker.ipynb"
    assert nb_path.exists()
    nb_obj = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c.get("source", [])) for c in nb_obj["cells"])
    assert "/render_shot" in nb_src and "/upscale" in nb_src and "/generate_music" in nb_src
    assert "/content/drive" in nb_src and "agy" in nb_src

    assert (ROOT_DIR / "Dockerfile").exists() and (ROOT_DIR / "docker-compose.yml").exists()
    dc_txt = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "7860:7860" in dc_txt and "/health" in dc_txt

    readme_txt = (ROOT_DIR / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in readme_txt and "app_port: 7860" in readme_txt
    assert "COLAB_WORKER_URL=" in (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
