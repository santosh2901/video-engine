"""Tests for Personal YouTube Workflow: 4-Mode Visual Director, Keyframe-First Gate, and YouTube SEO Packager."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio import refine_human_voiceover_file
from planning import (
    VISUAL_STYLE_DIRECTORS,
    apply_style_director,
    build_youtube_chapters,
    generate_project_blueprint,
    generate_youtube_seo_package,
    list_visual_styles,
    resolve_style_id,
)
from planning.schemas import SceneSpec
from render import KeyframeApprovalRequiredError, KeyframeGateManager, compute_video_motion_score


def test_unit_four_visual_style_directors():
    styles = list_visual_styles()
    assert [s["style_id"] for s in styles] == [
        "photoreal_cinema",
        "pixar_3d",
        "japanese_anime",
        "2d_cartoon",
    ]
    assert resolve_style_id("3D Pixar") == "pixar_3d"
    assert resolve_style_id("Anime Cinema") == "japanese_anime"
    assert resolve_style_id("Cinematic Film") == "photoreal_cinema"

    seen_prompts = set()
    for sid in VISUAL_STYLE_DIRECTORS:
        directed = apply_style_director(
            "Captain Aria inspects glowing crystal compass inside cavern",
            style_id=sid,
            character_locks=["Captain Aria"],
            prop_locks=["explorer_compass"],
        )
        assert directed["style_id"] == sid
        assert directed["lighting"] in directed["prompt"]
        assert directed["shading"] in directed["prompt"]
        assert directed["color_lens"] in directed["prompt"]
        assert "floating prop" in directed["negative_prompt"].lower()
        assert "duplicate character" in directed["negative_prompt"].lower()
        seen_prompts.add(directed["prompt"])
    assert len(seen_prompts) == 4


def test_unit_and_regression_keyframe_first_gate_lifecycle():
    with tempfile.TemporaryDirectory() as tmp:
        proj_root = Path(tmp) / "projects"
        mgr = KeyframeGateManager("kf_gate_demo", projects_root=proj_root)

        # Regression: Animating before generating/approving must be blocked strictly
        with pytest.raises(KeyframeApprovalRequiredError):
            mgr.animate_shot("s001_sh01", duration_sec=3.5, require_approval=True)

        # Generate keyframe -> still gated until explicit approval
        gen1 = mgr.generate_keyframe(
            shot_id="s001_sh01",
            visual_prompt="Clean editorial courtyard well under warm lantern glow",
            style_id="japanese_anime",
            scene_id=1,
            character_locks=["Tenali"],
            prop_locks=["stone_well"],
        )
        assert gen1["status"] == "generated" and gen1["revision"] == 1
        assert Path(gen1["keyframe_path"]).exists()
        assert mgr.can_animate_shot("s001_sh01", require_approval=True)["allowed"] is False

        with pytest.raises(KeyframeApprovalRequiredError):
            mgr.animate_shot("s001_sh01", duration_sec=3.5, require_approval=True)

        # Reject -> regenerate -> approve -> animate dynamically
        rej = mgr.reject_keyframe("s001_sh01", reason="Shift framing slightly closer")
        assert rej["status"] == "rejected"
        gen2 = mgr.generate_keyframe(
            shot_id="s001_sh01",
            visual_prompt="Closer medium frame at lantern-lit stone well",
            style_id="japanese_anime",
            scene_id=1,
        )
        assert gen2["revision"] == 2 and gen2["status"] == "generated"

        app = mgr.approve_keyframe("s001_sh01")
        assert app["status"] == "approved"
        assert mgr.can_animate_shot("s001_sh01", require_approval=True)["allowed"] is True

        anim = mgr.animate_shot("s001_sh01", duration_sec=3.2, camera_move="push_in", require_approval=True, upscale_1080p=False)
        assert Path(anim["video_path"]).exists()
        assert anim["is_static"] is False
        assert compute_video_motion_score(anim["video_path"])["is_static"] is False


def test_unit_and_regression_youtube_seo_packager():
    bundle = {
        "dominant_language": "en",
        "sources": [{"source_file": "script.txt", "source_type": "transcript", "detected_language": "en"}],
        "chunks": [
            {
                "chunk_id": 1,
                "sources": ["script.txt"],
                "chapters": ["Setup", "Climax", "Moral"],
                "text": (
                    "Europa Ocean Secrets reveal warm brine vents beneath miles of blue ice. "
                    "Engineers guide an autonomous submarine along jagged glowing ridges. "
                    "At dawn the probe relays crystals proving complex ocean chemistry exists."
                ),
            }
        ],
    }
    bp = generate_project_blueprint(
        bundle,
        project_id="seo_europa",
        target_duration_minutes=1.0,
        target_language="en",
        exact_scenes_count=5,
    )
    # Give scenes varied durations (including short 4.5s scenes) totaling ~31s to verify >=10s chapter merging!
    for sc, dur in zip(bp.scenes, [4.5, 6.0, 7.0, 8.0, 5.5]):
        sc.locked_audio_duration_sec = dur
        sc.estimated_duration_sec = dur

    with tempfile.TemporaryDirectory() as tmp:
        srt_p = Path(tmp) / "captions.srt"
        seo = generate_youtube_seo_package(bp, style_id="photoreal_cinema", srt_output_path=srt_p, language_lock_mode="English Only")

        kw_low = seo["primary_keyword"].lower()
        # 3-5 titles with primary keyword early
        assert 3 <= len(seo["titles"]) <= 5
        assert all(kw_low in t.lower()[:45] for t in seo["titles"]), f"Primary kw '{kw_low}' missing early in {seo['titles']}"

        # Description has primary keyword within first 125 characters
        assert kw_low in seo["opening_125"].lower()
        assert "Chapters:" in seo["description"]

        # Chapters start at 00:00 and every chapter >= 10s when runtime >= 20s
        assert seo["chapters"][0]["timestamp_mmss"] == "00:00"
        assert all(ch["duration_sec"] >= 10.0 for ch in seo["chapters"]), f"Sub-10s chapter leaked: {seo['chapters']}"

        # Clean .srt generated and aligned
        assert srt_p.exists() and "00:00:00,000 -->" in seo["srt_text"]
        assert seo["language_lock_ok"] is True

        # 8-15 non-spam tags
        assert 8 <= len(seo["tags"]) <= 15
        assert len(seo["tags"]) == len(set(seo["tags"]))


def test_integration_style_keyframe_gate_vo_and_seo_export():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        sr = 24000
        raw_vo = tmp_p / "vo.wav"
        t = np.linspace(0, 6.0, int(6.0 * sr), endpoint=False, dtype=np.float32)
        sf.write(str(raw_vo), (0.14 * np.sin(2 * math.pi * 185 * t)).astype(np.float32), sr)
        refined_vo = tmp_p / "vo_refined.wav"
        vo_info = refine_human_voiceover_file(raw_vo, refined_vo)
        assert refined_vo.exists() and vo_info["sample_rate"] == 48000

        # Build blueprint + run 2d_cartoon keyframe gate -> approve -> animate -> verify chapter compliance
        sc_list = [
            SceneSpec(
                scene_id=i,
                chapter=f"Act {i}",
                beat_stage=st_name,
                narration=f"Tenali quietly planned step {i} beside the lantern well.",
                visual_prompt=f"2D cartoon scene {i} at the stone courtyard well.",
                motion_prompt="smooth pan",
                estimated_duration_sec=5.5,
                locked_audio_duration_sec=5.5,
            )
            for i, st_name in enumerate(["Hook", "Setup", "Plan", "Action", "Moral"], start=1)
        ]
        chaps = build_youtube_chapters(sc_list, min_chapter_sec=10.0)
        assert chaps[0]["timestamp_mmss"] == "00:00" and all(c["duration_sec"] >= 10.0 for c in chaps)

        gate = KeyframeGateManager("yt_integ_proj", projects_root=tmp_p / "projects")
        kf = gate.generate_keyframe("s001_sh01", sc_list[0].visual_prompt, style_id="2d_cartoon", scene_id=1)
        assert kf["style_id"] == "2d_cartoon"
        assert gate.approve_all_generated() == 1
        out = gate.animate_shot("s001_sh01", duration_sec=3.0, camera_move="over_shoulder", require_approval=True, upscale_1080p=False)
        assert Path(out["video_path"]).exists() and not out["is_static"]
