"""Regression tests locking against known RCA failure modes:
1. Static / frozen video holds (>5s or near-zero motion)
2. Early climax / spoiler lines inside Hook/Setup/Plan beats
3. Character / prop drift (clones, vanishing facial hair, floating props, compound-name vault leaks)
4. Plot / physical-action reality mismatches (well-to-garden bailing vs pouring onto chest of stones)
5. Mixed-language narration leaks (`English Only` / `Telugu Only`)
6. Over-processed / robotic voiceover audio filters
7. Anti-slop UI tokens & performance-safe ambient background rules
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio import build_human_vo_filter_chain, validate_human_vo_filter, validate_language_lock
from planning import (
    SceneSpec,
    assign_and_order_beats,
    detect_early_spoiler_leaks,
    detect_scene_characters,
    ground_scene_visual_to_narration,
    load_character_vault,
    lock_character_and_prop_prompt,
    validate_beat_grounding,
)
from render import compute_video_motion_score, generate_stylized_keyframe, render_25d_ken_burns_clip


def test_regression_static_shot_detected_and_animated_passes():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        kf = tmp_p / "scene.jpg"
        generate_stylized_keyframe("Sunlit mountain ridge", kf, size=(640, 360), seed_index=2)

        static_mp4 = tmp_p / "frozen.mp4"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-loop", "1", "-i", str(kf),
                "-t", "2.5", "-vf", "scale=640:360,fps=24,format=yuv420p",
                "-c:v", "libx264", "-preset", "ultrafast", str(static_mp4),
            ],
            check=True,
        )
        m_static = compute_video_motion_score(static_mp4)
        assert m_static["is_static"] is True
        assert m_static["motion_score"] < 0.1

        moving_mp4 = tmp_p / "moving.mp4"
        render_25d_ken_burns_clip(
            kf, moving_mp4, duration_sec=2.5, resolution=(640, 360), fps=24,
            camera_move="pan_right", cinematic_fx=False, edge_fade=False,
        )
        m_moving = compute_video_motion_score(moving_mp4)
        assert m_moving["is_static"] is False
        assert m_moving["motion_score"] >= m_moving["threshold"]


def test_regression_early_spoiler_lines_caught_and_guarded():
    scenes = [
        SceneSpec(
            scene_id=1,
            chapter="Setup",
            beat_stage="Setup",
            narration="In the end the trick worked and Tenali outsmarted the thieves before dawn.",
            visual_prompt="Court jester whispering inside moonlit courtyard.",
            motion_prompt="smooth push in",
            estimated_duration_sec=5.0,
        ),
        SceneSpec(
            scene_id=2,
            chapter="Action",
            beat_stage="Action",
            narration="They carried heavy buckets from the well through midnight shadows.",
            visual_prompt="Characters carrying buckets near stone well at midnight.",
            motion_prompt="tracking camera",
            estimated_duration_sec=5.0,
        ),
        SceneSpec(
            scene_id=3,
            chapter="Moral",
            beat_stage="Moral",
            narration="Wisdom always wins without violence.",
            visual_prompt="Warm golden morning courtyard.",
            motion_prompt="pull out",
            estimated_duration_sec=4.0,
        ),
    ]
    leaks = detect_early_spoiler_leaks(scenes)
    assert len(leaks) == 1 and leaks[0]["scene_id"] == 1

    guarded = assign_and_order_beats(scenes, enforce_order=True)
    assert detect_early_spoiler_leaks(guarded) == []
    assert "the trick worked" not in guarded[0].narration.lower()


def test_regression_character_prop_drift_and_vault_isolation():
    vault = load_character_vault()
    assert detect_scene_characters("Tenali Ramakrishna spoke with King Krishnadevaraya.", vault=vault) == []

    locked = lock_character_and_prop_prompt(
        visual_prompt="Ravana stands beside floating chest in courtyard.",
        narration="Demon King Ravana holds an ancient scroll while twirling his thick black mustache.",
        characters=[next(v for v in vault if v["char_id"] == "ravana")],
    )
    assert "ravana" in locked["character_ids"]
    assert "ancient_scroll" in locked["prop_ids"]
    assert "floating prop" in locked["negative_prompt"].lower()
    assert "vanishing beard" in locked["negative_prompt"].lower()
    assert "duplicate character" in locked["negative_prompt"].lower()


def test_regression_plot_and_physical_reality_well_garden_mismatch():
    bad_scene = SceneSpec(
        scene_id=1,
        chapter="Midnight Garden",
        beat_stage="Action",
        narration="The thieves bailed water from the well to flood the thirsty garden plants at night.",
        visual_prompt="Thieves pouring water onto an open chest of stones in bright noon sunlight.",
        motion_prompt="push in",
        estimated_duration_sec=4.5,
    )
    check = validate_beat_grounding(bad_scene)
    assert check["ok"] is False
    assert any("Plot/physical reality" in w for w in check["warnings"])
    assert any("Time-of-day" in w for w in check["warnings"])

    fixed = ground_scene_visual_to_narration(bad_scene)
    assert "chest of stones" not in fixed.visual_prompt.lower()
    assert "bailing water from stone well into garden beds" in fixed.visual_prompt.lower()
    assert fixed.grounding_ok is True


def test_regression_mixed_language_leak_locked():
    leak_en = validate_language_lock("This is mixed తెలుగు narration", mode="English Only")
    assert leak_en["ok"] is False

    leak_te = validate_language_lock("తెనాలి కథ now switches completely into mixed english sentence", mode="Telugu Only")
    assert leak_te["ok"] is False

    assert validate_language_lock("Tenali saved his courtyard peacefully.", mode="English Only")["ok"] is True
    assert validate_language_lock("తెనాలి తోటలో నీరు పోశాడు.", mode="Telugu Only")["ok"] is True


def test_regression_robotic_audio_filter_rejected():
    bad_robotic = "highpass=f=240,afftdn=nf=-18:nr=25,acompressor=threshold=-12dB:ratio=12:attack=2:release=25,asetrate=44100*1.1"
    bad_chk = validate_human_vo_filter(bad_robotic)
    assert bad_chk["ok"] is False and len(bad_chk["issues"]) >= 3

    good_chain = build_human_vo_filter_chain()
    assert validate_human_vo_filter(good_chain)["ok"] is True


def test_regression_anti_slop_ui_and_ambient_performance_guards():
    app_txt = (ROOT_DIR / "story_studio" / "app.py").read_text(encoding="utf-8")
    assert "#7D2AE8" not in app_txt and "#00C4CC" not in app_txt
    assert "prefers-reduced-motion" in app_txt
    assert "visibilitychange" in app_txt
    assert "cs-wave-bg-canvas" in app_txt
    assert "Math.min(window.devicePixelRatio || 1, 1.5)" in app_txt
    assert "background: transparent !important" in app_txt
    assert "backdrop-filter: blur(" in app_txt
    assert "rgba(255, 255, 255, 0.94)" in app_txt
    assert "rgba(15, 23, 42, 0.78)" in app_txt
    assert "cs-top-bar-card" in app_txt
    assert "btn_lets_begin" not in app_txt and "ui_stage" not in app_txt
    assert "cs-kling-bg-video" not in app_txt and "bg_reel_select" not in app_txt

    for cfg in (ROOT_DIR / ".streamlit" / "config.toml", ROOT_DIR / "story_studio" / ".streamlit" / "config.toml"):
        t = cfg.read_text(encoding="utf-8")
        assert 'base = "light"' in t
        assert 'backgroundColor = "#FFFFFF"' in t
        assert "#7D2AE8" not in t and "#F59E0B" not in t


def _measure_shift_jitter_std(video_path: Path, max_frames: int = 40) -> tuple[float, float, float]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    assert len(frames) >= 12, f"Expected >= 12 frames in {video_path}, got {len(frames)}"
    dxs, dys = [], []
    for i in range(1, len(frames)):
        (dx, dy), _ = cv2.phaseCorrelate(frames[i - 1], frames[i])
        dxs.append(dx)
        dys.append(dy)
    return fps, float(np.std(dxs)), float(np.std(dys))


def _measure_full_reel_continuity(video_path: Path) -> tuple[float, float]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    assert len(frames) >= 60, f"Expected full reel frames in {video_path}, got {len(frames)}"
    diffs = [float(np.abs(frames[i] - frames[i - 1]).mean()) for i in range(1, len(frames))]
    loop_seam_diff = float(np.abs(frames[-1] - frames[0]).mean())
    return float(max(diffs)), loop_seam_diff


def test_regression_smooth_subpixel_motion_no_jitter():
    from render.motion_25d import compute_video_motion_score, generate_stylized_keyframe, render_25d_ken_burns_clip

    reel = ROOT_DIR / "assets" / "kling_bg_reel.mp4"
    fps, dx_std, dy_std = _measure_shift_jitter_std(reel, max_frames=40)
    assert fps >= 50.0, f"Expected silky 60fps background reel, got {fps}"
    assert dx_std < 0.12 and dy_std < 0.12, f"Background reel still shows shaky frame jitter: dx_std={dx_std:.4f}, dy_std={dy_std:.4f}"
    max_frame_diff, loop_seam_diff = _measure_full_reel_continuity(reel)
    assert max_frame_diff < 5.0, f"Background reel has transition jump spike: max_frame_diff={max_frame_diff:.3f}"
    assert loop_seam_diff < 5.0, f"Background reel has loop seam jump: loop_seam_diff={loop_seam_diff:.3f}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        kf = generate_stylized_keyframe("Astronaut on amber canyon", tmp_p / "kf.png", size=(1280, 720), seed_index=2)
        clip = Path(render_25d_ken_burns_clip(kf, tmp_p / "smooth.mp4", duration_sec=1.5, resolution=(640, 360), fps=24, motion_index=2))
        score = compute_video_motion_score(clip)
        assert score["is_static"] is False, f"Smooth clip flagged as static: {score}"
        _, c_dx_std, c_dy_std = _measure_shift_jitter_std(clip, max_frames=30)
        assert c_dx_std < 0.12 and c_dy_std < 0.12, f"Rendered 2.5D clip has pixel-snap jitter: dx_std={c_dx_std:.4f}, dy_std={c_dy_std:.4f}"
