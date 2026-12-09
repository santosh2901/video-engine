"""Unit tests: Beat Chronology, 3-5s Shot Caps, Character/Prop Registry, Human VO, Lyria Ducking, Translation Lock & Colab/HF Router."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio import (
    BEAT_MOOD_PRESETS,
    DEFAULT_LYRIA_NEGATIVE_PROMPT,
    HUMAN_VO_FILTER_CONFIG,
    LANGUAGE_LOCK_MODES,
    LyriaMusicGenerator,
    build_human_vo_filter_chain,
    mix_vo_with_lyria_ducking,
    translate_line_with_lock,
    validate_human_vo_filter,
    validate_language_lock,
)
from planning import (
    BEAT_STAGE_ORDER,
    CAMERA_MOVEMENTS,
    SceneSpec,
    assign_and_order_beats,
    extract_project_props,
    lock_character_and_prop_prompt,
    slice_scene_into_micro_shots,
)
from render import COLAB_API_BASE, COLAB_MCP_ENDPOINT, ColabRuntimeManager, ComputeRouter


def _mk_scene(sid: int, chapter: str, narr: str, vis: str, dur: float = 4.0, beat_stage: str = "Action") -> SceneSpec:
    return SceneSpec(
        scene_id=sid,
        chapter=chapter,
        beat_stage=beat_stage,
        visual_tier="parallax_25d",
        narration=narr,
        visual_prompt=vis,
        motion_prompt="smooth camera glide",
        estimated_duration_sec=dur,
    )


def test_unit_beat_ordering_chronological():
    scenes = [
        _mk_scene(1, "Closing Moral", "And that is the wisdom shared across the village.", "Warm lantern courtyard", beat_stage="Moral"),
        _mk_scene(2, "Cold Open Hook", "Midnight shadows creaked outside the scholar's courtyard.", "Moonlit stone courtyard", beat_stage="Hook"),
        _mk_scene(3, "Climax Reveal", "Sunlight revealed every thief trapped beside the empty well.", "Sunrise over courtyard well", beat_stage="Reveal"),
        _mk_scene(4, "The Plan", "The scholar whispered a clever strategy to his wife.", "Scholar whispering in doorway", beat_stage="Plan"),
        _mk_scene(5, "Midnight Setup", "Two burglars waited quietly behind the mango trees.", "Burglars crouching by trees", beat_stage="Setup"),
        _mk_scene(6, "The Action", "They dragged the heavy trunk and poured out bucket after bucket.", "Burglars lifting wooden bucket", beat_stage="Action"),
    ]
    ordered = assign_and_order_beats(scenes, enforce_order=True)
    stages = [s.beat_stage for s in ordered]
    assert stages == ["Hook", "Setup", "Plan", "Action", "Reveal", "Moral"]
    orders = [BEAT_STAGE_ORDER[s.beat_stage] for s in ordered]
    assert orders == sorted(orders)
    assert [s.scene_id for s in ordered] == [1, 2, 3, 4, 5, 6]


def test_unit_shot_slicer_duration_caps_and_camera_moves():
    assert "over_shoulder" in CAMERA_MOVEMENTS and "reaction_cut" in CAMERA_MOVEMENTS
    long_scene = _mk_scene(
        1,
        "Action",
        "All night long the tireless burglars hauled water out of the deep sandstone well under dim stars.",
        "Burglars pulling water buckets beside sandstone well at night",
        dur=24.0,
    )
    shots = slice_scene_into_micro_shots(
        long_scene,
        min_sec=3.0,
        max_sec=5.0,
        character_locks=["burglar_1"],
        prop_locks=["stone_well"],
    )
    assert len(shots) >= 5
    assert abs(sum(s.duration_sec for s in shots) - 24.0) < 0.05
    seen_cams = set()
    for idx, sh in enumerate(shots):
        assert 3.0 <= sh.duration_sec <= 5.0
        seen_cams.add(sh.camera_move)
        if idx > 0:
            assert sh.camera_move != shots[idx - 1].camera_move
    assert len(seen_cams) >= 4


def test_unit_character_and_prop_registry():
    story = "Captain Aria carried a heavy iron trunk and brass lantern toward the stone well while trimmed mustache glimmered."
    props = extract_project_props(story)
    prop_ids = {p["prop_id"] for p in props}
    assert {"iron_trunk", "brass_lantern", "stone_well"}.issubset(prop_ids)

    chars = [
        {
            "char_id": "captain_aria",
            "name": "Captain Aria",
            "aliases": ["aria", "captain aria"],
            "visual_dna": "Captain Aria (determined Pixar 3D explorer in cobalt coat, thick beard and crisp dark eyes)",
        }
    ]
    locked = lock_character_and_prop_prompt(
        visual_prompt="Medium shot at the courtyard well.",
        narration="Captain Aria grips the iron trunk and brass lantern with trimmed beard.",
        characters=chars,
        props=props,
    )
    assert "captain_aria" in locked["character_ids"]
    assert "iron_trunk" in locked["prop_ids"]
    assert "PROP CONTINUITY LOCK" in locked["prompt"]
    assert "floating prop" in locked["negative_prompt"].lower()
    assert "vanishing beard" in locked["negative_prompt"].lower()


def test_unit_human_vo_filter_config():
    chain = build_human_vo_filter_chain()
    assert f"highpass=f={HUMAN_VO_FILTER_CONFIG['highpass_hz']}" in chain
    assert "afftdn=nf=-28:nr=6" in chain
    assert "equalizer=f=220" in chain
    assert "loudnorm=I=-16.0:TP=-1.0" in chain
    assert validate_human_vo_filter(chain)["ok"] is True


def test_unit_lyria_generator_and_ducking_mixer():
    assert set(["Hook", "Setup", "Plan", "Action", "Reveal", "Moral"]).issubset(BEAT_MOOD_PRESETS.keys())
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        gen = LyriaMusicGenerator(provider="local_synth")
        score_wav = tmp_p / "lyria_action.wav"
        meta = gen.generate_score(score_wav, duration_sec=4.0, beat_stage="Action", seed=77, negative_prompt=DEFAULT_LYRIA_NEGATIVE_PROMPT)
        assert score_wav.exists() and meta["tempo_bpm"] == BEAT_MOOD_PRESETS["Action"]["tempo_bpm"]
        assert meta["negative_prompt"] == DEFAULT_LYRIA_NEGATIVE_PROMPT

        # Build clean human VO wav and verify -22 to -26 LUFS ducked mix
        sr = 48000
        t = np.linspace(0, 4.0, int(4.0 * sr), endpoint=False, dtype=np.float32)
        vo_wav = tmp_p / "vo.wav"
        sf.write(str(vo_wav), (0.14 * np.sin(2 * np.pi * 190 * t)).astype(np.float32), sr)
        mixed_wav = tmp_p / "mixed.wav"
        m_res = mix_vo_with_lyria_ducking(vo_wav, score_wav, mixed_wav, music_target_lufs=-24.0, vo_target_lufs=-16.0)
        assert mixed_wav.exists() and m_res["ducking_enabled"] is True
        assert -26.0 <= m_res["music_lufs"] <= -22.0


def test_unit_translation_language_lock():
    assert set(LANGUAGE_LOCK_MODES) == {"English Only", "Telugu Only", "Bilingual Subtitles"}
    te_line = translate_line_with_lock("Tenali walked into the moonlit garden well.", target_lang="te", mode="Telugu Only")
    assert validate_language_lock(te_line, mode="Telugu Only")["ok"] is True

    en_line = translate_line_with_lock("The hero kept calm at dawn.", target_lang="en", mode="English Only")
    assert validate_language_lock(en_line, mode="English Only")["ok"] is True

    bi_line = translate_line_with_lock("Wisdom wins without violence.", target_lang="te", mode="Bilingual Subtitles")
    assert "\n" in bi_line


def test_unit_colab_runtime_manager_and_compute_router():
    mgr = ColabRuntimeManager(worker_url="", oauth_token="oauth_tok_demo", accelerator="L4", auto_shutdown_idle=True)
    assert mgr.state == "Disconnected"
    assert mgr.get_mcp_config()["endpoint"] == COLAB_MCP_ENDPOINT
    assert mgr.get_mcp_config()["api_base"] == COLAB_API_BASE

    prov_ok = MagicMock(status_code=201)
    prov_ok.json.return_value = {"runtimeId": "rt-l4-99", "workerUrl": "https://colab-l4.ngrok-free.app"}
    with patch("render.colab_runtime.requests.post", return_value=prov_ok):
        p_res = mgr.provision_runtime("L4")
        assert p_res["ok"] is True and mgr.state == "Ready" and mgr.runtime_id == "rt-l4-99"

    # Idle auto-shutdown conserves compute units
    with patch("render.colab_runtime.requests.delete", return_value=MagicMock(status_code=204)):
        sd_res = mgr.auto_shutdown_if_idle(idle_seconds=60.0, now_ts=time.time() + 120.0)
        assert sd_res["triggered"] is True and mgr.state == "Disconnected"

    # ComputeRouter fallback ordering
    router = ComputeRouter(colab_url="https://colab-demo.ngrok-free.app", colab_api_key="sec", hf_token="hf_tok")
    ok_resp = MagicMock(status_code=200, content=b'{"gpu": "NVIDIA L4"}')
    ok_resp.json.return_value = {"gpu": "NVIDIA L4"}
    with patch("render.compute_router.requests.get", return_value=ok_resp):
        assert router.select_active_backend(preferred="auto", probe_network=True)["backend"] == "colab"
    with patch("render.compute_router.requests.get", side_effect=OSError("down")):
        assert router.select_active_backend(preferred="colab", probe_network=True)["backend"] == "huggingface"
    old_c, old_h, old_w = os.environ.pop("COLAB_WORKER_URL", None), os.environ.pop("HF_TOKEN", None), os.environ.pop("HF_WORKER_URL", None)
    try:
        assert ComputeRouter(colab_url="", hf_token="", hf_worker_url="").select_active_backend(probe_network=False)["backend"] == "local_25d"
    finally:
        if old_c is not None:
            os.environ["COLAB_WORKER_URL"] = old_c
        if old_h is not None:
            os.environ["HF_TOKEN"] = old_h
        if old_w is not None:
            os.environ["HF_WORKER_URL"] = old_w
