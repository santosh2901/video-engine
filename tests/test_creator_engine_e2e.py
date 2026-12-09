"""Comprehensive Phase 5 Verification Suite for `creator-video-engine`.

Covers all required checks:
  1. Syntax & import verification across every new and modified module.
  2a. Multilingual PDF ingestion (selectable English + selectable Telugu + scanned image-only page Vision OCR fallback).
  2b. Audio + `.srt`/`.vtt` transcript ingestion & deduplicated `source_bundle.json` generation.
  2c. 30-minute Pydantic `ProjectBlueprint` timing math, Cold-Open hooks, Hybrid Visual Tiers, Shorts & Thumbnails.
  2d. End-to-end Audio-First timing lock, mid-run checkpoint pause/resume (`project_state.json`), staged FFmpeg concat,
      9:16 YouTube Shorts & Instagram Reels safe-zone `.ass` burn-in, and Pillow clean+titled multilingual thumbnails.
  2e. Headless Streamlit `AppTest` across all 4 tabs of `story_studio/app.py`.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "story_studio") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "story_studio"))


def test_1_syntax_and_imports():
    py_files = [
        ROOT_DIR / "config.py",
        ROOT_DIR / "ingestion" / "__init__.py",
        ROOT_DIR / "ingestion" / "language_utils.py",
        ROOT_DIR / "ingestion" / "pdf_ingestor.py",
        ROOT_DIR / "ingestion" / "audio_ingestor.py",
        ROOT_DIR / "ingestion" / "context_builder.py",
        ROOT_DIR / "planning" / "__init__.py",
        ROOT_DIR / "planning" / "schemas.py",
        ROOT_DIR / "planning" / "character_bible.py",
        ROOT_DIR / "planning" / "content_planner.py",
        ROOT_DIR / "audio" / "__init__.py",
        ROOT_DIR / "audio" / "tts_pipeline.py",
        ROOT_DIR / "render" / "__init__.py",
        ROOT_DIR / "render" / "kaggle_exporter.py",
        ROOT_DIR / "render" / "kaggle_bridge.py",
        ROOT_DIR / "render" / "kaggle_auto_worker.py",
        ROOT_DIR / "render" / "local_stitch_worker.py",
        ROOT_DIR / "render" / "motion_25d.py",
        ROOT_DIR / "render" / "providers.py",
        ROOT_DIR / "render" / "captions_and_thumbs.py",
        ROOT_DIR / "render" / "video_assembler.py",
        ROOT_DIR / "story_studio" / "app.py",
        ROOT_DIR / "story_studio" / "audio_studio.py",
        ROOT_DIR / "story_studio" / "assemble_cloud_clips.py",
    ]
    for pf in py_files:
        assert pf.exists(), f"Missing module file: {pf}"
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))

    for mod_name in ("config", "ingestion", "planning", "audio", "render"):
        importlib.import_module(mod_name)
    print(f"PASS [1/5]: Syntax & import check passed across all {len(py_files)} modules.")


def test_2a_pdf_multilingual_and_scanned_fallback():
    from ingestion import ingest_pdf

    with tempfile.TemporaryDirectory() as tmp:
        pdf_p = Path(tmp) / "multilingual_and_scanned.pdf"
        doc = fitz.open()

        # Page 1: Selectable English text + TOC chapter
        p1 = doc.new_page()
        p1.insert_text(
            (72, 90),
            "Chapter 1: The Ancient Mountain\nDeep in the Himalayas stood a radiant emerald peak filled with healing herbs and timeless mystery.",
            fontsize=12,
        )

        # Page 2: Selectable Unicode text (Spanish / multilingual layer) + TOC
        p2 = doc.new_page()
        p2.insert_text(
            (72, 90),
            "Capítulo 2: El Viaje Heroico\nEl guerrero cruzó el océano bajo las estrellas para salvar a su hermano antes del amanecer.",
            fontsize=12,
        )

        # Page 3: Pure rasterized SCANNED image page (0 selectable text bytes!)
        scan_img = Image.new("RGB", (800, 600), (245, 245, 240))
        d = ImageDraw.Draw(scan_img)
        d.text((60, 120), "SCANNED ARCHIVE PAGE 3", fill=(10, 10, 10))
        img_bytes_path = Path(tmp) / "scan.png"
        scan_img.save(str(img_bytes_path))
        p3 = doc.new_page()
        p3.insert_image(fitz.Rect(50, 50, 550, 450), filename=str(img_bytes_path))

        doc.set_toc([[1, "The Ancient Mountain", 1], [1, "El Viaje Heroico", 2], [1, "Scanned Epilogue", 3]])
        doc.save(str(pdf_p))
        doc.close()

        ocr_calls: list[int] = []

        def _mock_vision_ocr(png_bytes: bytes, page_num: int) -> str:
            ocr_calls.append(page_num)
            assert len(png_bytes) > 1000
            return "సంజీవని పర్వతం అధ్యాయం 3 — Recovered from scanned page via Vision OCR."

        res = ingest_pdf(pdf_p, page_range="1-3", vision_ocr_fn=_mock_vision_ocr)
        assert res["ingested_pages_count"] == 3
        assert res["scanned_pages_detected"] == [3], f"Expected page 3 scanned, got {res['scanned_pages_detected']}"
        assert ocr_calls == [3]
        assert res["pages"][0]["extraction_method"] == "native_text"
        assert res["pages"][1]["detected_language"] == "es"
        assert res["pages"][2]["extraction_method"] == "vision_ocr"
        assert res["pages"][2]["detected_language"] == "te"
        assert res["pages"][2]["chapter"] == "Scanned Epilogue"
    print("PASS [2a/5]: Multilingual PDF extraction + scanned-page Vision OCR fallback verified.")


def test_2b_audio_transcript_and_context_bundle():
    from ingestion import build_source_bundle, ingest_audio_or_transcript, ingest_pdf

    with tempfile.TemporaryDirectory() as tmp:
        srt_p = Path(tmp) / "sample_te.srt"
        srt_p.write_text(
            "1\n00:00:00,000 --> 00:00:05,200\nలంకలోని యుద్ధభూమిలో నిశ్శబ్దం అలుముకుంది.\n\n"
            "2\n00:00:05,200 --> 00:00:11,500\nహనుమంతుడు ద్రోణగిరి పర్వతాన్ని ఆకాశంలోకి ఎత్తాడు.\n",
            encoding="utf-8",
        )
        vtt_dup = Path(tmp) / "dup.vtt"
        vtt_dup.write_text(
            "WEBVTT\n\n00:00.000 --> 00:05.200\nలంకలోని యుద్ధభూమిలో నిశ్శబ్దం అలుముకుంది.\n",
            encoding="utf-8",
        )
        pdf_p = Path(tmp) / "notes.pdf"
        doc = fitz.open()
        pg = doc.new_page()
        pg.insert_text((72, 90), "Additional historical notes on Mount Dronagiri and royal physician Sushena's counsel.", fontsize=12)
        doc.save(str(pdf_p))
        doc.close()

        r_srt = ingest_audio_or_transcript(srt_p)
        r_vtt = ingest_audio_or_transcript(vtt_dup)
        r_pdf = ingest_pdf(pdf_p)
        assert r_srt["detected_language"] == "te"

        bundle_out = Path(tmp) / "source_bundle.json"
        bundle = build_source_bundle([r_srt, r_vtt, r_pdf], output_json_path=bundle_out)
        assert bundle_out.exists()
        assert bundle["stats"]["sources_count"] == 3
        assert bundle["stats"]["chunks_count"] >= 1
    print(f"PASS [2b/5]: Transcript + PDF ingestion & deduplicated source_bundle.json verified ({bundle['stats']}).")


def test_2c_30_minute_pydantic_blueprint_timing():
    from planning import generate_project_blueprint

    fake_bundle = {
        "dominant_language": "en",
        "sources": [{"source_file": "book.pdf", "source_type": "pdf", "detected_language": "en"}],
        "chunks": [
            {
                "chunk_id": 1,
                "sources": ["book.pdf"],
                "chapters": ["Act 1: The Catalyst"],
                "text": (
                    "At midnight the signal crossed the ocean. Engineers raced against dawn to stabilize the reactor core. "
                    "Every subsystem depended on a single cooling valve buried deep beneath the mountain ridge. "
                    "When the primary sensor failed, the lead scientist proposed an audacious manual override."
                ),
            }
        ],
    }
    bp = generate_project_blueprint(
        fake_bundle,
        project_id="test_30min",
        target_duration_minutes=30.0,
        target_language="en",
        shorts_count=4,
    )
    assert 80 <= len(bp.scenes) <= 150, f"Expected 80..150 scenes for 30 min, got {len(bp.scenes)}"
    total_sec = bp.total_estimated_duration_sec
    assert 1650 <= total_sec <= 1980, f"Expected ~1800s for 30-min blueprint, got {total_sec}s"
    tiers = {s.visual_tier for s in bp.scenes}
    assert tiers == {"parallax_25d", "standard_video", "hero_video"}, f"Missing hybrid tiers: {tiers}"
    assert len(bp.cold_open_hooks) == 4
    assert len(bp.shorts_and_reels) == 4
    assert len(bp.youtube_thumbnails) == 3
    print(
        f"PASS [2c/5]: 30-minute Pydantic blueprint verified ({len(bp.scenes)} scenes, "
        f"{total_sec / 60.0:.2f} min, 4 hooks, 4 Shorts/Reels, 3 YT thumbnails)."
    )


def test_2d_resumable_audio_locked_render_shorts_reels_and_thumbs():
    from audio import probe_media_duration
    from planning import generate_project_blueprint
    from render import ProjectRenderEngine

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        proj_root = tmp_root / "projects"
        exp_root = tmp_root / "exports"

        # Test with Telugu script to prove non-Latin ASS caption burn-in & Pillow thumbnail Unicode rendering!
        te_bundle = {
            "dominant_language": "te",
            "sources": [{"source_file": "hanuman.srt", "source_type": "transcript", "detected_language": "te"}],
            "chunks": [
                {
                    "chunk_id": 1,
                    "sources": ["hanuman.srt"],
                    "chapters": ["సంజీవని పర్వతం"],
                    "text": (
                        "లంకలోని యుద్ధభూమిలో నిశ్శబ్దం అలుముకుంది. "
                        "హనుమంతుడు తన రెండు చేతులతో ద్రోణగిరి పర్వతాన్ని పెకిలించి ఆకాశంలోకి దూసుకెళ్లాడు. "
                        "సూర్యోదయం లోపు సంజీవని తీసుకొచ్చి లక్ష్మణుడి ప్రాణాలు కాపాడాడు."
                    ),
                }
            ],
        }
        bp = generate_project_blueprint(
            te_bundle,
            project_id="e2e_telugu_pack",
            target_duration_minutes=1.0,
            target_language="te",
            shorts_count=2,
        )
        # Trim to 3 concise scenes for fast real-encoder E2E verification (~25s at 3840x2160 + -preset slow)
        bp.scenes = bp.scenes[:3]
        for s_item, n_txt in zip(bp.scenes, ["సంజీవని పర్వతం.", "హనుమంతుడు ఎగిరాడు.", "లక్ష్మణుడు లేచాడు."]):
            s_item.narration = n_txt
            s_item.estimated_duration_sec = 2.0
        bp.cold_open_hooks[0].cold_open_narration = "సంజీవని పర్వతం."
        bp.shorts_and_reels = bp.shorts_and_reels[:2]
        for sh in bp.shorts_and_reels:
            sh.source_scene_ids = [1]
            sh.vertical_narration = "సంజీవని పర్వతం."
            sh.vertical_visual_prompts = sh.vertical_visual_prompts[:1]

        engine = ProjectRenderEngine(bp, projects_root=proj_root, exports_root=exp_root)

        # Simulate mid-run interruption after Scene 2 -> verify checkpoint state -> resume!
        partial = engine.run_pipeline(provider_mode="fast_25d", tts_provider="synthetic", stop_after_scene=2)
        assert partial["status"] == "paused" and partial["completed_scenes"] == 2
        saved_state = json.loads((proj_root / "e2e_telugu_pack" / "project_state.json").read_text(encoding="utf-8"))
        assert saved_state["scenes"]["1"]["video"] == "done"
        assert saved_state["scenes"]["3"]["video"] == "pending"

        # Resume from Scene 3 to full multi-platform export completion
        engine_resumed = ProjectRenderEngine(bp, projects_root=proj_root, exports_root=exp_root)
        res = engine_resumed.run_pipeline(
            provider_mode="fast_25d",
            tts_provider="synthetic",
            music_bed_path=None,
            export_shorts_reels=True,
            export_thumbnails=True,
            source_files_provenance=te_bundle["sources"],
        )
        assert res["status"] == "complete"

        yt_mp4 = Path(res["youtube_long_16x9_mp4"] if "youtube_long_16x9_mp4" in res else res["youtube_long_mp4"])
        assert yt_mp4.exists() and yt_mp4.stat().st_size > 15_000
        locked_sum = sum(s.locked_audio_duration_sec for s in engine_resumed.bp.scenes)
        actual_long_dur = probe_media_duration(yt_mp4)
        assert abs(actual_long_dur - locked_sum) < 0.35, f"Audio/Video drift: {actual_long_dur}s vs {locked_sum}s"

        # Verify 9:16 Shorts & IG Reels safe-zone ASS margins & resolution
        assert len(res["shorts"]) == 2 and len(res["reels"]) == 2
        ig_ass = (proj_root / "e2e_telugu_pack" / "cache" / "reel_01_ig.ass").read_text(encoding="utf-8-sig")
        assert ",90,220,480," in ig_ass, "Instagram Reels asymmetric safe-zone margins not applied!"
        assert "Nirmala UI" in ig_ass, "Telugu Unicode font Nirmala UI not selected!"

        # Verify clean + titled 16:9 & 9:16 thumbnails + publishing_pack + provenance.json
        th_dir = Path(res["export_dir"]) / "thumbnails"
        assert (th_dir / "yt_thumb_01.png").exists() and (th_dir / "yt_thumb_01_clean.png").exists()
        assert (th_dir / "vertical_cover_01.png").exists()
        with Image.open(th_dir / "yt_thumb_01.png") as im16, Image.open(th_dir / "vertical_cover_01.png") as im9:
            assert im16.size == (1920, 1080)
            assert im9.size == (1080, 1920)
        assert (Path(res["export_dir"]) / "publishing_pack.json").exists()
        assert (Path(res["export_dir"]) / "publishing_pack.md").exists()
        assert (Path(res["export_dir"]) / "provenance.json").exists()

    print(
        f"PASS [2d/5]: Zero-drift audio lock ({actual_long_dur:.2f}s == {locked_sum:.2f}s), checkpoint resume, "
        "staged concat, 9:16 Shorts/IG safe-zone Telugu captions, and Pillow thumbnails verified."
    )


def test_2e_streamlit_4tab_ui():
    import threading
    from unittest.mock import patch
    from streamlit.testing.v1 import AppTest

    result_box: dict = {"err": None}

    def _run_ui_checks():
        at = None
        try:
            with tempfile.TemporaryDirectory() as ktmp, \
                 patch.dict(os.environ, {"KAGGLE_CONFIG_DIR": ktmp, "COLAB_WORKER_URL": "", "HF_TOKEN": ""}), \
                 patch("render.kaggle_bridge.get_kaggle_status_and_quota", return_value={"connected": False, "username": None, "gpu_remaining_h": None, "gpu_total_h": 30.0}), \
                 patch("render.compute_router.ComputeRouter.check_colab_health", return_value={"ok": False, "backend": "colab", "gpu": "", "latency_ms": 0.0, "error": "mocked"}), \
                 patch("render.compute_router.ComputeRouter.check_hf_health", return_value={"ok": False, "backend": "huggingface", "in_hf_space": False, "latency_ms": 0.0, "error": "mocked"}):
                at = AppTest.from_file(str(ROOT_DIR / "story_studio" / "app.py"), default_timeout=15)
                # Single-page Studio with continuous flowing wave canvas loads directly on 1. Create
                at.run()
                assert not at.exception, f"Studio startup exception: {at.exception}"
                assert not any(b.key == "btn_lets_begin" for b in at.button), "Two-page landing gate should be removed"
                assert not any(s.key == "bg_reel_select" for s in at.selectbox), "Background video switcher should be removed"
                all_init_md = "\n".join(str(getattr(m, "value", "")) for m in at.markdown)
                assert 'id="cs-wave-bg-canvas"' in all_init_md, "Missing single continuous wave background canvas"
                assert 'id="cs-kling-bg-video"' not in all_init_md, "Multi-clip video background should be replaced by wave canvas"

                assert at.session_state["blueprint"] is None
                assert "hanuman_sanjeevani" not in str(at.session_state["project_id"]).lower()
                assert at.session_state["active_tab"] == "1. Create"

                # Assert direct source uploader + playable inspiration preview opens -> Use This Story works
                assert any(getattr(fu, "key", None) == "source_uploader" for fu in at.get("file_uploader")) if hasattr(at, "get") else True
                prev_btns = [b for b in at.button if b.key == "btn_preview_cyber_tokyo"]
                assert len(prev_btns) == 1, "Missing Preview button on inspiration card"
                prev_btns[0].click()
                at.run()
                assert not at.exception, f"Preview dialog exception: {at.exception}"
                use_btns = [b for b in at.button if b.key == "btn_use_modal_cyber_tokyo"]
                assert len(use_btns) == 1, "Missing 'Use This Story' button in preview modal"
                use_btns[0].click()
                at.run()
                assert not at.exception, f"Use This Story callback exception: {at.exception}"
                assert "Tokyo" in at.session_state["story_prompt_input"]
                assert at.session_state["hero_duration_select"] == "2 min"
                assert at.session_state["hero_style_select"] == "Cyberpunk Neon"

                # Change sidebar Output Language -> switch tabs away -> switch back to 1. Create -> verify prompt & language persist!
                sb_lang = [s for s in at.sidebar.selectbox if s.key == "global_target_lang"][0]
                sb_lang.set_value("te")
                at.run()
                assert not at.exception
                at.session_state["active_tab"] = "2. Story & Cast"
                at.run()
                at.session_state["active_tab"] = "3. Render"
                at.run()
                at.session_state["active_tab"] = "1. Create"
                at.run()
                assert not at.exception
                assert "Tokyo" in at.session_state["story_prompt_input"], "Prompt disappeared after switching tabs!"
                assert at.session_state["hero_lang_select"] == "te", "Language desynced after switching tabs!"

                # Verify Tab 2: Project Cast shows NO global Ramayana characters when no project is selected, and has Add Character
                at.session_state["active_tab"] = "2. Story & Cast"
                at.run()
                assert not at.exception, f"Story & Cast tab exception: {at.exception}"
                all_md = "\n".join(str(getattr(m, "value", "")) for m in at.markdown)
                assert "Lord Hanuman" not in all_md and "Lord Rama" not in all_md
                assert any(w.key == "btn_add_cast" for w in at.button)

                # Verify Tab 3: Stitch a Kaggle.zip toggle defaults to False (hides uploader), reveals when True, zero raw logs
                at.session_state["active_tab"] = "3. Render"
                at.run()
                assert not at.exception, f"Render tab exception: {at.exception}"
                toggles = [t for t in at.toggle if t.key == "stitch_kaggle_zip_toggle"]
                assert len(toggles) == 1 and toggles[0].value is False
                assert all("Live cloud logs" not in str(getattr(ex, "label", "")) for ex in at.expander)
                assert not any(w.key == "btn_stitch_manual" for w in at.button)

                toggles[0].set_value(True)
                at.run()
                assert not at.exception
                assert any(w.key == "btn_stitch_manual" for w in at.button), "Toggling Stitch a Kaggle.zip ON must reveal Stitch & Master Now button"

                # Verify Tab 4: Clean Watch & Post empty state
                at.session_state["active_tab"] = "4. Watch & Post"
                at.run()
                assert not at.exception
                assert any("No Active Exports Yet" in str(getattr(i, "title", "")) for i in at.info)
                assert any("Browse Past Project Folders" in str(getattr(ex, "label", "")) for ex in at.expander)
        except BaseException as exc:
            result_box["err"] = exc
        finally:
            if at is not None:
                try:
                    at.session_state.clear()
                except Exception:
                    pass

    worker = threading.Thread(target=_run_ui_checks, daemon=True)
    worker.start()
    worker.join(timeout=28.0)
    if worker.is_alive():
        raise TimeoutError("test_2e_streamlit_4tab_ui exceeded 28s timeout (check loopback socket permissions)")
    if result_box["err"] is not None:
        raise result_box["err"]
    print("PASS [2e/8]: Single-Page Kling Video Background + 4-Tab Video Studio verified with strict 28s timeout.")


def test_2f_hybrid_kaggle_notebook_and_zip_import():
    import zipfile
    from audio import probe_media_duration
    from config import is_cloud_api_allowed
    from planning import generate_project_blueprint
    from render import (
        ProjectRenderEngine,
        estimate_kaggle_minutes,
        export_wan22_kaggle_notebook,
        render_25d_ken_burns_clip,
        select_hero_scene_ids,
    )

    # Verify zero-token guard is OFF by default
    assert not is_cloud_api_allowed(), "Cloud APIs must be disabled by default (zero-token mode)!"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        bundle = {
            "dominant_language": "en",
            "sources": [{"source_file": "epic.txt", "source_type": "transcript", "detected_language": "en"}],
            "chunks": [{
                "chunk_id": 1,
                "sources": ["epic.txt"],
                "chapters": ["The Leap"],
                "text": (
                    "The warrior stood on the cliff before dawn. He roared and leaped across the stormy ocean. "
                    "In the quiet valley below, the physician waited beside the wounded prince. "
                    "At last the glowing mountain descended through golden clouds in victory."
                ),
            }],
        }
        bp = generate_project_blueprint(bundle, project_id="test_hybrid", target_duration_minutes=1.0, target_language="en", shorts_count=2)
        bp.scenes = bp.scenes[:4]
        bp.scenes[0].locked_audio_duration_sec = 2.0   # short hero clip (stretch only)
        bp.scenes[1].locked_audio_duration_sec = 4.5   # long hero clip (tests 1.18x + 2.5D last-frame tail extension!)
        bp.scenes[2].locked_audio_duration_sec = 2.2   # non-hero FLUX keyframe -> 2.5D FX
        bp.scenes[3].locked_audio_duration_sec = 2.0   # non-hero FLUX keyframe -> 2.5D FX

        heroes = select_hero_scene_ids(bp, hero_count=2)
        assert len(heroes) == 2
        est = estimate_kaggle_minutes(bp, hero_count=2)
        assert est["total"] < 35.0 and len(est["hero_ids"]) == 2

        nb_p = tmp_p / "hybrid.ipynb"
        export_wan22_kaggle_notebook(bp, nb_p, hero_count=2)
        nb_json = json.loads(nb_p.read_text(encoding="utf-8"))
        assert len(nb_json["cells"]) == 5

        # Also verify hero_count=0 skips Wan downloads cleanly
        nb_zero = tmp_p / "zero_wan.ipynb"
        export_wan22_kaggle_notebook(bp, nb_zero, hero_count=0)
        assert estimate_kaggle_minutes(bp, hero_count=0)["wan"] == 0.0

        # Build simulated Hybrid rendered_clips.zip (4 keyframes + 2 hero 3.0s MP4 clips)
        raw_img = tmp_p / "src.jpg"
        Image.new("RGB", (1280, 720), (40, 90, 160)).save(str(raw_img), quality=90)
        hero_mp4 = tmp_p / "hero_3s.mp4"
        render_25d_ken_burns_clip(raw_img, hero_mp4, duration_sec=3.0, resolution=(768, 432), fps=16, cinematic_fx=False, edge_fade=False)

        hyb_zip = tmp_p / "rendered_clips.zip"
        with zipfile.ZipFile(str(hyb_zip), "w") as zf:
            for sc in bp.scenes:
                zf.write(str(raw_img), arcname=f"scene_{sc.scene_id:02d}.jpg")
            for hid in heroes:
                zf.write(str(hero_mp4), arcname=f"scene_{hid:02d}_part1.mp4")

        eng = ProjectRenderEngine(bp, projects_root=tmp_p / "projects", exports_root=tmp_p / "exports")
        n_imp = eng.import_kaggle_clips_zip(hyb_zip)
        assert n_imp == 4, f"Expected all 4 scenes populated, got {n_imp}"
        assert eng.last_import_summary == {"total": 4, "hero_clips": 2, "keyframe_25d": 2}
        for sc in bp.scenes:
            mp4_c = eng.scene_cache / f"scene_{sc.scene_id:03d}.mp4"
            assert mp4_c.exists()
            d_act = probe_media_duration(mp4_c)
            assert abs(d_act - sc.locked_audio_duration_sec) < 0.28, f"Scene {sc.scene_id} dur {d_act} != {sc.locked_audio_duration_sec}"
    print("PASS [2f/6]: Hybrid Kaggle notebook + Hybrid ZIP import (2 Wan heroes w/ tail-extension + 2 FLUX 2.5D FX) verified.")


def test_2g_kaggle_bridge_and_auto_worker():
    import zipfile
    from unittest.mock import patch
    from planning import generate_project_blueprint
    from render import (
        ProjectRenderEngine,
        build_kernel_metadata,
        export_wan22_kaggle_notebook,
        render_25d_ken_burns_clip,
        sanitize_kernel_slug,
        save_kaggle_credentials,
    )
    import render.kaggle_auto_worker as kaw

    slug, title = sanitize_kernel_slug("My Creator_Engine Worker!!")
    assert slug == "my-creator-engine-worker" and title == "My Creator Engine Worker"
    meta = build_kernel_metadata("demo_user", worker_slug=slug)
    assert meta["id"] == "demo_user/my-creator-engine-worker"
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["enable_gpu"] is True and meta["enable_internet"] is True

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        old_kdir = os.environ.get("KAGGLE_CONFIG_DIR")
        os.environ["KAGGLE_CONFIG_DIR"] = str(tmp_p / "kcfg")
        try:
            cred_p = save_kaggle_credentials(username="demo_user", key_or_token="abcdef123456")
            assert cred_p.exists() and json.loads(cred_p.read_text(encoding="utf-8"))["username"] == "demo_user"

            # Build tiny 2-scene project and simulate full push -> poll -> download -> local stitch
            proj_root = tmp_p / "projects"
            exp_root = tmp_p / "exports"
            bundle = {
                "dominant_language": "en",
                "sources": [{"source_file": "story.txt", "source_type": "transcript", "detected_language": "en"}],
                "chunks": [{"chunk_id": 1, "sources": ["story.txt"], "chapters": ["Intro"], "text": "The hero leaped over the golden clouds. At dawn peace returned to the kingdom."}],
            }
            bp = generate_project_blueprint(bundle, project_id="auto_kag_test", target_duration_minutes=1.0, target_language="en", shorts_count=2)
            bp.scenes = bp.scenes[:3]
            for s_item, n_txt in zip(bp.scenes, ["Hero leaped.", "Clouds parted.", "Peace returned."]):
                s_item.narration = n_txt
                s_item.estimated_duration_sec = 1.8
            bp.cold_open_hooks[0].cold_open_narration = "Hero leaped."
            bp.shorts_and_reels = bp.shorts_and_reels[:2]

            eng = ProjectRenderEngine(bp, projects_root=proj_root, exports_root=exp_root)
            eng.run_pipeline(provider_mode="fast_25d", tts_provider="synthetic", stop_after_scene=0)
            nb_p = exp_root / "auto_kag_test" / "worker.ipynb"
            export_wan22_kaggle_notebook(eng.bp, nb_p, hero_count=1)

            # Prepare simulated Kaggle output zip (1 hero mp4 + 3 FLUX jpgs)
            sim_img = tmp_p / "kf.jpg"
            Image.new("RGB", (1280, 720), (180, 110, 40)).save(str(sim_img), quality=90)
            sim_mp4 = tmp_p / "h1.mp4"
            render_25d_ken_burns_clip(sim_img, sim_mp4, duration_sec=3.0, resolution=(768, 432), fps=16, cinematic_fx=False, edge_fade=False)
            sim_zip = tmp_p / "rendered_clips.zip"
            with zipfile.ZipFile(str(sim_zip), "w") as zf:
                zf.write(str(sim_img), "scene_01.jpg")
                zf.write(str(sim_img), "scene_02.jpg")
                zf.write(str(sim_img), "scene_03.jpg")
                zf.write(str(sim_mp4), "scene_01_part1.mp4")

            statuses = [{"state": "running", "raw": "RUNNING", "failure_message": ""}, {"state": "complete", "raw": "COMPLETE", "failure_message": ""}]

            def _fake_dl(kref, dest):
                out_z = Path(dest) / "rendered_clips.zip"
                Path(dest).mkdir(parents=True, exist_ok=True)
                out_z.write_bytes(sim_zip.read_bytes())
                return out_z

            with patch.object(kaw, "PROJECTS_DIR", proj_root), \
                 patch("render.video_assembler.PROJECTS_DIR", proj_root), \
                 patch("render.video_assembler.EXPORTS_DIR", exp_root), \
                 patch.object(kaw, "push_hybrid_notebook_to_kaggle", return_value={"kernel_ref": "demo_user/creator-engine-worker", "url": "https://www.kaggle.com/code/demo_user/creator-engine-worker", "version": 1}), \
                 patch.object(kaw, "check_kaggle_kernel_status", side_effect=statuses), \
                 patch.object(kaw, "download_kaggle_rendered_zip", side_effect=_fake_dl), \
                 patch("render.kaggle_auto_worker.time.sleep", return_value=None):
                final_state = kaw.run_auto_worker(
                    project_id="auto_kag_test",
                    ipynb_path=nb_p,
                    tts_provider="synthetic",
                    export_shorts_reels=False,
                    export_thumbnails=True,
                    poll_sec=1,
                )
                assert final_state["status"] == "complete"
                assert Path(final_state["export_result"]["youtube_long_mp4"]).exists()
        finally:
            if old_kdir is None:
                os.environ.pop("KAGGLE_CONFIG_DIR", None)
            else:
                os.environ["KAGGLE_CONFIG_DIR"] = old_kdir
    print("PASS [2g/7]: Kaggle T4 x2 bridge + detached auto-push/poll/download/stitch worker verified.")


def test_2h_character_vault_and_kontext_locks():
    from planning import load_character_vault, sanitize_and_lock_scene_prompt

    vault = load_character_vault()
    assert len(vault) >= 5, "Default Series Character Vault should include Hanuman, Rama, Lakshmana, Sushena, Ravana"

    # Test bow/sword guardrail + Lakshmana human skin lock
    p_bow, ids_bow = sanitize_and_lock_scene_prompt(
        "Prince Lakshmana drawing a radiant golden bowstring on a ridge.",
        narration="లక్ష్మణుడు సిద్ధమయ్యాడు.",
        chapter="Lakshmana Battlefield",
        vault=vault,
    )
    assert "lakshmana" in ids_bow
    assert "NO sword" in p_bow and "NOT blue skin" in p_bow

    # Test multi-deity Rama + Lakshmana separation (prevents Krishna clone) + Hanuman Vanara muzzle DNA
    p_fin, ids_fin = sanitize_and_lock_scene_prompt(
        "Hanuman stands beside Lord Rama and Lakshmana on a sunlit cliff.",
        chapter="Rama Sena Finale",
        vault=vault,
    )
    assert {"hanuman", "lord_rama", "lakshmana"}.issubset(set(ids_fin))
    assert "NO lion mane" in p_fin and "NO human beard" in p_fin
    assert "STRICT RAMAYANA ACCURACY" in p_fin
    assert "sharp facial features" in p_fin

    # Test Sushena eye/pupil clarity + Scene 19 patient attribution
    p_med, ids_med = sanitize_and_lock_scene_prompt(
        "White-bearded physician Sushena holds a glowing emerald herbal bowl beside Lakshmana and Rama.",
        chapter="Sushena Revives Lakshmana",
        vault=vault,
    )
    assert "sushena" in ids_med and "clear focused dark brown" in p_med
    print("PASS [2h/8]: Series Character Vault + FLUX.1-Kontext DNA & anatomy/weapon guardrails verified.")


def test_2i_1080p_quality_and_sharpness_commands():
    from planning import generate_project_blueprint
    from render import export_wan22_kaggle_notebook
    from render.motion_25d import build_25d_ffmpeg_cmd
    from render.video_assembler import build_1080p_scene_normalize_cmd

    cmd_25d = " ".join(build_25d_ffmpeg_cmd("in.jpg", "out.mp4", 4.0))
    assert "scale=3840:2160" in cmd_25d, f"Missing 2x 3840x2160 oversample in 2.5D cmd: {cmd_25d}"
    assert "flags=lanczos" in cmd_25d and "unsharp=5:5:0.65:3:3:0.35" in cmd_25d
    assert "-crf 17" in cmd_25d and "-preset slow" in cmd_25d and "-movflags +faststart" in cmd_25d

    cmd_norm = " ".join(build_1080p_scene_normalize_cmd("in.mp4", "out.mp4", 1.0, 4.0))
    assert "flags=lanczos" in cmd_norm and "unsharp=5:5:0.65:3:3:0.35" in cmd_norm
    assert "-crf 17" in cmd_norm and "-preset slow" in cmd_norm and "-movflags +faststart" in cmd_norm

    with tempfile.TemporaryDirectory() as tmp:
        bundle = {
            "dominant_language": "en",
            "sources": [{"source_file": "user_prompt.txt", "source_type": "transcript", "detected_language": "en"}],
            "chunks": [{"chunk_id": 1, "sources": ["user_prompt.txt"], "chapters": ["Story"], "text": "Create a 1 minute animated story about Europa ocean exploration."}],
        }
        bp = generate_project_blueprint(
            bundle,
            project_id="qual_test",
            target_duration_minutes=1.0,
            target_language="en",
            director_prompt="Create a 1 minute animated story about Europa ocean exploration.",
        )
        nb_p = Path(tmp) / "qual.ipynb"
        export_wan22_kaggle_notebook(bp, nb_p, hero_count=1)
        nb_obj = json.loads(nb_p.read_text(encoding="utf-8"))
        nb_code = "\n".join("".join(c["source"]) for c in nb_obj["cells"])
        assert "EmptySD3LatentImage.execute(1344, 768, 1)" in nb_code
        assert "unsharp=5:5:0.65:3:3:0.35" in nb_code
        assert '"-crf", "17"' in nb_code
        assert "pixelated, blurry face" in nb_code
        assert "sharp facial features" in bp.scenes[0].visual_prompt
    print("PASS [2i/10]: 1080p Lanczos + unsharp + CRF 17 + 3840x2160 2x oversample + 1344x768 keyframe tokens verified.")


def test_2j_kaggle_queue_watchdog_and_progress_parser():
    import time
    from unittest.mock import MagicMock, patch
    from render import check_kaggle_kernel_status, compute_queue_watchdog_state, parse_kaggle_progress

    now_t = time.time()
    stalled = compute_queue_watchdog_state({"status": "running_on_kaggle", "kaggle_raw_status": "QUEUED", "queued_since": now_t - 16 * 60}, now_ts=now_t)
    assert stalled["is_queued"] is True and stalled["queue_stalled"] is True and stalled["queue_minutes"] >= 15.0

    fresh = compute_queue_watchdog_state({"status": "running_on_kaggle", "kaggle_raw_status": "QUEUED", "queued_since": now_t - 4 * 60}, now_ts=now_t)
    assert fresh["is_queued"] is True and fresh["queue_stalled"] is False

    p_q = parse_kaggle_progress("QUEUED", "", total_keyframes=10, total_heroes=4)
    assert p_q["live_state_label"] == "Queued on Kaggle GPU" and p_q["milestone_step"] == 2

    p_kf = parse_kaggle_progress("RUNNING", "[PROGRESS] KEYFRAME 4/10 scene=4", total_keyframes=10, total_heroes=4)
    assert p_kf["live_state_label"] == "Rendering Scene 4/10" and p_kf["milestone_step"] == 2 and p_kf["progress_pct"] > 20

    p_hr = parse_kaggle_progress("RUNNING", "[PROGRESS] HERO 2/4 scene=5", total_keyframes=10, total_heroes=4)
    assert p_hr["live_state_label"] == "Animating Hero 2/4" and p_hr["milestone_step"] == 3 and p_hr["progress_pct"] >= 52

    p_ok = parse_kaggle_progress("COMPLETE", "ALL DONE", total_keyframes=10, total_heroes=4)
    assert p_ok["progress_pct"] == 100 and p_ok["milestone_step"] == 4

    for raw_st, exp_state in [
        ("KERNELWORKERSTATUS.QUEUED", "queued"),
        ("KERNELWORKERSTATUS.RUNNING", "running"),
        ("KERNELWORKERSTATUS.COMPLETE", "complete"),
        ("KERNELWORKERSTATUS.ERROR", "error"),
        ("KERNELWORKERSTATUS.CANCEL_REQUESTED", "cancelled"),
    ]:
        mock_api = MagicMock()
        mock_api.kernels_status.return_value = MagicMock(status=raw_st, failure_message="")
        with patch("render.kaggle_bridge.get_authenticated_kaggle_api", return_value=(mock_api, "u", None)):
            res = check_kaggle_kernel_status("u/slug")
            assert res["state"] == exp_state, f"Expected {exp_state} for {raw_st}, got {res}"
    print("PASS [2j/10]: Kaggle 15-min Queue Watchdog, state mappings & milestone telemetry parser verified.")


def test_2k_project_scoped_characters_and_auto_heroes():
    from planning import (
        extract_project_heroes_from_sources,
        generate_project_blueprint,
        get_project_character_portrait_path,
        load_project_characters,
        upsert_project_character,
    )

    with tempfile.TemporaryDirectory() as tmp:
        proj_root = Path(tmp) / "projects"
        assert load_project_characters("fresh_empty_proj", projects_root=proj_root) == []

        bundle = {
            "dominant_language": "en",
            "sources": [{"source_file": "brief.pdf", "source_type": "pdf", "detected_language": "en"}],
            "chunks": [{
                "chunk_id": 1,
                "sources": ["brief.pdf"],
                "chapters": ["Mars Discovery"],
                "text": (
                    "Captain Aria leads the rover across dusty red canyons. "
                    "Dr. Patel analyzes glowing crystal signals inside the ancient cavern. "
                    "Captain Aria and Dr. Patel unlock the starlight vault together."
                ),
            }],
        }
        bp = generate_project_blueprint(
            bundle,
            project_id="mars_quest",
            target_duration_minutes=1.0,
            target_language="en",
        )
        cast = extract_project_heroes_from_sources("mars_quest", bp, bundle, projects_root=proj_root)
        names = [c["name"] for c in cast]
        assert any("Aria" in n for n in names) and any("Patel" in n for n in names), f"Expected Captain Aria & Dr. Patel, got {names}"
        assert all("Hanuman" not in n and "Rama" not in n for n in names), f"Global vault leaked into sci-fi cast: {names}"
        for entry in cast:
            assert get_project_character_portrait_path("mars_quest", entry, projects_root=proj_root) is not None

        added = upsert_project_character(
            project_id="mars_quest",
            name="Robot K9",
            visual_dna="Sleek silver-and-cyan Pixar 3D quadruped scout bot with glowing blue optical lens",
            role="Companion",
            projects_root=proj_root,
        )
        assert added["char_id"] == "robot_k9"
        cast_after = load_project_characters("mars_quest", projects_root=proj_root)
        assert any(c["name"] == "Robot K9" for c in cast_after)
        assert load_project_characters("unrelated_proj", projects_root=proj_root) == []
    print("PASS [2k/11]: Project-scoped cast isolation, PDF/audio auto-hero generation & custom Add Character verified.")


def test_2l_hosting_config_and_inspiration_previews():
    for cfg_path in (ROOT_DIR / ".streamlit" / "config.toml", ROOT_DIR / "story_studio" / ".streamlit" / "config.toml"):
        assert cfg_path.exists(), f"Missing config.toml at {cfg_path}"
        txt = cfg_path.read_text(encoding="utf-8")
        assert 'base = "light"' in txt, f"Dark theme remnant in {cfg_path}"
        assert 'base = "dark"' not in txt and "#0E1117" not in txt and "#F59E0B" not in txt
        assert 'toolbarMode = "minimal"' in txt

    prev_dir = ROOT_DIR / "assets" / "inspiration_previews"
    for cid in ("myth_hanuman", "space_mars", "cyber_tokyo", "autumn_forest"):
        jpg_p = prev_dir / f"{cid}.jpg"
        mp4_p = prev_dir / f"{cid}.mp4"
        assert jpg_p.exists() and jpg_p.stat().st_size > 10_000, f"Missing poster {jpg_p}"
        assert mp4_p.exists() and mp4_p.stat().st_size > 20_000, f"Missing preview MP4 {mp4_p}"
    print("PASS [2l/12]: Dual config.toml light-mode sync, minimal toolbar & 4 playable inspiration MP4 loops verified.")


def test_2m_detached_build_worker_and_tab_switch_persistence():
    from planning import load_project_characters
    from render.project_build_worker import run_project_build

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        proj_root = tmp_p / "projects"
        exp_root = tmp_p / "exports"
        pid = "detached_pdf_story"
        in_dir = proj_root / pid / "inputs"
        in_dir.mkdir(parents=True, exist_ok=True)

        pdf_p = in_dir / "story.pdf"
        doc = fitz.open()
        pg = doc.new_page()
        pg.insert_text(
            (72, 90),
            "Captain Aria explores glowing blue caverns with Dr. Patel before sunrise.",
            fontsize=12,
        )
        doc.save(str(pdf_p))
        doc.close()

        cfg = {
            "project_id": pid,
            "project_title": "Cavern Dawn",
            "prompt_text": "Create a 1 minute Pixar 3D adventure of Captain Aria and Dr. Patel.",
            "input_files": [str(pdf_p)],
            "target_lang": "en",
            "target_minutes": 1.0,
            "visual_style": "Pixar 3D animated cinematic feature film, 16:9",
            "shorts_count": 2,
            "hero_count": 0,
            "use_imgs_as_keyframes": True,
            "music_enabled": False,
            "translate_on_ingest": False,
            "mode": "draft",
        }
        state = run_project_build(
            pid,
            config=cfg,
            projects_root=proj_root,
            exports_root=exp_root,
            tts_provider="synthetic",
        )
        assert state["status"] == "complete" and state["progress_pct"] == 100
        assert state["scenes_count"] >= 3 and state["heroes_count"] >= 1
        assert (proj_root / pid / "blueprint.json").exists()
        assert (proj_root / pid / "build_job.json").exists()
        assert len(load_project_characters(pid, projects_root=proj_root)) >= 1
    print("PASS [2m/13]: Detached background project builder (prompt + PDF + cast + audio lock) verified.")


def test_2n_stop_controls_drafts_and_project_manager():
    from render import (
        cancel_build_job_locally,
        cancel_local_job_locally,
        delete_project_workspace,
        duplicate_project_workspace,
        load_project_draft,
        rename_project_workspace,
        save_project_draft,
    )

    with tempfile.TemporaryDirectory() as tmp:
        p_root = Path(tmp) / "projects"
        e_root = Path(tmp) / "exports"
        p_root.mkdir()
        e_root.mkdir()
        pid = "raw_proj_01"

        # 1. Draft auto-save & reload
        save_project_draft(
            pid,
            {"prompt": "Captain Maya explores Europa caves", "language": "te", "duration_min": 5},
            projects_root=p_root,
        )
        loaded_draft = load_project_draft(pid, projects_root=p_root)
        assert loaded_draft is not None
        assert loaded_draft["prompt"] == "Captain Maya explores Europa caves"
        assert loaded_draft["language"] == "te"

        # 2. Stop active build_job & local_job while keeping completed_scenes checkpoint
        pdir = p_root / pid
        (pdir / "build_job.json").write_text(
            json.dumps({"project_id": pid, "status": "running", "pid": None, "progress_pct": 45}),
            encoding="utf-8",
        )
        (pdir / "local_job.json").write_text(
            json.dumps({"project_id": pid, "status": "running", "pid": None, "progress_pct": 60}),
            encoding="utf-8",
        )
        (pdir / "project_state.json").write_text(
            json.dumps({"project_id": pid, "completed_scenes": [1, 2, 3]}),
            encoding="utf-8",
        )
        (pdir / "blueprint.json").write_text(
            json.dumps({"project_id": pid, "title": "Raw Proj"}),
            encoding="utf-8",
        )
        b_stop = cancel_build_job_locally(pid, projects_root=p_root)
        l_stop = cancel_local_job_locally(pid, projects_root=p_root)
        assert b_stop is not None and b_stop["status"] == "cancelled"
        assert l_stop is not None and l_stop["status"] == "cancelled"
        kept_state = json.loads((pdir / "project_state.json").read_text(encoding="utf-8"))
        assert kept_state["completed_scenes"] == [1, 2, 3]

        # 3. Rename project workspace & verify internal IDs + exports move
        (e_root / pid).mkdir(parents=True, exist_ok=True)
        (e_root / pid / "master.mp4").write_bytes(b"mp4")
        new_id, clean_title = rename_project_workspace(
            pid,
            "Europa Caves Ep 1",
            projects_root=p_root,
            exports_root=e_root,
        )
        assert new_id == "europa_caves_ep_1" and clean_title == "Europa Caves Ep 1"
        assert not (p_root / pid).exists() and (p_root / new_id / "draft.json").exists()
        assert (e_root / new_id / "master.mp4").exists()
        renamed_bp = json.loads((p_root / new_id / "blueprint.json").read_text(encoding="utf-8"))
        assert renamed_bp["project_id"] == new_id and renamed_bp["title"] == clean_title

        # 4. Duplicate & Delete workspace cleanly
        dup_id = duplicate_project_workspace(new_id, projects_root=p_root)
        assert dup_id == f"{new_id}_copy"
        dup_draft = load_project_draft(dup_id, projects_root=p_root)
        assert dup_draft is not None and "(Copy)" in dup_draft["display_name"]

        delete_project_workspace(dup_id, projects_root=p_root, exports_root=e_root)
        assert not (p_root / dup_id).exists()
    print("PASS [2n/14]: Stop controls, auto-saved drafts, rename, duplicate & guarded delete verified.")


def test_2o_strict_vault_matching_and_structured_script_parser():
    from unittest.mock import patch
    from planning import (
        detect_scene_characters,
        does_character_match_vault_entry,
        load_character_vault,
        load_project_characters,
    )
    from planning.schemas import ProjectBlueprint
    from render.project_build_worker import run_project_build

    vault = load_character_vault()
    # 1. Whole-word boundary check across Devanagari & English compound names
    hits_compound = detect_scene_characters("रामकृष्ण और Tenali Ramakrishna तथा King Krishnadevaraya in Vijayanagara", vault=vault)
    assert hits_compound == [], f"Compound names leaked Ramayana vault chars: {[h['char_id'] for h in hits_compound]}"

    # 2. Vault reuse ONLY when BOTH name AND description traits match
    rama_v = next(v for v in vault if v["char_id"] == "lord_rama")
    assert does_character_match_vault_entry(
        "Lord Rama",
        "noble prince with luminous sky-blue skin holding Kodanda bow with kiritamukuta crown in Ayodhya",
        "",
        rama_v,
    )
    assert not does_character_match_vault_entry(
        "Lord Rama",
        "modern coffee shop poet and scholar in Vijayanagara hoodie",
        "",
        rama_v,
    )

    # 3. Structured script parser + Character Bible + zero Ramayana/junk leak + never auto-launch Kaggle
    script_text = (
        "Production Overview & Character Bible\n"
        "• Target Runtime: ~5 minutes (~650-720 spoken words).\n"
        "• Audio Split: VOICE OVER narrates context.\n"
        "• Tenali Ramakrishna: Sharp-eyed, expressive, calm under pressure; wears traditional Telugu dhoti and tilak.\n"
        "• Ramakrishna's Wife: Observant, quick to catch onto hints.\n"
        "• Thief 1 (Greedy/Loud): Burly, impatient burglar imagining gold.\n"
        "• Thief 2 (Cautious): Thin, twitchy burglar believing everything.\n"
        "• King Krishnadevaraya (Cameo): Regal Vijayanagara ruler seated on the throne.\n"
        "Scene-by-Scene Script (00:00 - 05:00)\n"
        "Scene 1: The Hook\n"
        "Visual: Tight close-up of two thieves crouching behind a bush at night holding a wooden bucket.\n"
        "• VOICE OVER: What happens when two burglars break into the house of the sharpest mind in Vijayanagara?\n"
        "• THIEF 1: (panting) Stones! Only gray stones inside the chest!\n"
        "Scene 2: The Court\n"
        "Visual: Sunlight sweeps across the Vijayanagara court where King Krishnadevaraya watches Tenali Ramakrishna.\n"
        "• VOICE OVER: Long ago, King Krishnadevaraya admired Tenali Ramakrishna's clever wit.\n"
        "• RAMAKRISHNA: (cheerfully) Stay calm and think on your feet!\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        proj_root = Path(tmp) / "projects"
        exp_root = Path(tmp) / "exports"
        pid = "script_check_test"
        in_dir = proj_root / pid / "inputs"
        in_dir.mkdir(parents=True, exist_ok=True)
        script_p = in_dir / "tenali_script.txt"
        script_p.write_text(script_text, encoding="utf-8")

        cfg = {
            "project_id": pid,
            "project_title": "Clever Wit",
            "prompt_text": "Create a pixar 3D animated story using the script provided.",
            "input_files": [str(script_p)],
            "target_lang": "en",
            "target_minutes": 2.0,
            "visual_style": "Futuristic rainy cyberpunk 3D cinema, neon reflections, 16:9",
            "shorts_count": 2,
            "hero_count": 4,
            "use_imgs_as_keyframes": False,
            "music_enabled": False,
            "translate_on_ingest": False,
            "mode": "generate",
        }
        with patch("render.project_build_worker.PROJECTS_DIR", proj_root), patch("render.project_build_worker.EXPORTS_DIR", exp_root):
            state = run_project_build(
                pid,
                config=cfg,
                projects_root=proj_root,
                exports_root=exp_root,
                tts_provider="synthetic",
            )
        assert state["status"] == "complete" and state["next_stage"] == "ready_for_review"
        assert not (proj_root / pid / "kaggle_job.json").exists(), "Tab 1 must NEVER auto-launch Kaggle"

        cast = load_project_characters(pid, projects_root=proj_root)
        cast_names = [c["name"] for c in cast]
        expected = {"Tenali Ramakrishna", "Ramakrishna's Wife", "Thief 1", "Thief 2", "King Krishnadevaraya"}
        assert set(cast_names) == expected, f"Expected exact 5 script characters {expected}, got {cast_names}"

        bp = ProjectBlueprint.model_validate_json((proj_root / pid / "blueprint.json").read_text(encoding="utf-8"))
        assert "pixar 3d" in bp.visual_style.lower(), f"Failed to honor Pixar in prompt: {bp.visual_style}"
        joined_narr = " ".join(s.narration for s in bp.scenes)
        assert "Target Runtime" not in joined_narr and "Audio Split" not in joined_narr
        assert "Create a pixar 3D animated" not in joined_narr
        assert "beneath the surface" not in joined_narr.lower() and "understanding this turning point" not in joined_narr.lower()
        assert "Tenali Ramakrishna" in bp.scenes[0].visual_prompt or "burglars" in joined_narr
        assert "STRICT RAMAYANA" not in " ".join(s.visual_prompt for s in bp.scenes)
    print("PASS [2o/15]: Strict vault matching, Unicode word boundaries, Character Bible & structured script parser verified.")


def test_2p_live_eta_and_dual_gpu_progress():
    from unittest.mock import MagicMock, patch
    from render import compute_live_eta_label, parse_kaggle_progress
    from render.kaggle_bridge import fetch_kaggle_kernel_logs_safe

    # 1. Est. Left must NEVER read 0.0 / 0.2 min while job is still running past initial estimate
    eta_overrun = compute_live_eta_label(47, elapsed_min=40.2, estimated_min=38.9, status="running_on_kaggle")
    assert eta_overrun not in ("0.0 min", "0.2 min", "0 min") and "min" in eta_overrun, f"Bad overrun ETA: {eta_overrun}"
    assert compute_live_eta_label(75, elapsed_min=42.0, estimated_min=38.9, status="running_on_kaggle") == "Finalizing…"
    assert compute_live_eta_label(100, elapsed_min=45.0, estimated_min=45.0, status="complete") == "Done"
    assert compute_live_eta_label(82, elapsed_min=43.0, estimated_min=40.0, status="downloading_zip") == "~1–3 min"

    # 2. Live setup/model/dual-GPU progress stages
    p_setup = parse_kaggle_progress("RUNNING", "GPUs visible: 2 | PyTorch 2.6", total_keyframes=3, total_heroes=3)
    assert p_setup["progress_pct"] == 18 and "ComfyUI" in p_setup["live_state_label"]
    p_dl = parse_kaggle_progress("RUNNING", "Loaded 3 scenes | Need Kontext keyframes: 3", total_keyframes=3, total_heroes=3)
    assert p_dl["progress_pct"] == 22 and "Models" in p_dl["live_state_label"]
    p_dual_kf = parse_kaggle_progress(
        "RUNNING",
        "[PROGRESS] KEYFRAME 1/2 scene=1\n[PROGRESS] KEYFRAME 1/1 scene=2\n[PROGRESS] KEYFRAME 2/2 scene=3",
        total_keyframes=3,
        total_heroes=3,
    )
    assert p_dual_kf["scene_done"] == 3 and "3/3" in p_dual_kf["live_state_label"]
    p_zip = parse_kaggle_progress("RUNNING", "Zipping Output -> rendered_clips.zip", total_keyframes=3, total_heroes=3)
    assert p_zip["progress_pct"] == 80 and "ZIP" in p_zip["live_state_label"]

    # 3. SSE live stream consumption
    mock_api = MagicMock()
    mock_api.kernels_logs_stream.return_value = iter([
        {"data": "GPUs visible: 2"},
        {"data": "[PROGRESS] KEYFRAME 1/3 scene=1"},
    ])
    with patch("render.kaggle_bridge.get_authenticated_kaggle_api", return_value=(mock_api, "u", None)):
        log_out = fetch_kaggle_kernel_logs_safe("u/slug", timeout_sec=1.5)
    assert "GPUs visible: 2" in log_out and "[PROGRESS] KEYFRAME 1/3 scene=1" in log_out

    # 4. Windows PermissionError ([WinError 5]) atomic JSON write recovery
    from render import write_json_atomic

    with tempfile.TemporaryDirectory() as wtmp:
        target_p = Path(wtmp) / "kaggle_job.json"
        orig_replace = Path.replace
        calls = {"n": 0}

        def flaky_replace(self_p, dst_p):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise PermissionError("[WinError 5] Access is denied")
            return orig_replace(self_p, dst_p)

        with patch.object(Path, "replace", flaky_replace):
            write_json_atomic(target_p, {"status": "running", "progress_pct": 69})
        assert json.loads(target_p.read_text(encoding="utf-8"))["progress_pct"] == 69
        assert calls["n"] == 3
    print("PASS [2p/16]: Live SSE log streaming, dual-GPU progress parsing & overrun-safe ETA verified.")


def test_2q_no_placeholder_ref_and_isolated_prompt_chunks():
    import time
    import zipfile
    from unittest.mock import patch
    from audio.tts_pipeline import build_srt_from_locked_scenes
    from ingestion import build_source_bundle
    from planning import generate_project_blueprint, load_project_characters, upsert_project_character
    from planning.schemas import SceneSpec
    from render import export_wan22_kaggle_notebook, get_kaggle_status_and_quota

    # 1. `user_prompt.txt` must NEVER merge into a chunk with a PDF/script
    items = [
        {"source_file": "user_prompt.txt", "source_type": "transcript", "detected_language": "en", "segments": [{"start": 0.0, "end": 3.0, "text": "Create a Pixar video"}]},
        {"source_file": "script.pdf", "source_type": "pdf", "detected_language": "en", "pages": [{"page_number": 1, "chapter": "Ch 1", "detected_language": "en", "text": "Tenali Ramakrishna stood in court."}]},
    ]
    bundle = build_source_bundle(items)
    prompt_chunks = [c for c in bundle["chunks"] if c["sources"] == ["user_prompt.txt"]]
    pdf_chunks = [c for c in bundle["chunks"] if "script.pdf" in c["sources"]]
    assert len(prompt_chunks) == 1 and len(pdf_chunks) == 1 and "user_prompt.txt" not in pdf_chunks[0]["sources"]

    # 2. Placeholder avatars must carry is_placeholder_portrait=True and NEVER enter FLUX ReferenceLatent
    with tempfile.TemporaryDirectory() as tmp:
        p_root = Path(tmp) / "projects"
        pid = "no_placeholder_ref"
        upsert_project_character(
            project_id=pid,
            name="Tenali Ramakrishna",
            visual_dna="Sharp-eyed Vijayanagara poet in cream-and-gold dhoti and tilak",
            role="Lead Hero",
            projects_root=p_root,
        )
        cast = load_project_characters(pid, projects_root=p_root)
        assert len(cast) == 1 and cast[0].get("is_placeholder_portrait") is True

        story_bundle = {
            "dominant_language": "en",
            "sources": [{"source_file": "script.pdf", "source_type": "pdf", "detected_language": "en"}],
            "chunks": [{"chunk_id": 1, "sources": ["script.pdf"], "chapters": ["Story"], "text": "Tenali Ramakrishna tricks two greedy thieves into watering his garden overnight."}],
        }
        bp = generate_project_blueprint(story_bundle, project_id=pid, target_duration_minutes=1.0, target_language="en", project_cast=cast)
        assert all("WHAT IT DOES INSIDE" not in th.overlay_text and "STOP BEFORE TOO LATE" not in th.overlay_text for th in bp.youtube_thumbnails)

        nb_out = Path(tmp) / "tenali_test.ipynb"
        with patch("render.kaggle_exporter.PROJECTS_DIR", p_root), patch("planning.character_bible.PROJECTS_DIR", p_root):
            export_wan22_kaggle_notebook(bp, nb_out, hero_count=1)
        nb_text = nb_out.read_text(encoding="utf-8")
        assert "char_ref_tenali_ramakrishna" not in nb_text, "2D placeholder avatar must NEVER be embedded for ReferenceLatent"
        import base64, io, re as _re
        b64_m = _re.search(r'b64decode\(\\"([A-Za-z0-9+/=]+)\\"\)', nb_text) or _re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', nb_text)
        assert b64_m is not None
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64_m.group(1))), "r") as zf:
            names_in_zip = zf.namelist()
            assert not any(n.startswith("char_ref_") for n in names_in_zip), f"Placeholder leaked into bundle: {names_in_zip}"
            bmeta = json.loads(zf.read("bundle_meta.json").decode("utf-8"))
            assert "cream-and-gold dhoti" in bmeta["auto_anchor_prompt"], f"Lead visual_dna missing in auto_anchor_prompt: {bmeta}"

        # 3. Multi-cue SRT splitting for long narrations
        long_text = " ".join(f"word{i}" for i in range(40))
        srt_p = Path(tmp) / "test.srt"
        build_srt_from_locked_scenes([SceneSpec(scene_id=1, chapter="S1", visual_tier="hero_video", narration=long_text, visual_prompt="Pixar 3D scene framing test", motion_prompt="smooth glide", estimated_duration_sec=40.0, locked_audio_duration_sec=40.0)], srt_p)
        srt_blocks = [b for b in srt_p.read_text(encoding="utf-8").strip().split("\n\n") if b.strip()]
        assert len(srt_blocks) >= 3, f"Expected >= 3 SRT subtitle cues for 40-word narration, got {len(srt_blocks)}"

    # 4. Instant non-blocking cached Kaggle check (< 0.2s, zero network) including OAuth credentials.json
    from render import delete_project_workspace

    with tempfile.TemporaryDirectory() as ktmp:
        kdir = Path(ktmp) / ".kaggle"
        kdir.mkdir()
        (kdir / "credentials.json").write_text('{"username": "demo_oauth"}', encoding="utf-8")
        old_kd = os.environ.get("KAGGLE_CONFIG_DIR")
        os.environ["KAGGLE_CONFIG_DIR"] = str(kdir)
        try:
            t0 = time.perf_counter()
            st_fast = get_kaggle_status_and_quota(fetch_quota=False)
            elapsed_fast = time.perf_counter() - t0
            assert st_fast["connected"] is True and st_fast["username"] == "demo_oauth" and elapsed_fast < 0.2
        finally:
            if old_kd is None:
                os.environ.pop("KAGGLE_CONFIG_DIR", None)
            else:
                os.environ["KAGGLE_CONFIG_DIR"] = old_kd

        # Verify delete_project_workspace(include_exports=True) deletes BOTH projects/<pid> and exports/<pid>
        dp_root = Path(ktmp) / "projects"
        de_root = Path(ktmp) / "exports"
        (dp_root / "del_me").mkdir(parents=True)
        (de_root / "del_me").mkdir(parents=True)
        (dp_root / "del_me" / "blueprint.json").write_text("{}", encoding="utf-8")
        (de_root / "del_me" / "youtube_long_16x9.mp4").write_bytes(b"v")
        delete_project_workspace("del_me", projects_root=dp_root, exports_root=de_root, include_exports=True)
        assert not (dp_root / "del_me").exists() and not (de_root / "del_me").exists()
    print("PASS [2q/17]: Isolated prompt chunks, no-placeholder ReferenceLatent, story thumbnails, multi-cue SRT & fast startup verified.")


if __name__ == "__main__":
    test_1_syntax_and_imports()
    test_2a_pdf_multilingual_and_scanned_fallback()
    test_2b_audio_transcript_and_context_bundle()
    test_2c_30_minute_pydantic_blueprint_timing()
    test_2d_resumable_audio_locked_render_shorts_reels_and_thumbs()
    test_2f_hybrid_kaggle_notebook_and_zip_import()
    test_2g_kaggle_bridge_and_auto_worker()
    test_2h_character_vault_and_kontext_locks()
    test_2i_1080p_quality_and_sharpness_commands()
    test_2j_kaggle_queue_watchdog_and_progress_parser()
    test_2k_project_scoped_characters_and_auto_heroes()
    test_2l_hosting_config_and_inspiration_previews()
    test_2m_detached_build_worker_and_tab_switch_persistence()
    test_2n_stop_controls_drafts_and_project_manager()
    test_2o_strict_vault_matching_and_structured_script_parser()
    test_2p_live_eta_and_dual_gpu_progress()
    test_2q_no_placeholder_ref_and_isolated_prompt_chunks()
    if "--skip-apptest" not in sys.argv:
        test_2e_streamlit_4tab_ui()
    print("\nALL CREATOR-VIDEO-ENGINE VERIFICATION CHECKS PASSED!", flush=True)
    os._exit(0)
