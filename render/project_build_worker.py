"""Detached Background Project Builder (`projects/<project_id>/build_job.json`).

Executes story ingestion (PDF / audio / images / prompt), storyboard generation, project-scoped
hero cast extraction, voiceover locking, Kaggle `.ipynb` preparation, and optional render launch
in an independent OS process so switching Streamlit tabs or closing the browser NEVER aborts work!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import EXPORTS_DIR, PROJECTS_DIR
from ingestion import IMAGE_EXTS, build_source_bundle, ingest_audio_or_transcript, ingest_image, ingest_pdf
from planning import extract_project_heroes_from_sources, generate_project_blueprint
from planning.content_planner import _resolve_visual_style
from render.kaggle_bridge import write_json_atomic
from render.kaggle_exporter import estimate_kaggle_minutes, export_wan22_kaggle_notebook
from render.video_assembler import ProjectRenderEngine

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4"}


def _write_build_job(
    job_file: Path,
    state: dict,
    progress_pct: int | None = None,
    step_label: str | None = None,
) -> None:
    now = time.time()
    state["updated_at"] = now
    state["elapsed_sec"] = round(now - float(state.get("started_at", now)), 1)
    if progress_pct is not None:
        state["progress_pct"] = max(0, min(100, int(progress_pct)))
    if step_label is not None:
        state["step_label"] = step_label
    write_json_atomic(job_file, state)


def run_project_build(
    project_id: str,
    config: dict | None = None,
    projects_root: Path | None = None,
    exports_root: Path | None = None,
    tts_provider: str = "edge_tts",
) -> dict:
    p_root = projects_root or PROJECTS_DIR
    e_root = exports_root or EXPORTS_DIR
    proj_dir = p_root / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = proj_dir / "build_config.json"
    job_file = proj_dir / "build_job.json"

    if config is None:
        if not cfg_file.exists():
            raise FileNotFoundError(f"Missing build_config.json for project '{project_id}'")
        config = json.loads(cfg_file.read_text(encoding="utf-8"))

    state = (
        json.loads(job_file.read_text(encoding="utf-8"))
        if job_file.exists()
        else {
            "project_id": project_id,
            "pid": None,
            "status": "running",
            "progress_pct": 5,
            "step_label": "Starting background story & hero builder...",
            "started_at": time.time(),
            "scenes_count": 0,
            "heroes_count": 0,
            "next_stage": "",
            "error": None,
        }
    )
    state["status"] = "running"
    state["error"] = None
    _write_build_job(job_file, state, 10, "Ingesting story & uploaded files...")

    try:
        prompt_text = (config.get("prompt_text") or "").strip()
        project_title = (config.get("project_title") or "").strip()
        target_lang = (config.get("target_lang") or "en").strip().lower()
        target_minutes = float(config.get("target_minutes") or 5.0)
        visual_style = config.get("visual_style") or "Pixar 3D animated cinematic feature film, 16:9"
        shorts_count = int(config.get("shorts_count") or 3)
        hero_count = int(config.get("hero_count") or 0)
        use_imgs_as_kf = bool(config.get("use_imgs_as_keyframes", True))
        music_enabled = bool(config.get("music_enabled", True))
        translate_on_ingest = bool(config.get("translate_on_ingest", False))
        mode = (config.get("mode") or "generate").strip().lower()
        worker_slug = (config.get("worker_slug") or "creator-engine-worker").strip()

        proj_inputs_dir = proj_dir / "inputs"
        proj_inputs_dir.mkdir(parents=True, exist_ok=True)
        kf_cache_dir = proj_dir / "cache" / "keyframes"
        kf_cache_dir.mkdir(parents=True, exist_ok=True)

        ingested_records: list[dict] = []
        uploaded_img_paths: list[Path] = []
        uploaded_aud_paths: list[Path] = []
        tgt_ingest = target_lang if translate_on_ingest else None

        if prompt_text:
            prompt_path = proj_inputs_dir / "user_prompt.txt"
            prompt_path.write_text(prompt_text, encoding="utf-8")
            ingested_records.append(ingest_audio_or_transcript(prompt_path, target_language=tgt_ingest))

        raw_files = config.get("input_files") or []
        if not raw_files and proj_inputs_dir.exists():
            raw_files = [
                str(p)
                for p in sorted(proj_inputs_dir.iterdir())
                if p.is_file() and p.name != "user_prompt.txt"
            ]

        # Ingest PDF/script documents BEFORE audio/video so clean scripts bypass redundant CPU transcription
        doc_first = sorted(
            raw_files,
            key=lambda s: 0 if Path(s).suffix.lower() in (".pdf", ".txt", ".srt", ".vtt") else 1,
        )
        doc_chars_extracted = 0
        for idx_f, f_str in enumerate(doc_first, start=1):
            fp = Path(f_str)
            if not fp.exists() or not fp.is_file():
                continue
            ext_low = fp.suffix.lower()
            pct_tick = 12 + int((idx_f / max(1, len(doc_first) + 1)) * 20)
            _write_build_job(job_file, state, pct_tick, f"Ingesting {fp.name}...")
            if ext_low == ".pdf":
                rec = ingest_pdf(fp, target_language=tgt_ingest)
                ingested_records.append(rec)
                doc_chars_extracted += sum(len(pg.get("text", "") or "") for pg in rec.get("pages", []))
            elif ext_low in IMAGE_EXTS:
                uploaded_img_paths.append(fp)
                if not prompt_text:
                    ingested_records.append(ingest_image(fp, target_language=tgt_ingest))
            elif ext_low in AUDIO_EXTS:
                uploaded_aud_paths.append(fp)
                if doc_chars_extracted >= 400:
                    # Script PDF already provides exact dialogue & scenes; keep audio strictly as refined voiceover track
                    continue
                rec = ingest_audio_or_transcript(
                    fp,
                    backend="faster_whisper",
                    source_language=(target_lang if target_lang != "auto" else None),
                    target_language=tgt_ingest,
                )
                ingested_records.append(rec)
            else:
                rec = ingest_audio_or_transcript(
                    fp,
                    backend="faster_whisper",
                    source_language=(target_lang if target_lang != "auto" else None),
                    target_language=tgt_ingest,
                )
                ingested_records.append(rec)
                doc_chars_extracted += sum(len(sg.get("text", "") or "") for sg in rec.get("segments", []))

        if not ingested_records and not prompt_text:
            raise ValueError("No valid story prompt or uploaded file provided.")

        bundle_path = proj_dir / "source_bundle.json"
        bundle = build_source_bundle(ingested_records, output_json_path=bundle_path)

        eff_visual_style = _resolve_visual_style(visual_style, prompt_text)
        _write_build_job(job_file, state, 40, "Building project-specific character cast...")
        cast_stub = SimpleNamespace(title=project_title or prompt_text[:60], visual_style=eff_visual_style, scenes=[])
        cast = extract_project_heroes_from_sources(
            project_id,
            cast_stub,
            bundle,
            projects_root=p_root,
        )
        state["heroes_count"] = len(cast)

        _write_build_job(job_file, state, 55, "Writing storyboard & character-locked visual prompts...")
        eff_minutes = float(target_minutes)
        if uploaded_aud_paths:
            from audio import probe_media_duration

            eff_minutes = max(1.0, round(probe_media_duration(uploaded_aud_paths[0]) / 60.0, 2))

        locked_sc = len(uploaded_img_paths) if (use_imgs_as_kf and len(uploaded_img_paths) >= 3) else None
        bp = generate_project_blueprint(
            bundle,
            project_id=project_id,
            target_duration_minutes=eff_minutes,
            target_language=target_lang,
            visual_style=eff_visual_style,
            shorts_count=shorts_count,
            director_prompt=prompt_text if prompt_text else None,
            exact_scenes_count=locked_sc,
            project_cast=cast,
        )
        if project_title:
            bp.title = project_title

        if use_imgs_as_kf and uploaded_img_paths:
            uploaded_img_paths.sort(key=lambda p: p.name)
            for idx_im in range(1, len(bp.scenes) + 1):
                img_src = uploaded_img_paths[(idx_im - 1) % len(uploaded_img_paths)]
                dst_kf = kf_cache_dir / f"scene_{idx_im:03d}.jpg"
                with Image.open(str(img_src)) as pim:
                    pim.convert("RGB").resize((1920, 1080), Image.LANCZOS).save(str(dst_kf), format="JPEG", quality=95)

        (proj_dir / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")
        state["scenes_count"] = len(bp.scenes)

        _write_build_job(job_file, state, 72, "Refining voiceover & locking scene timings...")
        primary_aud = uploaded_aud_paths[0] if uploaded_aud_paths else None
        eng_prep = ProjectRenderEngine(bp, projects_root=p_root, exports_root=e_root)
        eng_prep.run_pipeline(
            provider_mode="fast_25d",
            tts_provider=tts_provider,
            music_bed_path=None if music_enabled else "NONE",
            uploaded_narration_path=primary_aud,
            stop_after_scene=0,
        )
        (proj_dir / "blueprint.json").write_text(eng_prep.bp.model_dump_json(indent=2), encoding="utf-8")

        _write_build_job(job_file, state, 90, "Preparing Kaggle render notebook...")
        nb_out = e_root / bp.project_id / f"{bp.project_id}_Wan22_14B_Kaggle.ipynb"
        export_wan22_kaggle_notebook(eng_prep.bp, nb_out, hero_count=hero_count)

        # NEVER auto-launch Kaggle or local rendering during Tab 1 build — always let user verify cast & storyboard first
        state["status"] = "complete"
        state["next_stage"] = "ready_for_review"
        _write_build_job(
            job_file,
            state,
            100,
            f"Ready! {len(eng_prep.bp.scenes)} scenes & {len(cast)} character(s) built — review Cast & Scenes before rendering.",
        )
        return state
    except Exception as exc:
        state["status"] = "error"
        state["error"] = str(exc)
        _write_build_job(job_file, state, None, f"Build paused: {exc}")
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Detached background story, cast & voiceover builder")
    ap.add_argument("--project-id", required=True)
    args = ap.parse_args()
    run_project_build(project_id=args.project_id)


if __name__ == "__main__":
    main()
