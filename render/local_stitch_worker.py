"""Detached Background Local Stitch & Render Worker (`projects/<id>/local_job.json`).

Runs FFmpeg scene import, 2.5D motion, `-14 LUFS` audio mastering, 9:16 Shorts/Reels, and Thumbnails
in an independent OS process so switching tabs, switching windows, or refreshing Streamlit NEVER
cancels or resets an in-progress render!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PROJECTS_DIR
from planning.schemas import ProjectBlueprint
from render.kaggle_bridge import prepare_project_from_kaggle_zip, write_json_atomic
from render.video_assembler import ProjectRenderEngine


def _write_local_job(job_file: Path, state: dict, progress: float | None = None, msg: str | None = None) -> None:
    now = time.time()
    state["updated_at"] = now
    state["elapsed_sec"] = round(now - float(state.get("started_at", now)), 1)
    if progress is not None:
        state["progress"] = round(min(1.0, max(0.0, float(progress))), 3)
    if msg is not None:
        state["message"] = msg
    write_json_atomic(job_file, state)


def run_local_worker(
    project_id: str,
    zip_path: str | None = None,
    audio_path: str | None = None,
    fallback_lang: str = "te",
    provider_mode: str = "fast_25d",
    tts_provider: str = "edge_tts",
    voice_gender: str = "female",
    breath_pause_sec: float = 0.35,
    export_shorts_reels: bool = True,
    export_thumbnails: bool = True,
) -> dict:
    proj_dir = PROJECTS_DIR / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    job_file = proj_dir / "local_job.json"
    state = (
        json.loads(job_file.read_text(encoding="utf-8"))
        if job_file.exists()
        else {"project_id": project_id, "started_at": time.time()}
    )
    state["status"] = "running"
    state["error"] = None
    _write_local_job(job_file, state, 0.03, "Preparing project blueprint & audio sync...")

    try:
        bp_file = proj_dir / "blueprint.json"
        existing_bp = (
            ProjectBlueprint.model_validate_json(bp_file.read_text(encoding="utf-8"))
            if bp_file.exists()
            else None
        )
        matched_aud: Path | None = Path(audio_path) if (audio_path and Path(audio_path).exists()) else None
        if matched_aud is None and (proj_dir / "inputs").exists():
            aud_exts = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4", ".aac")
            cands = sorted(f for f in (proj_dir / "inputs").iterdir() if f.is_file() and f.suffix.lower() in aud_exts)
            if cands:
                matched_aud = cands[0]

        if zip_path and Path(zip_path).exists():
            resolved_bp, matched_aud = prepare_project_from_kaggle_zip(
                zip_path,
                target_project_id=project_id,
                current_bp=existing_bp,
                target_lang=fallback_lang,
                uploaded_audio_path=matched_aud,
            )
            eng = ProjectRenderEngine(resolved_bp)
            n_imp = eng.import_kaggle_clips_zip(
                zip_path,
                progress_cb=lambda f, m: _write_local_job(job_file, state, 0.06 + 0.50 * f, m),
            )
            imp_sum = getattr(eng, "last_import_summary", {})
            state["import_summary"] = imp_sum
            _write_local_job(
                job_file,
                state,
                0.58,
                f"Imported {n_imp}/{len(resolved_bp.scenes)} scenes ({imp_sum.get('hero_clips', 0)} Wan hero + {imp_sum.get('keyframe_25d', 0)} FLUX 2.5D). Mastering audio & exports...",
            )
            music_arg = "NONE" if (matched_aud and "master" in matched_aud.name.lower()) else None
            uploaded_narr = None  # already sliced per-scene in prepare_project_from_kaggle_zip if matched_aud existed
        else:
            if existing_bp is None:
                raise FileNotFoundError(f"No blueprint.json found for project {project_id}")
            eng = ProjectRenderEngine(existing_bp)
            music_arg = None
            uploaded_narr = matched_aud

        sb_file = proj_dir / "source_bundle.json"
        sources_prov = json.loads(sb_file.read_text(encoding="utf-8")).get("sources", []) if sb_file.exists() else []

        base_p = 0.58 if zip_path else 0.05
        span_p = 0.41 if zip_path else 0.94
        res = eng.run_pipeline(
            provider_mode=provider_mode,
            tts_provider=tts_provider,
            voice_gender=voice_gender,
            breath_pause_sec=breath_pause_sec,
            music_bed_path=music_arg,
            uploaded_narration_path=uploaded_narr,
            export_shorts_reels=export_shorts_reels,
            export_thumbnails=export_thumbnails,
            source_files_provenance=sources_prov,
            progress_cb=lambda f, m: _write_local_job(job_file, state, base_p + span_p * f, m),
        )

        state["status"] = "complete"
        state["export_result"] = res
        _write_local_job(
            job_file,
            state,
            1.0,
            f"Complete! Exported {res['duration_sec']:.1f}s 1080p episode, {len(res['shorts'])} Shorts, {len(res['reels'])} Reels & thumbnails.",
        )
        return state
    except Exception as exc:
        state["status"] = "error"
        state["error"] = str(exc)
        _write_local_job(job_file, state, None, f"Error (checkpoint saved — click Resume): {exc}")
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Detached non-blocking local ZIP stitch & multi-platform render worker")
    ap.add_argument("--project-id", required=True)
    ap.add_argument("--zip-path", default="")
    ap.add_argument("--audio-path", default="")
    ap.add_argument("--fallback-lang", default="te")
    ap.add_argument("--provider-mode", default="fast_25d")
    ap.add_argument("--tts-provider", default="edge_tts")
    ap.add_argument("--voice-gender", default="female")
    ap.add_argument("--breath-pause", type=float, default=0.35)
    ap.add_argument("--no-shorts", action="store_true")
    ap.add_argument("--no-thumbs", action="store_true")
    args = ap.parse_args()

    run_local_worker(
        project_id=args.project_id,
        zip_path=args.zip_path or None,
        audio_path=args.audio_path or None,
        fallback_lang=args.fallback_lang,
        provider_mode=args.provider_mode,
        tts_provider=args.tts_provider,
        voice_gender=args.voice_gender,
        breath_pause_sec=args.breath_pause,
        export_shorts_reels=not args.no_shorts,
        export_thumbnails=not args.no_thumbs,
    )


if __name__ == "__main__":
    main()
