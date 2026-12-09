"""Detached Background Worker: Push Hybrid `.ipynb` to Kaggle GPU -> Poll -> Download ZIP -> Auto-Stitch 1080p Package.

Runs independently of browser tabs and records clean structured milestone telemetry
(`progress_pct`, `milestone_step`, `live_state_label`, `queued_since`, `queue_minutes`, `queue_stalled`)
in `projects/<project_id>/kaggle_job.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import PROJECTS_DIR
from planning.schemas import ProjectBlueprint
from render.kaggle_bridge import (
    DEFAULT_ACCELERATOR,
    DEFAULT_WORKER_SLUG,
    QUEUE_WATCHDOG_MINUTES,
    check_kaggle_kernel_status,
    download_kaggle_rendered_zip,
    fetch_kaggle_kernel_logs_safe,
    get_authenticated_kaggle_api,
    parse_kaggle_progress,
    push_hybrid_notebook_to_kaggle,
    write_json_atomic,
)
from render.video_assembler import ProjectRenderEngine


def _write_job(job_file: Path, state: dict, msg: str | None = None) -> None:
    if (job_file.parent / "cancel_kaggle.flag").exists():
        return
    now = time.time()
    state["updated_at"] = now
    state["elapsed_min"] = round((now - float(state.get("started_at", now))) / 60.0, 1)
    if msg is not None:
        state["message"] = msg
    write_json_atomic(job_file, state)


def _start_live_log_streamer(
    kernel_ref: str,
    proj_dir: Path,
    job_file: Path,
    state: dict,
    state_lock: threading.Lock,
    total_scenes: int,
    hero_cnt: int,
) -> tuple[threading.Event, list[str]]:
    """Continuously stream live Kaggle SSE stdout into memory + `kaggle_live.log` and refresh milestones immediately."""
    stop_evt = threading.Event()
    buf: list[str] = []
    live_log_path = proj_dir / "kaggle_live.log"
    milestone_tokens = (
        "GPUs visible:",
        "Loaded ",
        "Need Kontext keyframes",
        "hf_hub_download",
        "Phase 0",
        "Keyframe locked",
        "[PROGRESS]",
        "Phase 2",
        "Hero scene",
        "DONE ->",
        "ALL DONE",
        "rendered_clips.zip",
    )

    def _runner() -> None:
        while not stop_evt.is_set() and not (proj_dir / "cancel_kaggle.flag").exists():
            try:
                api, _, _ = get_authenticated_kaggle_api()
                if api is None or not hasattr(api, "kernels_logs_stream"):
                    return
                total_chars = 0
                for ev in api.kernels_logs_stream(kernel_ref):
                    if stop_evt.is_set() or (proj_dir / "cancel_kaggle.flag").exists():
                        return
                    line = ev.get("data", "") if isinstance(ev, dict) else str(ev or "")
                    if not line:
                        continue
                    with state_lock:
                        buf.append(line)
                        total_chars += len(line)
                        while total_chars > 80_000 and len(buf) > 1:
                            dropped = buf.pop(0)
                            total_chars -= len(dropped)
                        snapshot = "\n".join(buf[-300:])
                    if any(tok in line for tok in milestone_tokens):
                        try:
                            live_log_path.write_text(snapshot[-20_000:], encoding="utf-8")
                        except Exception:
                            pass
                        with state_lock:
                            if state.get("status") == "running_on_kaggle":
                                parsed = parse_kaggle_progress(
                                    state.get("kaggle_raw_status") or "RUNNING",
                                    snapshot,
                                    total_keyframes=total_scenes,
                                    total_heroes=hero_cnt,
                                    elapsed_min=float(state.get("elapsed_min", 0.0)),
                                    estimated_min=float(state.get("estimated_min", 35.0)),
                                )
                                state.update(parsed)
                                _write_job(job_file, state, parsed["live_state_label"])
            except Exception:
                pass
            if not stop_evt.wait(8.0):
                continue

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return stop_evt, buf


def run_auto_worker(
    project_id: str,
    ipynb_path: Path,
    worker_slug: str = DEFAULT_WORKER_SLUG,
    accelerator: str | None = DEFAULT_ACCELERATOR,
    estimated_min: float = 35.0,
    tts_provider: str = "edge_tts",
    voice_gender: str = "female",
    breath_pause_sec: float = 0.35,
    export_shorts_reels: bool = True,
    export_thumbnails: bool = True,
    poll_sec: int = 30,
    push_first: bool = True,
    existing_kernel_ref: str | None = None,
) -> dict:
    proj_dir = PROJECTS_DIR / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    job_file = proj_dir / "kaggle_job.json"
    state = (
        json.loads(job_file.read_text(encoding="utf-8"))
        if job_file.exists()
        else {
            "project_id": project_id,
            "started_at": time.time(),
            "progress_pct": 10,
            "milestone_step": 1,
            "live_state_label": "Preparing Project",
            "estimated_min": float(estimated_min),
        }
    )
    state["error"] = None
    eff_accel = None if accelerator in (None, "", "default") else accelerator

    bp_file = proj_dir / "blueprint.json"
    total_scenes = int(state.get("scene_total") or 0)
    hero_cnt = int(state.get("hero_count") or 0)
    if bp_file.exists() and total_scenes == 0:
        try:
            bp_tmp = ProjectBlueprint.model_validate_json(bp_file.read_text(encoding="utf-8"))
            total_scenes = len(bp_tmp.scenes)
            state["scene_total"] = total_scenes
        except Exception:
            pass

    try:
        # --- STEP 1: Push Hybrid Notebook to Kaggle GPU ---
        if push_first:
            state["status"] = "pushing"
            state["milestone_step"] = 1
            state["progress_pct"] = 12
            state["live_state_label"] = "Submitting to Kaggle GPU"
            _write_job(job_file, state, "Submitting project to Kaggle GPU...")
            push_res = push_hybrid_notebook_to_kaggle(
                ipynb_path,
                worker_slug=worker_slug,
                accelerator=eff_accel,
                estimated_minutes=float(estimated_min),
            )
            kernel_ref = push_res["kernel_ref"]
            state["kernel_ref"] = kernel_ref
            state["kernel_url"] = push_res["url"]
            state["progress_pct"] = 15
            state["milestone_step"] = 2
            state["live_state_label"] = "Queued on Kaggle GPU"
            state["queued_since"] = time.time()
            state["queue_minutes"] = 0.0
            state["queue_stalled"] = False
            _write_job(job_file, state, "Queued on Kaggle GPU")
            time.sleep(10)
        else:
            kernel_ref = existing_kernel_ref or state.get("kernel_ref", "")
            if not kernel_ref:
                raise ValueError("No kernel_ref available to fetch from Kaggle.")

        # --- STEP 2: Poll Kaggle Status + Live SSE Log Stream Until `COMPLETE` ---
        state["status"] = "running_on_kaggle"
        consecutive_net_errs = 0
        state_lock = threading.Lock()
        stop_stream_evt, stream_buf = _start_live_log_streamer(
            kernel_ref, proj_dir, job_file, state, state_lock, total_scenes, hero_cnt
        )
        try:
            while True:
                if (proj_dir / "cancel_kaggle.flag").exists():
                    return state
                try:
                    st_info = check_kaggle_kernel_status(kernel_ref)
                    consecutive_net_errs = 0
                except Exception as net_exc:
                    consecutive_net_errs += 1
                    if consecutive_net_errs > 6:
                        raise RuntimeError(f"Lost connection to Kaggle API after 6 retries: {net_exc}") from net_exc
                    _write_job(job_file, state, f"Reconnecting to Kaggle ({consecutive_net_errs}/6)...")
                    time.sleep(poll_sec)
                    continue

                k_state = st_info["state"]
                raw = st_info["raw"]
                with state_lock:
                    state["kaggle_raw_status"] = raw

                if k_state == "complete":
                    with state_lock:
                        state["queued_since"] = None
                        state["queue_minutes"] = 0.0
                        state["queue_stalled"] = False
                        state["progress_pct"] = 80
                        state["milestone_step"] = 3
                        state["live_state_label"] = "Downloading ZIP"
                        _write_job(job_file, state, "Downloading rendered scenes from Kaggle...")
                    break
                if k_state in ("error", "cancelled"):
                    fail_detail = st_info.get("failure_message") or f"Kaggle kernel ended with status {raw}."
                    raise RuntimeError(f"Kaggle GPU run ended ({raw}): {fail_detail}")

                now_ts = time.time()
                if k_state == "queued":
                    with state_lock:
                        if not state.get("queued_since"):
                            state["queued_since"] = now_ts
                        q_min = round((now_ts - float(state["queued_since"])) / 60.0, 1)
                        state["queue_minutes"] = q_min
                        state["queue_stalled"] = q_min >= QUEUE_WATCHDOG_MINUTES
                        state["progress_pct"] = 15
                        state["milestone_step"] = 2
                        state["live_state_label"] = "Queued on Kaggle GPU"
                        _write_job(job_file, state, f"Queued on Kaggle GPU ({q_min:.1f}m)")
                else:
                    with state_lock:
                        log_txt = "\n".join(stream_buf[-300:]) if stream_buf else ""
                    if not log_txt.strip():
                        log_txt = fetch_kaggle_kernel_logs_safe(kernel_ref)
                    with state_lock:
                        state["queued_since"] = None
                        state["queue_minutes"] = 0.0
                        state["queue_stalled"] = False
                        parsed = parse_kaggle_progress(
                            raw,
                            log_txt,
                            total_keyframes=total_scenes,
                            total_heroes=hero_cnt,
                            elapsed_min=float(state.get("elapsed_min", 0.0)),
                            estimated_min=float(state.get("estimated_min", estimated_min)),
                        )
                        state.update(parsed)
                        _write_job(job_file, state, parsed["live_state_label"])

                time.sleep(max(10, int(poll_sec)))
                if (proj_dir / "cancel_kaggle.flag").exists():
                    return state
        finally:
            stop_stream_evt.set()

        # --- STEP 3: Auto-Download `rendered_clips.zip` ---
        state["status"] = "downloading_zip"
        state["progress_pct"] = 82
        state["milestone_step"] = 3
        state["live_state_label"] = "Downloading ZIP"
        dl_dir = proj_dir / "inputs" / "kaggle_output"
        zip_path = download_kaggle_rendered_zip(kernel_ref, dl_dir)
        _write_job(job_file, state, f"Downloaded {zip_path.name}")

        # --- STEP 4: Import Hybrid Clips/Keyframes & Stitch 1080p Episode + Shorts + Reels + Thumbnails ---
        state["status"] = "stitching_local"
        state["milestone_step"] = 4
        state["progress_pct"] = 84
        state["live_state_label"] = "Stitching 1080p"
        if not bp_file.exists():
            raise FileNotFoundError(f"Blueprint missing at {bp_file}")
        bp = ProjectBlueprint.model_validate_json(bp_file.read_text(encoding="utf-8"))
        sb_file = proj_dir / "source_bundle.json"
        sources_prov = json.loads(sb_file.read_text(encoding="utf-8")).get("sources", []) if sb_file.exists() else []

        engine = ProjectRenderEngine(bp)
        engine.import_kaggle_clips_zip(
            zip_path,
            progress_cb=lambda f, m: _write_job(job_file, {**state, "progress_pct": 84 + int(f * 6), "live_state_label": "Stitching 1080p"}, m),
        )

        def _prog(frac: float, p_msg: str) -> None:
            state["milestone_step"] = 4
            state["progress_pct"] = min(99, 90 + int(frac * 9))
            state["live_state_label"] = "Stitching 1080p"
            _write_job(job_file, state, f"Stitching 1080p ({state['progress_pct']}%): {p_msg}")

        in_dir = proj_dir / "inputs"
        aud_exts = (".m4a", ".mp3", ".wav", ".ogg", ".flac", ".mp4", ".aac")
        uploaded_aud_cands = (
            sorted(f for f in in_dir.iterdir() if f.is_file() and f.suffix.lower() in aud_exts)
            if in_dir.exists()
            else []
        )
        uploaded_narr = uploaded_aud_cands[0] if uploaded_aud_cands else None
        has_master_aud = bool(uploaded_narr and "master" in uploaded_narr.name.lower())
        music_arg = "NONE" if has_master_aud else None
        res = engine.run_pipeline(
            provider_mode="fast_25d",
            tts_provider=tts_provider,
            voice_gender=voice_gender,
            breath_pause_sec=breath_pause_sec,
            music_bed_path=music_arg,
            uploaded_narration_path=uploaded_narr,
            export_shorts_reels=export_shorts_reels,
            export_thumbnails=export_thumbnails,
            source_files_provenance=sources_prov,
            progress_cb=_prog,
        )

        state["status"] = "complete"
        state["progress_pct"] = 100
        state["milestone_step"] = 4
        state["live_state_label"] = "Complete"
        state["export_result"] = res
        _write_job(
            job_file,
            state,
            f"Ready! {res['duration_sec']:.1f}s 1080p video, {len(res['shorts'])} Shorts & {len(res['reels'])} Reels.",
        )
        return state

    except Exception as exc:
        state["status"] = "error"
        state["error"] = str(exc)
        state["live_state_label"] = "Paused"
        _write_job(job_file, state, f"Paused: {exc}")
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Detached Kaggle GPU push + poll + local stitch worker")
    ap.add_argument("--project-id", required=True)
    ap.add_argument("--ipynb", required=True)
    ap.add_argument("--worker-slug", default=DEFAULT_WORKER_SLUG)
    ap.add_argument("--accelerator", default=DEFAULT_ACCELERATOR)
    ap.add_argument("--estimated-min", type=float, default=35.0)
    ap.add_argument("--tts-provider", default="edge_tts")
    ap.add_argument("--voice-gender", default="female")
    ap.add_argument("--breath-pause", type=float, default=0.35)
    ap.add_argument("--poll-sec", type=int, default=30)
    ap.add_argument("--shorts", action="store_true")
    ap.add_argument("--thumbnails", action="store_true")
    ap.add_argument("--fetch-only", action="store_true", help="Skip push and fetch/stitch from existing kernel_ref")
    ap.add_argument("--kernel-ref", default="")
    args = ap.parse_args()

    run_auto_worker(
        project_id=args.project_id,
        ipynb_path=Path(args.ipynb),
        worker_slug=args.worker_slug,
        accelerator=None if args.accelerator == "default" else args.accelerator,
        estimated_min=args.estimated_min,
        tts_provider=args.tts_provider,
        voice_gender=args.voice_gender,
        breath_pause_sec=args.breath_pause,
        export_shorts_reels=args.shorts,
        export_thumbnails=args.thumbnails,
        poll_sec=args.poll_sec,
        push_first=not args.fetch_only,
        existing_kernel_ref=args.kernel_ref or None,
    )


if __name__ == "__main__":
    main()
