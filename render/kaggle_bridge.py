"""Official Kaggle Cloud GPU Bridge (OAuth / Token / `kaggle.json` -> Auto-Push `T4 x2` -> Poll -> Download).

Provides zero-token, zero-cost ($0) programmatic orchestration of Kaggle's `GPU T4 x2` (`NvidiaTeslaT4`)
runners directly from the local Creator Video Engine:
  - Supports 1-click Browser OAuth (`python -m kaggle.cli auth login`), `access_token` (`KGAT_...`), or `kaggle.json`.
  - Reads live weekly Kaggle GPU quota (`used_hours` / `remaining_hours` / `total_hours`).
  - Pushes any Hybrid `.ipynb` with `machine_shape="NvidiaTeslaT4"` (`GPU T4 x2`), `enable_gpu=True`, `enable_internet=True`.
  - Polls `kernels_status` and downloads `rendered_clips.zip` via `kernels_output` the moment rendering completes.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


def write_json_atomic(path: Path, payload: dict | list, retries: int = 10) -> None:
    """Windows-safe atomic JSON write using per-thread temp names + retry backoff on `PermissionError` (`WinError 5`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    tmp_p = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp_p.write_text(serialized, encoding="utf-8")
        for attempt in range(max(1, int(retries))):
            try:
                tmp_p.replace(path)
                return
            except (PermissionError, OSError):
                if attempt + 1 < retries:
                    time.sleep(0.04 * (attempt + 1))
        path.write_text(serialized, encoding="utf-8")
    except Exception:
        try:
            path.write_text(serialized, encoding="utf-8")
        except Exception:
            pass
    finally:
        try:
            if tmp_p.exists():
                tmp_p.unlink()
        except Exception:
            pass

from config import EXPORTS_DIR, PROJECTS_DIR, ROOT_DIR

DEFAULT_WORKER_SLUG = "creator-engine-worker"
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"  # Kaggle's machine_shape for GPU T4 x2
QUEUE_WATCHDOG_MINUTES = 15.0


def get_kaggle_config_dir() -> Path:
    """Resolve active Kaggle config directory (`KAGGLE_CONFIG_DIR`, `~/.kaggle`, or workspace `.kaggle` fallback)."""
    env_dir = os.environ.get("KAGGLE_CONFIG_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    home_kag = Path.home() / ".kaggle"
    try:
        home_kag.mkdir(parents=True, exist_ok=True)
        return home_kag
    except OSError:
        local_kag = ROOT_DIR / ".kaggle"
        local_kag.mkdir(parents=True, exist_ok=True)
        os.environ["KAGGLE_CONFIG_DIR"] = str(local_kag)
        return local_kag


def sanitize_kernel_slug(slug_or_title: str) -> tuple[str, str]:
    """Return `(slug, matching_title)` guaranteed to satisfy Kaggle's `slugify(title) == slug` rule."""
    words = [w for w in re.split(r"[^a-zA-Z0-9]+", (slug_or_title or "").strip()) if w]
    if not words:
        words = ["creator", "engine", "worker"]
    slug = "-".join(w.lower() for w in words)[:48].strip("-")
    if len(slug) < 5:
        slug = f"{slug}-worker"
    title = " ".join(w.capitalize() for w in slug.split("-"))
    return slug, title


def save_kaggle_credentials(
    username: str = "",
    key_or_token: str = "",
    kaggle_json_bytes: bytes | None = None,
) -> Path:
    """Persist Kaggle credentials into `~/.kaggle/` (`kaggle.json` or `access_token`) outside git."""
    cfg_dir = get_kaggle_config_dir()
    if kaggle_json_bytes is not None:
        parsed = json.loads(kaggle_json_bytes.decode("utf-8"))
        if "username" not in parsed or "key" not in parsed:
            raise ValueError("Uploaded kaggle.json must contain 'username' and 'key' fields.")
        dst = cfg_dir / "kaggle.json"
        dst.write_text(json.dumps({"username": parsed["username"].strip(), "key": parsed["key"].strip()}, indent=2), encoding="utf-8")
        return dst

    tok = (key_or_token or "").strip()
    usr = (username or "").strip()
    if not tok:
        raise ValueError("Provide a Kaggle API token/key or upload kaggle.json.")

    # New Kaggle `KGAT_...` personal access tokens work via `~/.kaggle/access_token` without needing legacy key JSON
    if tok.startswith("KGAT_") and not usr:
        dst = cfg_dir / "access_token"
        dst.write_text(tok, encoding="utf-8")
        os.environ["KAGGLE_API_TOKEN"] = tok
        return dst

    if not usr:
        raise ValueError("Kaggle username is required when using a classic API key.")
    dst = cfg_dir / "kaggle.json"
    dst.write_text(json.dumps({"username": usr, "key": tok}, indent=2), encoding="utf-8")
    return dst


def start_kaggle_browser_oauth() -> subprocess.Popen:
    """Launch Kaggle's official OAuth browser login (`KaggleApi().auth_login_cli(force=True)`) so user approves in 1 click."""
    get_kaggle_config_dir()
    code = (
        "from kaggle.api.kaggle_api_extended import KaggleApi; "
        "KaggleApi().auth_login_cli(no_launch_browser=False, force=True)"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )


def get_authenticated_kaggle_api():
    """Return `(api, username, auth_error)` safely without allowing `KaggleApi.authenticate()` to `sys.exit(1)`."""
    cfg_dir = get_kaggle_config_dir()
    tok_file = cfg_dir / "access_token"
    if tok_file.exists() and not os.environ.get("KAGGLE_API_TOKEN"):
        tok_txt = tok_file.read_text(encoding="utf-8").strip()
        if tok_txt:
            os.environ["KAGGLE_API_TOKEN"] = tok_txt

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        username = api.get_config_value("username") or ""
        if not username:
            cfg_json = cfg_dir / "kaggle.json"
            if cfg_json.exists():
                username = json.loads(cfg_json.read_text(encoding="utf-8")).get("username", "")
        if not username:
            return None, "", "Not signed in to Kaggle yet."
        return api, username, None
    except (Exception, SystemExit) as exc:
        msg = str(exc).strip() or "Kaggle authentication required. Sign in via browser OAuth or add kaggle.json."
        return None, "", msg


_QUOTA_BG_TS = 0.0


def _refresh_quota_cache_async() -> None:
    """Populate `.quota_cache.json` in a background thread so cold UI startup stays < 5 ms."""
    global _QUOTA_BG_TS
    now = time.time()
    if (now - _QUOTA_BG_TS) < 60.0:
        return
    _QUOTA_BG_TS = now
    import threading

    def _bg() -> None:
        try:
            get_kaggle_status_and_quota(fetch_quota=True)
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()


def get_kaggle_status_and_quota(fetch_quota: bool = True) -> dict:
    """Check Kaggle connection status and weekly GPU quota (fast local cache when `fetch_quota=False`)."""
    cfg_dir = get_kaggle_config_dir()
    cache_p = cfg_dir / ".quota_cache.json"
    cached: dict | None = None
    if cache_p.exists():
        try:
            raw_c = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(raw_c, dict) and (time.time() - float(raw_c.get("_cached_at", 0.0))) < 600.0:
                cached = raw_c
        except Exception:
            cached = None

    if not fetch_quota:
        kjson = cfg_dir / "kaggle.json"
        cred_json = cfg_dir / "credentials.json"
        tok_f = cfg_dir / "access_token"
        has_creds = (
            kjson.exists()
            or cred_json.exists()
            or tok_f.exists()
            or bool(os.environ.get("KAGGLE_API_TOKEN", "").strip())
        )
        if not has_creds:
            return {"connected": False, "username": "", "error": "Not signed in to Kaggle yet.", "gpu_used_h": None, "gpu_remaining_h": None, "gpu_total_h": None}
        if cached and cached.get("connected"):
            return {k: v for k, v in cached.items() if k != "_cached_at"}
        uname = ""
        for cand_p in (kjson, cred_json):
            if cand_p.exists():
                try:
                    data_c = json.loads(cand_p.read_text(encoding="utf-8"))
                    if isinstance(data_c, dict):
                        uname = str(data_c.get("username") or data_c.get("user") or "")
                        if uname:
                            break
                except Exception:
                    pass
        _refresh_quota_cache_async()
        return {"connected": True, "username": uname, "error": None, "gpu_used_h": None, "gpu_remaining_h": None, "gpu_total_h": None}

    api, username, err = get_authenticated_kaggle_api()
    if api is None:
        return {"connected": False, "username": "", "error": err, "gpu_used_h": None, "gpu_remaining_h": None, "gpu_total_h": None}
    info = {
        "connected": True,
        "username": username,
        "error": None,
        "gpu_used_h": None,
        "gpu_remaining_h": None,
        "gpu_total_h": None,
        "quota_refresh_utc": None,
    }
    try:
        q = api.quota_view()
        if q and getattr(q, "gpu_quota", None) is not None:
            used = q.gpu_quota.time_used.total_seconds() / 3600.0
            total = q.gpu_quota.total_time_allowed.total_seconds() / 3600.0
            info["gpu_used_h"] = round(used, 2)
            info["gpu_total_h"] = round(total, 2)
            info["gpu_remaining_h"] = round(max(0.0, total - used), 2)
        if q and getattr(q, "quota_refresh_time", None) is not None:
            info["quota_refresh_utc"] = str(q.quota_refresh_time)
    except Exception as exc:
        info["quota_note"] = str(exc)
    try:
        cache_p.write_text(json.dumps({**info, "_cached_at": time.time()}, indent=2), encoding="utf-8")
    except Exception:
        pass
    return info


def build_kernel_metadata(
    username: str,
    worker_slug: str = DEFAULT_WORKER_SLUG,
    code_filename: str = "worker.ipynb",
    accelerator: str | None = DEFAULT_ACCELERATOR,
) -> dict:
    """Create validated `kernel-metadata.json` requesting Kaggle GPU + internet."""
    slug, title = sanitize_kernel_slug(worker_slug)
    meta = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": code_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if accelerator:
        meta["machine_shape"] = accelerator
    return meta


def push_hybrid_notebook_to_kaggle(
    ipynb_path: str | Path,
    worker_slug: str = DEFAULT_WORKER_SLUG,
    accelerator: str | None = DEFAULT_ACCELERATOR,
    estimated_minutes: float = 40.0,
    allow_busy_override: bool = False,
) -> dict:
    """Run pre-flight safety checks (size < 1MB, no active concurrent job, sufficient GPU quota) and push to Kaggle."""
    nb_p = Path(ipynb_path)
    if not nb_p.exists():
        raise FileNotFoundError(f"Notebook not found: {nb_p}")
    nb_bytes = nb_p.stat().st_size
    if nb_bytes > 1_020_000:
        raise ValueError(f"Notebook is {nb_bytes / 1024:.0f} KB (exceeds Kaggle's 1 MB API cap). Lower hero scene count or image size.")

    api, username, err = get_authenticated_kaggle_api()
    if api is None:
        raise RuntimeError(f"Kaggle not authenticated: {err}")

    meta = build_kernel_metadata(username, worker_slug=worker_slug, code_filename="worker.ipynb", accelerator=accelerator)

    # Pre-flight Guard 1: Check weekly GPU quota so Kaggle never aborts a render halfway through
    try:
        q = api.quota_view()
        if q and getattr(q, "gpu_quota", None) is not None:
            rem_min = max(0.0, (q.gpu_quota.total_time_allowed.total_seconds() - q.gpu_quota.time_used.total_seconds()) / 60.0)
            if rem_min < max(10.0, estimated_minutes * 0.75):
                raise RuntimeError(
                    f"Only {rem_min:.0f} min of weekly Kaggle GPU quota left, which is below the ~{estimated_minutes:.0f} min needed. "
                    "Switch Motion level to 'Chill · ~10m' or wait for weekly quota reset."
                )
    except RuntimeError:
        raise
    except Exception:
        pass

    # Pre-flight Guard 2: Don't clobber an episode that is currently running on the same Kaggle worker slug
    if not allow_busy_override:
        try:
            existing_st = check_kaggle_kernel_status(meta["id"])
            if existing_st["state"] in ("running", "queued"):
                raise RuntimeError(
                    f"Kaggle worker '{meta['id']}' is already {existing_st['raw']} right now! "
                    "Let the current episode finish first or retry on a fresh worker."
                )
        except RuntimeError as r_err:
            if "already " in str(r_err):
                raise
        except Exception:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        shutil.copy2(str(nb_p), str(tmp_p / "worker.ipynb"))
        (tmp_p / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        try:
            resp = api.kernels_push(str(tmp_p), acc=accelerator) if accelerator else api.kernels_push(str(tmp_p))
        except Exception as push_exc:
            resp_body = getattr(getattr(push_exc, "response", None), "text", "") or ""
            if accelerator:
                meta_fallback = dict(meta)
                meta_fallback.pop("machine_shape", None)
                (tmp_p / "kernel-metadata.json").write_text(json.dumps(meta_fallback, indent=2), encoding="utf-8")
                try:
                    resp = api.kernels_push(str(tmp_p))
                except Exception as retry_exc:
                    r_body = getattr(getattr(retry_exc, "response", None), "text", "") or resp_body
                    raise RuntimeError(f"{retry_exc} {r_body[:300]}") from retry_exc
            else:
                raise RuntimeError(f"{push_exc} {resp_body[:300]}") from push_exc
        err_msg = getattr(resp, "error", None)
        if err_msg:
            raise RuntimeError(f"Kaggle kernels_push error: {err_msg}")
        ref = getattr(resp, "ref", None) or meta["id"]
        if ref.startswith("/code/"):
            ref = ref[len("/code/") :].strip("/")
        url = getattr(resp, "url", None) or f"https://www.kaggle.com/code/{meta['id']}"
        version = getattr(resp, "version_number", None)
        return {"kernel_ref": meta["id"], "reported_ref": ref, "url": url, "version": version}


def check_kaggle_kernel_status(kernel_ref: str) -> dict:
    """Map Kaggle KernelWorkerStatus (`QUEUED`, `RUNNING`, `COMPLETE`, `ERROR`, `CANCEL_REQUESTED`) cleanly."""
    api, _, err = get_authenticated_kaggle_api()
    if api is None:
        raise RuntimeError(f"Kaggle not authenticated: {err}")
    resp = api.kernels_status(kernel_ref)
    raw = str(getattr(resp, "status", "") or "").upper()
    fail_msg = getattr(resp, "failure_message", None) or ""
    if "COMPLETE" in raw:
        state = "complete"
    elif "ERROR" in raw or "FAIL" in raw:
        state = "error"
    elif "CANCEL" in raw:
        state = "cancelled"
    elif "QUEUE" in raw or "NEW" in raw:
        state = "queued"
    elif "RUNNING" in raw:
        state = "running"
    else:
        state = "queued" if not raw else "running"
    return {"state": state, "raw": raw, "failure_message": fail_msg}


def fetch_kaggle_kernel_logs_safe(kernel_ref: str, timeout_sec: float = 4.0) -> str:
    """Safely stream live Kaggle stdout via SSE (`kernels_logs_stream`) with post-run `kernels_logs` fallback."""
    if not kernel_ref:
        return ""
    try:
        import threading

        api, _, _ = get_authenticated_kaggle_api()
        if api is None:
            return ""
        chunks: list[str] = []
        done_evt = threading.Event()

        def _read_stream() -> None:
            try:
                if hasattr(api, "kernels_logs_stream"):
                    total_chars = 0
                    for ev in api.kernels_logs_stream(kernel_ref):
                        line = ev.get("data", "") if isinstance(ev, dict) else str(ev or "")
                        if line:
                            chunks.append(line)
                            total_chars += len(line)
                            if total_chars > 65_000:
                                del chunks[0]
                                total_chars = sum(len(c) for c in chunks)
            except Exception:
                pass
            finally:
                done_evt.set()

        t = threading.Thread(target=_read_stream, daemon=True)
        t.start()
        done_evt.wait(max(0.5, float(timeout_sec)))
        joined = "\n".join(chunks)
        if joined.strip():
            return joined[-60_000:]
        if hasattr(api, "kernels_logs"):
            return str(api.kernels_logs(kernel_ref) or "")
        return ""
    except Exception:
        return ""


def parse_kaggle_progress(
    raw_status: str,
    log_text: str,
    total_keyframes: int = 0,
    total_heroes: int = 0,
    elapsed_min: float = 0.0,
    estimated_min: float = 35.0,
) -> dict:
    """Compute clean structured milestone telemetry (`0..100%`, 4 steps, human label) without exposing raw logs."""
    raw = (raw_status or "").upper()
    txt = log_text or ""
    has_live_log = bool(txt.strip())

    if "COMPLETE" in raw or "ALL DONE" in txt:
        return {
            "progress_pct": 100,
            "milestone_step": 4,
            "live_state_label": "Complete",
            "scene_done": total_keyframes,
            "scene_total": total_keyframes,
            "telemetry_source": "live_stream" if has_live_log else "estimated",
        }
    if "QUEUE" in raw or "NEW" in raw:
        return {
            "progress_pct": 15,
            "milestone_step": 2,
            "live_state_label": "Queued on Kaggle GPU",
            "scene_done": 0,
            "scene_total": total_keyframes,
            "telemetry_source": "live_stream" if has_live_log else "estimated",
        }

    # Check packaging / zip stage near end of Kaggle run
    if "rendered_clips.zip" in txt or "Zipping Output" in txt or "zipping output" in txt.lower():
        return {
            "progress_pct": 80,
            "milestone_step": 3,
            "live_state_label": "Packaging Output ZIP",
            "scene_done": total_heroes or total_keyframes,
            "scene_total": total_heroes or total_keyframes,
            "telemetry_source": "live_stream",
        }

    # Parse structured hero animation progress (Step 3) across both GPUs
    hero_matches = re.findall(r"\[PROGRESS\]\s*HERO\s+(\d+)/(\d+)", txt)
    unique_hero_scenes = set(re.findall(r"\[PROGRESS\]\s*HERO\s+\d+/\d+\s+scene=(\d+)", txt))
    if hero_matches or unique_hero_scenes or "Phase 2" in txt or "Hero scene" in txt:
        if hero_matches:
            h_tot = max(total_heroes or 1, int(hero_matches[-1][1]))
            h_done = min(h_tot, max(int(hero_matches[-1][0]), len(unique_hero_scenes)))
        else:
            h_done_alt = len(re.findall(r"DONE -> scene_\d+_part1\.mp4", txt))
            h_tot = max(1, total_heroes or 1)
            h_done = min(h_tot, max(h_done_alt, len(unique_hero_scenes)))
        pct = 52 + int(round((h_done / h_tot) * 26))
        return {
            "progress_pct": min(79, max(52, pct)),
            "milestone_step": 3,
            "live_state_label": f"Animating Hero {max(1, h_done) if h_done else 1}/{h_tot}",
            "scene_done": h_done,
            "scene_total": h_tot,
            "telemetry_source": "live_stream",
        }

    # Parse structured keyframe generation progress (Step 2) across both GPUs
    kf_matches = re.findall(r"\[PROGRESS\]\s*KEYFRAME\s+(\d+)/(\d+)", txt)
    unique_kf_scenes = set(re.findall(r"\[PROGRESS\]\s*KEYFRAME\s+\d+/\d+\s+scene=(\d+)", txt))
    kf_alt = len(re.findall(r"Keyframe locked", txt))
    k_tot = max(total_keyframes or 1, int(kf_matches[-1][1])) if kf_matches else max(1, total_keyframes or 1)
    k_done = min(k_tot, max(int(kf_matches[-1][0]), len(unique_kf_scenes))) if kf_matches else min(k_tot, kf_alt)
    if kf_matches or kf_alt > 0 or "Phase 0" in txt:
        pct = 24 + int(round((k_done / max(1, k_tot)) * 26))
        label = f"Rendering Scene {k_done}/{k_tot}" if k_done > 0 else "Preparing Keyframe Model"
        return {
            "progress_pct": min(51, max(24, pct)),
            "milestone_step": 2,
            "live_state_label": label,
            "scene_done": k_done,
            "scene_total": k_tot,
            "telemetry_source": "live_stream",
        }

    # Intermediate model/environment setup milestones before first keyframe marker appears
    if "Need Kontext keyframes" in txt or "hf_hub_download" in txt or "Downloading" in txt:
        return {
            "progress_pct": 22,
            "milestone_step": 2,
            "live_state_label": "Downloading AI Models (FLUX + Wan 2.2)",
            "scene_done": 0,
            "scene_total": total_keyframes,
            "telemetry_source": "live_stream",
        }
    if "GPUs visible:" in txt or "ComfyUI" in txt or "pip install" in txt:
        return {
            "progress_pct": 18,
            "milestone_step": 2,
            "live_state_label": "Setting up ComfyUI on Kaggle GPU",
            "scene_done": 0,
            "scene_total": total_keyframes,
            "telemetry_source": "live_stream",
        }

    # Smooth estimated progression when live SSE logs have not delivered markers yet
    ratio = min(0.95, max(0.0, elapsed_min / max(10.0, estimated_min)))
    est_pct = min(78, max(20, 20 + int(round(ratio * 58))))
    if elapsed_min < 6.0:
        est_label, est_step = "Starting Kaggle GPU & Models", 2
    elif est_pct < 52:
        est_label, est_step = "Generating Keyframes on Kaggle GPU", 2
    else:
        est_label, est_step = "Animating Hero Scenes on Kaggle GPU", 3
    return {
        "progress_pct": est_pct,
        "milestone_step": est_step,
        "live_state_label": est_label,
        "scene_done": 0,
        "scene_total": total_keyframes,
        "telemetry_source": "estimated",
    }


def compute_live_eta_label(
    progress_pct: int,
    elapsed_min: float,
    estimated_min: float,
    status: str,
) -> str:
    """Compute realistic remaining time string that never reads `0.0 min` while rendering is still active."""
    st_low = (status or "").strip().lower()
    if st_low == "complete" or progress_pct >= 100:
        return "Done"
    if st_low in ("cancelled", "error", ""):
        return "—"
    if "queue" in st_low or progress_pct <= 15:
        return f"~{max(1.0, float(estimated_min)):.0f} min"
    if st_low in ("downloading_zip", "stitching_local") or progress_pct >= 80:
        return "~1–3 min"

    pct_clamped = max(16, min(79, int(progress_pct)))
    est_m = max(5.0, float(estimated_min))
    elap_m = max(0.0, float(elapsed_min))
    base_rem = est_m - elap_m

    frac_done = max(0.12, min(0.92, (pct_clamped - 12.0) / 76.0))
    pace_rem = max(2.0, (elap_m / frac_done) - elap_m) if elap_m >= 1.0 else est_m

    if elap_m >= est_m - 1.0:
        if pct_clamped >= 72:
            return "Finalizing…"
        return f"~{max(3.0, min(35.0, pace_rem)):.0f} min"

    if pct_clamped >= 25 and elap_m >= 3.0:
        blended = 0.5 * max(2.0, base_rem) + 0.5 * pace_rem
        return f"~{max(2.0, blended):.0f} min"
    return f"~{max(2.0, base_rem):.0f} min"


def compute_queue_watchdog_state(
    job_state: dict | None,
    threshold_min: float = QUEUE_WATCHDOG_MINUTES,
    now_ts: float | None = None,
) -> dict:
    """Determine if a Kaggle job has remained QUEUED past `threshold_min` (default 15 minutes)."""
    if not job_state:
        return {"is_queued": False, "queue_minutes": 0.0, "queue_stalled": False}
    raw = str(job_state.get("kaggle_raw_status") or "").upper()
    status = str(job_state.get("status") or "").lower()
    is_queued = status not in ("complete", "error", "cancelled", "downloading_zip", "stitching_local") and (
        "QUEUE" in raw or "NEW" in raw or job_state.get("live_state_label") == "Queued on Kaggle GPU"
    )
    if not is_queued:
        return {"is_queued": False, "queue_minutes": 0.0, "queue_stalled": False}

    cur_t = now_ts if now_ts is not None else time.time()
    q_since = job_state.get("queued_since") or job_state.get("started_at")
    q_min = float(job_state.get("queue_minutes") or 0.0)
    if q_since:
        q_min = max(q_min, (cur_t - float(q_since)) / 60.0)
    q_min = round(max(0.0, q_min), 1)
    return {
        "is_queued": True,
        "queue_minutes": q_min,
        "queue_stalled": bool(job_state.get("queue_stalled")) or q_min >= float(threshold_min),
    }


def terminate_worker_pid(pid: int | None) -> None:
    """Safely terminate a detached background worker process by PID."""
    if not pid:
        return
    try:
        pid_int = int(pid)
    except Exception:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/PID", str(pid_int)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        else:
            import signal
            os.kill(pid_int, signal.SIGTERM)
    except Exception:
        pass


def cancel_remote_kaggle_kernel(worker_slug: str = DEFAULT_WORKER_SLUG) -> tuple[bool, str]:
    """Push a tiny CPU no-op script to `worker_slug` so any running/queued Kaggle GPU run is superseded."""
    api, username, err = get_authenticated_kaggle_api()
    if api is None:
        return False, f"Kaggle not authenticated: {err}"
    slug, title = sanitize_kernel_slug(worker_slug)
    meta = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": "cancel_worker.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            (tmp_p / "cancel_worker.py").write_text('print("Stopped by Creator Studio user request.")\n', encoding="utf-8")
            (tmp_p / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            api.kernels_push(str(tmp_p))
        return True, "Stopped locally and superseded remote Kaggle GPU worker."
    except Exception as exc:
        return False, f"Stopped local tracking — check Kaggle page to confirm GPU stopped ({exc})."


def cancel_kaggle_job_locally(
    project_id: str,
    projects_root: Path | None = None,
    cancel_remote: bool = True,
) -> None:
    """Stop local Kaggle poller (with cancel flag) and supersede remote Kaggle GPU run when requested."""
    proj_dir = (projects_root or PROJECTS_DIR) / project_id
    job_file = proj_dir / "kaggle_job.json"
    if not job_file.exists():
        return
    try:
        (proj_dir / "cancel_kaggle.flag").write_text(str(time.time()), encoding="utf-8")
        state = json.loads(job_file.read_text(encoding="utf-8"))
        terminate_worker_pid(state.get("pid"))
        cancel_msg = "Stopped by user"
        if cancel_remote and state.get("status") not in ("complete", "cancelled", "") and projects_root is None:
            _ok, cancel_msg = cancel_remote_kaggle_kernel(state.get("worker_slug") or DEFAULT_WORKER_SLUG)
        state["status"] = "cancelled"
        state["live_state_label"] = "Stopped by user"
        state["message"] = cancel_msg
        state["updated_at"] = time.time()
        write_json_atomic(job_file, state)
    except Exception:
        pass


def cancel_build_job_locally(project_id: str, projects_root: Path | None = None) -> dict | None:
    """Stop detached story/PDF/cast/audio builder cleanly while keeping saved inputs & partial state."""
    job_file = (projects_root or PROJECTS_DIR) / project_id / "build_job.json"
    if not job_file.exists():
        return None
    try:
        state = json.loads(job_file.read_text(encoding="utf-8"))
        terminate_worker_pid(state.get("pid"))
        state["status"] = "cancelled"
        state["step_label"] = "Stopped by user"
        state["updated_at"] = time.time()
        write_json_atomic(job_file, state)
        return state
    except Exception:
        return None


def cancel_local_job_locally(project_id: str, projects_root: Path | None = None) -> dict | None:
    """Stop detached local 2.5D stitch/render worker while preserving completed scene checkpoints."""
    job_file = (projects_root or PROJECTS_DIR) / project_id / "local_job.json"
    if not job_file.exists():
        return None
    try:
        state = json.loads(job_file.read_text(encoding="utf-8"))
        terminate_worker_pid(state.get("pid"))
        state["status"] = "cancelled"
        state["message"] = "Stopped by user — completed scenes saved for resume"
        state["updated_at"] = time.time()
        write_json_atomic(job_file, state)
        return state
    except Exception:
        return None


def save_project_draft(project_id: str, draft_data: dict, projects_root: Path | None = None) -> Path:
    """Atomically persist user's in-progress prompt and studio settings to `draft.json`."""
    proj_dir = (projects_root or PROJECTS_DIR) / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    draft_file = proj_dir / "draft.json"
    payload = dict(draft_data)
    payload["project_id"] = project_id
    payload["updated_at"] = time.time()
    write_json_atomic(draft_file, payload)
    return draft_file


def load_project_draft(project_id: str, projects_root: Path | None = None) -> dict | None:
    draft_file = (projects_root or PROJECTS_DIR) / project_id / "draft.json"
    if not draft_file.exists():
        return None
    try:
        return json.loads(draft_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def rename_project_workspace(
    old_project_id: str,
    new_name: str,
    projects_root: Path | None = None,
    exports_root: Path | None = None,
) -> tuple[str, str]:
    """Rename a project folder + optional export folder safely and update internal JSON IDs."""
    p_root = projects_root or PROJECTS_DIR
    e_root = exports_root or EXPORTS_DIR
    display_title = (new_name or "").strip()
    if not display_title:
        raise ValueError("Project name cannot be empty.")

    base_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", display_title.lower()).strip("_") or f"project_{int(time.time()) % 100000}"
    if base_slug == old_project_id:
        old_dir = p_root / old_project_id
        if (old_dir / "blueprint.json").exists():
            bp_data = json.loads((old_dir / "blueprint.json").read_text(encoding="utf-8"))
            bp_data["title"] = display_title
            (old_dir / "blueprint.json").write_text(json.dumps(bp_data, indent=2, ensure_ascii=False), encoding="utf-8")
        old_draft = load_project_draft(old_project_id, projects_root=p_root) or {}
        old_draft["display_name"] = display_title
        save_project_draft(old_project_id, old_draft, projects_root=p_root)
        return old_project_id, display_title

    new_pid = base_slug
    suffix = 2
    while (p_root / new_pid).exists():
        new_pid = f"{base_slug}_{suffix}"
        suffix += 1

    old_pdir = p_root / old_project_id
    new_pdir = p_root / new_pid
    if old_pdir.exists():
        shutil.move(str(old_pdir), str(new_pdir))
    else:
        new_pdir.mkdir(parents=True, exist_ok=True)

    old_edir = e_root / old_project_id
    new_edir = e_root / new_pid
    if old_edir.exists() and not new_edir.exists():
        shutil.move(str(old_edir), str(new_edir))

    bp_file = new_pdir / "blueprint.json"
    if bp_file.exists():
        bp_data = json.loads(bp_file.read_text(encoding="utf-8"))
        bp_data["project_id"] = new_pid
        bp_data["title"] = display_title
        bp_file.write_text(json.dumps(bp_data, indent=2, ensure_ascii=False), encoding="utf-8")

    st_file = new_pdir / "project_state.json"
    if st_file.exists():
        st_data = json.loads(st_file.read_text(encoding="utf-8"))
        st_data["project_id"] = new_pid
        st_file.write_text(json.dumps(st_data, indent=2, ensure_ascii=False), encoding="utf-8")

    draft_data = load_project_draft(new_pid, projects_root=p_root) or {}
    draft_data["display_name"] = display_title
    save_project_draft(new_pid, draft_data, projects_root=p_root)
    return new_pid, display_title


def duplicate_project_workspace(source_project_id: str, projects_root: Path | None = None) -> str:
    """Create a clean copy of a project's blueprint, draft, characters, and uploaded inputs."""
    p_root = projects_root or PROJECTS_DIR
    src_dir = p_root / source_project_id
    if not src_dir.exists():
        raise FileNotFoundError(f"Project '{source_project_id}' not found.")

    base = f"{source_project_id}_copy"
    new_pid = base
    n = 2
    while (p_root / new_pid).exists():
        new_pid = f"{base}_{n}"
        n += 1

    dst_dir = p_root / new_pid
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("blueprint.json", "source_bundle.json", "draft.json"):
        src_f = src_dir / fname
        if src_f.exists():
            shutil.copy2(str(src_f), str(dst_dir / fname))
    for sub in ("characters", "inputs"):
        src_sub = src_dir / sub
        if src_sub.exists():
            shutil.copytree(str(src_sub), str(dst_dir / sub), dirs_exist_ok=True)

    bp_file = dst_dir / "blueprint.json"
    if bp_file.exists():
        bp_data = json.loads(bp_file.read_text(encoding="utf-8"))
        bp_data["project_id"] = new_pid
        bp_data["title"] = f"{bp_data.get('title', source_project_id)} (Copy)"
        bp_file.write_text(json.dumps(bp_data, indent=2, ensure_ascii=False), encoding="utf-8")

    draft = load_project_draft(new_pid, projects_root=p_root) or {}
    if draft:
        draft["display_name"] = f"{draft.get('display_name') or source_project_id} (Copy)"
        save_project_draft(new_pid, draft, projects_root=p_root)
    return new_pid


def delete_project_workspace(
    project_id: str,
    projects_root: Path | None = None,
    exports_root: Path | None = None,
    include_exports: bool = False,
) -> None:
    """Stop active workers and remove a project workspace directory cleanly."""
    p_root = projects_root or PROJECTS_DIR
    cancel_build_job_locally(project_id, projects_root=p_root)
    cancel_local_job_locally(project_id, projects_root=p_root)
    cancel_kaggle_job_locally(project_id, projects_root=p_root)
    pdir = p_root / project_id
    if pdir.exists():
        shutil.rmtree(str(pdir), ignore_errors=True)
    if include_exports:
        edir = (exports_root or EXPORTS_DIR) / project_id
        if edir.exists():
            shutil.rmtree(str(edir), ignore_errors=True)


def download_kaggle_rendered_zip(kernel_ref: str, dest_dir: str | Path) -> Path:
    """Download `rendered_clips.zip` (and logs) from a completed Kaggle kernel run into `dest_dir`."""
    api, _, err = get_authenticated_kaggle_api()
    if api is None:
        raise RuntimeError(f"Kaggle not authenticated: {err}")
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api.kernels_output(kernel_ref, path=str(out_dir), force=True, quiet=True)
    matches = sorted(out_dir.rglob("rendered_clips.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(
            f"Kaggle run '{kernel_ref}' finished without producing rendered_clips.zip in {out_dir}. Check kernel logs."
        )
    return matches[0]


def read_kaggle_job_state(project_id: str, projects_root: Path | None = None) -> dict | None:
    job_file = (projects_root or PROJECTS_DIR) / project_id / "kaggle_job.json"
    if not job_file.exists():
        return None
    try:
        return json.loads(job_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_local_job_state(project_id: str, projects_root: Path | None = None) -> dict | None:
    job_file = (projects_root or PROJECTS_DIR) / project_id / "local_job.json"
    if not job_file.exists():
        return None
    try:
        return json.loads(job_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_build_job_state(project_id: str, projects_root: Path | None = None) -> dict | None:
    job_file = (projects_root or PROJECTS_DIR) / project_id / "build_job.json"
    if not job_file.exists():
        return None
    try:
        return json.loads(job_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def launch_detached_project_build(
    project_id: str,
    build_config: dict,
    projects_root: Path | None = None,
) -> dict:
    """Spawn detached story/PDF/cast/audio builder so switching Streamlit tabs NEVER aborts progress."""
    proj_dir = (projects_root or PROJECTS_DIR) / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = proj_dir / "build_config.json"
    job_file = proj_dir / "build_job.json"

    cfg_file.write_text(json.dumps(build_config, indent=2, ensure_ascii=False), encoding="utf-8")
    init_state = {
        "project_id": project_id,
        "pid": None,
        "status": "running",
        "progress_pct": 5,
        "step_label": "Starting background story & hero builder...",
        "started_at": time.time(),
        "updated_at": time.time(),
        "elapsed_sec": 0.0,
        "scenes_count": 0,
        "heroes_count": 0,
        "next_stage": "",
        "error": None,
    }
    job_file.write_text(json.dumps(init_state, indent=2, ensure_ascii=False), encoding="utf-8")

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = [sys.executable, "-m", "render.project_build_worker", "--project-id", project_id]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )
    init_state["pid"] = proc.pid
    job_file.write_text(json.dumps(init_state, indent=2, ensure_ascii=False), encoding="utf-8")
    return init_state


def launch_detached_local_stitch(
    project_id: str,
    zip_path: str | Path | None = None,
    audio_path: str | Path | None = None,
    fallback_lang: str = "te",
    provider_mode: str = "fast_25d",
    tts_provider: str = "edge_tts",
    voice_gender: str = "female",
    breath_pause_sec: float = 0.35,
    export_shorts_reels: bool = True,
    export_thumbnails: bool = True,
) -> dict:
    """Spawn a detached local FFmpeg stitch/render worker so UI tab/window changes never interrupt rendering."""
    proj_dir = PROJECTS_DIR / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    job_file = proj_dir / "local_job.json"

    init_state = {
        "project_id": project_id,
        "pid": None,
        "status": "running",
        "progress": 0.02,
        "started_at": time.time(),
        "updated_at": time.time(),
        "elapsed_sec": 0.0,
        "message": "Starting background local stitcher (safe to switch tabs or windows)...",
        "export_result": None,
        "error": None,
    }
    job_file.write_text(json.dumps(init_state, indent=2), encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "render.local_stitch_worker",
        "--project-id", project_id,
        "--fallback-lang", fallback_lang,
        "--provider-mode", provider_mode,
        "--tts-provider", tts_provider,
        "--voice-gender", voice_gender,
        "--breath-pause", str(breath_pause_sec),
    ]
    if zip_path:
        cmd.extend(["--zip-path", str(Path(zip_path).resolve())])
    if audio_path:
        cmd.extend(["--audio-path", str(Path(audio_path).resolve())])
    if not export_shorts_reels:
        cmd.append("--no-shorts")
    if not export_thumbnails:
        cmd.append("--no-thumbs")

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )
    init_state["pid"] = proc.pid
    write_json_atomic(job_file, init_state)
    return init_state


def resume_kaggle_job_tracking(project_id: str) -> dict:
    """Re-attach a detached poller/downloader to an already-pushed Kaggle kernel without restarting GPU work."""
    cur = read_kaggle_job_state(project_id)
    if not cur or not cur.get("kernel_ref"):
        raise ValueError(f"No existing Kaggle kernel reference found for '{project_id}'.")
    terminate_worker_pid(cur.get("pid"))
    nb_path = EXPORTS_DIR / project_id / f"{project_id}_Wan22_14B_Kaggle.ipynb"
    return launch_detached_kaggle_auto_job(
        project_id=project_id,
        ipynb_path=nb_path,
        worker_slug=cur.get("worker_slug") or DEFAULT_WORKER_SLUG,
        accelerator=None if cur.get("accelerator") == "default" else (cur.get("accelerator") or DEFAULT_ACCELERATOR),
        estimated_min=float(cur.get("estimated_min") or 35.0),
        total_scenes=int(cur.get("scene_total") or 0),
        hero_count=int(cur.get("hero_count") or 6),
        fetch_only=True,
        existing_kernel_ref=cur["kernel_ref"],
        preserve_started_at=cur.get("started_at"),
    )


def prepare_project_from_kaggle_zip(
    zip_path: str | Path,
    target_project_id: str,
    current_bp=None,
    target_lang: str = "en",
    uploaded_audio_path: str | Path | None = None,
):
    """Resolve or reconstruct a `ProjectBlueprint` + exact per-scene audio from any Kaggle `rendered_clips.zip`,
    even when uploaded onto a blank 'New project' session without loading a blueprint first.
    """
    import zipfile as _zf
    from planning import generate_project_blueprint
    from planning.schemas import ProjectBlueprint

    sb_rows: list[dict] = []
    with _zf.ZipFile(str(zip_path), "r") as zf:
        sb_names = [n for n in zf.namelist() if n.endswith("storyboard.json")]
        if sb_names:
            sb_rows = json.loads(zf.read(sb_names[0]).decode("utf-8"))

    resolved_bp = None
    matched_master_audio: Path | None = Path(uploaded_audio_path) if uploaded_audio_path else None

    # 1. Use current blueprint if scene count matches
    if current_bp is not None and (not sb_rows or len(current_bp.scenes) == len(sb_rows)):
        resolved_bp = current_bp.model_copy(deep=True)
        resolved_bp.project_id = target_project_id

    # 2. Otherwise auto-match against saved projects in `projects/*/blueprint.json` by scene count & titles
    if resolved_bp is None and sb_rows and PROJECTS_DIR.exists():
        sb_titles = [str(r.get("title", "")).strip() for r in sb_rows]
        for pdir in sorted(PROJECTS_DIR.iterdir(), reverse=True):
            bpf = pdir / "blueprint.json"
            if not bpf.exists():
                continue
            try:
                cand = ProjectBlueprint.model_validate_json(bpf.read_text(encoding="utf-8"))
                if len(cand.scenes) == len(sb_rows) and [s.chapter.strip() for s in cand.scenes] == sb_titles:
                    resolved_bp = cand.model_copy(deep=True)
                    resolved_bp.project_id = target_project_id
                    if matched_master_audio is None:
                        in_cand = pdir / "inputs"
                        if in_cand.exists():
                            aud_cands = [
                                f for f in sorted(in_cand.iterdir())
                                if f.is_file() and f.suffix.lower() in (".m4a", ".mp3", ".wav") and "master" in f.name.lower()
                            ]
                            if aud_cands:
                                matched_master_audio = aud_cands[0]
                    break
            except Exception:
                continue

    # 3. Fallback: reconstruct a clean ProjectBlueprint directly from `storyboard.json` inside the ZIP
    if resolved_bp is None:
        if not sb_rows:
            raise ValueError("No active blueprint loaded and no storyboard.json found inside the uploaded ZIP.")
        synth_text = " ".join(str(r.get("title") or r.get("prompt") or f"Scene {i}") for i, r in enumerate(sb_rows, 1))
        fake_bundle = {
            "dominant_language": target_lang,
            "sources": [{"source_file": Path(zip_path).name, "source_type": "kaggle_zip", "detected_language": target_lang}],
            "chunks": [{"chunk_id": 1, "sources": [Path(zip_path).name], "chapters": [str(sb_rows[0].get("title", "Episode"))], "text": synth_text}],
        }
        tot_min = max(1.0, sum(float(r.get("duration", 5.0)) for r in sb_rows) / 60.0)
        resolved_bp = generate_project_blueprint(
            fake_bundle,
            project_id=target_project_id,
            target_duration_minutes=tot_min,
            target_language=target_lang,
            exact_scenes_count=max(3, len(sb_rows)),
        )
        for sc, row in zip(resolved_bp.scenes, sb_rows):
            sc.chapter = str(row.get("title") or sc.chapter)
            sc.estimated_duration_sec = max(1.0, float(row.get("duration", sc.estimated_duration_sec)))
            sc.locked_audio_duration_sec = sc.estimated_duration_sec

    # If exact `[t_start, t_end]` master audio is present (uploaded or matched), slice exact scene WAVs so drift = 0.00s!
    if matched_master_audio and matched_master_audio.exists() and sb_rows and len(sb_rows) == len(resolved_bp.scenes):
        proj_dir = PROJECTS_DIR / target_project_id
        aud_cache = proj_dir / "cache" / "audio"
        aud_cache.mkdir(parents=True, exist_ok=True)
        from audio.tts_pipeline import probe_media_duration, synthesize_scene_audio

        st_path = proj_dir / "project_state.json"
        st_data = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {"project_id": target_project_id, "scenes": {}}
        for sc, row in zip(resolved_bp.scenes, sb_rows):
            t0 = float(row.get("t_start", 0.0))
            t1 = float(row.get("t_end", t0 + sc.estimated_duration_sec))
            wav_out = aud_cache / f"scene_{sc.scene_id:03d}.wav"
            dur_w = synthesize_scene_audio(
                sc.narration,
                wav_out,
                language=resolved_bp.language,
                uploaded_clip_slice=(str(matched_master_audio), t0, max(t0 + 0.5, t1)),
                breath_pause_sec=0.0,
            )
            sc.locked_audio_duration_sec = dur_w
            st_data.setdefault("scenes", {})[str(sc.scene_id)] = {"audio": "done", "video": "pending", "duration_sec": dur_w, "error": None}
        st_path.write_text(json.dumps(st_data, indent=2, ensure_ascii=False), encoding="utf-8")
        (proj_dir / "blueprint.json").write_text(resolved_bp.model_dump_json(indent=2), encoding="utf-8")

    return resolved_bp, matched_master_audio


def launch_detached_kaggle_auto_job(
    project_id: str,
    ipynb_path: str | Path,
    worker_slug: str = DEFAULT_WORKER_SLUG,
    accelerator: str | None = DEFAULT_ACCELERATOR,
    estimated_min: float = 35.0,
    total_scenes: int = 0,
    hero_count: int = 6,
    tts_provider: str = "edge_tts",
    voice_gender: str = "female",
    breath_pause_sec: float = 0.35,
    export_shorts_reels: bool = True,
    export_thumbnails: bool = True,
    poll_interval_sec: int = 30,
    fetch_only: bool = False,
    existing_kernel_ref: str = "",
    preserve_started_at: float | None = None,
) -> dict:
    """Spawn a detached background worker that pushes to Kaggle, polls until complete, downloads ZIP, and stitches locally."""
    proj_dir = PROJECTS_DIR / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = proj_dir / "cancel_kaggle.flag"
    if cancel_flag.exists():
        cancel_flag.unlink()
    job_file = proj_dir / "kaggle_job.json"
    started_ts = float(preserve_started_at) if preserve_started_at else time.time()

    init_state = {
        "project_id": project_id,
        "pid": None,
        "worker_slug": worker_slug,
        "accelerator": accelerator or "default",
        "kernel_ref": existing_kernel_ref,
        "kernel_url": f"https://www.kaggle.com/code/{existing_kernel_ref}" if existing_kernel_ref else "",
        "status": "running_on_kaggle" if fetch_only else "starting",
        "kaggle_raw_status": "FETCHING" if fetch_only else "STARTING",
        "progress_pct": 60 if fetch_only else 10,
        "milestone_step": 3 if fetch_only else 1,
        "live_state_label": "Reconnecting to Kaggle GPU..." if fetch_only else "Preparing Project",
        "scene_done": 0,
        "scene_total": int(total_scenes),
        "hero_count": int(hero_count),
        "queued_since": None,
        "queue_minutes": 0.0,
        "queue_stalled": False,
        "started_at": started_ts,
        "updated_at": time.time(),
        "elapsed_min": round((time.time() - started_ts) / 60.0, 1),
        "estimated_min": round(float(estimated_min), 1),
        "message": "Reconnecting to running Kaggle GPU kernel..." if fetch_only else "Preparing Story & Audio Lock",
        "export_result": None,
        "error": None,
    }
    write_json_atomic(job_file, init_state)

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = [
        sys.executable,
        "-m",
        "render.kaggle_auto_worker",
        "--project-id", project_id,
        "--ipynb", str(Path(ipynb_path).resolve()),
        "--worker-slug", worker_slug,
        "--accelerator", accelerator or "default",
        "--estimated-min", str(round(float(estimated_min), 1)),
        "--tts-provider", tts_provider,
        "--voice-gender", voice_gender,
        "--breath-pause", str(breath_pause_sec),
        "--poll-sec", str(poll_interval_sec),
    ]
    if export_shorts_reels:
        cmd.append("--shorts")
    if export_thumbnails:
        cmd.append("--thumbnails")
    if fetch_only:
        cmd.append("--fetch-only")
        if existing_kernel_ref:
            cmd.extend(["--kernel-ref", existing_kernel_ref])

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True,
    )
    init_state["pid"] = proc.pid
    write_json_atomic(job_file, init_state)
    return init_state


def resume_kaggle_job_tracking(project_id: str) -> dict:
    """Re-attach a detached poller/downloader to an already-pushed Kaggle kernel without restarting GPU work."""
    cur = read_kaggle_job_state(project_id)
    if not cur or not cur.get("kernel_ref"):
        raise ValueError(f"No existing Kaggle kernel reference found for '{project_id}'.")
    terminate_worker_pid(cur.get("pid"))
    nb_path = EXPORTS_DIR / project_id / f"{project_id}_Wan22_14B_Kaggle.ipynb"
    return launch_detached_kaggle_auto_job(
        project_id=project_id,
        ipynb_path=nb_path,
        worker_slug=cur.get("worker_slug") or DEFAULT_WORKER_SLUG,
        accelerator=None if cur.get("accelerator") == "default" else (cur.get("accelerator") or DEFAULT_ACCELERATOR),
        estimated_min=float(cur.get("estimated_min") or 35.0),
        total_scenes=int(cur.get("scene_total") or 0),
        hero_count=int(cur.get("hero_count") or 6),
        fetch_only=True,
        existing_kernel_ref=cur["kernel_ref"],
        preserve_started_at=cur.get("started_at"),
    )


def retry_kaggle_job(
    project_id: str,
    ipynb_path: str | Path,
    current_job_state: dict | None = None,
    fallback_default_gpu: bool = True,
    **kwargs,
) -> dict:
    """Terminate stalled poller and re-push to a fresh worker slug (switching to default GPU pool when needed)."""
    if current_job_state is None:
        current_job_state = read_kaggle_job_state(project_id)
    if current_job_state:
        terminate_worker_pid(current_job_state.get("pid"))
    fresh_slug = f"{DEFAULT_WORKER_SLUG}-r{int(time.time()) % 10000}"
    accel = None if fallback_default_gpu else DEFAULT_ACCELERATOR
    return launch_detached_kaggle_auto_job(
        project_id=project_id,
        ipynb_path=ipynb_path,
        worker_slug=fresh_slug,
        accelerator=accel,
        **kwargs,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Kaggle Cloud GPU Bridge CLI")
    ap.add_argument("--cancel", metavar="PROJECT_ID", help="Stop local poller and remote Kaggle GPU kernel")
    ap.add_argument("--resume", metavar="PROJECT_ID", help="Reconnect local poller to existing Kaggle GPU kernel")
    args = ap.parse_args()
    if args.cancel:
        cancel_kaggle_job_locally(args.cancel, cancel_remote=True)
        st_after = read_kaggle_job_state(args.cancel) or {}
        print(st_after.get("status", "unknown"), "-", st_after.get("message", "done"))
    elif args.resume:
        st_res = resume_kaggle_job_tracking(args.resume)
        print("resumed", st_res.get("kernel_ref"), "pid", st_res.get("pid"))
