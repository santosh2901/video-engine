"""Hybrid Compute Provider Router: Google Colab GPU Worker + Hugging Face + Kaggle + Local 2.5D Fallback.

Routes heavy diffusion/video shot rendering to an attached Google Colab GPU runtime
(`COLAB_WORKER_URL` + optional `COLAB_API_KEY` Bearer auth) or a Hugging Face Space / Inference
worker (`HF_WORKER_URL` / `HF_TOKEN`), with resilient timeout/disconnect detection and
automatic local 2.5D checkpointed fallback so jobs never stall or lose state.
"""
from __future__ import annotations

import base64
import os
import subprocess
import time
from pathlib import Path
from typing import Literal

import requests

from config import get_colab_config, get_h264_encoder_args, get_hf_config
from .motion_25d import compute_video_motion_score, generate_stylized_keyframe, render_25d_ken_burns_clip

ComputeBackend = Literal["colab", "huggingface", "kaggle", "local_25d"]


class ComputeRouter:
    """Clean, health-probed router combining Google Colab GPU, Hugging Face, and Local 2.5D fallback."""

    def __init__(
        self,
        colab_url: str | None = None,
        colab_api_key: str | None = None,
        hf_token: str | None = None,
        hf_worker_url: str | None = None,
        hf_model: str | None = None,
    ):
        ccfg = get_colab_config()
        hcfg = get_hf_config()
        self.colab_url = (colab_url if colab_url is not None else ccfg["url"]).strip().rstrip("/")
        self.colab_api_key = (colab_api_key if colab_api_key is not None else ccfg["api_key"]).strip()
        self.hf_token = (hf_token if hf_token is not None else hcfg["token"]).strip()
        self.hf_worker_url = (hf_worker_url if hf_worker_url is not None else hcfg["worker_url"]).strip().rstrip("/")
        self.hf_model = (hf_model if hf_model is not None else hcfg["inference_model"]).strip()
        self.space_id = hcfg["space_id"]

    def _colab_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.colab_api_key:
            headers["Authorization"] = f"Bearer {self.colab_api_key}"
        return headers

    def _hf_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"
        return headers

    def check_colab_health(self, timeout_sec: float = 4.0) -> dict:
        if not self.colab_url:
            return {"ok": False, "backend": "colab", "gpu": "", "latency_ms": 0.0, "error": "COLAB_WORKER_URL not set"}
        t0 = time.monotonic()
        try:
            resp = requests.get(
                f"{self.colab_url}/health",
                headers=self._colab_headers(),
                timeout=timeout_sec,
            )
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            if resp.status_code == 200:
                data = resp.json() if resp.content else {}
                return {
                    "ok": True,
                    "backend": "colab",
                    "gpu": str(data.get("gpu") or data.get("device") or "Colab GPU"),
                    "latency_ms": ms,
                    "error": "",
                }
            return {
                "ok": False,
                "backend": "colab",
                "gpu": "",
                "latency_ms": ms,
                "error": f"HTTP {resp.status_code}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend": "colab",
                "gpu": "",
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "error": str(exc),
            }

    def check_hf_health(self, timeout_sec: float = 4.0) -> dict:
        in_space = bool(self.space_id)
        if self.hf_worker_url:
            t0 = time.monotonic()
            try:
                resp = requests.get(
                    f"{self.hf_worker_url}/health",
                    headers=self._hf_headers(),
                    timeout=timeout_sec,
                )
                ms = round((time.monotonic() - t0) * 1000.0, 1)
                if resp.status_code == 200:
                    return {
                        "ok": True,
                        "backend": "huggingface",
                        "mode": "hf_worker",
                        "in_hf_space": in_space,
                        "latency_ms": ms,
                        "error": "",
                    }
            except Exception as exc:
                return {
                    "ok": False,
                    "backend": "huggingface",
                    "mode": "hf_worker",
                    "in_hf_space": in_space,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "error": str(exc),
                }
        if self.hf_token:
            return {
                "ok": True,
                "backend": "huggingface",
                "mode": "hf_inference_api",
                "in_hf_space": in_space,
                "latency_ms": 0.0,
                "error": "",
            }
        return {
            "ok": False,
            "backend": "huggingface",
            "mode": "hf_space_host" if in_space else "unconfigured",
            "in_hf_space": in_space,
            "latency_ms": 0.0,
            "error": "HF_TOKEN / HF_WORKER_URL not set",
        }

    def select_active_backend(self, preferred: str = "auto", probe_network: bool = True) -> dict:
        """Select highest-priority healthy compute backend (`colab` -> `huggingface` -> `kaggle` -> `local_25d`)."""
        pref = (preferred or "auto").strip().lower()
        colab_status = (
            self.check_colab_health()
            if (probe_network and self.colab_url and pref in ("auto", "colab"))
            else {"ok": False, "error": "not probed"}
        )
        hf_status = (
            self.check_hf_health()
            if (probe_network and pref in ("auto", "huggingface"))
            else {"ok": bool(self.hf_token or self.hf_worker_url), "in_hf_space": bool(self.space_id), "error": ""}
        )

        if pref == "local_25d":
            chosen: ComputeBackend = "local_25d"
            reason = "Selected Local 2.5D studio renderer explicitly."
        elif pref == "colab":
            if colab_status.get("ok"):
                chosen, reason = "colab", f"Colab GPU healthy ({colab_status.get('gpu')})."
            elif hf_status.get("ok"):
                chosen, reason = "huggingface", f"Colab unavailable ({colab_status.get('error')}); using Hugging Face."
            else:
                chosen, reason = "local_25d", f"Colab unavailable ({colab_status.get('error')}); fell back to Local 2.5D."
        elif pref == "huggingface":
            if hf_status.get("ok"):
                chosen, reason = "huggingface", "Hugging Face worker/inference ready."
            elif colab_status.get("ok"):
                chosen, reason = "colab", "Hugging Face worker unavailable; routed to Colab GPU."
            else:
                chosen, reason = "local_25d", "Hugging Face worker unavailable; fell back to Local 2.5D."
        elif pref == "kaggle":
            chosen, reason = "kaggle", "Kaggle T4 x2 notebook workflow selected."
        else:
            if colab_status.get("ok"):
                chosen, reason = "colab", f"Auto-routed to Colab GPU ({colab_status.get('gpu')})."
            elif hf_status.get("ok"):
                chosen, reason = "huggingface", "Auto-routed to Hugging Face compute."
            else:
                chosen, reason = "local_25d", "Auto-routed to Local 2.5D fallback (no active GPU tunnel)."

        return {
            "backend": chosen,
            "reason": reason,
            "colab_healthy": bool(colab_status.get("ok")),
            "colab_detail": colab_status,
            "hf_available": bool(hf_status.get("ok")),
            "hf_detail": hf_status,
            "in_hf_space": bool(self.space_id),
        }

    def _try_colab_render(
        self,
        shot_payload: dict,
        out_mp4: Path,
        upscale_1080p: bool,
        timeout_sec: float,
    ) -> tuple[bool, str]:
        if not self.colab_url:
            return False, "COLAB_WORKER_URL not configured"
        req_body = {**shot_payload, "upscale_1080p": bool(upscale_1080p)}
        try:
            resp = requests.post(
                f"{self.colab_url}/render-shot",
                headers=self._colab_headers(),
                json=req_body,
                timeout=timeout_sec,
            )
            if resp.status_code != 200:
                return False, f"Colab worker returned HTTP {resp.status_code}"
            ct = (resp.headers.get("Content-Type") or "").lower()
            raw_bytes: bytes | None = None
            if "application/json" in ct:
                data = resp.json()
                b64 = data.get("video_base64") or ""
                vurl = data.get("video_url") or ""
                if b64:
                    raw_bytes = base64.b64decode(b64)
                elif vurl:
                    dl = requests.get(vurl, headers=self._colab_headers(), timeout=timeout_sec)
                    if dl.status_code == 200:
                        raw_bytes = dl.content
            else:
                raw_bytes = resp.content

            if not raw_bytes or len(raw_bytes) < 1000:
                return False, "Colab worker returned empty clip"

            raw_mp4 = out_mp4.with_suffix(".colab_raw.mp4")
            raw_mp4.write_bytes(raw_bytes)
            target_w, target_h = (1920, 1080) if upscale_1080p else (1280, 720)
            dur = max(0.5, float(shot_payload.get("duration_sec", 4.0)))
            enc = get_h264_encoder_args("high")
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(raw_mp4),
                    "-vf", f"scale={target_w}:{target_h}:flags=lanczos,unsharp=5:5:0.65:3:3:0.35,fps=24,format=yuv420p,setsar=1",
                    "-t", f"{dur:.3f}", "-r", "24", "-an", *enc, "-movflags", "+faststart", str(out_mp4),
                ],
                stdin=subprocess.DEVNULL,
                check=True,
            )
            raw_mp4.unlink(missing_ok=True)
            return out_mp4.exists() and out_mp4.stat().st_size > 1500, ""
        except requests.Timeout:
            return False, "Colab worker request timed out"
        except requests.ConnectionError as exc:
            return False, f"Colab worker disconnected: {exc}"
        except Exception as exc:
            return False, f"Colab worker error: {exc}"

    def _try_hf_render(
        self,
        shot_payload: dict,
        keyframe_path: Path,
        out_mp4: Path,
        upscale_1080p: bool,
        timeout_sec: float,
    ) -> tuple[bool, str]:
        if self.hf_worker_url:
            try:
                resp = requests.post(
                    f"{self.hf_worker_url}/render-shot",
                    headers=self._hf_headers(),
                    json={**shot_payload, "upscale_1080p": bool(upscale_1080p)},
                    timeout=timeout_sec,
                )
                if resp.status_code == 200 and len(resp.content) > 1500:
                    out_mp4.write_bytes(resp.content)
                    return True, ""
            except Exception as exc:
                return False, f"HF worker error: {exc}"

        if self.hf_token:
            try:
                api_url = f"https://router.huggingface.co/hf-inference/models/{self.hf_model}"
                resp = requests.post(
                    api_url,
                    headers=self._hf_headers(),
                    json={"inputs": str(shot_payload.get("visual_prompt", ""))[:900]},
                    timeout=min(timeout_sec, 40.0),
                )
                if resp.status_code == 200 and len(resp.content) > 2000:
                    keyframe_path.parent.mkdir(parents=True, exist_ok=True)
                    keyframe_path.write_bytes(resp.content)
                    render_25d_ken_burns_clip(
                        keyframe_path,
                        out_mp4,
                        duration_sec=float(shot_payload.get("duration_sec", 4.0)),
                        camera_move=shot_payload.get("camera_move"),
                        upscale_1080p=upscale_1080p,
                    )
                    return True, ""
                return False, f"HF inference HTTP {resp.status_code}"
            except Exception as exc:
                return False, f"HF inference error: {exc}"
        return False, "Hugging Face compute not configured"

    def dispatch_shot_render(
        self,
        shot_payload: dict,
        out_mp4: str | Path,
        keyframe_path: str | Path | None = None,
        preferred: str = "auto",
        upscale_1080p: bool = True,
        timeout_sec: float = 45.0,
    ) -> dict:
        """Dispatch a shot render to Colab -> Hugging Face -> Local 2.5D fallback with motion verification."""
        out_p = Path(out_mp4)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        kf_p = Path(keyframe_path) if keyframe_path else out_p.with_suffix(".jpg")
        dur = max(0.5, float(shot_payload.get("duration_sec", 4.0)))
        cam = shot_payload.get("camera_move")
        scene_id = int(shot_payload.get("scene_id", 1))
        pref = (preferred or "auto").strip().lower()

        fallback_reasons: list[str] = []
        backend_used: ComputeBackend = "local_25d"
        fallback_used = False

        if pref in ("auto", "colab") and self.colab_url:
            ok, err = self._try_colab_render(shot_payload, out_p, upscale_1080p, timeout_sec)
            if ok:
                backend_used = "colab"
                motion = compute_video_motion_score(out_p)
                return {
                    "ok": True,
                    "backend_used": backend_used,
                    "fallback_used": False,
                    "fallback_reason": "",
                    "output_path": str(out_p),
                    "motion": motion,
                }
            fallback_reasons.append(err)

        if pref in ("auto", "colab", "huggingface") and (self.hf_worker_url or self.hf_token):
            ok, err = self._try_hf_render(shot_payload, kf_p, out_p, upscale_1080p, timeout_sec)
            if ok:
                backend_used = "huggingface"
                fallback_used = bool(fallback_reasons)
                motion = compute_video_motion_score(out_p)
                return {
                    "ok": True,
                    "backend_used": backend_used,
                    "fallback_used": fallback_used,
                    "fallback_reason": "; ".join(fallback_reasons),
                    "output_path": str(out_p),
                    "motion": motion,
                }
            fallback_reasons.append(err)

        # Resilient local 2.5D fallback
        if not kf_p.exists() or kf_p.stat().st_size < 1500:
            generate_stylized_keyframe(
                str(shot_payload.get("visual_prompt", "Editorial 3D studio scene")),
                kf_p,
                size=(1920, 1080) if upscale_1080p else (1280, 720),
                seed_index=scene_id,
                subtitle_hint=str(shot_payload.get("chapter", "")),
            )
        render_25d_ken_burns_clip(
            kf_p,
            out_p,
            duration_sec=dur,
            resolution=(1920, 1080) if upscale_1080p else (1280, 720),
            fps=24,
            motion_index=scene_id,
            camera_move=cam,
            upscale_1080p=upscale_1080p,
        )
        motion = compute_video_motion_score(out_p)
        return {
            "ok": True,
            "backend_used": "local_25d",
            "fallback_used": bool(fallback_reasons) or (pref in ("colab", "huggingface")),
            "fallback_reason": "; ".join(fallback_reasons) or ("Direct local 2.5D render" if pref == "local_25d" else ""),
            "output_path": str(out_p),
            "motion": motion,
        }
