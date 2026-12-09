"""Keyframe-First Gate Manager: Generate, inspect, approve/reject, or regenerate stills BEFORE animating video."""
from __future__ import annotations

import json
import time
from pathlib import Path

from config import PROJECTS_DIR
from planning.visual_director import apply_style_director, resolve_style_id
from render.compute_router import ComputeRouter
from render.kaggle_bridge import write_json_atomic
from render.motion_25d import compute_video_motion_score, generate_stylized_keyframe, render_25d_ken_burns_clip


class KeyframeApprovalRequiredError(RuntimeError):
    """Raised when animating a shot whose keyframe has not yet been approved under the Keyframe-First gate."""


class KeyframeGateManager:
    """Disk-checkpointed Keyframe-First workflow per shot (`projects/<pid>/keyframe_gate.json`)."""

    def __init__(self, project_id: str, projects_root: Path | None = None):
        self.project_id = project_id
        self.projects_root = Path(projects_root) if projects_root else PROJECTS_DIR
        self.project_dir = self.projects_root / project_id
        self.keyframes_dir = self.project_dir / "cache" / "keyframes"
        self.scenes_dir = self.project_dir / "cache" / "scenes"
        self.gate_file = self.project_dir / "keyframe_gate.json"
        self.keyframes_dir.mkdir(parents=True, exist_ok=True)
        self.scenes_dir.mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()

    def _load_state(self) -> dict:
        if self.gate_file.exists():
            try:
                data = json.loads(self.gate_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("shots"), dict):
                    return data
            except Exception:
                pass
        return {"project_id": self.project_id, "updated_at": "", "shots": {}}

    def _save_state(self) -> None:
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json_atomic(self.gate_file, self.state)

    def get_shot_state(self, shot_id: str) -> dict:
        return dict(self.state.get("shots", {}).get(shot_id, {"shot_id": shot_id, "status": "pending", "revision": 0}))

    def generate_keyframe(
        self,
        shot_id: str,
        visual_prompt: str,
        style_id: str = "pixar_3d",
        scene_id: int = 1,
        seed_offset: int = 0,
        character_locks: list[str] | None = None,
        prop_locks: list[str] | None = None,
        size: tuple[int, int] = (1280, 720),
    ) -> dict:
        """Generate or regenerate a styled still keyframe and place it in `'generated'` state awaiting approval."""
        prev = self.state["shots"].get(shot_id, {})
        rev = int(prev.get("revision", 0)) + 1
        sid = resolve_style_id(style_id)
        directed = apply_style_director(
            visual_prompt,
            style_id=sid,
            character_locks=character_locks,
            prop_locks=prop_locks,
        )
        kf_path = self.keyframes_dir / f"{shot_id}.jpg"
        generate_stylized_keyframe(
            prompt=directed["prompt"],
            output_img=kf_path,
            size=size,
            seed_index=scene_id + rev + int(seed_offset),
            subtitle_hint=f"{directed['label']} · {shot_id} r{rev}",
        )
        entry = {
            "shot_id": shot_id,
            "scene_id": int(scene_id),
            "style_id": sid,
            "status": "generated",
            "revision": rev,
            "keyframe_path": str(kf_path),
            "directed_prompt": directed["prompt"],
            "negative_prompt": directed["negative_prompt"],
            "reject_reason": "",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self.state["shots"][shot_id] = entry
        self._save_state()
        return dict(entry)

    def approve_keyframe(self, shot_id: str) -> dict:
        entry = self.state["shots"].get(shot_id)
        if not entry or not entry.get("keyframe_path") or not Path(entry["keyframe_path"]).exists():
            raise FileNotFoundError(f"Cannot approve '{shot_id}': generate a still keyframe first.")
        entry["status"] = "approved"
        entry["reject_reason"] = ""
        entry["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._save_state()
        return dict(entry)

    def reject_keyframe(self, shot_id: str, reason: str = "Adjust composition or character traits") -> dict:
        entry = self.state["shots"].setdefault(shot_id, {"shot_id": shot_id, "revision": 0})
        entry["status"] = "rejected"
        entry["reject_reason"] = reason.strip()
        entry["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._save_state()
        return dict(entry)

    def approve_all_generated(self) -> int:
        count = 0
        for shot_id, entry in self.state.get("shots", {}).items():
            kp = entry.get("keyframe_path") or ""
            if entry.get("status") == "generated" and kp and Path(kp).exists():
                entry["status"] = "approved"
                entry["reject_reason"] = ""
                count += 1
        if count:
            self._save_state()
        return count

    def can_animate_shot(self, shot_id: str, require_approval: bool = True) -> dict:
        entry = self.state["shots"].get(shot_id)
        if not entry:
            return {
                "allowed": not require_approval,
                "status": "pending",
                "reason": "No keyframe generated yet." if require_approval else "Gate bypassed.",
                "keyframe_path": None,
            }
        status = entry.get("status", "pending")
        kp = entry.get("keyframe_path")
        has_file = bool(kp and Path(kp).exists())
        if require_approval and (status != "approved" or not has_file):
            return {
                "allowed": False,
                "status": status,
                "reason": f"Keyframe '{shot_id}' status is '{status}'; approve keyframe before animating.",
                "keyframe_path": kp if has_file else None,
            }
        return {"allowed": True, "status": status, "reason": "Keyframe approved.", "keyframe_path": kp if has_file else None}

    def animate_shot(
        self,
        shot_id: str,
        duration_sec: float,
        camera_move: str = "push_in",
        scene_id: int = 1,
        output_mp4: str | Path | None = None,
        require_approval: bool = True,
        upscale_1080p: bool = True,
        compute_router: ComputeRouter | None = None,
    ) -> dict:
        """Animate an approved keyframe into dynamic video (never bypasses approval when `require_approval=True`)."""
        gate = self.can_animate_shot(shot_id, require_approval=require_approval)
        if not gate["allowed"]:
            raise KeyframeApprovalRequiredError(gate["reason"])

        entry = self.state["shots"][shot_id]
        kf_path = Path(entry["keyframe_path"])
        out_p = Path(output_mp4) if output_mp4 else (self.scenes_dir / f"{shot_id}.mp4")
        dur = max(0.5, float(duration_sec))

        if compute_router is not None:
            res = compute_router.dispatch_shot_render(
                {
                    "scene_id": int(scene_id),
                    "shot_id": shot_id,
                    "camera_move": camera_move,
                    "visual_prompt": entry.get("directed_prompt", shot_id),
                    "duration_sec": dur,
                },
                out_mp4=out_p,
                keyframe_path=kf_path,
                upscale_1080p=upscale_1080p,
            )
            motion = res.get("motion") or compute_video_motion_score(out_p)
            backend_used = res.get("backend_used", "local_25d")
        else:
            render_25d_ken_burns_clip(
                kf_path,
                out_p,
                duration_sec=dur,
                resolution=(1920, 1080) if upscale_1080p else (1280, 720),
                fps=24,
                motion_index=int(scene_id),
                camera_move=camera_move,
                upscale_1080p=upscale_1080p,
            )
            motion = compute_video_motion_score(out_p)
            backend_used = "local_25d"

        entry["video_path"] = str(out_p)
        entry["motion_score"] = motion["motion_score"]
        entry["motion_warning"] = motion["is_static"]
        self._save_state()
        return {
            "shot_id": shot_id,
            "keyframe_path": str(kf_path),
            "video_path": str(out_p),
            "backend_used": backend_used,
            "motion_score": motion["motion_score"],
            "is_static": motion["is_static"],
            "duration_sec": dur,
        }
