"""Resumable 30-Minute Video Engine & Multi-Platform Exporter (`projects/<id>/` -> `exports/<id>/`).

Key Scalability & Reliability Guarantees:
  1. Disk-Checkpointed Scene State (`projects/<project_id>/project_state.json`):
     Every rendered audio WAV and scene MP4 is cached under `projects/<id>/cache/`. If a 140-scene
     30-minute render stops at Scene 72, re-running skips 1..72 instantly and resumes at Scene 73.
  2. Staged FFmpeg Concat Demuxer Passes (chunks of <= 25 scenes, `-c copy`, zero 150-input filtergraphs).
  3. Complete Upload-Ready Multi-Platform Export Package (`exports/<project_id>/`):
     - `youtube_long_16x9.mp4` + `youtube_long_16x9.srt` + `chapters.txt`
     - `youtube_shorts/short_01_9x16.mp4` .. `short_0N_9x16.mp4`
     - `instagram_reels/reel_01_9x16.mp4` .. `reel_0N_9x16.mp4`
     - `thumbnails/yt_thumb_01.png` .. `03.png` (+ `_clean.png`) + `thumbnails/vertical_cover_01.png`
     - `publishing_pack.json`, `publishing_pack.md`, and `provenance.json`
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Callable

from audio.tts_pipeline import (
    build_srt_from_locked_scenes,
    master_project_audio,
    probe_media_duration,
    split_audio_into_n_breath_windows,
    synthesize_scene_audio,
)
from config import DEFAULT_MUSIC_BED, EXPORTS_DIR, PROJECTS_DIR, get_h264_encoder_args
from planning.content_planner import recalculate_blueprint_timing
from planning.schemas import ProjectBlueprint
from render.kaggle_bridge import write_json_atomic
from .captions_and_thumbs import (
    burn_vertical_captions_and_hook,
    render_thumbnail_pair,
    write_safe_zone_ass,
)
from .compute_router import ComputeRouter
from .motion_25d import compute_video_motion_score, render_25d_ken_burns_clip
from .providers import VideoRenderProvider, extract_last_frame

UPSCALE_1080P_VF = "scale=1920:1080:flags=lanczos,unsharp=5:5:0.65:3:3:0.35"


def build_1080p_scene_normalize_cmd(
    input_mp4: str | Path,
    output_mp4: str | Path,
    pts: float,
    duration_sec: float,
    fps: int = 24,
    fade_fx: str = "",
) -> list[str]:
    """Build 1080p Lanczos + unsharp mastering FFmpeg command for scene normalization."""
    enc = get_h264_encoder_args("high")
    vf = (
        f"setpts={pts:.5f}*PTS,"
        f"{UPSCALE_1080P_VF},"
        f"fps={fps}{fade_fx},format=yuv420p,setsar=1"
    )
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(input_mp4),
        "-vf", vf,
        "-t", f"{duration_sec:.3f}",
        "-r", str(fps),
        "-video_track_timescale", "24000",
        "-an", *enc,
        "-movflags", "+faststart",
        str(output_mp4),
    ]


def staged_concat_mp4s(mp4_paths: list[str | Path], output_mp4: str | Path, chunk_size: int = 25) -> str:
    """Concatenate any number of standardized MP4s (e.g. 150 scenes) in constant memory via staged concat demuxer."""
    out_p = Path(output_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if len(mp4_paths) == 1:
        shutil.copy2(str(mp4_paths[0]), str(out_p))
        return str(out_p)

    with tempfile.TemporaryDirectory() as tmp:
        cur_list = [Path(p).resolve() for p in mp4_paths]
        stage = 0
        while len(cur_list) > chunk_size:
            next_list: list[Path] = []
            for idx in range(0, len(cur_list), chunk_size):
                batch = cur_list[idx : idx + chunk_size]
                if len(batch) == 1:
                    next_list.append(batch[0])
                    continue
                list_txt = Path(tmp) / f"stage{stage}_{idx}.txt"
                stage_mp4 = Path(tmp) / f"stage{stage}_{idx}.mp4"
                list_txt.write_text(
                    "\n".join(f"file '{str(b).replace(chr(92), '/')}'" for b in batch),
                    encoding="utf-8",
                )
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(stage_mp4)],
                    check=True,
                )
                next_list.append(stage_mp4)
            cur_list = next_list
            stage += 1

        final_txt = Path(tmp) / "final_concat.txt"
        final_txt.write_text(
            "\n".join(f"file '{str(b).replace(chr(92), '/')}'" for b in cur_list),
            encoding="utf-8",
        )
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(final_txt), "-c", "copy", str(out_p)],
            check=True,
        )
    return str(out_p)


class ProjectRenderEngine:
    """End-to-end checkpointed audio, scene video, Shorts/Reels, and thumbnail builder."""

    def __init__(self, blueprint: ProjectBlueprint, projects_root: Path | None = None, exports_root: Path | None = None):
        self.bp = blueprint
        self.project_dir = (projects_root or PROJECTS_DIR) / blueprint.project_id
        self.export_dir = (exports_root or EXPORTS_DIR) / blueprint.project_id
        self.audio_cache = self.project_dir / "cache" / "audio"
        self.keyframe_cache = self.project_dir / "cache" / "keyframes"
        self.scene_cache = self.project_dir / "cache" / "scenes"
        self.state_file = self.project_dir / "project_state.json"

        for d in (self.audio_cache, self.keyframe_cache, self.scene_cache, self.export_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.state = self._load_or_init_state()

    def _load_or_init_state(self) -> dict:
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        st = {
            "project_id": self.bp.project_id,
            "updated_at": "",
            "scenes": {
                str(s.scene_id): {"audio": "pending", "video": "pending", "duration_sec": None, "error": None}
                for s in self.bp.scenes
            },
            "exports_complete": False,
        }
        self._save_state(st)
        return st

    def _save_state(self, st: dict | None = None) -> None:
        target = st or self.state
        target["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json_atomic(self.state_file, target)
        bp_tmp = self.project_dir / f"blueprint.{id(self)}.tmp"
        bp_tmp.write_text(self.bp.model_dump_json(indent=2), encoding="utf-8")
        bp_tmp.replace(self.project_dir / "blueprint.json")

    def regenerate_single_shot(
        self,
        scene_id: int,
        shot_id: str | None = None,
        camera_move: str | None = None,
        visual_prompt: str | None = None,
        compute_router: ComputeRouter | None = None,
        upscale_1080p: bool = True,
        preferred_backend: str = "auto",
    ) -> dict:
        """Regenerate a single scene or 3-5s micro-shot with motion validation & atomic checkpoint persistence."""
        target_sc = next((s for s in self.bp.scenes if s.scene_id == scene_id), None)
        if target_sc is None:
            raise ValueError(f"Scene {scene_id} not found in blueprint '{self.bp.project_id}'")

        target_sh = None
        if shot_id:
            target_sh = next((sh for sh in target_sc.sub_shots if sh.shot_id == shot_id), None)

        if camera_move:
            if target_sh is not None:
                target_sh.camera_move = camera_move
            else:
                target_sc.camera_move = camera_move
        if visual_prompt:
            if target_sh is not None:
                target_sh.visual_prompt = visual_prompt
            else:
                target_sc.visual_prompt = visual_prompt

        router = compute_router or ComputeRouter()
        kf_p = self.keyframe_cache / f"scene_{scene_id:03d}.jpg"
        if target_sh is not None:
            out_mp4 = self.scene_cache / f"{target_sh.shot_id}.mp4"
            payload = {
                "scene_id": scene_id,
                "shot_id": target_sh.shot_id,
                "chapter": target_sc.chapter,
                "camera_move": target_sh.camera_move,
                "visual_prompt": target_sh.visual_prompt,
                "duration_sec": target_sh.duration_sec,
            }
        else:
            out_mp4 = self.scene_cache / f"scene_{scene_id:03d}.mp4"
            payload = {
                "scene_id": scene_id,
                "chapter": target_sc.chapter,
                "camera_move": target_sc.camera_move,
                "visual_prompt": target_sc.visual_prompt,
                "duration_sec": float(target_sc.locked_audio_duration_sec or target_sc.estimated_duration_sec),
            }

        res = router.dispatch_shot_render(
            payload,
            out_mp4=out_mp4,
            keyframe_path=kf_p,
            preferred=preferred_backend,
            upscale_1080p=upscale_1080p,
        )
        motion = res.get("motion") or compute_video_motion_score(out_mp4)
        if target_sh is not None:
            target_sh.motion_score = motion["motion_score"]
            target_sh.motion_warning = bool(motion["is_static"])
            target_sh.status = "done"

        sid = str(scene_id)
        sc_state = self.state.setdefault("scenes", {}).setdefault(sid, {"audio": "pending", "video": "pending"})
        sc_state["video"] = "done"
        sc_state["last_motion_score"] = motion["motion_score"]
        sc_state["last_backend"] = res.get("backend_used", "local_25d")
        if target_sh is not None:
            sc_state.setdefault("regenerated_shots", {})[target_sh.shot_id] = {
                "camera_move": target_sh.camera_move,
                "motion_score": motion["motion_score"],
                "backend_used": res.get("backend_used", "local_25d"),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        self._save_state()
        return {
            "scene_id": scene_id,
            "shot_id": target_sh.shot_id if target_sh else f"scene_{scene_id:03d}",
            "output_path": str(out_mp4),
            "motion_score": motion["motion_score"],
            "is_static": motion["is_static"],
            "backend_used": res.get("backend_used", "local_25d"),
        }

    def import_kaggle_clips_zip(
        self,
        zip_path: str | Path,
        fps: int = 24,
        progress_cb: Callable[[float, str], None] | None = None,
        skip_existing: bool = True,
    ) -> int:
        """Import Hybrid or Full Kaggle `rendered_clips.zip` into the resumable scene & keyframe cache.

        - Hero scenes with `scene_XX_part*.mp4`: normalized to exact audio lock (stretching up to 1.18x; if
          narration is longer, seamlessly extends from the clip's last frame via 2.5D push-in so motion never slows down).
        - Non-hero scenes with `scene_XX.jpg` only: rendered locally via 2.5D Ken Burns + cinema light FX in seconds.
        - Per-scene atomic writes & checkpoints so any interrupted run resumes instantly from the exact remaining scene.
        """
        from PIL import Image

        hero_imported = 0
        parallax_imported = 0
        total_sc = max(1, len(self.bp.scenes))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            with zipfile.ZipFile(str(zip_path), "r") as zf:
                zf.extractall(tmp)

            # Save auto-generated series character anchor if present so Episode 2..N & Tab 2 show the real 3D face!
            auto_leads = list(tmp_p.rglob("char_ref_auto_lead.jpg"))
            if auto_leads:
                shutil.copy2(str(auto_leads[0]), str(self.project_dir / "cache" / "series_lead_portrait.jpg"))
                try:
                    from planning.character_bible import load_project_characters, save_project_characters, get_project_characters_dir

                    proj_cast = load_project_characters(self.bp.project_id, projects_root=self.projects_root)
                    if proj_cast and proj_cast[0].get("is_placeholder_portrait"):
                        lead_cid = proj_cast[0]["char_id"]
                        p_dst = get_project_characters_dir(self.bp.project_id, projects_root=self.projects_root) / "portraits" / f"{lead_cid}.jpg"
                        p_dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(str(auto_leads[0]), str(p_dst))
                        proj_cast[0]["portrait_file"] = f"portraits/{lead_cid}.jpg"
                        proj_cast[0]["is_placeholder_portrait"] = False
                        save_project_characters(self.bp.project_id, proj_cast, projects_root=self.projects_root)
                except Exception:
                    pass

            for idx, s in enumerate(self.bp.scenes, start=1):
                dur = max(0.5, float(s.locked_audio_duration_sec or s.estimated_duration_sec))
                dst = self.scene_cache / f"scene_{s.scene_id:03d}.mp4"
                kf_dst = self.keyframe_cache / f"scene_{s.scene_id:03d}.jpg"

                # 1. Copy FLUX/uploaded keyframe image from zip if present (`scene_01.jpg` / `scene_001.jpg` / `.png` / `.webp`)
                kf_Matches: list[Path] = []
                for ext in ("jpg", "jpeg", "png", "webp"):
                    kf_Matches.extend(sorted(tmp_p.rglob(f"scene_{s.scene_id:02d}.{ext}")))
                    kf_Matches.extend(sorted(tmp_p.rglob(f"scene_{s.scene_id:03d}.{ext}")))
                if kf_Matches and (not kf_dst.exists() or kf_dst.stat().st_size < 2000):
                    with Image.open(str(kf_Matches[0])) as zim:
                        zim.convert("RGB").resize((1920, 1080), Image.LANCZOS).save(str(kf_dst), format="JPEG", quality=93)

                # 2. Check for Wan 2.2 animated hero clip(s)
                parts = sorted(tmp_p.rglob(f"scene_{s.scene_id:02d}_part*.mp4"))
                if not parts:
                    parts = sorted(tmp_p.rglob(f"scene_{s.scene_id:02d}.mp4"))

                # Fast checkpoint skip if valid MP4 already rendered on disk
                if skip_existing and dst.exists() and dst.stat().st_size > 8000:
                    try:
                        if abs(probe_media_duration(dst) - dur) < 0.35:
                            self.state["scenes"].setdefault(str(s.scene_id), {})["video"] = "done"
                            if parts:
                                self.state["scenes"][str(s.scene_id)]["mode"] = "wan_hero"
                                hero_imported += 1
                            else:
                                self.state["scenes"][str(s.scene_id)]["mode"] = "flux_25d"
                                parallax_imported += 1
                            if progress_cb:
                                progress_cb(idx / total_sc, f"Scene {idx}/{total_sc}: cached ({s.chapter})")
                            continue
                    except Exception:
                        pass

                tmp_dst = tmp_p / f"out_scene_{s.scene_id:03d}.mp4"
                if parts:
                    if progress_cb:
                        progress_cb((idx - 0.5) / total_sc, f"Scene {idx}/{total_sc}: syncing Wan 2.2 hero animation ({s.chapter})...")
                    joined = tmp_p / f"joined_{s.scene_id:03d}.mp4"
                    staged_concat_mp4s(parts, joined)
                    raw_dur = max(0.1, probe_media_duration(joined))
                    max_stretch_dur = raw_dur * 1.18

                    if dur - max_stretch_dur < 0.65:
                        pts = dur / raw_dur
                        fade_fx = ""
                        if dur >= 1.2:
                            fo = max(0.0, dur - 0.16)
                            fade_fx = f",fade=t=in:st=0:d=0.16,fade=t=out:st={fo:.3f}:d=0.16"
                        subprocess.run(
                            build_1080p_scene_normalize_cmd(joined, tmp_dst, pts=pts, duration_sec=dur, fps=fps, fade_fx=fade_fx),
                            stdin=subprocess.DEVNULL,
                            check=True,
                        )
                    else:
                        # Play Wan clip smoothly at 1.18x, then seamlessly extend its last frame with 2.5D motion!
                        wan_dur = round(max_stretch_dur, 3)
                        rem_dur = round(dur - wan_dur, 3)
                        pts = wan_dur / raw_dur
                        wan_seg = tmp_p / f"wan_seg_{s.scene_id:03d}.mp4"
                        tail_seg = tmp_p / f"tail_seg_{s.scene_id:03d}.mp4"
                        last_jpg = tmp_p / f"last_{s.scene_id:03d}.jpg"
                        subprocess.run(
                            build_1080p_scene_normalize_cmd(
                                joined, wan_seg, pts=pts, duration_sec=wan_dur, fps=fps, fade_fx=",fade=t=in:st=0:d=0.16"
                            ),
                            stdin=subprocess.DEVNULL,
                            check=True,
                        )
                        extract_last_frame(wan_seg, last_jpg)
                        render_25d_ken_burns_clip(
                            last_jpg,
                            tail_seg,
                            duration_sec=rem_dur,
                            resolution=(1920, 1080),
                            fps=fps,
                            motion_index=0,
                            cinematic_fx=False,
                            edge_fade="out",
                        )
                        staged_concat_mp4s([wan_seg, tail_seg], tmp_dst)

                    shutil.move(str(tmp_dst), str(dst))
                    if not kf_dst.exists():
                        subprocess.run(
                            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(dst), "-frames:v", "1", "-update", "1", str(kf_dst)],
                            check=True,
                        )
                    self.state["scenes"].setdefault(str(s.scene_id), {})["video"] = "done"
                    self.state["scenes"][str(s.scene_id)]["mode"] = "wan_hero"
                    self._save_state()
                    hero_imported += 1

                elif kf_dst.exists() and kf_dst.stat().st_size > 2000:
                    if progress_cb:
                        progress_cb((idx - 0.5) / total_sc, f"Scene {idx}/{total_sc}: rendering FLUX 2.5D cinema FX ({s.chapter})...")
                    render_25d_ken_burns_clip(
                        kf_dst,
                        tmp_dst,
                        duration_sec=dur,
                        resolution=(1920, 1080),
                        fps=fps,
                        motion_index=s.scene_id,
                        cinematic_fx=True,
                        edge_fade=True,
                    )
                    shutil.move(str(tmp_dst), str(dst))
                    self.state["scenes"].setdefault(str(s.scene_id), {})["video"] = "done"
                    self.state["scenes"][str(s.scene_id)]["mode"] = "flux_25d"
                    self._save_state()
                    parallax_imported += 1

                if progress_cb:
                    progress_cb(idx / total_sc, f"Scene {idx}/{total_sc} ready ({s.chapter})")

        total_imported = hero_imported + parallax_imported
        self.last_import_summary = {
            "total": total_imported,
            "hero_clips": hero_imported,
            "keyframe_25d": parallax_imported,
        }
        self.state["last_kaggle_import"] = self.last_import_summary
        self._save_state()
        return total_imported

    def mark_failed_scenes_for_retry(self) -> int:
        reset = 0
        for sid, info in self.state.get("scenes", {}).items():
            if info.get("video") == "failed" or info.get("audio") == "failed":
                if info.get("audio") == "failed":
                    info["audio"] = "pending"
                if info.get("video") == "failed":
                    info["video"] = "pending"
                info["error"] = None
                reset += 1
        self._save_state()
        return reset

    def run_pipeline(
        self,
        provider_mode: str = "fast_25d",
        tts_provider: str = "edge_tts",
        voice_gender: str = "female",
        breath_pause_sec: float = 0.35,
        music_bed_path: str | Path | None = None,
        uploaded_narration_path: str | Path | None = None,
        export_shorts_reels: bool = True,
        export_thumbnails: bool = True,
        source_files_provenance: list[dict] | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
        stop_after_scene: int | None = None,
        upscale_1080p: bool = True,
    ) -> dict:
        """Execute Audio-First locking -> Resumable Scene Video Render -> Long-Form + Shorts + Reels + Thumbnails."""
        provider = VideoRenderProvider(mode=provider_mode)
        total_sc = len(self.bp.scenes)

        # Apply user-selected Cold-Open Hook variant to Scene 1 only for prompt-generated stories (never overwrite uploaded scripts)
        if uploaded_narration_path is None and self.bp.scenes and self.bp.scenes[0].source_ref == "user_prompt" and 0 <= self.bp.selected_hook_index < len(self.bp.cold_open_hooks):
            chosen_hook = self.bp.cold_open_hooks[self.bp.selected_hook_index]
            self.bp.scenes[0].narration = chosen_hook.cold_open_narration
            self.bp.scenes[0].visual_prompt = chosen_hook.visual_prompt

        breath_windows = (
            split_audio_into_n_breath_windows(uploaded_narration_path, total_sc)
            if (uploaded_narration_path and Path(uploaded_narration_path).exists())
            else None
        )

        # --- STAGE 1: Per-Scene Audio Synthesis (or Breath-Aligned Uploaded Audio Slicing) & Duration Lock ---
        scene_wavs: list[Path] = []
        for idx, sc in enumerate(self.bp.scenes, start=1):
            sid = str(sc.scene_id)
            s_state = self.state["scenes"].setdefault(sid, {"audio": "pending", "video": "pending"})
            wav_p = self.audio_cache / f"scene_{sc.scene_id:03d}.wav"

            if s_state.get("audio") == "done" and wav_p.exists() and wav_p.stat().st_size > 1000:
                locked_dur = probe_media_duration(wav_p)
            else:
                if progress_cb:
                    progress_cb((idx - 1) / (total_sc * 2.5), f"Audio [{idx}/{total_sc}]: Scene {sc.scene_id}")
                try:
                    clip_slice = (
                        (str(uploaded_narration_path), breath_windows[idx - 1][0], breath_windows[idx - 1][1])
                        if breath_windows is not None
                        else None
                    )
                    locked_dur = synthesize_scene_audio(
                        sc.narration,
                        wav_p,
                        language=self.bp.language,
                        tts_provider=tts_provider,
                        voice_gender=voice_gender,
                        breath_pause_sec=0.0 if clip_slice is not None else breath_pause_sec,
                        uploaded_clip_slice=clip_slice,
                    )
                    s_state["audio"] = "done"
                    s_state["duration_sec"] = locked_dur
                    s_state["error"] = None
                except Exception as exc:
                    s_state["audio"] = "failed"
                    s_state["error"] = str(exc)
                    self._save_state()
                    raise

            sc.locked_audio_duration_sec = locked_dur
            scene_wavs.append(wav_p)
            self._save_state()

        self.bp = recalculate_blueprint_timing(self.bp, breath_pause_sec=breath_pause_sec)
        self._save_state()

        # --- STAGE 2: Resumable Per-Scene Visual Rendering (Checkpointed) ---
        scene_mp4s: list[Path] = []
        for idx, sc in enumerate(self.bp.scenes, start=1):
            if stop_after_scene is not None and idx > stop_after_scene:
                self._save_state()
                return {"status": "paused", "completed_scenes": idx - 1, "total_scenes": total_sc}

            sid = str(sc.scene_id)
            s_state = self.state["scenes"][sid]
            kf_p = self.keyframe_cache / f"scene_{sc.scene_id:03d}.jpg"
            vid_p = self.scene_cache / f"scene_{sc.scene_id:03d}.mp4"
            dur = float(sc.locked_audio_duration_sec or sc.estimated_duration_sec)

            if s_state.get("video") == "done" and vid_p.exists() and vid_p.stat().st_size > 4000:
                scene_mp4s.append(vid_p)
                continue

            if progress_cb:
                progress_cb(0.40 + 0.42 * ((idx - 1) / total_sc), f"Video [{idx}/{total_sc}]: Scene {sc.scene_id} ({sc.visual_tier})")
            try:
                provider.ensure_keyframe(
                    sc.visual_prompt, kf_p, size=(1920, 1080), seed_index=sc.scene_id, subtitle_hint=sc.chapter
                )
                provider.render_scene_visual(
                    scene_id=sc.scene_id,
                    visual_tier=sc.visual_tier,
                    keyframe_path=kf_p,
                    motion_prompt=sc.motion_prompt,
                    target_duration_sec=dur,
                    output_mp4=vid_p,
                    resolution=(1920, 1080) if upscale_1080p else (1280, 720),
                    fps=24,
                    camera_move=getattr(sc, "camera_move", None),
                    upscale_1080p=upscale_1080p,
                )
                motion = compute_video_motion_score(vid_p)
                for sh in getattr(sc, "sub_shots", []) or []:
                    sh.motion_score = motion["motion_score"]
                    sh.motion_warning = bool(motion["is_static"])
                    sh.status = "done"
                s_state["video"] = "done"
                s_state["motion_score"] = motion["motion_score"]
                s_state["error"] = None
                self._save_state()
                scene_mp4s.append(vid_p)
            except Exception as exc:
                s_state["video"] = "failed"
                s_state["error"] = str(exc)
                self._save_state()
                raise

        # --- STAGE 3: Master Audio (`-14 LUFS` + Music Ducking) & Staged 1080p Long-Form Export ---
        if progress_cb:
            progress_cb(0.84, "Mastering -14 LUFS audio & assembling 1080p YouTube feature...")
        if music_bed_path == "NONE":
            chosen_music = None
        else:
            chosen_music = music_bed_path if music_bed_path else (DEFAULT_MUSIC_BED if DEFAULT_MUSIC_BED.exists() else None)
        master_m4a = self.project_dir / "cache" / "master_audio_14lufs.m4a"
        master_project_audio(scene_wavs, master_m4a, music_bed_path=chosen_music)

        silent_long = self.project_dir / "cache" / "silent_long_16x9.mp4"
        staged_concat_mp4s(scene_mp4s, silent_long, chunk_size=25)

        yt_long_mp4 = self.export_dir / "youtube_long_16x9.mp4"
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(silent_long), "-i", str(master_m4a),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "copy",
                "-shortest", "-movflags", "+faststart",
                str(yt_long_mp4),
            ],
            check=True,
        )
        yt_srt = build_srt_from_locked_scenes(self.bp.scenes, self.export_dir / "youtube_long_16x9.srt")
        chapters_txt = "\n".join(f"{c.timestamp_mmss} {c.title}" for c in self.bp.chapters)
        (self.export_dir / "chapters.txt").write_text(chapters_txt, encoding="utf-8")

        # --- STAGE 4: Automated YouTube Shorts & Instagram Reels (`1080x1920`, Safe-Zone ASS) ---
        shorts_paths: list[str] = []
        reels_paths: list[str] = []
        if export_shorts_reels:
            shorts_dir = self.export_dir / "youtube_shorts"
            reels_dir = self.export_dir / "instagram_reels"
            shorts_dir.mkdir(parents=True, exist_ok=True)
            reels_dir.mkdir(parents=True, exist_ok=True)

            for sh in self.bp.shorts_and_reels:
                if progress_cb:
                    progress_cb(0.90, f"Exporting vertical Short & Reel #{sh.clip_id}...")
                sh_wav = self.audio_cache / f"short_{sh.clip_id:02d}.wav"
                src_ids = sh.source_scene_ids or [1]
                src_scene_wavs = [self.audio_cache / f"scene_{sid:03d}.wav" for sid in src_ids]
                if uploaded_narration_path is not None and all(w.exists() and w.stat().st_size > 1000 for w in src_scene_wavs):
                    with tempfile.TemporaryDirectory() as tmp_aud:
                        cat_txt = Path(tmp_aud) / "short_aud.txt"
                        cat_txt.write_text(
                            "\n".join(f"file '{str(w.resolve()).replace(chr(92), '/')}'" for w in src_scene_wavs),
                            encoding="utf-8",
                        )
                        subprocess.run(
                            [
                                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                                "-f", "concat", "-safe", "0", "-i", str(cat_txt),
                                "-t", "55.0", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
                                str(sh_wav),
                            ],
                            check=True,
                        )
                    sh_dur = min(55.0, max(1.0, probe_media_duration(sh_wav)))
                else:
                    sh_dur = min(
                        58.0,
                        synthesize_scene_audio(
                            sh.vertical_narration,
                            sh_wav,
                            language=self.bp.language,
                            tts_provider=tts_provider,
                            voice_gender=voice_gender,
                            breath_pause_sec=0.25,
                        ),
                    )
                # Build vertical 9:16 visual track from real rendered scene animations when available!
                seg_dur = round(sh_dur / max(1, len(src_ids)), 3)
                v_segs: list[Path] = []
                enc_v = get_h264_encoder_args("high")
                for v_i, sc_ref_id in enumerate(src_ids, start=1):
                    vmp4 = self.scene_cache / f"short_{sh.clip_id:02d}_seg{v_i}.mp4"
                    rendered_16x9 = self.scene_cache / f"scene_{sc_ref_id:03d}.mp4"
                    if rendered_16x9.exists() and rendered_16x9.stat().st_size > 8000:
                        orig_d = max(0.2, probe_media_duration(rendered_16x9))
                        pts_v = seg_dur / orig_d
                        subprocess.run(
                            [
                                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                                "-i", str(rendered_16x9),
                                "-vf", f"setpts={pts_v:.5f}*PTS,crop=ih*9/16:ih:(iw-ow)/2:0,scale=1080:1920:flags=lanczos,unsharp=5:5:0.65:3:3:0.35,fps=24,format=yuv420p,setsar=1",
                                "-t", f"{seg_dur:.3f}", "-r", "24", "-video_track_timescale", "24000",
                                "-an", *enc_v, "-movflags", "+faststart", str(vmp4),
                            ],
                            stdin=subprocess.DEVNULL,
                            check=True,
                        )
                    else:
                        vp = (sh.vertical_visual_prompts or [self.bp.scenes[0].visual_prompt])[min(v_i - 1, len(sh.vertical_visual_prompts) - 1)]
                        vkf = self.keyframe_cache / f"short_{sh.clip_id:02d}_kf{v_i}.jpg"
                        provider.ensure_keyframe(vp, vkf, size=(1080, 1920), seed_index=100 + sh.clip_id * 10 + v_i)
                        provider.render_scene_visual(
                            scene_id=1000 + sh.clip_id * 10 + v_i,
                            visual_tier="parallax_25d",
                            keyframe_path=vkf,
                            motion_prompt=vp,
                            target_duration_sec=seg_dur,
                            output_mp4=vmp4,
                            resolution=(1080, 1920),
                            fps=24,
                        )
                    v_segs.append(vmp4)
                raw_vert = self.scene_cache / f"short_{sh.clip_id:02d}_raw_9x16.mp4"
                staged_concat_mp4s(v_segs, raw_vert)

                # Burn YouTube Shorts version
                ass_yt = self.project_dir / "cache" / f"short_{sh.clip_id:02d}_yt.ass"
                write_safe_zone_ass(
                    sh.vertical_narration, sh_dur, sh.hook_text_overlay, ass_yt,
                    platform="youtube_shorts", fallback_lang=self.bp.language,
                )
                sh_out = shorts_dir / f"short_{sh.clip_id:02d}_9x16.mp4"
                burn_vertical_captions_and_hook(raw_vert, sh_wav, ass_yt, sh_out, max_duration_sec=sh_dur)
                shorts_paths.append(str(sh_out))

                # Burn Instagram Reels version (asymmetric safe zone avoiding right icons & bottom drawer)
                ass_ig = self.project_dir / "cache" / f"reel_{sh.clip_id:02d}_ig.ass"
                write_safe_zone_ass(
                    sh.vertical_narration, sh_dur, sh.hook_text_overlay, ass_ig,
                    platform="instagram_reels", fallback_lang=self.bp.language,
                )
                ig_out = reels_dir / f"reel_{sh.clip_id:02d}_9x16.mp4"
                burn_vertical_captions_and_hook(raw_vert, sh_wav, ass_ig, ig_out, max_duration_sec=sh_dur)
                reels_paths.append(str(ig_out))

        # --- STAGE 5: Thumbnails (16:9 Clean + Titled + 9:16 Vertical Cover) ---
        thumb_paths: list[str] = []
        if export_thumbnails:
            if progress_cb:
                progress_cb(0.96, "Rendering 16:9 & 9:16 thumbnails...")
            th_dir = self.export_dir / "thumbnails"
            th_dir.mkdir(parents=True, exist_ok=True)
            for th in self.bp.youtube_thumbnails[:3]:
                tkf = self.keyframe_cache / f"yt_thumb_src_{th.concept_id:02d}.jpg"
                # Reuse Scene 1/climax keyframe if available or generate dedicated high-contrast frame
                fallback_kf = self.keyframe_cache / f"scene_{min(len(self.bp.scenes), th.concept_id):03d}.jpg"
                src_img = str(fallback_kf) if fallback_kf.exists() else provider.ensure_keyframe(
                    th.image_prompt, tkf, size=(1920, 1080), seed_index=500 + th.concept_id
                )
                titled_p = th_dir / f"yt_thumb_{th.concept_id:02d}.png"
                clean_p = th_dir / f"yt_thumb_{th.concept_id:02d}_clean.png"
                render_thumbnail_pair(
                    src_img, th.overlay_text, titled_p, clean_p,
                    size=(1920, 1080), accent_hex=th.accent_color_hex, fallback_lang=self.bp.language,
                )
                thumb_paths.append(str(titled_p))

            vc = self.bp.vertical_covers[0]
            vkf_cov = self.keyframe_cache / "vert_cover_src_01.jpg"
            kf_sc1 = self.keyframe_cache / "scene_001.jpg"
            if kf_sc1.exists() and kf_sc1.stat().st_size > 2000:
                from PIL import Image, ImageOps

                with Image.open(str(kf_sc1)) as sim:
                    ImageOps.fit(sim.convert("RGB"), (1080, 1920), method=Image.LANCZOS).save(str(vkf_cov), format="JPEG", quality=93)
                v_src = str(vkf_cov)
            else:
                v_src = provider.ensure_keyframe(vc.image_prompt, vkf_cov, size=(1080, 1920), seed_index=601)
            vc_out = th_dir / "vertical_cover_01.png"
            render_thumbnail_pair(
                v_src, vc.overlay_text, vc_out, th_dir / "vertical_cover_01_clean.png",
                size=(1080, 1920), accent_hex=vc.accent_color_hex, fallback_lang=self.bp.language,
            )
            thumb_paths.append(str(vc_out))

        # --- STAGE 6: Publishing Pack (`.json` + `.md`) & Copyright/Compliance `provenance.json` ---
        from planning.youtube_seo import generate_youtube_seo_package

        seo_pkg = generate_youtube_seo_package(
            self.bp,
            style_id=getattr(self.bp, "style_id", None) or getattr(self.bp, "visual_style", None),
        )
        merged_titles = seo_pkg["titles"] or self.bp.seo_title_variants
        merged_tags = seo_pkg["tags"] or self.bp.youtube_tags
        merged_desc = seo_pkg["description"] or f"{self.bp.youtube_description}\n\nChapters:\n{chapters_txt}"
        (self.export_dir / "chapters.txt").write_text(seo_pkg["chapters_text"] or chapters_txt, encoding="utf-8")

        pub_pack = {
            "project_id": self.bp.project_id,
            "language": self.bp.language,
            "primary_keyword": seo_pkg["primary_keyword"],
            "style_id": seo_pkg["style_id"],
            "seo_titles": merged_titles,
            "cold_open_hooks": [h.model_dump() for h in self.bp.cold_open_hooks],
            "youtube_description": merged_desc,
            "opening_125": seo_pkg["opening_125"],
            "chapters": seo_pkg["chapters"] or [c.model_dump() for c in self.bp.chapters],
            "chapters_text": seo_pkg["chapters_text"] or chapters_txt,
            "youtube_tags": merged_tags,
            "srt_text": seo_pkg["srt_text"],
            "shorts_and_reels_copy": [
                {
                    "clip_id": s.clip_id,
                    "youtube_shorts_title": s.youtube_shorts_title,
                    "youtube_shorts_description": s.youtube_shorts_description,
                    "instagram_reels_caption": s.instagram_reels_caption,
                    "instagram_hashtags": " ".join(s.instagram_hashtags),
                }
                for s in self.bp.shorts_and_reels
            ],
        }
        (self.export_dir / "publishing_pack.json").write_text(
            json.dumps(pub_pack, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md_lines = [
            f"# Publishing Pack — {self.bp.title}",
            "",
            "## SEO Title Variants",
            *[f"- {t}" for t in merged_titles],
            "",
            "## YouTube Description & Chapters",
            "```text",
            pub_pack["youtube_description"],
            "```",
            "",
            "## YouTube Tags",
            f"`{', '.join(merged_tags)}`",
            "",
            "## Shorts & Instagram Reels Copy",
        ]
        for scopy in pub_pack["shorts_and_reels_copy"]:
            md_lines += [
                f"### Clip #{scopy['clip_id']}",
                f"- **YouTube Shorts Title:** {scopy['youtube_shorts_title']}",
                f"- **Instagram Reels Caption:** {scopy['instagram_reels_caption']}",
                f"- **Instagram Hashtags:** `{scopy['instagram_hashtags']}`",
                "",
            ]
        (self.export_dir / "publishing_pack.md").write_text("\n".join(md_lines), encoding="utf-8")

        provenance = {
            "project_id": self.bp.project_id,
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_files": source_files_provenance or [],
            "provider_mode": provider_mode,
            "tts_provider": tts_provider,
            "language": self.bp.language,
            "scenes_count": total_sc,
            "final_duration_sec": probe_media_duration(yt_long_mp4),
            "audio_standard": "-14.0 LUFS / -1.5 dBTP / 48 kHz AAC",
        }
        (self.export_dir / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

        self.state["exports_complete"] = True
        self._save_state()
        if progress_cb:
            progress_cb(1.0, "Export package complete!")

        return {
            "status": "complete",
            "export_dir": str(self.export_dir),
            "youtube_long_mp4": str(yt_long_mp4),
            "youtube_srt": yt_srt,
            "shorts": shorts_paths,
            "reels": reels_paths,
            "thumbnails": thumb_paths,
            "duration_sec": provenance["final_duration_sec"],
        }


def cleanup_temp_workspace_files(
    projects_root: str | Path | None = None,
    exports_root: str | Path | None = None,
    max_age_hours: float = 24.0,
    include_patterns: tuple[str, ...] = ("*.tmp", "*.part", "*.tts_in.txt", "*.colab_raw.mp4", "temp_*", "_tmp_*"),
) -> dict:
    """Safely remove stale temporary files without deleting checkpoints (`project_state.json`, `blueprint.json`) or final exports."""
    removed: list[str] = []
    bytes_freed = 0
    cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
    roots = [
        Path(projects_root) if projects_root else PROJECTS_DIR,
        Path(exports_root) if exports_root else EXPORTS_DIR,
    ]
    for root in roots:
        if not root.exists():
            continue
        for pat in include_patterns:
            for cand in root.rglob(pat):
                if not cand.is_file():
                    continue
                try:
                    st = cand.stat()
                    if max_age_hours <= 0.0 or st.st_mtime <= cutoff:
                        sz = st.st_size
                        cand.unlink(missing_ok=True)
                        removed.append(str(cand))
                        bytes_freed += sz
                except Exception:
                    pass
    return {"removed_count": len(removed), "bytes_freed": bytes_freed, "removed_paths": removed[:50]}
