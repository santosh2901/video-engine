"""Local Per-Scene Synced Cloud-Clips Assembler (Hybrid FLUX + Wan 2.2 14B -> 1080p Movie).

Supports both Full-Motion and Hybrid `rendered_clips.zip` archives:
  - Hero scenes (`scene_XX_part*.mp4`): joins parts and stretches smoothly up to 1.18x; if the spoken
    window is longer, seamlessly extends the last frame via 2.5D Ken Burns push-in so motion never turns slow-mo.
  - Non-hero scenes (`scene_XX.jpg` only): renders smooth 24fps 2.5D camera motion + cinema light FX locally.
  - Supports instant `-c copy` micro-fade assembly (`xfade_sec=0.0`) or crossfade dissolve (`xfade_sec > 0`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from render.motion_25d import render_25d_ken_burns_clip
from render.providers import extract_last_frame

SCENE_RE = re.compile(r"scene_(\d+)(?:_part(\d+))?\.mp4$", re.IGNORECASE)
SCENE_IMG_RE = re.compile(r"scene_(\d+)\.(?:jpg|jpeg|png|webp)$", re.IGNORECASE)


def probe_duration(path: str) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True, check=True,
    )
    return float(res.stdout.strip())


def _load_storyboard(extract_dir: str | None, storyboard_path: str | None) -> dict[int, dict]:
    candidates = [
        storyboard_path,
        os.path.join(extract_dir, "storyboard.json") if extract_dir else None,
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kaggle_cloud_studio", "storyboard.json"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            return {int(item["scene"]): item for item in data if "scene" in item}
    return {}


def collect_scene_groups(
    clips_zip: str | None, clips_dir: str | None, tmp_dir: str
) -> tuple[dict[int, list[str]], dict[int, str], str | None]:
    extract_dir = None
    if clips_zip:
        if not os.path.exists(clips_zip):
            raise FileNotFoundError(f"ZIP file not found: {clips_zip}")
        extract_dir = os.path.join(tmp_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(clips_zip, "r") as zf:
            zf.extractall(extract_dir)
        clips_dir = extract_dir

    if not clips_dir or not os.path.isdir(clips_dir):
        raise ValueError("Provide a valid --clips-zip or --clips-dir containing .mp4 or .jpg files.")

    groups: dict[int, list[tuple[int, str]]] = {}
    images: dict[int, str] = {}
    fallback_idx = 1000
    for root, _, files in os.walk(clips_dir):
        for fn in sorted(files):
            full = os.path.join(root, fn)
            low = fn.lower()
            if low.endswith(".mp4"):
                m = SCENE_RE.search(fn)
                if m:
                    sc_id = int(m.group(1))
                    part_id = int(m.group(2) or 1)
                    groups.setdefault(sc_id, []).append((part_id, full))
                else:
                    fallback_idx += 1
                    groups[fallback_idx] = [(1, full)]
            else:
                mi = SCENE_IMG_RE.search(fn)
                if mi:
                    images.setdefault(int(mi.group(1)), full)

    if not groups and not images:
        raise RuntimeError(f"No .mp4 clips or scene_XX.jpg images found in {clips_dir}")

    ordered: dict[int, list[str]] = {}
    for sc_id in sorted(groups.keys()):
        parts = [p for _, p in sorted(groups[sc_id], key=lambda x: x[0])]
        ordered[sc_id] = parts
    return ordered, images, extract_dir


def _concat_scene_parts(parts: list[str], out_mp4: str, tmp_dir: str) -> str:
    if len(parts) == 1:
        return parts[0]
    lst = os.path.join(tmp_dir, f"concat_{os.path.basename(out_mp4)}.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p in parts:
            safe_p = p.replace("\\", "/")
            f.write(f"file '{safe_p}'\n")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out_mp4],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_mp4


def _xfade_batch(clips: list[str], durs: list[float], xfade_sec: float, out_mp4: str) -> float:
    if len(clips) == 1:
        if clips[0] != out_mp4:
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-i", clips[0], "-c", "copy", out_mp4], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return durs[0]
    inputs: list[str] = []
    for c in clips:
        inputs += ["-i", c]
    fc: list[str] = []
    cur = "[0:v]"
    offset = durs[0] - xfade_sec
    for i in range(1, len(clips)):
        nxt = f"[v{i}]"
        fc.append(f"{cur}[{i}:v]xfade=transition=fade:duration={xfade_sec:.3f}:offset={max(0.0, offset):.3f}{nxt}")
        cur = nxt
        offset += durs[i] - xfade_sec
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", *inputs,
            "-filter_complex", ";".join(fc),
            "-map", cur,
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            out_mp4,
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return probe_duration(out_mp4)


def assemble_cloud_clips(
    output_mp4: str,
    audio_path: str,
    clips_zip: str | None = None,
    clips_dir: str | None = None,
    storyboard_path: str | None = None,
    xfade_sec: float = 0.35,
    fps: int = 24,
) -> dict:
    t0 = time.time()
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio track not found: {audio_path}")
    audio_dur = probe_duration(audio_path)

    with tempfile.TemporaryDirectory() as tmp:
        scene_groups, scene_images, extract_dir = collect_scene_groups(clips_zip, clips_dir, tmp)
        sb_map = _load_storyboard(extract_dir, storyboard_path)
        scene_ids = sorted(set(scene_groups.keys()) | set(scene_images.keys()))
        n_scenes = len(scene_ids)
        total_clips = sum(len(v) for v in scene_groups.values())

        has_exact_times = all(
            (sc_id in sb_map and "t_start" in sb_map[sc_id] and "t_end" in sb_map[sc_id])
            for sc_id in scene_ids
        )

        # Concatenate parts inside each hero scene (None for image-only scenes)
        raw_scene_mp4s: list[str | None] = []
        raw_scene_durs: list[float] = []
        for sc_id in scene_ids:
            if sc_id in scene_groups:
                joined = _concat_scene_parts(scene_groups[sc_id], os.path.join(tmp, f"raw_sc_{sc_id:02d}.mp4"), tmp)
                raw_scene_mp4s.append(joined)
                raw_scene_durs.append(probe_duration(joined))
            else:
                raw_scene_mp4s.append(None)
                est_d = (
                    max(1.0, float(sb_map[sc_id]["t_end"]) - float(sb_map[sc_id]["t_start"]))
                    if sc_id in sb_map and "t_end" in sb_map[sc_id]
                    else max(2.0, audio_dur / max(1, n_scenes))
                )
                raw_scene_durs.append(est_d)

        eff_xf = round(min(max(0.0, xfade_sec), min(raw_scene_durs) * 0.25), 3) if (n_scenes > 1 and xfade_sec > 0) else 0.0

        # Determine exact target duration per scene & matching audio slice
        aud_ss = 0.0
        if has_exact_times:
            slots = [max(1.0, float(sb_map[sc_id]["t_end"]) - float(sb_map[sc_id]["t_start"])) for sc_id in scene_ids]
            # Check if scenes are contiguous (e.g. full movie 1..26 or contiguous range)
            is_contiguous = all(
                abs(float(sb_map[scene_ids[i]]["t_start"]) - float(sb_map[scene_ids[i - 1]]["t_end"])) < 0.25
                for i in range(1, n_scenes)
            )
            if is_contiguous:
                aud_ss = float(sb_map[scene_ids[0]]["t_start"])
                final_dur = min(max(1.0, audio_dur - aud_ss), sum(slots))
            else:
                final_dur = min(audio_dur, sum(slots))
            # Compensate for xfade overlaps so EVERY scene boundary hits exact t_end_k!
            target_scene_durs = []
            for idx, sl in enumerate(slots):
                if n_scenes == 1:
                    target_scene_durs.append(sl)
                elif idx in (0, n_scenes - 1):
                    target_scene_durs.append(sl + 0.5 * eff_xf)
                else:
                    target_scene_durs.append(sl + eff_xf)
        else:
            total_raw = sum(raw_scene_durs) - eff_xf * max(0, n_scenes - 1)
            if total_raw < audio_dur * 0.55:
                scale = 1.0
                final_dur = max(1.0, total_raw)
            else:
                scale = max(0.80, min(1.25, audio_dur / max(total_raw, 0.5)))
                final_dur = audio_dur
            target_scene_durs = [rd * scale for rd in raw_scene_durs]

        print(
            f"Assembling {n_scenes} scene(s) ({total_clips} clip parts) | audio_offset={aud_ss:.2f}s | "
            f"target_dur={final_dur:.2f}s | exact_sync={has_exact_times}",
            flush=True,
        )

        # Normalize each scene to exact target_scene_durs[idx] @ 1920x1080 24fps
        norm_clips: list[str] = []
        norm_durs: list[float] = []
        use_micro_fade = (eff_xf == 0.0)
        for idx, (sc_id, src_mp4, rd, td) in enumerate(zip(scene_ids, raw_scene_mp4s, raw_scene_durs, target_scene_durs)):
            np_out = os.path.join(tmp, f"norm_{idx:03d}_sc{sc_id:02d}.mp4")
            if src_mp4 is None:
                render_25d_ken_burns_clip(
                    scene_images[sc_id],
                    np_out,
                    duration_sec=td,
                    resolution=(1920, 1080),
                    fps=fps,
                    motion_index=sc_id,
                    cinematic_fx=True,
                    edge_fade=use_micro_fade,
                )
            elif td - rd * 1.18 >= 0.65:
                wan_dur = round(rd * 1.18, 3)
                rem_dur = round(td - wan_dur, 3)
                pts = wan_dur / max(rd, 0.1)
                wan_seg = os.path.join(tmp, f"wan_seg_{sc_id:02d}.mp4")
                tail_seg = os.path.join(tmp, f"tail_seg_{sc_id:02d}.mp4")
                last_jpg = os.path.join(tmp, f"last_{sc_id:02d}.jpg")
                fi = ",fade=t=in:st=0:d=0.16" if use_micro_fade else ""
                vf = (
                    f"setpts={pts:.5f}*PTS,"
                    f"scale=1920:1080:flags=lanczos,unsharp=5:5:0.65:3:3:0.35,fps={fps}{fi},format=yuv420p,setsar=1"
                )
                subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-y", "-i", src_mp4, "-vf", vf,
                        "-t", f"{wan_dur:.3f}", "-r", str(fps), "-video_track_timescale", "24000",
                        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        wan_seg,
                    ],
                    stdin=subprocess.DEVNULL,
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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
                    edge_fade="out" if use_micro_fade else False,
                )
                _concat_scene_parts([wan_seg, tail_seg], np_out, tmp)
            else:
                pts = td / max(rd, 0.1)
                f_str = f",fade=t=in:st=0:d=0.16,fade=t=out:st={max(0.0, td - 0.16):.3f}:d=0.16" if (use_micro_fade and td >= 1.2) else ""
                vf = (
                    f"setpts={pts:.5f}*PTS,"
                    f"scale=1920:1080:flags=lanczos,unsharp=5:5:0.65:3:3:0.35,fps={fps}{f_str},format=yuv420p,setsar=1"
                )
                subprocess.run(
                    [
                        "ffmpeg", "-nostdin", "-y", "-i", src_mp4, "-vf", vf,
                        "-t", f"{td:.3f}", "-r", str(fps), "-video_track_timescale", "24000",
                        "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        np_out,
                    ],
                    stdin=subprocess.DEVNULL,
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            norm_clips.append(np_out)
            norm_durs.append(probe_duration(np_out))

        vid_merged = os.path.join(tmp, "merged_raw.mp4")
        if eff_xf <= 0.0:
            _concat_scene_parts(norm_clips, vid_merged, tmp)
            merged_dur = probe_duration(vid_merged)
        else:
            # Dissolve in safe batches of <= 9 scenes so FFmpeg RAM stays tiny even for 26+ scenes!
            BATCH = 9
            cur_clips = norm_clips
            cur_durs = norm_durs
            rd_idx = 0
            while len(cur_clips) > BATCH:
                next_clips: list[str] = []
                next_durs: list[float] = []
                for b_start in range(0, len(cur_clips), BATCH):
                    chunk_c = cur_clips[b_start : b_start + BATCH]
                    chunk_d = cur_durs[b_start : b_start + BATCH]
                    b_out = os.path.join(tmp, f"batch_r{rd_idx}_{b_start:02d}.mp4")
                    bd = _xfade_batch(chunk_c, chunk_d, eff_xf, b_out)
                    next_clips.append(b_out)
                    next_durs.append(bd)
                cur_clips, cur_durs = next_clips, next_durs
                rd_idx += 1
            merged_dur = _xfade_batch(cur_clips, cur_durs, eff_xf, vid_merged)

        # Apply cinema fade-in / fade-out and mux with exact audio window
        os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)
        fo_st = max(0.0, min(merged_dur, final_dur) - 1.8)
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y",
                "-i", vid_merged,
                "-ss", f"{aud_ss:.3f}", "-i", audio_path,
                "-vf", f"fade=t=in:st=0:d=0.8,fade=t=out:st={fo_st:.2f}:d=1.8",
                "-af", f"afade=t=in:st=0:d=0.4,afade=t=out:st={fo_st:.2f}:d=1.8",
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
                "-t", f"{final_dur:.3f}",
                "-movflags", "+faststart",
                output_mp4,
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    out_dur = probe_duration(output_mp4)
    print(f"DONE in {time.time()-t0:.1f}s -> {output_mp4} ({out_dur:.2f}s, {n_scenes} scenes, {total_clips} clips)", flush=True)
    return {"output": output_mp4, "scenes_count": n_scenes, "clips_count": total_clips, "duration": out_dur}


def main():
    ap = argparse.ArgumentParser(description="Assemble Kaggle Wan 2.2 clips with exact per-scene Telugu audio sync")
    ap.add_argument("--clips-zip", help="Path to rendered_clips.zip downloaded from Kaggle/Colab")
    ap.add_argument("--clips-dir", help="Or path to folder of .mp4 clips")
    ap.add_argument("--storyboard", help="Optional path to storyboard.json")
    ap.add_argument("--audio", required=True, help="Refined narration/music audio track (.m4a/.wav/.mp3)")
    ap.add_argument("--output", required=True, help="Final 1080p MP4 path")
    ap.add_argument("--xfade", type=float, default=0.0, help="Crossfade dissolve seconds (0.0 = fast micro-fade concat)")
    args = ap.parse_args()
    assemble_cloud_clips(
        args.output, args.audio, clips_zip=args.clips_zip, clips_dir=args.clips_dir,
        storyboard_path=args.storyboard, xfade_sec=args.xfade,
    )


if __name__ == "__main__":
    main()
