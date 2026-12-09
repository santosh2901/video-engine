"""Smooth 2.5D Ken Burns / Depth Parallax Renderer & Illustrated Keyframe Generator."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import detect_script_font, get_h264_encoder_args

SHARP_1080P_FILTER = "scale=1920:1080:flags=lanczos,unsharp=5:5:0.65:3:3:0.35"


def generate_stylized_keyframe(
    prompt: str,
    output_img: str | Path,
    size: tuple[int, int] = (1920, 1080),
    seed_index: int = 1,
    subtitle_hint: str = "",
) -> str:
    """Create a rich cinematic high-contrast stylized scene keyframe when running in fast local 2.5D
    or dry-run mode without external diffusion servers, ensuring clean framing for both 16:9 and 9:16.
    """
    out_p = Path(output_img)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    w, h = size

    palettes = [
        ((12, 20, 44), (36, 78, 128), (255, 184, 28)),
        ((26, 14, 38), (94, 38, 92), (255, 118, 54)),
        ((10, 30, 34), (24, 98, 92), (90, 240, 195)),
        ((34, 18, 14), (116, 52, 26), (255, 208, 90)),
    ]
    c_top, c_mid, c_glow = palettes[seed_index % len(palettes)]

    img = Image.new("RGB", (w, h), c_top)
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(c_top[0] * (1 - t) + c_mid[0] * t)
        g = int(c_top[1] * (1 - t) + c_mid[1] * t)
        b = int(c_top[2] * (1 - t) + c_mid[2] * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Volumetric golden/cyan atmospheric light orb + silhouette horizon layers
    orb = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(orb)
    cx = int(w * (0.64 if w >= h else 0.50))
    cy = int(h * 0.42)
    rad = int(min(w, h) * 0.34)
    odraw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(*c_glow, 95))
    orb = orb.filter(ImageFilter.GaussianBlur(radius=max(12, rad // 3)))
    img = Image.alpha_composite(img.convert("RGBA"), orb).convert("RGB")

    # Foreground cinematic silhouette ridge + subtle atmospheric stars/particles for horizontal parallax cues
    sdraw = ImageDraw.Draw(img)
    for px_i in range(28):
        px = int(((px_i * 173 + seed_index * 67) % 100) / 100.0 * w)
        py = int(((px_i * 97 + seed_index * 41) % 68) / 100.0 * h)
        r_dot = 2 + (px_i % 3)
        sdraw.ellipse([px - r_dot, py - r_dot, px + r_dot, py + r_dot], fill=(245, 232, 200))
    ridge_pts = [(0, h)]
    for step in range(0, w + 64, 64):
        elev = int(h * 0.78 + math.sin(step * 0.006 + seed_index) * (h * 0.045))
        ridge_pts.append((step, elev))
    ridge_pts.append((w, h))
    sdraw.polygon(ridge_pts, fill=(8, 10, 18))

    if subtitle_hint:
        _, font_path = detect_script_font(subtitle_hint)
        try:
            font = ImageFont.truetype(font_path, max(18, w // 48))
            sdraw.text((int(w * 0.06), int(h * 0.88)), subtitle_hint[:55], fill=(225, 232, 245), font=font)
        except Exception:
            pass

    img.save(str(out_p), quality=92)
    return str(out_p)


CAMERA_MOVE_INDEX: dict[str, int] = {
    "push_in": 0,
    "pull_out": 1,
    "pan_right": 2,
    "pan_left": 3,
    "tilt_up": 4,
    "tracking": 2,
    "over_shoulder": 0,
    "reaction_cut": 1,
}


def build_25d_ffmpeg_cmd(
    image_path: str | Path,
    output_mp4: str | Path,
    duration_sec: float,
    resolution: tuple[int, int] = (1920, 1080),
    fps: int = 24,
    motion_index: int = 0,
    cinematic_fx: bool = True,
    edge_fade: bool | str = True,
    camera_move: str | None = None,
) -> list[str]:
    """Build the 2x-oversampled Lanczos + unsharp 2.5D Ken Burns FFmpeg command."""
    out_p = Path(output_mp4)
    w, h = resolution
    dur = max(0.25, float(duration_sec))
    total_frames = max(6, int(round(dur * fps)))

    # Oversample 2x (3840x2160 for 1080p) with Lanczos before zoompan so camera zooms never pixelate faces
    up_w = (int(w * 2) // 2) * 2
    up_h = (int(h * 2) // 2) * 2
    resolved_idx = CAMERA_MOVE_INDEX.get((camera_move or "").strip().lower(), motion_index)
    mode = resolved_idx % 5
    if mode == 0:
        z_expr = f"min(1.0+0.12*on/{total_frames},1.12)"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih*0.44-(ih/zoom*0.44)"
    elif mode == 1:
        z_expr = f"max(1.13-0.13*on/{total_frames},1.0)"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif mode == 2:
        z_expr = "1.10"
        x_expr = f"(iw-iw/zoom)*(on/{total_frames})"
        y_expr = "ih*0.48-(ih/zoom*0.48)"
    elif mode == 3:
        z_expr = f"min(1.06+0.07*on/{total_frames},1.13)"
        x_expr = f"(iw-iw/zoom)*(1-on/{total_frames})"
        y_expr = "ih*0.46-(ih/zoom*0.46)"
    else:
        z_expr = f"min(1.08+0.05*on/{total_frames},1.13)"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = f"(ih-ih/zoom)*(0.75-0.45*on/{total_frames})"

    sharp_filter = SHARP_1080P_FILTER if (w == 1920 and h == 1080) else f"scale={w}:{h}:flags=lanczos,unsharp=5:5:0.65:3:3:0.35"
    fx_chain: list[str] = [sharp_filter]
    if cinematic_fx:
        fx_chain.append("eq=contrast=1.03:saturation=1.05")
        fx_chain.append("vignette=PI/6.5")
    if edge_fade and dur >= 0.6:
        fade_d = min(0.16, round(dur * 0.2, 2))
        fo_st = max(0.0, dur - fade_d)
        if edge_fade == "in":
            fx_chain.append(f"fade=t=in:st=0:d={fade_d:.2f}")
        elif edge_fade == "out":
            fx_chain.append(f"fade=t=out:st={fo_st:.3f}:d={fade_d:.2f}")
        else:
            fx_chain.append(f"fade=t=in:st=0:d={fade_d:.2f},fade=t=out:st={fo_st:.3f}:d={fade_d:.2f}")

    fx_suffix = "," + ",".join(fx_chain)
    vf = (
        f"scale={up_w}:{up_h}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={w}x{h}:fps={fps}"
        f"{fx_suffix},format=yuv420p,setsar=1"
    )
    enc_args = get_h264_encoder_args(quality="high")
    return [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(image_path),
        "-vf", vf,
        "-t", f"{dur:.3f}",
        "-r", str(fps),
        "-video_track_timescale", "24000",
        "-an", *enc_args,
        "-movflags", "+faststart",
        str(out_p),
    ]


def _prepare_subpixel_canvas(image_path: str | Path, resolution: tuple[int, int], margin_factor: float = 1.28):
    """Load and Lanczos-prescale source image to >= margin_factor * resolution for sub-pixel warp headroom."""
    import cv2

    src = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if src is None:
        raise FileNotFoundError(f"Cannot read image for sub-pixel motion: {image_path}")
    src_h, src_w = src.shape[:2]
    w, h = int(resolution[0]), int(resolution[1])
    base_scale = max(w / max(1, src_w), h / max(1, src_h)) * margin_factor
    cw = max(w + 16, int(round(src_w * base_scale)))
    ch = max(h + 16, int(round(src_h * base_scale)))
    if cw != src_w or ch != src_h:
        interp = cv2.INTER_LANCZOS4 if cw > src_w else cv2.INTER_AREA
        canvas = cv2.resize(src, (cw, ch), interpolation=interp)
    else:
        canvas = src
    return canvas


def _build_vignette_mask(width: int, height: int):
    """Precompute soft radial vignette multiplier in float32 [~0.88..1.0]."""
    import numpy as np

    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    dist2 = np.clip((xv * xv + yv * yv) * 0.5, 0.0, 1.0)
    mask = 1.0 - 0.12 * (dist2 ** 1.35)
    return mask[:, :, None]


def _compute_motion_pose(
    u: float,
    mode: int,
    out_w: int,
    out_h: int,
    canvas_w: int,
    canvas_h: int,
    seamless_loop: bool,
) -> tuple[float, float, float]:
    """Compute continuous float64 (scale, center_x, center_y) in canvas pixels for progress u in [0, 1]."""
    # Smooth glide curve: seamless orbit returns identically to start at u=1; linear+cosine blend avoids harsh stops
    if seamless_loop:
        eased = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
    else:
        cos_ease = 0.5 * (1.0 - math.cos(math.pi * u))
        eased = 0.65 * u + 0.35 * cos_ease

    # Maximum safe travel from canvas center without touching border
    fit_scale = max(out_w / canvas_w, out_h / canvas_h)
    max_zoom_in = 1.065
    base_zoom = 1.03

    if mode == 0:  # push_in
        zoom = 1.0 + (max_zoom_in - 1.0) * eased
        cx = canvas_w * 0.5
        cy = canvas_h * (0.49 - 0.015 * eased)
    elif mode == 1:  # pull_out
        zoom = max_zoom_in - (max_zoom_in - 1.0) * eased
        cx = canvas_w * 0.5
        cy = canvas_h * 0.5
    elif mode == 2:  # pan_right
        zoom = base_zoom
        vis_w = (out_w / (fit_scale * zoom))
        travel_x = max(0.0, (canvas_w - vis_w) * 0.30)
        cx = canvas_w * 0.5 - travel_x * 0.5 + travel_x * eased
        cy = canvas_h * 0.49
    elif mode == 3:  # pan_left
        zoom = base_zoom + 0.015 * eased
        vis_w = (out_w / (fit_scale * zoom))
        travel_x = max(0.0, (canvas_w - vis_w) * 0.30)
        cx = canvas_w * 0.5 + travel_x * 0.5 - travel_x * eased
        cy = canvas_h * 0.49
    else:  # tilt_up
        zoom = base_zoom + 0.015 * eased
        vis_h = (out_h / (fit_scale * zoom))
        travel_y = max(0.0, (canvas_h - vis_h) * 0.30)
        cx = canvas_w * 0.5
        cy = canvas_h * 0.5 + travel_y * 0.5 - travel_y * eased

    scale = fit_scale * zoom
    return scale, cx, cy


def _render_subpixel_frame(
    canvas,
    out_w: int,
    out_h: int,
    scale: float,
    cx: float,
    cy: float,
    vignette_mask=None,
    cinematic_fx: bool = True,
):
    """Warp a single frame with float64 sub-pixel precision via INTER_CUBIC."""
    import cv2
    import numpy as np

    mat = np.array(
        [
            [scale, 0.0, out_w * 0.5 - cx * scale],
            [0.0, scale, out_h * 0.5 - cy * scale],
        ],
        dtype=np.float64,
    )
    frame = cv2.warpAffine(
        canvas,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if cinematic_fx:
        f32 = frame.astype(np.float32)
        f32 = (f32 - 127.5) * 1.04 + 127.5
        if vignette_mask is not None:
            f32 *= vignette_mask
        frame = np.clip(f32, 0.0, 255.0).astype(np.uint8)
    return frame


def _open_raw_ffmpeg_writer(
    output_mp4: str | Path,
    resolution: tuple[int, int],
    fps: int,
    quality: str = "high",
    crf: int | None = None,
    preset: str | None = None,
) -> subprocess.Popen:
    out_p = Path(output_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    w, h = int(resolution[0]), int(resolution[1])
    if crf is not None:
        enc_args = [
            "-c:v", "libx264",
            "-preset", preset or "medium",
            "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p",
            "-g", str(int(fps)),
        ]
    else:
        enc_args = get_h264_encoder_args(quality=quality)
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(int(fps)),
        "-i", "-",
        "-an", *enc_args,
        "-movflags", "+faststart",
        str(out_p),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def render_smooth_subpixel_clip(
    image_path: str | Path,
    output_mp4: str | Path,
    duration_sec: float,
    resolution: tuple[int, int] = (1920, 1080),
    fps: int = 24,
    motion_index: int = 0,
    cinematic_fx: bool = True,
    edge_fade: bool | str = True,
    camera_move: str | None = None,
    seamless_loop: bool = False,
    crf: int | None = None,
    preset: str | None = None,
) -> str:
    """Render butter-smooth sub-pixel floating-point camera motion with zero zoompan integer jitter."""
    import numpy as np

    w, h = int(resolution[0]), int(resolution[1])
    dur = max(0.25, float(duration_sec))
    total_frames = max(6, int(round(dur * fps)))
    resolved_idx = CAMERA_MOVE_INDEX.get((camera_move or "").strip().lower(), motion_index)
    mode = resolved_idx % 5

    canvas = _prepare_subpixel_canvas(image_path, (w, h))
    ch, cw = canvas.shape[:2]
    vignette_mask = _build_vignette_mask(w, h) if cinematic_fx else None

    fade_frames = int(round(min(0.16, dur * 0.2) * fps)) if (edge_fade and dur >= 0.6) else 0
    fade_in_on = edge_fade in (True, "in") and fade_frames > 0
    fade_out_on = edge_fade in (True, "out") and fade_frames > 0

    proc = _open_raw_ffmpeg_writer(output_mp4, (w, h), fps, quality="high", crf=crf, preset=preset)
    try:
        denom = float(total_frames if seamless_loop else max(1, total_frames - 1))
        for i in range(total_frames):
            u = i / denom
            scale, cx, cy = _compute_motion_pose(u, mode, w, h, cw, ch, seamless_loop=seamless_loop)
            frame = _render_subpixel_frame(canvas, w, h, scale, cx, cy, vignette_mask, cinematic_fx=cinematic_fx)

            gain = 1.0
            if fade_in_on and i < fade_frames:
                gain = min(gain, (i + 0.5) / fade_frames)
            if fade_out_on and i >= total_frames - fade_frames:
                gain = min(gain, (total_frames - i - 0.5) / fade_frames)
            if gain < 0.999:
                frame = np.clip(frame.astype(np.float32) * max(0.0, gain), 0, 255).astype(np.uint8)

            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())

        assert proc.stdin is not None
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, "ffmpeg", stderr=stderr_out)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return str(output_mp4)


def render_seamless_bg_reel(
    image_paths: list[str | Path],
    output_mp4: str | Path,
    clip_duration_sec: float = 4.0,
    crossfade_sec: float = 1.0,
    resolution: tuple[int, int] = (1280, 720),
    fps: int = 60,
    crf: int = 22,
    preset: str = "medium",
) -> str:
    """Render a seamless 60fps looping multi-scene cinema reel with smooth cosine cross-dissolves."""
    import numpy as np

    if not image_paths:
        raise ValueError("image_paths must not be empty")
    w, h = int(resolution[0]), int(resolution[1])
    xf_frames = max(1, min(int(round(crossfade_sec * fps)), int(round(clip_duration_sec * fps)) // 2))
    clip_frames = max(xf_frames * 2 + 2, int(round(clip_duration_sec * fps)))
    stride = clip_frames - xf_frames
    n_clips = len(image_paths)
    total_out_frames = n_clips * stride

    canvases = [_prepare_subpixel_canvas(p, (w, h)) for p in image_paths]
    vignette_mask = _build_vignette_mask(w, h)
    modes = [0, 2, 1, 4, 3]

    proc = _open_raw_ffmpeg_writer(output_mp4, (w, h), fps, crf=crf, preset=preset)
    try:
        for out_idx in range(total_out_frames):
            clip_idx = out_idx // stride
            local_f = out_idx % stride
            cur_canvas = canvases[clip_idx]
            cur_h, cur_w = cur_canvas.shape[:2]
            cur_mode = modes[clip_idx % len(modes)]
            cur_frame_idx = (xf_frames + local_f) if n_clips > 1 else local_f
            u_cur = cur_frame_idx / max(1, clip_frames - 1)
            sc, cx, cy = _compute_motion_pose(u_cur, cur_mode, w, h, cur_w, cur_h, seamless_loop=False)
            frame_cur = _render_subpixel_frame(cur_canvas, w, h, sc, cx, cy, vignette_mask, cinematic_fx=True)

            # Blend cleanly into next clip (wrapping last clip seamlessly back into clip 0)
            xf_start = stride - xf_frames
            if local_f >= xf_start and n_clips > 1:
                next_idx = (clip_idx + 1) % n_clips
                next_local = local_f - xf_start
                next_canvas = canvases[next_idx]
                nh, nw = next_canvas.shape[:2]
                next_mode = modes[next_idx % len(modes)]
                u_next = next_local / max(1, clip_frames - 1)
                nsc, ncx, ncy = _compute_motion_pose(u_next, next_mode, w, h, nw, nh, seamless_loop=False)
                frame_next = _render_subpixel_frame(next_canvas, w, h, nsc, ncx, ncy, vignette_mask, cinematic_fx=True)

                alpha = (next_local + 0.5) / xf_frames
                alpha = 0.5 * (1.0 - math.cos(math.pi * alpha))
                blended = frame_cur.astype(np.float32) * (1.0 - alpha) + frame_next.astype(np.float32) * alpha
                out_frame = np.clip(blended, 0.0, 255.0).astype(np.uint8)
            else:
                out_frame = frame_cur

            assert proc.stdin is not None
            proc.stdin.write(out_frame.tobytes())

        assert proc.stdin is not None
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, "ffmpeg", stderr=stderr_out)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return str(output_mp4)


def render_25d_ken_burns_clip(
    image_path: str | Path,
    output_mp4: str | Path,
    duration_sec: float,
    resolution: tuple[int, int] = (1920, 1080),
    fps: int = 24,
    motion_index: int = 0,
    cinematic_fx: bool = True,
    edge_fade: bool | str = True,
    camera_move: str | None = None,
    upscale_1080p: bool = True,
) -> str:
    """Render jitter-free 2.5D Ken Burns / parallax motion with cinema light FX for exact `duration_sec`."""
    out_p = Path(output_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    target_res = resolution if (upscale_1080p or resolution != (1920, 1080)) else (1280, 720)
    try:
        return render_smooth_subpixel_clip(
            image_path=image_path,
            output_mp4=out_p,
            duration_sec=duration_sec,
            resolution=target_res,
            fps=fps,
            motion_index=motion_index,
            cinematic_fx=cinematic_fx,
            edge_fade=edge_fade,
            camera_move=camera_move,
        )
    except ImportError:
        cmd = build_25d_ffmpeg_cmd(
            image_path=image_path,
            output_mp4=out_p,
            duration_sec=duration_sec,
            resolution=target_res,
            fps=fps,
            motion_index=motion_index,
            cinematic_fx=cinematic_fx,
            edge_fade=edge_fade,
            camera_move=camera_move,
        )
        subprocess.run(cmd, stdin=subprocess.DEVNULL, check=True)
        return str(out_p)


def compute_video_motion_score(
    video_path: str | Path,
    sample_frames: int = 8,
    static_threshold: float = 0.25,
) -> dict:
    """Measure frame-to-frame pixel change across evenly spaced frames (`0..255` mean abs diff)
    to automatically flag static or frozen shots before assembly.
    """
    import numpy as np

    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video file not found for motion scoring: {vp}")

    w, h = 160, 90
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(vp),
        "-vf", f"scale={w}:{h},fps=4",
        "-frames:v", str(max(2, int(sample_frames))),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    frame_bytes = w * h * 3
    raw = res.stdout
    n_frames = len(raw) // frame_bytes
    if n_frames < 2:
        return {"motion_score": 0.0, "max_frame_diff": 0.0, "is_static": True, "threshold": static_threshold, "frames_sampled": n_frames}

    arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, h, w, 3).astype(np.float32)
    diffs = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2, 3))
    score = round(float(np.mean(diffs)), 4)
    max_diff = round(float(np.max(diffs)), 4)
    return {
        "motion_score": score,
        "max_frame_diff": max_diff,
        "is_static": score < static_threshold,
        "threshold": static_threshold,
        "frames_sampled": n_frames,
    }
