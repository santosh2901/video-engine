r"""Safe-Zone Word-Highlighted 9:16 ASS Captions, 3s Hook Cards, and Multilingual Pillow Thumbnails.

Platform Safe Zones (`1080x1920` Vertical):
  - `youtube_shorts`: Centered horizontally (`MarginL=80, MarginR=80`), `MarginV=420` above bottom title bar,
    plus a bold 0:00–0:03 upper-center Hook Title Card (`\pos(540,340)`).
  - `instagram_reels`: Asymmetric safe zone (`MarginL=90, MarginR=220, MarginV=480`) strictly avoiding
    Instagram's right-side Like/Comment/Share icon column (`x > 880`) and bottom caption overlay (`y > 1440`).

Unicode Script Safety:
  Automatically selects `Nirmala UI` (Telugu/Hindi/Tamil/Indic), `Microsoft YaHei` / `Yu Gothic` / `Malgun Gothic`
  (CJK), or `Segoe UI` / `Tahoma` (Latin/Cyrillic/Arabic) so captions and thumbnails NEVER render `□□□` boxes.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from config import detect_script_font, get_h264_encoder_args


def _fmt_ass_time(sec: float) -> str:
    cs_total = max(0, int(round(sec * 100)))
    h, rem = divmod(cs_total, 360_000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    return (text or "").replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def write_safe_zone_ass(
    narration: str,
    total_duration_sec: float,
    hook_text_overlay: str,
    output_ass: str | Path,
    platform: Literal["youtube_shorts", "instagram_reels"] = "youtube_shorts",
    fallback_lang: str = "en",
) -> dict:
    """Generate dynamic word-highlighted `.ass` subtitles + 0:00-0:03 hook card inside platform safe zones."""
    out_p = Path(output_ass)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    font_family, _ = detect_script_font(f"{hook_text_overlay} {narration}", fallback_lang=fallback_lang)

    if platform == "instagram_reels":
        # Asymmetric left-shifted alignment avoiding right-side icons (220px right margin, 480px bottom margin)
        margin_l, margin_r, margin_v = 90, 220, 480
        hook_pos_x, hook_pos_y = 485, 360
    else:
        margin_l, margin_r, margin_v = 80, 80, 420
        hook_pos_x, hook_pos_y = 540, 340

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font_family},60,&H00FFFFFF,&H0000D4FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4.5,2.0,2,{margin_l},{margin_r},{margin_v},1
Style: HookCard,{font_family},68,&H0000D4FF,&H00FFFFFF,&H00000000,&HB4000000,-1,0,0,0,100,100,0,0,3,16.0,0.0,8,90,{margin_r},300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []

    # 3-second punchy visual hook banner (0.00s -> 3.00s)
    clean_hook = _escape_ass(hook_text_overlay)
    if clean_hook:
        hook_end = min(3.0, max(1.5, total_duration_sec * 0.4))
        events.append(
            f"Dialogue: 2,0:00:00.00,{_fmt_ass_time(hook_end)},HookCard,,0,0,0,,"
            f"{{\\pos({hook_pos_x},{hook_pos_y})\\fad(120,200)}}{clean_hook}"
        )

    # Dynamic 3-4 word phrase chunks with active-word yellow highlight (`&H0000D4FF&` in BGR ASS)
    words = [w for w in _escape_ass(narration).split() if w]
    if words:
        chunk_size = 3
        phrases = [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]
        total_words = len(words)
        usable_dur = max(1.0, total_duration_sec - 0.15)
        word_cursor = 0
        for phr in phrases:
            for active_idx in range(len(phr)):
                t0 = (word_cursor / total_words) * usable_dur
                t1 = ((word_cursor + 1) / total_words) * usable_dur
                styled_words = []
                for j, w_tok in enumerate(phr):
                    if j == active_idx:
                        styled_words.append(f"{{\\c&H0000D4FF&\\fscx108\\fscy108}}{w_tok}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}")
                    else:
                        styled_words.append(w_tok)
                events.append(
                    f"Dialogue: 1,{_fmt_ass_time(t0)},{_fmt_ass_time(t1)},Caption,,{margin_l},{margin_r},{margin_v},,"
                    + " ".join(styled_words)
                )
                word_cursor += 1

    out_p.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
    return {
        "ass_path": str(out_p),
        "platform": platform,
        "margins": {"left": margin_l, "right": margin_r, "bottom": margin_v},
        "font_family": font_family,
    }


def burn_vertical_captions_and_hook(
    input_vertical_mp4: str | Path,
    audio_path: str | Path,
    ass_path: str | Path,
    output_mp4: str | Path,
    max_duration_sec: float = 58.0,
) -> str:
    """Burn `.ass` captions + 3s hook card into `1080x1920` MP4 using relative `cwd` (Windows path-safe)."""
    out_p = Path(output_mp4).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    enc_args = get_h264_encoder_args("high")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        local_ass = tmp_dir / "burn.ass"
        shutil.copy2(str(ass_path), str(local_ass))

        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(Path(input_vertical_mp4).resolve()),
                "-i", str(Path(audio_path).resolve()),
                "-vf", "ass=burn.ass,format=yuv420p",
                "-map", "0:v:0", "-map", "1:a:0",
                *enc_args,
                "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
                "-t", f"{min(59.5, float(max_duration_sec)):.3f}",
                "-shortest",
                "-movflags", "+faststart",
                str(out_p),
            ],
            cwd=str(tmp_dir),
            check=True,
        )
    return str(out_p)


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = (hex_str or "#FFB800").lstrip("#")
    if len(h) == 6:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (255, 184, 0)


def render_thumbnail_pair(
    base_image_path: str | Path,
    overlay_text: str,
    output_titled_png: str | Path,
    output_clean_png: str | Path | None = None,
    size: tuple[int, int] = (1920, 1080),
    accent_hex: str = "#FFB800",
    fallback_lang: str = "en",
) -> dict:
    """Export BOTH clean no-text thumbnail AND high-contrast Pillow bold-typography thumbnail."""
    titled_p = Path(output_titled_png)
    titled_p.parent.mkdir(parents=True, exist_ok=True)
    w, h = size

    src = Image.open(str(base_image_path)).convert("RGB")
    # Center-crop cleanly to target aspect ratio (16:9 or 9:16)
    target_ratio = w / h
    src_ratio = src.width / max(1, src.height)
    if src_ratio > target_ratio:
        new_w = int(src.height * target_ratio)
        left = (src.width - new_w) // 2
        src = src.crop((left, 0, left + new_w, src.height))
    else:
        new_h = int(src.width / target_ratio)
        top = (src.height - new_h) // 2
        src = src.crop((0, top, src.width, top + new_h))
    clean_img = ImageEnhance.Contrast(src.resize((w, h), Image.LANCZOS)).enhance(1.12)

    if output_clean_png:
        clean_p = Path(output_clean_png)
        clean_p.parent.mkdir(parents=True, exist_ok=True)
        clean_img.save(str(clean_p), format="PNG")

    # Apply subtle readability gradient on text zone (left 58% for 16:9, upper 42% for 9:16)
    canvas = clean_img.convert("RGBA")
    grad = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad)
    if w >= h:
        limit_x = int(w * 0.62)
        for x in range(limit_x):
            alpha = int(175 * (1.0 - (x / limit_x)) ** 1.35)
            gdraw.line([(x, 0), (x, h)], fill=(6, 10, 20, alpha))
    else:
        limit_y = int(h * 0.45)
        for y in range(limit_y):
            alpha = int(180 * (1.0 - (y / limit_y)) ** 1.3)
            gdraw.line([(0, y), (w, y)], fill=(6, 10, 20, alpha))
    canvas = Image.alpha_composite(canvas, grad)

    draw = ImageDraw.Draw(canvas)
    font_family, font_path = detect_script_font(overlay_text, fallback_lang=fallback_lang)
    font_px = max(56, int(h * 0.115) if w >= h else int(w * 0.105))
    raw_txt = (overlay_text or "").strip()
    is_ascii = all(ord(ch) < 128 for ch in raw_txt)
    disp_txt = raw_txt.upper() if is_ascii else raw_txt
    wrapped_lines = textwrap.wrap(disp_txt, width=12 if w >= h else 14)[:3]
    accent_rgb = _hex_to_rgb(accent_hex)
    x0 = int(w * 0.065) if w >= h else int(w * 0.09)
    y0 = int(h * 0.18) if w >= h else int(h * 0.13)

    # Accent vertical bar on 16:9 thumbnails
    if w >= h and wrapped_lines:
        bar_h = int(len(wrapped_lines) * font_px * 1.25)
        draw.rounded_rectangle([x0 - 26, y0 + 6, x0 - 10, y0 + bar_h], radius=6, fill=(*accent_rgb, 255))

    if is_ascii or not wrapped_lines:
        try:
            font = ImageFont.truetype(font_path, font_px)
        except Exception:
            font = ImageFont.load_default()
        y_cur = y0
        for idx, ln in enumerate(wrapped_lines):
            fill_col = (*accent_rgb, 255) if idx == len(wrapped_lines) - 1 else (255, 255, 255, 255)
            draw.text((x0 + 6, y_cur + 7), ln, font=font, fill=(0, 0, 0, 210))
            draw.text(
                (x0, y_cur),
                ln,
                font=font,
                fill=fill_col,
                stroke_width=max(4, font_px // 15),
                stroke_fill=(8, 8, 12, 255),
            )
            y_cur += int(font_px * 1.20)
        canvas.convert("RGB").save(str(titled_p), format="PNG")
    else:
        # Complex Unicode scripts (Telugu/Hindi/Tamil/Arabic/etc.): use libass HarfBuzz OpenType shaping!
        r_c, g_c, b_c = accent_rgb
        ass_accent = f"&H00{b_c:02X}{g_c:02X}{r_c:02X}"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bg_png = tmp_dir / "bg.png"
            ass_f = tmp_dir / "thumb.ass"
            canvas.convert("RGB").save(str(bg_png), format="PNG")

            ass_lines = [
                "[Script Info]",
                "ScriptType: v4.00+",
                f"PlayResX: {w}",
                f"PlayResY: {h}",
                "WrapStyle: 2",
                "ScaledBorderAndShadow: yes",
                "",
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                f"Style: ThumbWhite,{font_family},{int(font_px * 1.18)},&H00FFFFFF,&H00FFFFFF,&H000C0808,&HC8000000,-1,0,0,0,100,100,0,0,1,{max(5, font_px // 14)},5,7,0,0,0,1",
                f"Style: ThumbAccent,{font_family},{int(font_px * 1.18)},{ass_accent},{ass_accent},&H000C0808,&HC8000000,-1,0,0,0,100,100,0,0,1,{max(5, font_px // 14)},5,7,0,0,0,1",
                "",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            ]
            y_cur = y0
            for idx, ln in enumerate(wrapped_lines):
                st_name = "ThumbAccent" if idx == len(wrapped_lines) - 1 else "ThumbWhite"
                ass_lines.append(
                    f"Dialogue: 1,0:00:00.00,0:00:05.00,{st_name},,0,0,0,,{{\\pos({x0},{y_cur})}}{_escape_ass(ln)}"
                )
                y_cur += int(font_px * 1.28)
            ass_f.write_text("\n".join(ass_lines) + "\n", encoding="utf-8-sig")

            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", "bg.png",
                    "-vf", "ass=thumb.ass",
                    "-frames:v", "1",
                    str(titled_p.resolve()),
                ],
                cwd=str(tmp_dir),
                check=True,
            )
    return {"titled": str(titled_p), "clean": str(output_clean_png) if output_clean_png else None}
