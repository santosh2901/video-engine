"""Automatic YouTube SEO Packager (Titles, Keyword-125 Description, >=10s Chapters, SRT Captions & 8-15 Tags)."""
from __future__ import annotations

import re
from pathlib import Path

from audio.translation_subtitles import generate_locked_subtitles_srt
from planning.visual_director import VISUAL_STYLE_DIRECTORS, resolve_style_id

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
    "about", "what", "when", "where", "how", "why", "story", "video", "animated",
    "episode", "short", "film", "before", "after", "across", "their", "your",
}


def extract_primary_keyword(title: str, narration: str = "") -> str:
    """Derive a crisp 2-3 word primary YouTube search keyword phrase positioned early in titles & description."""
    raw = re.sub(r"[^A-Za-z0-9\s\-]", " ", (title or "").strip())
    tokens = [w for w in raw.split() if len(w) >= 3 and w.lower() not in _STOP_WORDS]
    if tokens:
        return " ".join(tokens[:3])
    narr_tokens = [w for w in re.sub(r"[^A-Za-z0-9\s\-]", " ", narration).split() if len(w) >= 4 and w.lower() not in _STOP_WORDS]
    return " ".join(narr_tokens[:2]) or "Animated Story"


def _fmt_youtube_ts(sec: float) -> str:
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def build_youtube_chapters(scenes: list, min_chapter_sec: float = 10.0) -> list[dict]:
    """Build YouTube-compliant chapters starting at `00:00` where chapters span >= `min_chapter_sec` when total >= 20s."""
    if not scenes:
        return [{"timestamp_mmss": "00:00", "start_sec": 0.0, "end_sec": 0.0, "duration_sec": 0.0, "title": "Opening"}]

    durs = [max(0.5, float(getattr(sc, "locked_audio_duration_sec", None) or getattr(sc, "estimated_duration_sec", 4.0))) for sc in scenes]
    total_dur = sum(durs)
    eff_min = float(min_chapter_sec) if total_dur >= 20.0 else min(float(min_chapter_sec), max(1.0, total_dur / 2.0))

    raw_groups: list[dict] = []
    cur_start = 0.0
    cur_dur = 0.0
    cur_title = ""
    cursor = 0.0

    for idx, (sc, d) in enumerate(zip(scenes, durs)):
        stage = (getattr(sc, "beat_stage", "") or "").strip()
        chap = (getattr(sc, "chapter", "") or "").strip()
        label = chap if (chap and chap.lower() not in ("act 1", "main story")) else (stage or f"Part {idx + 1}")
        if not cur_title:
            cur_start = cursor
            cur_title = label
        cur_dur += d
        cursor += d
        is_last = idx == len(scenes) - 1
        if cur_dur >= eff_min or is_last:
            raw_groups.append({
                "start_sec": round(cur_start, 2),
                "end_sec": round(cursor, 2),
                "duration_sec": round(cur_dur, 2),
                "title": cur_title[:60],
            })
            cur_dur = 0.0
            cur_title = ""

    # If the trailing group is < eff_min and there is a previous group, merge backward so every chapter obeys >=10s!
    if len(raw_groups) >= 2 and raw_groups[-1]["duration_sec"] < eff_min:
        tail = raw_groups.pop()
        raw_groups[-1]["end_sec"] = tail["end_sec"]
        raw_groups[-1]["duration_sec"] = round(raw_groups[-1]["duration_sec"] + tail["duration_sec"], 2)

    out: list[dict] = []
    for i, grp in enumerate(raw_groups):
        st = 0.0 if i == 0 else grp["start_sec"]
        out.append({
            "timestamp_mmss": _fmt_youtube_ts(st),
            "start_sec": st,
            "end_sec": grp["end_sec"],
            "duration_sec": round(grp["end_sec"] - st, 2),
            "title": grp["title"],
        })
    return out


def generate_youtube_seo_package(
    blueprint,
    style_id: str | None = None,
    srt_output_path: str | Path | None = None,
    language_lock_mode: str = "English Only",
) -> dict:
    """Produce clickable titles, keyword-125 description, >=10s chapters, locked .srt captions & 8-15 focused tags."""
    scenes = list(getattr(blueprint, "scenes", []) or [])
    title = (getattr(blueprint, "title", "") or "Animated Story").strip()
    narration_all = " ".join((getattr(sc, "narration", "") or "").strip() for sc in scenes)
    lang = (getattr(blueprint, "language", "en") or "en").strip().lower()

    sid = resolve_style_id(style_id or getattr(blueprint, "style_id", None) or getattr(blueprint, "visual_style", "pixar_3d"))
    style_label = VISUAL_STYLE_DIRECTORS[sid]["label"]
    kw = extract_primary_keyword(title, narration_all)

    # 1. 4 clickable title options placing primary keyword early (<= 70 chars)
    titles = [
        f"{kw}: The Complete {style_label} Story"[:70],
        f"{kw} — What Really Happened (1080p)"[:70],
        f"{kw} Explained in {len(scenes)} Visual Beats"[:70],
        f"Inside {kw}: Full Episode & Hidden Lesson"[:70],
    ]
    dedup_titles = list(dict.fromkeys(t.strip() for t in titles if t.strip()))[:5]

    # 2. Chapters (>=10s each when runtime >= 20s)
    chapters = build_youtube_chapters(scenes, min_chapter_sec=10.0)
    chapters_block = "\n".join(f"{c['timestamp_mmss']} {c['title']}" for c in chapters)

    # 3. Description with primary keyword strictly inside the first ~125 characters + summary + CTA + chapters
    summary_snippet = (narration_all[:220].rsplit(" ", 1)[0] if len(narration_all) > 220 else narration_all).strip()
    opening_hook = f"{kw} — watch this {style_label} animated episode bringing every turning point to life in 1080p."
    if kw.lower() not in opening_hook[:125].lower():
        opening_hook = f"{kw}: {opening_hook}"
    description = (
        f"{opening_hook}\n\n"
        f"Episode Summary:\n{summary_snippet or title}\n\n"
        f"Subscribe and share your thoughts in the comments for the next {style_label} story!\n\n"
        f"Chapters:\n{chapters_block}"
    )

    # 4. Aligned .srt captions
    if srt_output_path is not None:
        srt_res = generate_locked_subtitles_srt(
            scenes,
            output_srt=srt_output_path,
            mode=language_lock_mode,
            target_lang=lang,
        )
        srt_text = Path(srt_res["srt_path"]).read_text(encoding="utf-8")
        srt_path_str = srt_res["srt_path"]
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_srt = Path(tmp) / "captions.srt"
            srt_res = generate_locked_subtitles_srt(scenes, output_srt=tmp_srt, mode=language_lock_mode, target_lang=lang)
            srt_text = tmp_srt.read_text(encoding="utf-8")
        srt_path_str = ""

    # 5. Focused 8-15 tags (primary, style variants, long-tail topic terms — zero spam)
    kw_low = kw.lower()
    style_low = style_label.lower()
    raw_tags = [
        kw_low,
        f"{kw_low} story",
        f"{kw_low} explained",
        f"{kw_low} animated",
        style_low,
        f"{style_low} animation",
        f"{kw_low} full episode",
        "animated storytelling",
        "visual narrative",
        "1080p animated film",
        f"{lang} animated story",
        "character driven story",
    ]
    for sc in scenes[:4]:
        st_lbl = (getattr(sc, "beat_stage", "") or "").lower()
        if st_lbl and f"{kw_low} {st_lbl}" not in raw_tags:
            raw_tags.append(f"{kw_low} {st_lbl}")
    focused_tags = list(dict.fromkeys(t.strip() for t in raw_tags if 2 <= len(t.strip()) <= 45))[:15]
    while len(focused_tags) < 8:
        focused_tags.append(f"{kw_low} part {len(focused_tags) + 1}")

    return {
        "primary_keyword": kw,
        "style_id": sid,
        "style_label": style_label,
        "titles": dedup_titles,
        "description": description,
        "opening_125": description[:125],
        "chapters": chapters,
        "chapters_text": chapters_block,
        "tags": focused_tags,
        "srt_text": srt_text,
        "srt_path": srt_path_str,
        "language_lock_mode": language_lock_mode,
        "language_lock_ok": bool(srt_res.get("language_lock_ok", True)),
    }
