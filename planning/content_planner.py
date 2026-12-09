"""1–30 Minute Long-Form Blueprint, Retention Hook, Shorts/Reels, and Thumbnail Planner.

Scales seamlessly from 1 minute (~6–8 scenes) up to 30 minutes (~90–140 scenes):
  - Parses natural-language duration cues from user prompts (e.g. 'create a two minute animation video...' -> 2.0 min).
  - Distinguishes short command/topic prompts ('create a video about...') from full uploaded documents/scripts,
    generating a real multi-act spoken script instead of reading the user's command out loud!
  - Uses Gemini / OpenAI structured story generation when API keys are set, with a rich topic-aware
    multilingual script writer fallback so keyless local runs still produce cohesive, engaging narratives.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

from config import count_spoken_units, get_language_spec
from ingestion.language_utils import normalize_unicode, translate_text
from .beat_engine import (
    assign_and_order_beats,
    ground_scene_visual_to_narration,
    slice_scene_into_micro_shots,
)
from .character_bible import (
    FACIAL_SHARPNESS_TOKENS,
    detect_scene_characters,
    does_character_match_vault_entry,
    extract_project_props,
    load_character_vault,
    lock_character_and_prop_prompt,
    parse_character_bible_from_text,
    sanitize_and_lock_scene_prompt,
)
from .schemas import (
    ChapterMark,
    HookVariant,
    MicroShotSpec,
    ProjectBlueprint,
    PropSpec,
    SceneSpec,
    ShortClipSpec,
    ThumbnailConcept,
    VisualTier,
)

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12,
    "fifteen": 15, "twenty": 20, "twenty-five": 25, "thirty": 30,
}


def parse_duration_from_prompt(prompt: str | None) -> float | None:
    """Extract explicit duration like '2 minute', 'two minute', '10-min', '90 seconds' from a prompt."""
    if not prompt:
        return None
    txt = prompt.lower()
    m_num = re.search(r"\b(\d+(?:\.\d+)?)\s*[-\s]?(?:minute|minutes|min|mins)\b", txt)
    if m_num:
        return max(1.0, min(30.0, float(m_num.group(1))))
    for word, val in WORD_NUMBERS.items():
        if re.search(rf"\b{word}\s*[-\s]?(?:minute|minutes|min|mins)\b", txt):
            return float(val)
    m_sec = re.search(r"\b(\d+)\s*[-\s]?(?:second|seconds|sec|secs)\b", txt)
    if m_sec:
        return max(1.0, min(30.0, round(float(m_sec.group(1)) / 60.0, 2)))
    return None


def extract_clean_topic(prompt: str) -> str:
    """Strip command boilerplate ('create a two minute animation video spreading awareness on...') -> clean subject."""
    cleaned = re.sub(
        r"^(?:please\s+)?(?:create|make|generate|build|write|produce)\s+(?:a|an|the)?\s*"
        r"(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)\s*[-\s]?(?:minute|minutes|min|second|seconds)\s+)?"
        r"(?:(?:\w+\s+){0,3}?(?:animation|animated|pixar|3d|video|movie|film|story|documentary|episode)\s+)?"
        r"(?:(?:about|on|regarding|explaining|showing|spreading\s+awareness\s+on|spreading\s+awareness\s+about|for)\s+)?",
        "",
        prompt.strip(),
        flags=re.IGNORECASE,
    ).strip(" .,:;!?-")
    if not cleaned:
        cleaned = prompt.strip()
    return cleaned[:1].upper() + cleaned[1:]


def is_short_command_prompt(source_bundle: dict, director_prompt: str | None) -> bool:
    stats = source_bundle.get("stats", {})
    total_chars = int(stats.get("total_chars", 0))
    sources = source_bundle.get("sources", [])
    only_prompt_src = len(sources) == 1 and sources[0].get("source_file") == "user_prompt.txt"
    if not only_prompt_src:
        return False
    if total_chars < 320:
        return True
    txt = (director_prompt or "").strip().lower()
    return bool(re.match(r"^(please\s+)?(create|make|generate|build|write|produce)\b", txt)) and total_chars < 600


def _resolve_visual_style(visual_style: str, director_prompt: str | None) -> str:
    """Honor explicit visual style requested in the user's story prompt even if dropdown kept a different preset."""
    p_low = (director_prompt or "").lower()
    v_low = (visual_style or "").lower()
    if any(k in p_low for k in ("pixar", "3d pixar")) and "pixar" not in v_low:
        return "Pixar 3D animated cinematic feature film, rich volumetric lighting, expressive characters, 16:9"
    if any(k in p_low for k in ("studio ghibli", "anime")) and "anime" not in v_low and "ghibli" not in v_low:
        return "Studio Ghibli painterly anime feature film, soft sunlit atmosphere, expressive characters, 16:9"
    if "watercolor" in p_low and "watercolor" not in v_low:
        return "Luminous hand-painted watercolor storybook film, soft ink outlines, warm paper texture, 16:9"
    if "cyberpunk" in p_low and "cyberpunk" not in v_low:
        return "Futuristic rainy cyberpunk 3D cinema, neon reflections, glowing holograms, bold contrast, 16:9"
    return visual_style


def _build_story_character_sheet(raw_text: str, topic: str) -> str:
    """Build a deterministic Pixar 3D character appearance sheet strictly tailored to this story."""
    bible_chars = parse_character_bible_from_text(raw_text)
    if bible_chars:
        return "; ".join(f"{c['name']} ({c['description']})" for c in bible_chars[:2])

    vault = load_character_vault()
    matched = [v for v in vault if does_character_match_vault_entry("", "", f"{topic} {raw_text}", v)]
    if matched:
        return "; ".join(c["visual_dna"] for c in matched[:2])

    # Extract likely protagonist name or noun phrase cleanly without paid tokens
    name_m = re.search(
        r"\b([A-Z][a-z]{2,15})\b(?:\s+(?:the|and|discovers|finds|learns|travels|fights|saves|builds|climbs|explores))",
        raw_text or "",
    )
    lead_name = name_m.group(1) if name_m else "our protagonist"
    t_low = f"{topic} {raw_text}".lower()
    if any(k in t_low for k in ("space", "astronaut", "planet", "galaxy", "star", "mars", "cosmos")):
        return (
            f"{lead_name}, a determined young explorer in a crisp white-and-cobalt insulated space suit with a "
            "clear reflective visor framing expressive dark brown eyes, warm tan skin, and subtle rim lighting"
        )
    if any(k in t_low for k in ("ocean", "sea", "whale", "reef", "island", "pirate", "fisher")):
        return (
            f"{lead_name}, a spirited coastal adventurer with wind-tousled dark wavy hair, expressive warm brown eyes, "
            "sun-kissed skin, weathered indigo tunic, and soft turquoise water-bounce lighting"
        )
    if any(k in t_low for k in ("king", "queen", "prince", "princess", "forest", "myth", "dragon", "village", "temple", "sage")):
        return (
            f"{lead_name}, an expressive Pixar 3D hero with warm golden-tan skin, sharp dark brown eyes, "
            "intricately woven saffron-and-indigo silk tunic with antique brass clasps, and golden-hour rim light"
        )
    return (
        f"{lead_name}, a vivid Pixar 3D lead character with consistent facial structure, expressive detailed dark eyes, "
        "warm natural skin texture, tailored cobalt-and-amber jacket, and soft cinematic key lighting"
    )


def _parse_rough_story_into_beats(
    raw_text: str, topic: str, n_scenes: int, lang: str, char_sheet: str
) -> list[tuple[str, str, str]]:
    """Parse multi-sentence rough notes/stories into distinct Pixar 3D scenes locked to `char_sheet`."""
    cleaned_notes = normalize_unicode(raw_text or "").strip()
    clauses = [
        c.strip(" -\t\r\n")
        for c in re.split(r"(?<=[.!?।！？])\s+|\n+|;\s*", cleaned_notes)
        if len(c.strip()) >= 6
    ]
    if not clauses:
        clauses = [topic]

    arc_beats = [
        ("Cold Open Hook", "medium close-up dramatic reveal with expressive eyes catching warm rim light"),
        ("Act 1: World & Character", "medium two-shot framing showing character expression and tactile surroundings"),
        ("Act 1: Inciting Spark", "over-the-shoulder medium close-up capturing sudden curiosity and tension"),
        ("Act 2: Rising Challenge", "dynamic medium tracking shot with crisp fabric motion and dramatic contrast"),
        ("Act 2: Deepening Stakes", "emotional close-up focusing on determined facial expression and subtle dust motes"),
        ("Act 3: Turning Point", "decisive medium action shot illuminated by breaking golden sunlight"),
        ("Act 3: Climax", "intense close-up peak emotion with glowing volumetric highlights"),
        ("Finale: Resolution", "uplifting warm medium portrait as golden dawn light settles across the scene"),
    ]

    out: list[tuple[str, str, str]] = []
    for i in range(n_scenes):
        src_clause = clauses[min(len(clauses) - 1, int((i / max(1, n_scenes)) * len(clauses)))]
        arc_idx = min(len(arc_beats) - 1, int((i / max(1, n_scenes - 1)) * len(arc_beats)))
        chap, framing = arc_beats[arc_idx]
        narr = src_clause
        if lang.split("-")[0] != "en":
            narr = translate_text(narr, lang, source_lang="en")
        vis = (
            f"{framing}, featuring {char_sheet}. "
            f"Story moment: {src_clause[:140]}. {FACIAL_SHARPNESS_TOKENS}"
        )
        out.append((narr, chap, vis))
    return out


def _build_structured_topic_beats(topic: str, n_scenes: int, lang: str, char_sheet: str = "") -> list[tuple[str, str, str]]:
    """Generate a cohesive multi-act narrative arc around `topic` with locked character consistency."""
    t_low = topic.lower()
    sheet = char_sheet or _build_story_character_sheet(topic, topic)
    if any(k in t_low for k in ("smok", "tobacco", "cigarette", "vape", "nicotine", "health")):
        templates = [
            ("Cold Open Hook",
             "Every single puff looks harmless in the moment, yet inside the human body a silent chain reaction begins within ten seconds.",
             f"Medium close-up of {sheet} beside a softly lit window, translucent luminous cutaway showing delicate airways under moody lighting, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 1: The Hidden Trap",
             "When smoke enters the airways, thousands of microscopic toxins coat delicate lung tissue and narrow vital blood vessels immediately.",
             f"Macro 3D close-up transition showing dark swirling particles entering warm glowing bronchial pathways, dramatic depth of field, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 1: The Hidden Trap",
             "Nicotine races to the brain and triggers a brief rush of dopamine, tricking the mind into craving the habit that drains its energy.",
             f"Emotional medium close-up of {sheet} by a rain-streaked window at dusk, reflective troubled eyes looking at an unlit cigarette, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 2: Real-Life Impact",
             "Over months and years, stamina fades, breathing grows heavy on simple stairs, and the heart works overtime to carry oxygen.",
             f"Medium shot of {sheet} pausing out of breath on sunlit stone steps with focused fatigued facial detail and warm rim light, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 2: Real-Life Impact",
             "Even worse, secondhand smoke drifts silently toward loved ones at home, affecting children and elders in shared rooms.",
             f"Poignant medium two-shot in a warm living room as {sheet} notices a child coughing and looks down with sudden resolve, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 3: The Turning Point",
             "Here is the remarkable truth: healing starts the moment you stop, and within twenty-four hours oxygen levels begin rising again.",
             f"Heroic medium close-up of {sheet} snapping a cigarette cleanly and tossing it aside as warm morning sunlight breaks through, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 3: Recovery",
             "Week by week, circulation strengthens, lung cilia awaken, and every deep breath feels clearer, steadier, and stronger.",
             f"Vibrant medium close-up of {sheet} smiling softly and inhaling crisp morning air on a sunlit overlook, {FACIAL_SHARPNESS_TOKENS}"),
            ("Finale: Choose Life",
             "Quitting is not losing a habit — it is reclaiming vibrant years, clear lungs, and a brighter future for everyone around you.",
             f"Warm golden sunrise medium portrait of {sheet} walking joyfully beside smiling family members, {FACIAL_SHARPNESS_TOKENS}"),
        ]
    else:
        templates = [
            ("Cold Open Hook",
             f"One unexpected detail about {topic} changes everything we thought we knew from the very first moment.",
             f"Dramatic medium close-up introducing {sheet} immersed in {topic}, catching warm rim light and glowing atmospheric depth, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 1: Origins & Stakes",
             f"Behind {topic} stands a human test of courage, curiosity, and choices made before anyone else notices what is at stake.",
             f"Crisp medium establishing shot framing {sheet} in the living world of {topic} with rich textures and tactile props, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 2: Rising Conflict",
             f"As momentum builds around {topic}, hidden obstacles force quick thinking and test every quiet assumption.",
             f"Dynamic medium action shot of {sheet} confronting the central challenge of {topic}, sharp eye highlights and rim lighting, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 2: Deeper Insight",
             f"Looking closer uncovers how cause and consequence connect inside {topic}, revealing the turning point waiting beneath the surface.",
             f"Intimate close-up of {sheet} examining a key clue of {topic} in warm focused studio lighting, {FACIAL_SHARPNESS_TOKENS}"),
            ("Act 3: Breakthrough",
             f"With sudden clarity and determination, a bold decision flips the outcome of {topic} and opens a decisive new chapter.",
             f"Heroic medium close-up of {sheet} achieving the breakthrough moment of {topic} bathed in golden dawn rays, {FACIAL_SHARPNESS_TOKENS}"),
            ("Finale: Lasting Message",
             f"In the end, {topic} proves how a single conscious step today reshapes every tomorrow.",
             f"Uplifting golden-hour medium portrait of {sheet} looking forward calmly as {topic} concludes in warm sunlight, {FACIAL_SHARPNESS_TOKENS}"),
        ]

    out: list[tuple[str, str, str]] = []
    for i in range(n_scenes):
        idx = min(len(templates) - 1, int((i / max(1, n_scenes - 1)) * len(templates)))
        chap, narr, vis = templates[idx]
        if lang.split("-")[0] != "en":
            narr = translate_text(narr, lang, source_lang="en")
        out.append((narr, chap, vis))
    return out


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def assign_hybrid_visual_tier(scene_idx: int, total_scenes: int) -> VisualTier:
    if scene_idx <= 2 or scene_idx >= total_scenes - 1:
        return "hero_video"
    if abs(scene_idx - (total_scenes // 2)) <= 1 or abs(scene_idx - int(total_scenes * 0.82)) <= 1:
        return "hero_video"
    if scene_idx % 3 == 0:
        return "standard_video"
    return "parallax_25d"


def _parse_structured_script_scenes(source_bundle: dict) -> list[dict]:
    """Parse structured scripts (`Scene 1: ...`, `Visual: ...`, `VOICE OVER:` / `SPEAKER:`) into clean beats."""
    chunks = source_bundle.get("chunks", []) or []
    doc_chunks = [c for c in chunks if (c.get("sources") or []) != ["user_prompt.txt"]]
    active_chunks = doc_chunks or chunks
    full_text = normalize_unicode("\n".join(c.get("text", "") or "" for c in active_chunks))
    if not full_text.strip():
        return []

    scene_matches = list(re.finditer(r"(?:^|\n)\s*(Scene\s+\d+\s*:[^\n]*)", full_text, flags=re.IGNORECASE))
    if not scene_matches:
        return []

    beats: list[dict] = []
    for idx, sm in enumerate(scene_matches):
        header = " ".join(sm.group(1).split())
        chap_clean = re.sub(r"\s*\(\d{1,2}:\d{2}\s*[–-]\s*\d{1,2}:\d{2}\)\s*$", "", header).strip()
        body_start = sm.end()
        body_end = scene_matches[idx + 1].start() if idx + 1 < len(scene_matches) else len(full_text)
        body = full_text[body_start:body_end].strip()

        vis_match = re.search(
            r"(?:^|\n)\s*Visual\s*:\s*(.+?)(?=\n\s*(?:•|[-*]?\s*(?:VOICE\s*OVER|[A-Z][A-Z0-9'’\-\s]{1,28}:)|$))",
            body,
            flags=re.IGNORECASE | re.DOTALL,
        )
        visual_cue = " ".join(vis_match.group(1).split()) if vis_match else ""
        dialog_part = body[vis_match.end():] if vis_match else body

        # Reconstruct bulleted / line-wrapped dialogue blocks (`VOICE OVER:`, `THIEF 1:`, `RAMAKRISHNA:`)
        raw_entries: list[str] = []
        cur = ""
        for ln in dialog_part.splitlines():
            s = ln.strip()
            if not s:
                if cur:
                    raw_entries.append(cur.strip())
                    cur = ""
                continue
            if s in ("•", "-", "*"):
                if cur:
                    raw_entries.append(cur.strip())
                    cur = ""
                continue
            is_new_spk = bool(re.match(r"^(?:[•\-*]\s*)?(?:VOICE\s*OVER|VO|NARRATOR|[A-Z][A-Z0-9'’\-\s]{1,28})\s*:", s))
            if is_new_spk:
                if cur:
                    raw_entries.append(cur.strip())
                cur = re.sub(r"^[•\-*]\s*", "", s)
            elif cur:
                cur = f"{cur} {s}"
            else:
                cur = re.sub(r"^[•\-*]\s*", "", s)
        if cur:
            raw_entries.append(cur.strip())

        parsed_lines: list[tuple[str, str, str]] = []
        for ent in raw_entries:
            dm = re.match(r"^(VOICE\s*OVER|VO|NARRATOR|[A-Z][A-Z0-9'’\-\s]{1,28}?)\s*:\s*(.+)$", ent, flags=re.DOTALL)
            if not dm:
                continue
            spk = " ".join(dm.group(1).split())
            raw_line = " ".join(dm.group(2).split())
            stage_cues = re.findall(r"\(([^)]{2,60})\)", raw_line)
            spoken = re.sub(r"\([^)]{1,60}\)\s*", "", raw_line).strip()
            spoken = re.sub(r"\s{2,}", " ", spoken)
            if spoken:
                parsed_lines.append((spk, spoken, "; ".join(stage_cues)))

        # Emit 1 line per beat on compact scripts, or 2 spoken lines per beat on longer scripts
        step_SZ = 1 if len(parsed_lines) <= 4 else 2
        for j in range(0, len(parsed_lines), step_SZ):
            group = parsed_lines[j : j + step_SZ]
            narr_txt = " ".join(x[1] for x in group).strip()
            acting = "; ".join(f"{x[0].title()}: {x[2]}" for x in group if x[2])
            spk_note = ", ".join(dict.fromkeys(x[0].title() for x in group if x[0].upper() not in ("VOICE OVER", "VO", "NARRATOR")))
            vis_parts = [visual_cue or chap_clean]
            if spk_note:
                vis_parts.append(f"Featuring {spk_note}")
            if acting:
                vis_parts.append(f"Expression/action: {acting}")
            beats.append({
                "chapter": chap_clean,
                "narration": narr_txt,
                "visual_cue": ". ".join(p for p in vis_parts if p),
                "source_ref": "script",
            })

    return beats


def _extract_sentences(source_bundle: dict, strip_prompt_chunks: bool = True) -> list[tuple[str, str, str]]:
    chunks = source_bundle.get("chunks", []) or []
    if strip_prompt_chunks:
        doc_chunks = [c for c in chunks if (c.get("sources") or []) != ["user_prompt.txt"]]
        if doc_chunks:
            chunks = doc_chunks
    items: list[tuple[str, str, str]] = []
    for ch in chunks:
        chap = (ch.get("chapters") or ["Main Story"])[0]
        src = ", ".join(ch.get("sources") or ["source"])
        if ch.get("page_range"):
            src = f"{src} p.{ch['page_range'][0]}-{ch['page_range'][1]}"
        raw = normalize_unicode(ch.get("text", ""))
        parts = re.split(r"(?<=[.!?।！？])\s+|\n+", raw)
        for p in parts:
            p_clean = p.strip()
            if len(p_clean) >= 8:
                items.append((p_clean, chap, src))
    if not items:
        items = [("An extraordinary story unfolds from the uploaded archive.", "Introduction", "source")]
    return items


def _fit_narration_to_words(
    seed_text: str,
    target_words: int,
    lang_code: str,
    beat_num: int,
    topic: str,
    allow_filler: bool = True,
) -> str:
    spec = get_language_spec(lang_code)
    cur_units = count_spoken_units(seed_text, lang_code)
    if not allow_filler:
        return seed_text
    if cur_units >= max(6, int(target_words * 0.72)):
        if cur_units > int(target_words * 1.45) and not spec.is_cjk:
            return " ".join(seed_text.split()[: int(target_words * 1.25)])
        return seed_text

    bridges_en = [
        f"Every detail of {topic} shapes what happens next.",
        "Tension quietly builds before the decisive moment arrives.",
        "A clever choice changes everything in an instant.",
        "Step by step, courage and wit lead toward the outcome.",
    ]
    combined = seed_text
    guard = 0
    while count_spoken_units(combined, lang_code) < int(target_words * 0.85) and guard < 4:
        step_filler = bridges_en[(beat_num + guard) % len(bridges_en)]
        if lang_code.split("-")[0] != "en":
            step_filler = translate_text(step_filler, lang_code, source_lang="en")
        combined = f"{combined} {step_filler}".strip()
        guard += 1
    return combined


def _try_llm_enrichment(
    source_bundle: dict,
    target_lang: str,
    target_minutes: float,
    visual_style: str,
    target_scenes: int,
    director_prompt: str | None = None,
) -> dict | None:
    from config import is_cloud_api_allowed

    api_key = os.environ.get("GEMINI_API_KEY", "").strip() if is_cloud_api_allowed() else ""
    if not api_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        digest = "\n\n".join(c["text"][:1800] for c in source_bundle.get("chunks", [])[:8])
        dir_line = f"\nUSER PROMPT / INSTRUCTIONS:\n{director_prompt.strip()}\n" if director_prompt and director_prompt.strip() else ""
        scene_req = (
            f"- generated_scenes (array of {min(target_scenes, 24)} objects: {{chapter, narration, visual_prompt}})\n"
            if target_scenes <= 24
            else ""
        )
        prompt = (
            f"You are an elite YouTube documentary & Pixar animation showrunner. Return ONLY valid JSON (no markdown fences) in output language "
            f"'{target_lang}' (keep visual_prompt and image_prompt fields in detailed English matching style: '{visual_style}', prioritizing medium/close-up character framing and consistent appearance) "
            f"for a {target_minutes:.1f}-minute video with keys:\n"
            "- title (string)\n"
            "- character_sheet (string locking protagonist age, face, eyes, hair, attire across all scenes)\n"
            "- seo_title_variants (array of 3 strings)\n"
            "- youtube_description (string)\n"
            "- youtube_tags (array of 12 strings)\n"
            "- cold_open_hooks (array of 4 objects: {style, cold_open_narration, visual_prompt, on_screen_text})\n"
            f"{scene_req}"
            f"- thumbnail_overlays (array of 3 short 2-4 word strings)\n{dir_line}\n"
            f"SOURCE MATERIAL:\n{digest[:12000]}"
        )
        # Use Gemini Google Search grounding when cloud APIs are enabled for rich factual storytelling
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={"tools": [{"google_search": {}}]},
            )
        except Exception:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
        if resp and resp.text:
            raw_json = resp.text.strip()
            raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.IGNORECASE).strip()
            return json.loads(raw_json)
    except Exception:
        return None
    return None


def recalculate_blueprint_timing(
    blueprint: ProjectBlueprint,
    breath_pause_sec: float = 0.35,
    preserve_existing_estimates: bool = False,
) -> ProjectBlueprint:
    spec = get_language_spec(blueprint.language)
    wpm = blueprint.wpm or spec.wpm
    chapters: list[ChapterMark] = []
    seen_chap = ""
    cursor = 0.0

    for sc in blueprint.scenes:
        if sc.locked_audio_duration_sec is None and not (preserve_existing_estimates and sc.estimated_duration_sec >= 2.5):
            units = max(1, count_spoken_units(sc.narration, blueprint.language))
            spoken_sec = (units / max(60, wpm)) * 60.0
            sc.estimated_duration_sec = round(max(3.5, spoken_sec + breath_pause_sec), 2)
        dur = sc.locked_audio_duration_sec or sc.estimated_duration_sec
        if sc.chapter != seen_chap:
            if not chapters and cursor > 0.0:
                chapters.append(ChapterMark(timestamp_mmss="00:00", start_sec=0.0, title="Cold Open Hook"))
            chapters.append(ChapterMark(timestamp_mmss=_fmt_mmss(cursor), start_sec=round(cursor, 2), title=sc.chapter))
            seen_chap = sc.chapter
        cursor += dur

    if not chapters or chapters[0].start_sec != 0.0:
        chapters.insert(0, ChapterMark(timestamp_mmss="00:00", start_sec=0.0, title="Cold Open Hook"))
    blueprint.chapters = chapters
    return blueprint


def generate_project_blueprint(
    source_bundle: dict,
    project_id: str | None = None,
    target_duration_minutes: float = 5.0,
    target_language: str | None = None,
    custom_wpm: int | None = None,
    visual_style: str = "Pixar 3D animated cinematic feature film, rich volumetric lighting, expressive characters, 16:9",
    shorts_count: int = 3,
    director_prompt: str | None = None,
    exact_scenes_count: int | None = None,
    project_cast: list[dict] | None = None,
) -> ProjectBlueprint:
    """Generate a strict Pydantic `ProjectBlueprint` scaled from 1 to 30 minutes."""
    pid = project_id or f"proj_{int(time.time())}"
    visual_style = _resolve_visual_style(visual_style, director_prompt)

    # Honor explicit duration inside user's prompt (e.g. 'create a two minute animation video...')!
    parsed_prompt_min = parse_duration_from_prompt(director_prompt)
    effective_min = parsed_prompt_min if parsed_prompt_min is not None else float(target_duration_minutes)
    target_min = max(1.0, min(30.0, effective_min))
    target_total_sec = target_min * 60.0

    lang = (target_language or source_bundle.get("dominant_language") or "en").strip().lower()
    if lang == "auto":
        lang = source_bundle.get("dominant_language") or "en"
    spec = get_language_spec(lang)
    wpm = int(custom_wpm or spec.wpm)

    avg_scene_sec = 13.0 if target_min >= 10 else (10.0 if target_min >= 3 else 8.5)
    prompt_mode = is_short_command_prompt(source_bundle, director_prompt)
    structured_beats = [] if prompt_mode else _parse_structured_script_scenes(source_bundle)

    if exact_scenes_count is not None and int(exact_scenes_count) >= 3:
        target_scenes = min(200, int(exact_scenes_count))
    elif structured_beats:
        target_scenes = max(3, len(structured_beats))
    else:
        target_scenes = max(5, min(150, int(round(target_total_sec / avg_scene_sec))))
    per_scene_sec = round(target_total_sec / target_scenes, 2)
    breath_sec = 0.35
    words_per_scene = max(8, int(round(((per_scene_sec - breath_sec) / 60.0) * wpm)))

    clean_topic = extract_clean_topic(director_prompt or "") if prompt_mode else ""

    llm_meta = _try_llm_enrichment(
        source_bundle, lang, target_min, visual_style, target_scenes, director_prompt=director_prompt
    )
    digest_for_sheet = " ".join(c.get("text", "")[:1500] for c in source_bundle.get("chunks", [])[:4])
    if project_cast:
        char_sheet = "; ".join(c.get("visual_dna", c.get("name", "")) for c in project_cast[:3])
        active_lock_vault = list(project_cast)
    else:
        char_sheet = (llm_meta or {}).get("character_sheet") or _build_story_character_sheet(
            f"{director_prompt or ''} {digest_for_sheet}", clean_topic or director_prompt or "Story"
        )
        global_vault = load_character_vault()
        active_lock_vault = [
            v for v in global_vault if does_character_match_vault_entry("", "", f"{director_prompt or ''} {digest_for_sheet}", v)
        ]

    if prompt_mode:
        base_title = (llm_meta or {}).get("title") or clean_topic or "Animated Story"
        raw_input_len = len((director_prompt or "").strip())
        if raw_input_len > 140 and (re.search(r"[.!?।]\s+\S", director_prompt or "") or "\n" in (director_prompt or "")):
            topic_beats = _parse_rough_story_into_beats(director_prompt or base_title, base_title, target_scenes, lang, char_sheet)
        else:
            topic_beats = _build_structured_topic_beats(base_title, target_scenes, lang, char_sheet=char_sheet)
        raw_sentences = [(narr, ch, "user_prompt") for narr, ch, _ in topic_beats]
        custom_vis_cues = [vis for _, _, vis in topic_beats]
    elif structured_beats:
        raw_sentences = [(b["narration"], b["chapter"], b["source_ref"]) for b in structured_beats]
        custom_vis_cues = [b["visual_cue"] for b in structured_beats]
        lead_names = parse_character_bible_from_text(digest_for_sheet)
        first_line = raw_sentences[0][0]
        base_title = (
            (llm_meta or {}).get("title")
            or (lead_names[0]["name"] if lead_names else "")
            or (" ".join(first_line.split()[:6]).strip(".,:;!?") or "Animated Story")
        )
    else:
        raw_sentences = _extract_sentences(source_bundle, strip_prompt_chunks=True)
        if source_bundle.get("dominant_language") and source_bundle["dominant_language"].split("-")[0] != lang.split("-")[0]:
            raw_sentences = [
                (translate_text(txt, lang, source_lang=source_bundle["dominant_language"]), ch, ref)
                for txt, ch, ref in raw_sentences[: target_scenes * 2]
            ] or raw_sentences
        first_sentence = raw_sentences[0][0]
        base_title = (llm_meta or {}).get("title") or (" ".join(first_sentence.split()[:7]).strip(".,:;!?") or "Epic Visual Story")
        custom_vis_cues = []

    # 1. Build 4 Cold-Open Hook Variants
    hook_archetypes = [
        ("High-Stakes Teaser", "STOP AND WATCH", "dramatic extreme close-up, high contrast rim lighting, rising embers"),
        ("Pattern Interrupt", "THE HIDDEN TRUTH", "sweeping orbital camera reveal over cinematic scene at dusk"),
        ("Curiosity Question", "WHAT HAPPENS INSIDE", "glowing visual metaphor illuminated by volumetric god-rays"),
        ("Emotional Turn", "CHOOSE YOUR FUTURE", "expressive protagonist standing resolute in warm golden sunrise"),
    ]
    hooks: list[HookVariant] = []
    llm_hooks = (llm_meta or {}).get("cold_open_hooks") or []
    for idx, (arch, default_overlay, cam_cue) in enumerate(hook_archetypes, start=1):
        lh = llm_hooks[idx - 1] if idx - 1 < len(llm_hooks) and isinstance(llm_hooks[idx - 1], dict) else {}
        h_narr = lh.get("cold_open_narration") or _fit_narration_to_words(
            raw_sentences[min(idx - 1, len(raw_sentences) - 1)][0],
            max(12, int(round((18.0 / 60.0) * wpm))),
            lang,
            idx,
            base_title,
            allow_filler=prompt_mode,
        )
        h_vis = lh.get("visual_prompt") or f"{visual_style}. Cold-open hook shot for '{base_title}', {cam_cue}, zero text."
        h_ov = lh.get("on_screen_text") or (
            translate_text(default_overlay, lang, source_lang="en") if lang != "en" else default_overlay
        )
        hooks.append(
            HookVariant(
                variant_id=idx,
                style=lh.get("style") or arch,
                cold_open_narration=h_narr,
                visual_prompt=h_vis,
                on_screen_text=h_ov[:32],
                estimated_sec=min(25.0, per_scene_sec * 1.4),
            )
        )

    # 2. Build Scaled Scene-by-Scene Storyboard
    scenes: list[SceneSpec] = []
    llm_scenes = (llm_meta or {}).get("generated_scenes") or []
    n_acts = min(6, max(3, int(math.ceil(target_min / 5.0))))
    scenes_per_act = max(1, math.ceil(target_scenes / n_acts))

    for s_idx in range(1, target_scenes + 1):
        tier = assign_hybrid_visual_tier(s_idx, target_scenes)
        ls = llm_scenes[s_idx - 1] if s_idx - 1 < len(llm_scenes) and isinstance(llm_scenes[s_idx - 1], dict) else None

        if ls and ls.get("narration") and ls.get("visual_prompt"):
            chap_name = ls.get("chapter") or f"Act {min(n_acts, ((s_idx - 1) // scenes_per_act) + 1)}"
            src_txt = _fit_narration_to_words(ls["narration"], words_per_scene, lang, s_idx, base_title, allow_filler=prompt_mode)
            vis_p = f"{visual_style}. {ls['visual_prompt']} Zero text, zero watermark."
            src_ref = "llm_prompt"
        elif s_idx == 1 and prompt_mode:
            chap_name = "Cold Open Hook"
            src_txt = hooks[0].cold_open_narration
            vis_p = custom_vis_cues[0] if custom_vis_cues else hooks[0].visual_prompt
            if not vis_p.startswith(visual_style[:15]):
                vis_p = f"{visual_style}. {vis_p}, zero text."
            src_ref = raw_sentences[0][2]
        else:
            mapped_i = min(len(raw_sentences) - 1, int(((s_idx - 1) / max(1, target_scenes - 1)) * len(raw_sentences)))
            raw_txt, orig_chap, src_ref = raw_sentences[mapped_i]
            act_num = min(n_acts, ((s_idx - 1) // scenes_per_act) + 1)
            chap_name = orig_chap if orig_chap and orig_chap not in ("Document Start", "Spoken Transcript") else f"Act {act_num}"
            src_txt = _fit_narration_to_words(raw_txt, words_per_scene, lang, s_idx, base_title, allow_filler=prompt_mode)
            if custom_vis_cues:
                cue = custom_vis_cues[min(len(custom_vis_cues) - 1, mapped_i if not prompt_mode else s_idx - 1)]
                vis_p = f"{visual_style}. {cue}, zero text, zero watermark."
            else:
                vis_p = (
                    f"{visual_style}. Scene {s_idx} ({chap_name}): medium close-up featuring {char_sheet}; "
                    f"visual storytelling of '{src_txt[:140]}'. {FACIAL_SHARPNESS_TOKENS}, zero text, zero watermark."
                )

        cam_motion = (
            "dynamic sweeping tracking camera, expressive full-character motion and atmospheric particles"
            if tier == "hero_video"
            else (
                "smooth medium push-in camera, natural character breathing and cloth motion"
                if tier == "standard_video"
                else "cinematic 2.5D depth parallax slow Ken Burns glide, rich volumetric lighting"
            )
        )
        locked_vis_p, _ = sanitize_and_lock_scene_prompt(vis_p, narration=src_txt, chapter=chap_name, vault=active_lock_vault)
        scenes.append(
            SceneSpec(
                scene_id=s_idx,
                chapter=chap_name,
                visual_tier=tier,
                narration=src_txt,
                visual_prompt=locked_vis_p,
                motion_prompt=f"{visual_style}. {cam_motion}. Keep character faces, eyes, and proportions strictly locked to starting frame.",
                estimated_duration_sec=per_scene_sec,
                source_ref=src_ref,
            )
        )

    raw_sum = sum(s.estimated_duration_sec for s in scenes)
    if raw_sum > 0:
        factor = target_total_sec / raw_sum
        for s in scenes:
            s.estimated_duration_sec = round(max(2.5, s.estimated_duration_sec * factor), 2)

    # 2b. Core RCA Guarantees: chronological beat order, early-spoiler guard, prop locks, action grounding & 3-5s micro-shots
    scenes = assign_and_order_beats(scenes, enforce_order=False if structured_beats else True)
    extracted_props = extract_project_props(f"{director_prompt or ''} {digest_for_sheet}", scenes=scenes)
    prop_specs = [
        PropSpec(
            prop_id=pr["prop_id"],
            name=pr["name"],
            visual_dna=pr["visual_dna"],
            negative_constraints=pr.get("negative_constraints", []),
        )
        for pr in extracted_props
    ]
    refined_scenes: list[SceneSpec] = []
    for s in scenes:
        locked = lock_character_and_prop_prompt(
            s.visual_prompt,
            narration=s.narration,
            chapter=s.chapter,
            characters=active_lock_vault,
            props=extracted_props,
        )
        s.visual_prompt = locked["prompt"]
        s.props = locked["prop_ids"]
        s = ground_scene_visual_to_narration(s)
        s.sub_shots = slice_scene_into_micro_shots(
            s,
            character_locks=locked["character_ids"],
            prop_locks=locked["prop_ids"],
        )
        if s.sub_shots:
            s.camera_move = s.sub_shots[0].camera_move
        refined_scenes.append(s)
    scenes = refined_scenes

    # 3. Build 2 to 5 High-Retention YouTube Shorts & Instagram Reels (30-55s each across distinct scenes)
    n_shorts = max(2, min(5, int(shorts_count)))
    shorts: list[ShortClipSpec] = []
    for c_idx in range(1, n_shorts + 1):
        if len(scenes) <= n_shorts:
            start_sc = ((c_idx - 1) % max(1, len(scenes))) + 1
        else:
            start_sc = min(len(scenes), int(round((c_idx - 1) * (len(scenes) - 1) / max(1, n_shorts))) + 1)
        picked: list[SceneSpec] = []
        acc_dur = 0.0
        for offset in range(len(scenes)):
            cand = scenes[(start_sc - 1 + offset) % len(scenes)]
            picked.append(cand)
            acc_dur += cand.estimated_duration_sec
            if acc_dur >= 36.0 or len(picked) >= min(5, len(scenes)):
                break
        clip_dur = round(max(32.0, min(55.0, acc_dur)), 1)

        hook_ov = hooks[(c_idx - 1) % len(hooks)].on_screen_text
        hook_line = picked[0].narration.split(".")[0][:110].strip()
        vert_narr = " ".join(p.narration for p in picked)
        shorts.append(
            ShortClipSpec(
                clip_id=c_idx,
                title=f"{base_title[:42]} — Highlight #{c_idx}",
                target_duration_sec=clip_dur,
                hook_text_overlay=hook_ov,
                hook_narration=hook_line,
                source_scene_ids=[p.scene_id for p in picked],
                vertical_narration=vert_narr,
                vertical_visual_prompts=[
                    f"{p.visual_prompt} Framed vertically 9:16 portrait, centered subject." for p in picked
                ],
                youtube_shorts_title=f"{hook_ov}! {base_title[:45]} #shorts",
                youtube_shorts_description=(
                    f"{hook_line}\n\nWatch the full {target_min:g}-minute story via the Related Video link above!"
                ),
                instagram_reels_caption=f"{hook_ov} — {hook_line}\n\nFull episode on our YouTube channel!",
                instagram_hashtags=["#awareness", "#animation", "#reels", "#viralshorts", f"#{lang}"],
            )
        )

    # 4. Build 3 YouTube 16:9 Thumbnails + Vertical 9:16 Cover (topic-aware overlays)
    thumb_colors = ["#FFB800", "#FF3B30", "#00E5FF"]
    t_low_title = f"{base_title} {director_prompt or ''}".lower()
    if any(k in t_low_title for k in ("smok", "tobacco", "cigarette", "vape", "nicotine")):
        thumb_overlays_default = ["WHAT IT DOES INSIDE", "STOP BEFORE TOO LATE", "CHOOSE LIFE TODAY"]
    else:
        short_lbl = re.sub(r"[^A-Za-z0-9\s]+", "", base_title).strip().upper()[:22] or "THE UNTOLD STORY"
        thumb_overlays_default = [short_lbl, "THE CLEVER TWIST", "WATCH THE ENDING"]
    yt_thumbs: list[ThumbnailConcept] = []
    for t_i in range(3):
        ov_txt = thumb_overlays_default[t_i]
        if lang != "en":
            ov_txt = translate_text(ov_txt, lang, source_lang="en")
        yt_thumbs.append(
            ThumbnailConcept(
                concept_id=t_i + 1,
                aspect_ratio="16:9",
                overlay_text=ov_txt,
                image_prompt=(
                    f"{visual_style}. High-contrast YouTube thumbnail 16:9 for '{base_title}', "
                    "expressive hero close-up on the right two-thirds, dramatic rim lighting, clean dark gradient "
                    "negative space on the upper-left for bold typography, zero embedded text."
                ),
                focal_rule="Subject eyes on upper-right rule-of-thirds intersection; clean upper-left text zone",
                accent_color_hex=thumb_colors[t_i],
            )
        )

    vert_covers = [
        ThumbnailConcept(
            concept_id=1,
            aspect_ratio="9:16",
            overlay_text=yt_thumbs[0].overlay_text,
            image_prompt=(
                f"{visual_style}. Vertical 9:16 Shorts/Reels cover for '{base_title}', centered dramatic subject, "
                "high-contrast rim light, clean upper-center title zone, zero embedded text."
            ),
            focal_rule="Centered portrait subject in middle 1:1 grid safe for profile grid crop + 9:16 feed",
            accent_color_hex="#FFB800",
        )
    ]

    seo_titles = (llm_meta or {}).get("seo_title_variants") or [
        f"{base_title} — Eye-Opening Animated Short Film",
        f"What Really Happens: {base_title} Explained",
        f"{base_title}: The Truth Everyone Needs to See",
    ]
    yt_desc = (llm_meta or {}).get("youtube_description") or (
        f"{base_title} ({target_min:g}-Minute Animated Episode)\n\n"
        f"{hooks[0].cold_open_narration}\n\n"
        "Subscribe for more impactful animated stories!"
    )
    yt_tags = (llm_meta or {}).get("youtube_tags") or [
        base_title[:30], "animated story", "3d animation", "awareness", lang, spec.name.lower()
    ]

    bp = ProjectBlueprint(
        project_id=pid,
        title=base_title,
        language=lang,
        visual_style=visual_style,
        target_duration_minutes=target_min,
        wpm=wpm,
        selected_hook_index=0,
        cold_open_hooks=hooks,
        scenes=scenes,
        chapters=[],
        seo_title_variants=seo_titles[:3],
        youtube_description=yt_desc,
        youtube_tags=yt_tags,
        shorts_and_reels=shorts,
        youtube_thumbnails=yt_thumbs,
        vertical_covers=vert_covers,
        prop_registry=prop_specs,
        language_locked=True,
    )
    return recalculate_blueprint_timing(
        bp,
        breath_pause_sec=breath_sec,
        preserve_existing_estimates=not bool(structured_beats),
    )
