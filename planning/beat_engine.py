"""Chronological Beat Ordering, Early-Spoiler Prevention, Action Grounding & 3-5s Micro-Shot Slicer.

Solves core narrative & pacing failure modes:
  1. Beat Ordering: enforces `Hook -> Setup -> Plan -> Action -> Reveal -> Moral`.
  2. Spoiler Leakage: detects & remediates climax/reveal/moral lines leaking into early Setup/Plan beats.
  3. Physical Action Grounding: verifies that concrete verbs, time-of-day, and props spoken in
     narration match the generated `visual_prompt` (no day/night contradictions or missing actions).
  4. Micro-Shot Slicer: breaks long narration blocks into dynamic 3-5s micro-shots with distinct
     rotating camera movements synced cleanly to phrase windows or scene duration.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

from .schemas import MicroShotSpec, SceneSpec

CANONICAL_BEAT_STAGES: tuple[str, ...] = ("Hook", "Setup", "Plan", "Action", "Reveal", "Moral")
BEAT_STAGE_ORDER: dict[str, int] = {stage: idx for idx, stage in enumerate(CANONICAL_BEAT_STAGES)}

CAMERA_MOVEMENTS: tuple[str, ...] = (
    "push_in",
    "pan_right",
    "over_shoulder",
    "reaction_cut",
    "tilt_up",
    "pull_out",
    "pan_left",
    "tracking",
)

_EARLY_SPOILER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bin\s+the\s+end\b", re.IGNORECASE),
    re.compile(r"\bthe\s+trick\s+worked\b", re.IGNORECASE),
    re.compile(r"\bthe\s+secret\s+was\b", re.IGNORECASE),
    re.compile(r"\bmoral\s+of\s+the\s+story\b", re.IGNORECASE),
    re.compile(r"\bfinally\s+revealed\b", re.IGNORECASE),
    re.compile(r"\blesson\s+learned\b", re.IGNORECASE),
    re.compile(r"\bcaught\s+the\s+thieves\b", re.IGNORECASE),
    re.compile(r"\boutsmarted\b", re.IGNORECASE),
    re.compile(r"\bsuper\s+twist\b", re.IGNORECASE),
    re.compile(r"\bspoiler\b", re.IGNORECASE),
)

_MORAL_CHAPTER_HINTS = ("moral", "lesson", "finale", "closing", "takeaway", "resolution", "epilogue")
_REVEAL_CHAPTER_HINTS = ("climax", "reveal", "twist", "turning point", "confession", "payoff", "victory")
_ACTION_CHAPTER_HINTS = ("action", "chase", "heist", "battle", "confrontation", "effort")
_PLAN_CHAPTER_HINTS = ("plan", "idea", "strategy", "scheme", "preparation", "spotting", "spark")
_SETUP_CHAPTER_HINTS = ("setup", "world", "intro", "context", "midnight problem", "arrival", "opening")
_HOOK_CHAPTER_HINTS = ("hook", "cold open", "teaser", "interrupt")

_PHYSICAL_ACTIONS: dict[str, str] = {
    "digging": "character physically digging earth with clear hand-tool motion",
    "carrying": "character gripping and carrying weight with bent elbows and posture",
    "pouring": "tilted container pouring liquid clearly with visible stream",
    "drawing water": "pulling bucket rope hand-over-hand over stone well rim",
    "running": "dynamic mid-stride running pose with trailing fabric motion",
    "hiding": "crouched figure partially concealed behind shadow/foliage",
    "lifting": "muscular upward lifting stance holding object firmly with both hands",
    "throwing": "extended arm follow-through releasing object in motion",
    "opening": "hands prying open hinged lid or wooden door with interior light",
    "whispering": "two characters leaning close with cupped hand near ear",
    "sleeping": "resting character in prone calm posture under woven blanket",
    "climbing": "hands and boots gripping rock ledge / ladder in upward climb",
    "sailing": "vessel gliding across sculpted waves with billowing sail",
    "painting": "hand holding brush applying pigment strokes onto canvas",
    "writing": "quill or pen touching open scroll/parchment on table",
    "splashing": "droplets arcing through sunlit air around active movement",
    "dragging": "straining backward posture pulling heavy rope or trunk",
}

_DAY_KEYWORDS = ("bright noon", "sunny daytime", "broad daylight", "blazing midday sun")
_NIGHT_KEYWORDS = ("night", "midnight", "darkness", "starlight", "moonlight", "torchlight", "twilight", "lantern-lit")


def infer_beat_stage(index: int, total: int, chapter: str = "", narration: str = "") -> str:
    """Determine canonical beat stage from story position, chapter title, and narration cues."""
    ch_low = (chapter or "").strip().lower()
    if index == 0 or any(k in ch_low for k in _HOOK_CHAPTER_HINTS):
        return "Hook"
    if total >= 2 and index == total - 1 and any(k in ch_low for k in _MORAL_CHAPTER_HINTS):
        return "Moral"
    if any(k in ch_low for k in _MORAL_CHAPTER_HINTS) and index >= max(1, total - 2):
        return "Moral"
    if any(k in ch_low for k in _REVEAL_CHAPTER_HINTS) and index >= max(1, total // 2):
        return "Reveal"
    if any(k in ch_low for k in _ACTION_CHAPTER_HINTS):
        return "Action"
    if any(k in ch_low for k in _PLAN_CHAPTER_HINTS) and index < max(2, int(total * 0.65)):
        return "Plan"
    if any(k in ch_low for k in _SETUP_CHAPTER_HINTS) and index <= max(1, total // 3):
        return "Setup"

    ratio = index / max(1, total - 1)
    if ratio <= 0.08:
        return "Hook"
    if ratio <= 0.28:
        return "Setup"
    if ratio <= 0.46:
        return "Plan"
    if ratio <= 0.72:
        return "Action"
    if ratio <= 0.90:
        return "Reveal"
    return "Moral"


def detect_early_spoiler_leaks(scenes: Iterable[SceneSpec]) -> list[dict]:
    """Identify scenes in early beats (Hook/Setup/Plan) that contain premature climax/moral spoilers."""
    leaks: list[dict] = []
    scene_list = list(scenes)
    for sc in scene_list:
        stage = getattr(sc, "beat_stage", "Action") or "Action"
        if BEAT_STAGE_ORDER.get(stage, 3) > BEAT_STAGE_ORDER["Plan"]:
            continue
        narr = getattr(sc, "narration", "") or ""
        matched = [pat.pattern for pat in _EARLY_SPOILER_PATTERNS if pat.search(narr)]
        if matched:
            leaks.append({
                "scene_id": sc.scene_id,
                "beat_stage": stage,
                "matched_patterns": matched,
                "narration_excerpt": narr[:120],
            })
    return leaks


def _strip_early_spoiler_clauses(text: str) -> str:
    cleaned = text
    for pat in _EARLY_SPOILER_PATTERNS:
        cleaned = pat.sub("before the secret unfolded", cleaned)
    return " ".join(cleaned.split()).strip()


def assign_and_order_beats(scenes: list[SceneSpec], enforce_order: bool = True) -> list[SceneSpec]:
    """Assign canonical `Hook -> Setup -> Plan -> Action -> Reveal -> Moral` beat stages,
    sort monotonically if `enforce_order=True`, and neutralize premature climax leaks in early beats.
    """
    if not scenes:
        return []

    total = len(scenes)
    enriched: list[tuple[int, int, SceneSpec]] = []
    valid_stages = set(CANONICAL_BEAT_STAGES)
    for idx, sc in enumerate(scenes):
        copy_sc = sc.model_copy(deep=True)
        existing_stage = getattr(copy_sc, "beat_stage", None)
        # Preserve an explicit caller-set stage unless it's unset/default "Action" on edge positions
        if existing_stage in valid_stages and (
            existing_stage != "Action" or infer_beat_stage(idx, total, copy_sc.chapter, copy_sc.narration) == "Action"
        ):
            stage = existing_stage
        else:
            stage = infer_beat_stage(idx, total, copy_sc.chapter, copy_sc.narration)
        copy_sc.beat_stage = stage
        copy_sc.camera_move = copy_sc.camera_move or CAMERA_MOVEMENTS[idx % len(CAMERA_MOVEMENTS)]
        enriched.append((BEAT_STAGE_ORDER[stage], idx, copy_sc))

    if enforce_order:
        enriched.sort(key=lambda item: (item[0], item[1]))

    ordered: list[SceneSpec] = []
    for new_id, (_, _, sc) in enumerate(enriched, start=1):
        sc.scene_id = new_id
        # Prevent climax/moral spoiler phrases from appearing inside Hook/Setup/Plan beats
        if BEAT_STAGE_ORDER.get(sc.beat_stage, 3) <= BEAT_STAGE_ORDER["Plan"]:
            for pat in _EARLY_SPOILER_PATTERNS:
                if pat.search(sc.narration or ""):
                    sc.narration = _strip_early_spoiler_clauses(sc.narration)
                    warnings = list(sc.grounding_warnings or [])
                    note = "Early climax phrasing softened to preserve tension until Reveal beat."
                    if note not in warnings:
                        warnings.append(note)
                    sc.grounding_warnings = warnings
                    break
        ordered.append(sc)
    return ordered


def validate_beat_grounding(scene: SceneSpec) -> dict:
    """Check whether physical actions, time-of-day lighting, and key props in narration match `visual_prompt`."""
    narr = (scene.narration or "").strip()
    vis = (scene.visual_prompt or "").strip()
    n_low = narr.lower()
    v_low = vis.lower()

    warnings: list[str] = []
    patch_clauses: list[str] = []

    # 1. Day vs Night contradiction guard
    narr_is_night = any(re.search(rf"\b{re.escape(k)}\b", n_low) for k in ("night", "midnight", "darkness", "starlight", "moonlight"))
    vis_is_bright_day = any(k in v_low for k in _DAY_KEYWORDS)
    if narr_is_night and vis_is_bright_day:
        warnings.append("Time-of-day contradiction: narration describes night/midnight while visual says bright daytime.")
        patch_clauses.append("nocturnal moonlight and warm lantern illumination matching night narration")

    narr_is_day = any(k in n_low for k in ("morning", "sunrise", "noon", "daylight", "afternoon"))
    vis_is_midnight = "pitch-black midnight" in v_low
    if narr_is_day and vis_is_midnight:
        warnings.append("Time-of-day contradiction: narration describes daytime while visual specifies pitch-black midnight.")
        patch_clauses.append("natural daylight matching spoken narration")

    # 2. Physical action verb alignment
    for verb, vis_phrase in _PHYSICAL_ACTIONS.items():
        if re.search(rf"\b{re.escape(verb)}\b", n_low):
            verb_root = verb.split()[0][:5]
            if verb_root not in v_low and verb not in v_low:
                warnings.append(f"Action grounding gap: narration states '{verb}', ensure visual explicitly shows that physical action.")
                patch_clauses.append(vis_phrase)

    # 3. Prop holding vs empty-hands contradiction
    narr_heavy_prop = any(k in n_low for k in ("trunk", "chest", "mountain", "bucket", "lantern", "bow", "scroll", "pot"))
    if narr_heavy_prop and "empty hands" in v_low:
        warnings.append("Prop contradiction: narration describes carrying/using a physical prop while visual states empty hands.")
        patch_clauses.append("character hands firmly gripping the referenced story prop cleanly")

    # 4. Physical/plot reality guard (e.g. bailing water from a well into a garden vs pouring water onto open chest of stones)
    mentions_well_garden = ("well" in n_low and ("garden" in n_low or "plant" in n_low or "water" in n_low or "bail" in n_low))
    vis_bad_chest_pour = any(k in v_low for k in ("pouring water onto", "dumping water on", "splashing onto")) and any(
        k in v_low for k in ("chest", "trunk", "stones", "rocks")
    )
    if (mentions_well_garden and vis_bad_chest_pour) or ("chest of stones" in v_low and "well" in n_low):
        warnings.append(
            "Plot/physical reality contradiction: narration describes bailing water from well into garden, not pouring water onto a chest of stones."
        )
        patch_clauses.append("bailing water from stone well into garden beds")

    return {
        "ok": len(warnings) == 0,
        "warnings": warnings,
        "suggested_patch": "; ".join(dict.fromkeys(patch_clauses)),
    }


def ground_scene_visual_to_narration(scene: SceneSpec) -> SceneSpec:
    """Attach missing physical action cues and flag contradictions cleanly on `SceneSpec`."""
    copy_sc = scene.model_copy(deep=True)
    report = validate_beat_grounding(copy_sc)
    copy_sc.grounding_warnings = report["warnings"]
    if report["suggested_patch"]:
        vis = copy_sc.visual_prompt.strip().rstrip(".")
        # Remove conflicting daytime tag if night narration was contradicted
        if any("night/midnight" in w for w in report["warnings"]):
            for day_kw in _DAY_KEYWORDS:
                vis = re.sub(re.escape(day_kw), "moonlit night scene", vis, flags=re.IGNORECASE)
        if "empty hands" in vis.lower():
            vis = re.sub(r"\bempty hands\b", "hands holding the story prop", vis, flags=re.IGNORECASE)
        if any("chest of stones" in w for w in report["warnings"]):
            vis = re.sub(
                r"(?:pouring|dumping|splashing)\s+water\s+(?:onto|on)\s+(?:an?\s+open\s+)?(?:chest|trunk)(?:\s+of\s+stones)?",
                "bailing water from stone well into garden beds",
                vis,
                flags=re.IGNORECASE,
            )
        copy_sc.visual_prompt = f"{vis}. Physical action focus: {report['suggested_patch']}."
        # Re-verify after automatic patch
        recheck = validate_beat_grounding(copy_sc)
        copy_sc.grounding_ok = recheck["ok"]
        copy_sc.grounding_warnings = recheck["warnings"]
    else:
        copy_sc.grounding_ok = True
    return copy_sc


def slice_scene_into_micro_shots(
    scene: SceneSpec,
    phrase_windows: list[tuple[float, float]] | None = None,
    min_sec: float = 3.0,
    max_sec: float = 5.0,
    character_locks: list[str] | None = None,
    prop_locks: list[str] | None = None,
) -> list[MicroShotSpec]:
    """Slice a scene duration into dynamic 3-5s micro-shots with distinct rotating camera moves.

    - If `phrase_windows` are supplied, segments align to speech pauses and split any segment
      longer than `max_sec` into balanced sub-windows `<= max_sec`.
    - No two consecutive micro-shots share the same `camera_move`.
    """
    min_d = max(1.0, float(min_sec))
    max_d = max(min_d, float(max_sec))
    total_dur = max(0.5, float(scene.locked_audio_duration_sec or scene.estimated_duration_sec or 4.0))

    raw_spans: list[tuple[float, float]] = []
    if phrase_windows:
        for st, en in phrase_windows:
            seg_d = float(en) - float(st)
            if seg_d <= 0.15:
                continue
            if seg_d <= max_d:
                raw_spans.append((round(float(st), 3), round(float(en), 3)))
            else:
                n_parts = max(2, int(math.ceil(seg_d / max_d)))
                part_d = seg_d / n_parts
                for p_i in range(n_parts):
                    p_st = float(st) + p_i * part_d
                    p_en = float(en) if p_i == n_parts - 1 else float(st) + (p_i + 1) * part_d
                    raw_spans.append((round(p_st, 3), round(p_en, 3)))

    if not raw_spans:
        if total_dur <= max_d:
            raw_spans = [(0.0, round(total_dur, 3))]
        else:
            # Choose shot count so average shot length stays naturally inside [min_d, max_d]
            n_shots = max(2, int(math.ceil(total_dur / max_d)))
            step = total_dur / n_shots
            raw_spans = [
                (round(i * step, 3), round(total_dur if i == n_shots - 1 else (i + 1) * step, 3))
                for i in range(n_shots)
            ]

    # Merge tiny trailing slivers if possible without breaking max_d
    merged: list[tuple[float, float]] = []
    for st, en in raw_spans:
        if merged and (en - st) < min_d * 0.65 and (en - merged[-1][0]) <= max_d:
            merged[-1] = (merged[-1][0], en)
        else:
            merged.append((st, en))

    cam_offset = (scene.scene_id - 1) % len(CAMERA_MOVEMENTS)
    last_cam: str | None = None
    shots: list[MicroShotSpec] = []
    n_total = len(merged)

    for idx, (st, en) in enumerate(merged):
        dur = round(max(0.25, en - st), 3)
        cam = CAMERA_MOVEMENTS[(cam_offset + idx) % len(CAMERA_MOVEMENTS)]
        if cam == last_cam:
            cam = CAMERA_MOVEMENTS[(cam_offset + idx + 1) % len(CAMERA_MOVEMENTS)]
        last_cam = cam

        angle_cue = {
            "push_in": "intimate medium close-up pushing inward",
            "pan_right": "horizontal pan right across action plane",
            "over_shoulder": "over-the-shoulder framing linking subject gaze to action target",
            "reaction_cut": "crisp close reaction shot capturing facial emotion",
            "tilt_up": "upward tilt emphasizing vertical scale and emotion",
            "pull_out": "smooth pull-back revealing surrounding environment",
            "pan_left": "lateral track left keeping subject sharp",
            "tracking": "dynamic tracking shot following physical motion",
        }.get(cam, "smooth cinematic framing")

        shot_vis = f"{scene.visual_prompt.rstrip(' .')}. Shot {idx + 1}/{n_total} framing: {angle_cue}."
        shots.append(
            MicroShotSpec(
                shot_id=f"s{scene.scene_id:03d}_sh{idx + 1:02d}",
                scene_id=scene.scene_id,
                start_sec=round(st, 3),
                end_sec=round(en, 3),
                duration_sec=dur,
                camera_move=cam,
                visual_prompt=shot_vis,
                character_locks=list(character_locks or []),
                prop_locks=list(prop_locks or getattr(scene, "props", []) or []),
                status="pending",
            )
        )
    return shots
