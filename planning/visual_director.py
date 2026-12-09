"""4-Mode Multi-Style Visual Director (`photoreal_cinema`, `pixar_3d`, `japanese_anime`, `2d_cartoon`).

Injects style-calibrated lighting, shading, color/lens rules, and strict negative constraints
against character clones, missing facial traits, floating props, and cross-style visual drift.
"""
from __future__ import annotations

from planning.character_bible import ANTI_DRIFT_NEGATIVE_CONSTRAINTS, STRONG_NEGATIVE_PROMPT

VISUAL_STYLE_DIRECTORS: dict[str, dict] = {
    "photoreal_cinema": {
        "style_id": "photoreal_cinema",
        "label": "Photoreal Cinema",
        "lighting": "natural motivated golden-hour & practical key lighting with soft tungsten fill and realistic bounce shadow",
        "shading": "physically accurate subsurface skin pores, authentic fabric weave, weathered brass and natural stone reflectance",
        "color_lens": "35mm anamorphic prime lens, shallow f/2.0 depth of field, subtle organic film grain, rich Kodak-style highlight rolloff, 16:9",
        "negative_constraints": (
            "cartoon outline, anime cel shading, plastic 3D toy render, watercolor smudge, flat vector illustration, "
            "over-airbrushed skin, glowing neon cyberpunk haze"
        ),
    },
    "pixar_3d": {
        "style_id": "pixar_3d",
        "label": "Pixar 3D",
        "lighting": "warm sculpted key light with crisp ocular catchlights, volumetric sunbeams, and expressive rim separation",
        "shading": "tactile Pixar-grade 3D feature shaders, soft stylized skin subsurface, finely woven silk & carved timber materials",
        "color_lens": "50mm cinema framing, warm storybook amber-and-indigo color harmony, clean medium close-up depth, 16:9",
        "negative_constraints": (
            "flat 2D vector outline, harsh monochrome sketch, uncanny valley photoreal pores, muddy low-poly mesh, anime flat cel shadow"
        ),
    },
    "japanese_anime": {
        "style_id": "japanese_anime",
        "label": "Japanese Anime",
        "lighting": "luminous painted sky backlighting, crisp silhouette rim highlights, gentle drifting dust motes",
        "shading": "theatrical Japanese anime hand-inked variable linework with two-tone cel shading and painterly gouache backdrops",
        "color_lens": "theatrical Makoto-style widescreen framing, vibrant atmospheric sky gradients, crisp expressive eyes, 16:9",
        "negative_constraints": (
            "3D CGI plastic toy render, photoreal skin pores, live-action camera bokeh, thick Western Sunday-funnies outline"
        ),
    },
    "2d_cartoon": {
        "style_id": "2d_cartoon",
        "label": "2D Cartoon",
        "lighting": "clear storybook key direction, bright readable warm highlights, soft graphic ambient bounce",
        "shading": "clean editorial 2D animation with uniform ink outlines, expressive bold silhouettes, and harmonious planar shadow fills",
        "color_lens": "wide crisp 2D animation framing, curated warm-ochre and slate palette, clean legibility at 1080p, 16:9",
        "negative_constraints": (
            "3D octane render, photoreal skin wrinkles, uncanny realism, anime speedlines clutter, noisy grunge texture"
        ),
    },
}

_LABEL_ALIASES: dict[str, str] = {
    "photoreal_cinema": "photoreal_cinema",
    "photoreal cinema": "photoreal_cinema",
    "cinematic film": "photoreal_cinema",
    "photoreal": "photoreal_cinema",
    "35mm film": "photoreal_cinema",
    "pixar_3d": "pixar_3d",
    "pixar 3d": "pixar_3d",
    "3d pixar": "pixar_3d",
    "mythic epic": "pixar_3d",
    "japanese_anime": "japanese_anime",
    "japanese anime": "japanese_anime",
    "anime cinema": "japanese_anime",
    "anime": "japanese_anime",
    "2d_cartoon": "2d_cartoon",
    "2d cartoon": "2d_cartoon",
    "cartoon": "2d_cartoon",
    "2d animation": "2d_cartoon",
}


def list_visual_styles() -> list[dict]:
    """Return ordered metadata cards for all 4 Visual Director engines."""
    return [dict(v) for v in VISUAL_STYLE_DIRECTORS.values()]


def resolve_style_id(style_or_label: str | None) -> str:
    raw = (style_or_label or "").strip().lower()
    if raw in VISUAL_STYLE_DIRECTORS:
        return raw
    if raw in _LABEL_ALIASES:
        return _LABEL_ALIASES[raw]
    if "anime" in raw or "ghibli" in raw:
        return "japanese_anime"
    if "cartoon" in raw or "2d" in raw:
        return "2d_cartoon"
    if "photoreal" in raw or "35mm" in raw or "live action" in raw or "cinematic film" in raw:
        return "photoreal_cinema"
    return "pixar_3d"


def apply_style_director(
    visual_prompt: str,
    style_id: str = "pixar_3d",
    character_locks: list[str] | None = None,
    prop_locks: list[str] | None = None,
) -> dict:
    """Apply calibrated lighting, shading, color/lens grammar, and anti-drift negative constraints."""
    sid = resolve_style_id(style_id)
    spec = VISUAL_STYLE_DIRECTORS[sid]

    locks_clause_parts: list[str] = []
    if character_locks:
        locks_clause_parts.append(f"Locked characters: {', '.join(character_locks)}")
    if prop_locks:
        locks_clause_parts.append(f"Locked props: {', '.join(prop_locks)}")
    locks_suffix = f" {'. '.join(locks_clause_parts)}." if locks_clause_parts else ""

    directed_prompt = (
        f"[{spec['label']} Direction] {visual_prompt.strip().rstrip('.')}. "
        f"Lighting: {spec['lighting']}. "
        f"Shading: {spec['shading']}. "
        f"Lens & Color: {spec['color_lens']}."
        f"{locks_suffix} "
        "Keep facial traits, attire, and held props strictly consistent; zero duplicate clones."
    )
    negative = ", ".join(
        dict.fromkeys(
            part.strip()
            for part in f"{spec['negative_constraints']}, {ANTI_DRIFT_NEGATIVE_CONSTRAINTS}, {STRONG_NEGATIVE_PROMPT}".split(",")
            if part.strip()
        )
    )
    return {
        "style_id": sid,
        "label": spec["label"],
        "prompt": directed_prompt,
        "negative_prompt": negative,
        "lighting": spec["lighting"],
        "shading": spec["shading"],
        "color_lens": spec["color_lens"],
    }
