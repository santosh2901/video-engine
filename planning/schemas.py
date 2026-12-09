"""Strict Pydantic v2 Schemas for 1–30 Minute Long-Form Video, Hooks, Shorts/Reels, and Thumbnails."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator

VisualTier = Literal["parallax_25d", "standard_video", "hero_video"]
BeatStage = Literal["Hook", "Setup", "Plan", "Action", "Reveal", "Moral"]


class MicroShotSpec(BaseModel):
    shot_id: str = Field(..., min_length=2)
    scene_id: int = Field(..., ge=1)
    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: float = Field(default=4.0, gt=0.0)
    duration_sec: float = Field(..., gt=0.2, le=5.5)
    camera_move: str = Field(default="push_in")
    visual_prompt: str = Field(..., min_length=5)
    character_locks: list[str] = Field(default_factory=list)
    prop_locks: list[str] = Field(default_factory=list)
    motion_score: float | None = Field(default=None)
    motion_warning: bool = Field(default=False)
    status: str = Field(default="pending")
    keyframe_status: str = Field(default="pending")
    keyframe_path: str | None = Field(default=None)


class PropSpec(BaseModel):
    prop_id: str = Field(..., min_length=2)
    name: str
    visual_dna: str
    negative_constraints: list[str] = Field(default_factory=list)


class HookVariant(BaseModel):
    variant_id: int = Field(..., ge=1, description="1 = Primary Cold-Open, 2..4 = Swappable Alternatives")
    style: str = Field(..., description="Hook archetype (e.g. High-Stakes Teaser, Pattern Interrupt)")
    cold_open_narration: str = Field(..., min_length=5, description="0:00-0:30 spoken cold-open hook")
    visual_prompt: str = Field(..., min_length=10, description="High-impact 16:9 visual keyframe prompt")
    on_screen_text: str = Field(..., description="Short punchy 2-5 word pattern-interrupt text")
    estimated_sec: float = Field(default=24.0, ge=5.0, le=45.0)


class SceneSpec(BaseModel):
    scene_id: int = Field(..., ge=1)
    chapter: str = Field(default="Act 1")
    beat_stage: str = Field(default="Action")
    camera_move: str = Field(default="push_in")
    visual_tier: VisualTier = Field(default="parallax_25d")
    narration: str = Field(..., min_length=1)
    visual_prompt: str = Field(..., min_length=10)
    motion_prompt: str = Field(..., min_length=5)
    estimated_duration_sec: float = Field(..., gt=0.5)
    locked_audio_duration_sec: float | None = Field(default=None)
    source_ref: str | None = Field(default=None)
    props: list[str] = Field(default_factory=list)
    sub_shots: list[MicroShotSpec] = Field(default_factory=list)
    grounding_ok: bool = Field(default=True)
    grounding_warnings: list[str] = Field(default_factory=list)


class ChapterMark(BaseModel):
    timestamp_mmss: str
    start_sec: float = Field(..., ge=0.0)
    title: str


class ShortClipSpec(BaseModel):
    clip_id: int = Field(..., ge=1)
    title: str
    target_duration_sec: float = Field(default=42.0, ge=25.0, le=59.0)
    hook_text_overlay: str = Field(..., description="Bold 3-second visual title card text")
    hook_narration: str = Field(..., description="Spoken 0-3s hook line")
    source_scene_ids: list[int] = Field(default_factory=list)
    vertical_narration: str = Field(..., min_length=10)
    vertical_visual_prompts: list[str] = Field(default_factory=list)
    youtube_shorts_title: str
    youtube_shorts_description: str
    instagram_reels_caption: str
    instagram_hashtags: list[str] = Field(default_factory=list)


class ThumbnailConcept(BaseModel):
    concept_id: int = Field(..., ge=1)
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    overlay_text: str = Field(..., description="Short 2-4 word high-contrast overlay text")
    image_prompt: str = Field(..., min_length=15)
    focal_rule: str = Field(default="Rule of thirds — expressive subject right, bold text upper-left")
    accent_color_hex: str = Field(default="#FFB800")

    @field_validator("overlay_text")
    @classmethod
    def _cap_words(cls, v: str) -> str:
        words = v.strip().split()
        return " ".join(words[:5]) if len(words) > 5 else v.strip()


class ProjectBlueprint(BaseModel):
    project_id: str
    title: str
    language: str = Field(default="en")
    visual_style: str = Field(default="Pixar 3D animated cinematic storytelling, volumetric lighting, 16:9")
    target_duration_minutes: float = Field(..., ge=1.0, le=30.0)
    wpm: int = Field(default=145, ge=60, le=320)
    selected_hook_index: int = Field(default=0, ge=0)
    cold_open_hooks: list[HookVariant] = Field(..., min_length=4)
    scenes: list[SceneSpec] = Field(..., min_length=3)
    chapters: list[ChapterMark] = Field(default_factory=list)
    seo_title_variants: list[str] = Field(..., min_length=3)
    youtube_description: str
    youtube_tags: list[str] = Field(default_factory=list)
    shorts_and_reels: list[ShortClipSpec] = Field(..., min_length=2, max_length=5)
    youtube_thumbnails: list[ThumbnailConcept] = Field(..., min_length=3)
    vertical_covers: list[ThumbnailConcept] = Field(..., min_length=1)
    prop_registry: list[PropSpec] = Field(default_factory=list)
    language_locked: bool = Field(default=True)
    style_id: str = Field(default="pixar_3d")

    @property
    def total_estimated_duration_sec(self) -> float:
        return round(sum(s.locked_audio_duration_sec or s.estimated_duration_sec for s in self.scenes), 2)
