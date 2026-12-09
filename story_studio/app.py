"""Creator Studio — Editorial Video & Shorts Workbench (Colab + Hugging Face Ready)."""
from __future__ import annotations

import base64
import datetime
import io
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image

STUDIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = STUDIO_DIR.parent
for p_str in (str(ROOT_DIR), str(STUDIO_DIR)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

# Evict stale cached workspace modules once when a long-lived Streamlit server hot-reloads new code
_STUDIO_CODE_VERSION = "2026.12.07.v29"
if getattr(sys, "_creator_engine_ver", None) != _STUDIO_CODE_VERSION:
    for _mname in list(sys.modules.keys()):
        if _mname == "config" or _mname.startswith(("config.", "ingestion", "planning", "audio", "render")):
            sys.modules.pop(_mname, None)
    sys._creator_engine_ver = _STUDIO_CODE_VERSION  # type: ignore[attr-defined]

from audio import (
    BEAT_MOOD_PRESETS,
    LANGUAGE_LOCK_MODES,
    LyriaMusicGenerator,
    build_human_vo_filter_chain,
    extract_speech_phrase_windows,
    generate_locked_subtitles_srt,
    mix_vo_with_lyria_ducking,
    refine_human_voiceover_file,
    validate_human_vo_filter,
    validate_language_lock,
)
from config import (
    EXPORTS_DIR,
    LANGUAGES,
    PROJECTS_DIR,
    count_spoken_units,
    get_colab_config,
    get_hf_config,
    get_language_spec,
    is_cloud_api_allowed,
)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
from planning import (
    CANONICAL_BEAT_STAGES,
    ProjectBlueprint,
    VISUAL_STYLE_DIRECTORS,
    apply_style_director,
    assign_and_order_beats,
    delete_project_character,
    detect_early_spoiler_leaks,
    extract_project_heroes_from_sources,
    generate_project_blueprint,
    generate_youtube_seo_package,
    get_project_character_portrait_path,
    ground_scene_visual_to_narration,
    load_project_characters,
    recalculate_blueprint_timing,
    resolve_style_id,
    save_project_characters,
    slice_scene_into_micro_shots,
    upsert_project_character,
    validate_beat_grounding,
)
from render import (
    ColabRuntimeManager,
    ComputeRouter,
    DEFAULT_HERO_COUNT,
    DEFAULT_WORKER_SLUG,
    KeyframeApprovalRequiredError,
    KeyframeGateManager,
    ProjectRenderEngine,
    cancel_build_job_locally,
    cancel_kaggle_job_locally,
    cancel_local_job_locally,
    cleanup_temp_workspace_files,
    compute_live_eta_label,
    compute_queue_watchdog_state,
    delete_project_workspace,
    duplicate_project_workspace,
    estimate_kaggle_minutes,
    export_wan22_kaggle_notebook,
    generate_episode_run_report,
    get_kaggle_status_and_quota,
    launch_detached_kaggle_auto_job,
    launch_detached_local_stitch,
    launch_detached_project_build,
    load_project_draft,
    prepare_project_from_kaggle_zip,
    read_build_job_state,
    read_kaggle_job_state,
    read_local_job_state,
    rename_project_workspace,
    resume_kaggle_job_tracking,
    retry_kaggle_job,
    sanitize_kernel_slug,
    save_kaggle_credentials,
    save_project_draft,
    start_kaggle_browser_oauth,
)

st.set_page_config(
    page_title="Creator Studio",
    page_icon=":material/movie_edit:",
    layout="wide",
)

INSPIRATION_DIR = ROOT_DIR / "assets" / "inspiration_previews"
SUPPORTED_SOURCE_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp",
    ".pdf", ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4",
    ".txt", ".srt", ".vtt",
}

STUDIO_TABS = ["1. Create", "2. Story & Cast", "3. Render", "4. Watch & Post"]

STYLE_PRESETS: dict[str, str] = {
    "3D Pixar": "Pixar 3D animated cinematic feature film, expressive characters, rich volumetric lighting, 16:9",
    "Mythic Epic": "Epic mythological Pixar-grade 3D animation, divine golden aura, lush textures, dramatic lighting, 16:9",
    "Anime Cinema": "High-detail anime feature film, vibrant skies, emotional lighting, crisp linework, 16:9",
    "Cyberpunk Neon": "Futuristic rainy cyberpunk 3D cinema, neon reflections, glowing holograms, bold contrast, 16:9",
    "Cinematic Film": "Ultra-cinematic 35mm film look, natural skin tones, shallow depth of field, volumetric light, 16:9",
}

DURATION_OPTIONS: dict[str, int] = {
    "2 min": 2,
    "3 min": 3,
    "4 min": 4,
    "5 min": 5,
    "10 min": 10,
    "15 min": 15,
    "20 min": 20,
    "30 min": 30,
}

HERO_CLIP_OPTIONS: dict[str, int] = {
    "0 Clips (Fast 2.5D)": 0,
    "3 Clips ($0)": 3,
    "6 Clips ($0)": 6,
    "10 Clips ($0)": 10,
}

INSPIRATION_CARDS: list[dict] = [
    {
        "id": "myth_hanuman",
        "title": "Epic Mythology Adventure",
        "prompt": "Hanuman leaps across the ocean to Lanka at golden sunrise, 3D Pixar lighting",
        "badge": "5 min • 1080p",
        "duration_label": "5 min",
        "style_label": "3D Pixar",
        "gradient": "linear-gradient(135deg, #9A3412 0%, #B45309 60%, #78350F 100%)",
        "tag": "Mythic",
    },
    {
        "id": "space_mars",
        "title": "Space Explorer Odyssey",
        "prompt": "An astronaut discovers glowing crystal ruins on Mars at sunset, cinematic camera sweep",
        "badge": "3 min • 1080p",
        "duration_label": "3 min",
        "style_label": "3D Pixar",
        "gradient": "linear-gradient(135deg, #292524 0%, #44403C 60%, #9A3412 100%)",
        "tag": "Expedition",
    },
    {
        "id": "cyber_tokyo",
        "title": "Rainy Tokyo Prototype",
        "prompt": "Warm sodium streetlamps reflect on wet Tokyo alleys as a young inventor activates a bronze-and-glass scout drone",
        "badge": "2 min • 9:16 + 16:9",
        "duration_label": "2 min",
        "style_label": "Cyberpunk Neon",
        "gradient": "linear-gradient(135deg, #1C1917 0%, #57534E 60%, #B45309 100%)",
        "tag": "Urban Film",
    },
    {
        "id": "autumn_forest",
        "title": "Enchanted Autumn Forest",
        "prompt": "Golden leaves drifting through sunbeams as forest guardians awaken",
        "badge": "4 min • 1080p",
        "duration_label": "4 min",
        "style_label": "3D Pixar",
        "gradient": "linear-gradient(135deg, #14532D 0%, #3F6212 58%, #92400E 100%)",
        "tag": "Fable",
    },
]

# Editorial Daylight CSS: High-craft warm linen/stone aesthetic, crisp hairlines, functional micro-interactions
_EDITORIAL_STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

@keyframes csPanelReveal {
    from { opacity: 0; transform: translateY(4px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes csSkeletonSweep {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

/* Single-Page Studio over Continuous Plain Flowing Wave Canvas */
html,
body,
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main,
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
header[data-testid="stHeader"] {
    background: transparent !important;
    background-color: transparent !important;
    color: #0F172A !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

#cs-wave-bg-canvas {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    z-index: 0;
    pointer-events: none;
    display: block;
    transform: translate3d(0, 0, 0);
    background: linear-gradient(180deg, #0B1324 0%, #162442 56%, #243656 100%);
}

.stApp .main .block-container {
    position: relative;
    z-index: 2;
    padding-top: 1.4rem !important;
}

.cs-top-bar-card {
    background: rgba(15, 23, 42, 0.68);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 14px;
    padding: 12px 18px;
    box-shadow: 0 10px 28px rgba(9, 13, 24, 0.24);
}
.cs-top-bar-title {
    margin: 0;
    font-family: 'Newsreader', Georgia, serif;
    font-size: 32px;
    font-weight: 500;
    line-height: 1.1;
    letter-spacing: -0.02em;
    color: #FFFFFF !important;
    text-shadow: 0 2px 14px rgba(0, 0, 0, 0.45);
}
.cs-top-bar-sub,
.cs-top-bar-sub strong {
    margin: 4px 0 0 0;
    font-size: 13px;
    color: #F1F5F9 !important;
}

section[data-testid="stSidebar"] {
    background-color: rgba(255, 255, 255, 0.95) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-right: 1px solid rgba(255, 255, 255, 0.72) !important;
    color: #0F172A !important;
    z-index: 3 !important;
}

div[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stExpander"],
[data-testid="stAlert"] {
    background-color: rgba(255, 255, 255, 0.94) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-radius: 14px !important;
    border: 1px solid rgba(255, 255, 255, 0.78) !important;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.16) !important;
}

h1, h2, h3, h4, label, p, span {
    color: #0F172A;
}

/* Canvas-level headings sitting directly over the dark video backdrop */
.stApp .main .block-container h2,
.stApp .main .block-container h3,
.stApp .main .block-container h2 *,
.stApp .main .block-container h3 * {
    color: #FFFFFF !important;
    text-shadow: 0 2px 12px rgba(0, 0, 0, 0.75);
}
/* Headings inside frosted light containers/dialogs/expanders/sidebar snap back to dark ink */
div[data-testid="stVerticalBlockBorderWrapper"] h2,
div[data-testid="stVerticalBlockBorderWrapper"] h3,
div[data-testid="stVerticalBlockBorderWrapper"] h2 *,
div[data-testid="stVerticalBlockBorderWrapper"] h3 *,
[data-testid="stExpander"] h2,
[data-testid="stExpander"] h3,
[data-testid="stExpander"] h2 *,
[data-testid="stExpander"] h3 *,
[data-testid="stDialog"] h2,
[data-testid="stDialog"] h3,
[data-testid="stDialog"] h2 *,
[data-testid="stDialog"] h3 *,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h2 *,
section[data-testid="stSidebar"] h3 * {
    color: #0F172A !important;
    text-shadow: none !important;
}

/* Sleek Custom Sliders */
[data-testid="stSlider"] [role="slider"] {
    background-color: #B45309 !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.25) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div:nth-child(2) {
    background-color: #B45309 !important;
}

.stCaption, [data-testid="stCaptionContainer"] * {
    color: #57534E !important;
}

/* Text Inputs & Textareas */
[data-baseweb="textarea"],
[data-baseweb="input"],
textarea,
input[type="text"],
input[type="password"],
input[type="number"] {
    background-color: #FFFFFF !important;
    color: #1C1917 !important;
    opacity: 1 !important;
}
[data-baseweb="textarea"],
[data-baseweb="input"] {
    border: 1px solid #D6D3D1 !important;
    border-radius: 8px !important;
}
[data-baseweb="textarea"]:focus-within,
[data-baseweb="input"]:focus-within {
    border-color: #B45309 !important;
    box-shadow: 0 0 0 2px rgba(180, 83, 9, 0.14) !important;
}
textarea::placeholder,
input::placeholder {
    color: #78716C !important;
    opacity: 1 !important;
}

/* PRIMARY CTA BUTTONS — Tactile Terracotta Accent */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="baseButton-primary"],
button[kind="primaryFormSubmit"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
    background-color: #B45309 !important;
    background-image: none !important;
    color: #FFFFFF !important;
    border: 1px solid #92400E !important;
    opacity: 1 !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    transition: background-color 0.15s ease, transform 0.12s ease, box-shadow 0.15s ease !important;
}
button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] *,
button[data-testid="baseButton-primary"] *,
button[kind="primaryFormSubmit"] * {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    opacity: 1 !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="baseButton-primary"]:hover,
button[kind="primaryFormSubmit"]:hover {
    background-color: #92400E !important;
    color: #FFFFFF !important;
    opacity: 1 !important;
    box-shadow: 0 4px 12px rgba(146, 64, 14, 0.22) !important;
}
button[kind="primary"]:hover *,
button[data-testid="stBaseButton-primary"]:hover *,
button[data-testid="baseButton-primary"]:hover * {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    opacity: 1 !important;
}
button[kind="primary"]:active,
button[data-testid="stBaseButton-primary"]:active {
    transform: translateY(1px) !important;
}
button[kind="primary"]:focus-visible,
button[data-testid="stBaseButton-primary"]:focus-visible {
    outline: 2px solid #B45309 !important;
    outline-offset: 2px !important;
}
button[kind="primary"]:disabled,
button[data-testid="stBaseButton-primary"]:disabled {
    background-color: #E7E5E4 !important;
    border-color: #D6D3D1 !important;
    color: #78716C !important;
    opacity: 1 !important;
    box-shadow: none !important;
    transform: none !important;
}
button[kind="primary"]:disabled *,
button[data-testid="stBaseButton-primary"]:disabled * {
    color: #78716C !important;
    fill: #78716C !important;
}

/* SECONDARY / TERTIARY / DOWNLOAD BUTTONS */
button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
button[data-testid="baseButton-secondary"],
button[kind="tertiary"],
button[data-testid="stBaseButton-tertiary"],
[data-testid="stDownloadButton"] button,
[data-testid="stPopover"] > div > button,
[data-testid="stPopover"] button {
    background-color: #FFFFFF !important;
    color: #1C1917 !important;
    border: 1px solid #D6D3D1 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    transition: background-color 0.14s ease, border-color 0.14s ease, transform 0.12s ease !important;
}
button[kind="secondary"] *,
button[data-testid="stBaseButton-secondary"] *,
button[data-testid="baseButton-secondary"] *,
button[kind="tertiary"] *,
button[data-testid="stBaseButton-tertiary"] *,
[data-testid="stDownloadButton"] button *,
[data-testid="stPopover"] button * {
    color: #1C1917 !important;
    fill: #1C1917 !important;
    opacity: 1 !important;
}
button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover,
button[data-testid="baseButton-secondary"]:hover,
button[kind="tertiary"]:hover,
button[data-testid="stBaseButton-tertiary"]:hover,
[data-testid="stDownloadButton"] button:hover,
[data-testid="stPopover"] > div > button:hover,
[data-testid="stPopover"] button:hover {
    background-color: #F5F2EB !important;
    color: #1C1917 !important;
    border-color: #A8A29E !important;
    opacity: 1 !important;
}
button[kind="secondary"]:active,
button[data-testid="stBaseButton-secondary"]:active {
    transform: translateY(1px) !important;
}
button[kind="secondary"]:disabled,
button[data-testid="stBaseButton-secondary"]:disabled {
    background-color: #F5F5F4 !important;
    color: #A8A29E !important;
    border-color: #E7E5E4 !important;
    opacity: 1 !important;
}

/* SELECTBOXES, NUMBER INPUTS & POPOVERS */
[data-baseweb="select"],
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #1C1917 !important;
    border-color: #D6D3D1 !important;
    border-radius: 8px !important;
    opacity: 1 !important;
}
[data-baseweb="select"]:hover,
[data-baseweb="select"]:hover > div,
[data-baseweb="select"]:focus-within > div {
    background-color: #FAF9F6 !important;
    color: #1C1917 !important;
    border-color: #B45309 !important;
    opacity: 1 !important;
}
[data-baseweb="select"] div,
[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-baseweb="select"] > div > div:last-child {
    background-color: transparent !important;
    color: #1C1917 !important;
    opacity: 1 !important;
}
[data-baseweb="select"] svg,
[data-testid="stSelectbox"] svg {
    background-color: transparent !important;
    color: #44403C !important;
    fill: #44403C !important;
    opacity: 1 !important;
}
[data-testid="stNumberInput"] > div,
[data-testid="stNumberInputContainer"] {
    background-color: #FFFFFF !important;
    border-color: #D6D3D1 !important;
    border-radius: 8px !important;
}
[data-testid="stNumberInput"] button,
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"],
[data-testid="stNumberInputContainer"] button {
    background-color: #FAF9F6 !important;
    color: #1C1917 !important;
    border-left: 1px solid #D6D3D1 !important;
    opacity: 1 !important;
}
[data-testid="stNumberInput"] button:hover {
    background-color: #FEF3C7 !important;
    color: #92400E !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[data-testid="stMainMenuPopover"],
[data-testid="stMainMenuList"],
[role="listbox"] {
    background-color: #FFFFFF !important;
    color: #1C1917 !important;
    border: 1px solid #D6D3D1 !important;
    border-radius: 10px !important;
}
[role="option"] {
    background-color: #FFFFFF !important;
    color: #1C1917 !important;
    opacity: 1 !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
    background-color: #F5F2EB !important;
    color: #1C1917 !important;
    opacity: 1 !important;
}

/* SEGMENTED CONTROLS & TABS */
[data-testid="stButtonGroup"],
[data-testid="stButtonGroup"] > div {
    background-color: rgba(255, 255, 255, 0.94) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.78) !important;
    border-radius: 10px !important;
    padding: 3px !important;
    gap: 5px !important;
}
[data-testid="stButtonGroup"] button,
button[kind="segmented_control"],
button[data-testid="stBaseButton-segmented_control"],
[data-testid="stSegmentedControl"] button,
[data-baseweb="tab"] {
    background-color: transparent !important;
    color: #44403C !important;
    border: 1px solid transparent !important;
    border-radius: 7px !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
[data-testid="stButtonGroup"] button *,
button[kind="segmented_control"] *,
button[data-testid="stBaseButton-segmented_control"] *,
[data-testid="stSegmentedControl"] button *,
[data-baseweb="tab"] * {
    color: #44403C !important;
    fill: #44403C !important;
    opacity: 1 !important;
}
[data-testid="stButtonGroup"] button:hover,
button[kind="segmented_control"]:hover,
button[data-testid="stBaseButton-segmented_control"]:hover,
[data-testid="stSegmentedControl"] button:hover,
[data-baseweb="tab"]:hover {
    background-color: #F1EFEA !important;
    color: #1C1917 !important;
    border-color: #D6D3D1 !important;
    opacity: 1 !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"],
button[kind="segmented_controlActive"],
button[data-testid="stBaseButton-segmented_controlActive"],
button[kind="segmented_controlActive"]:hover,
button[data-testid="stBaseButton-segmented_controlActive"]:hover,
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[aria-pressed="true"],
[data-baseweb="tab"][aria-selected="true"] {
    background-color: #1C1917 !important;
    background-image: none !important;
    color: #FFFFFF !important;
    border-color: #1C1917 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"] *,
[data-testid="stButtonGroup"] button[aria-pressed="true"] *,
button[kind="segmented_controlActive"] *,
button[data-testid="stBaseButton-segmented_controlActive"] *,
button[kind="segmented_controlActive"]:hover *,
button[data-testid="stBaseButton-segmented_controlActive"]:hover *,
[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
[data-testid="stSegmentedControl"] button[aria-pressed="true"] *,
[data-baseweb="tab"][aria-selected="true"] * {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    opacity: 1 !important;
}

/* ALERTS */
[data-testid="stAlert"],
[data-testid="stAlertContainer"] {
    background-color: #FAF9F6 !important;
    border: 1px solid #D6D3D1 !important;
    border-radius: 10px !important;
    color: #1C1917 !important;
    opacity: 1 !important;
}
[data-testid="stAlert"] *,
[data-testid="stAlertContainer"] *,
[data-testid="stAlertContent"] *,
[data-testid="stAlertTitle"] {
    color: #1C1917 !important;
    opacity: 1 !important;
}
[data-testid="stAlertDynamicIcon"],
[data-testid="stAlertDynamicIcon"] * {
    color: #B45309 !important;
    fill: #B45309 !important;
}

/* EXPANDERS & DIALOGS */
[data-testid="stExpander"],
[data-testid="stExpanderDetails"],
[data-testid="stStatusWidget"],
[data-testid="stDialog"] [role="dialog"],
[role="dialog"] {
    background-color: #FFFFFF !important;
    border-color: #E7E5E4 !important;
    color: #1C1917 !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:hover {
    background-color: #FAF9F6 !important;
    color: #1C1917 !important;
    border-radius: 10px !important;
}

/* CHECKBOXES & PROGRESS */
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] label p {
    color: #1C1917 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}
[data-testid="stCheckbox"] input:checked + div,
[data-testid="stCheckbox"] [aria-checked="true"] > div:first-child {
    background-color: #B45309 !important;
    border-color: #B45309 !important;
}
[data-testid="stProgress"] [role="progressbar"] > div {
    background-color: #E7E5E4 !important;
}
[data-testid="stProgress"] [role="progressbar"] > div > div {
    background-color: #B45309 !important;
    background-image: none !important;
}

/* FILE UPLOADER DROPZONE */
[data-testid="stFileUploaderDropzone"] {
    background-color: #FAF9F6 !important;
    border: 1px dashed #A8A29E !important;
    color: #1C1917 !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] small {
    display: none !important;
}

/* EDITORIAL HEADER MASTHEAD (Translucent Cinema Glass over Live Video) */
.cs-editorial-masthead {
    position: relative;
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 14px;
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.28);
    box-shadow: 0 18px 42px rgba(15, 23, 42, 0.30);
}
.cs-masthead-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #FDE68A !important;
    margin-bottom: 6px;
}
.cs-masthead-title {
    margin: 0 0 6px 0;
    font-family: 'Newsreader', Georgia, serif;
    font-size: 31px;
    font-weight: 500;
    line-height: 1.15;
    color: #FFFFFF !important;
    text-shadow: 0 2px 14px rgba(0, 0, 0, 0.45) !important;
    letter-spacing: -0.015em;
}
.cs-masthead-sub {
    margin: 0;
    max-width: 660px;
    font-size: 14.5px;
    line-height: 1.5;
    color: #F1F5F9 !important;
}

/* COMPUTE BAR & KPI STRIP */
.cs-compute-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: #FAF9F6;
    border: 1px solid #E7E5E4;
    border-radius: 10px;
    padding: 10px 14px;
    margin: 8px 0 4px 0;
}
.cs-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid #E7E5E4;
    background: #FFFFFF;
    color: #1C1917;
}
.cs-pill-ok {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #14532D;
}
.cs-pill-warn {
    background: #FFFBEB;
    border-color: #FDE68A;
    color: #92400E;
}
.cs-pill-bad {
    background: #FEF2F2;
    border-color: #FECACA;
    color: #991B1B;
}
.cs-kpi-card {
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.78);
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    border-radius: 10px;
    padding: 12px 15px;
}
.cs-kpi-label {
    font-size: 11px;
    font-weight: 700;
    color: #78716C;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 3px;
}
.cs-kpi-value {
    font-size: 21px;
    font-weight: 700;
    color: #1C1917;
    line-height: 1.2;
}
.cs-stepper {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 10px 0 6px 0;
}
.cs-step {
    background: #FAF9F6;
    border: 1px solid #E7E5E4;
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 12.5px;
    font-weight: 600;
    color: #57534E;
}
.cs-step-done {
    background: #ECFDF5;
    border-color: #A7F3D0;
    color: #14532D;
}
.cs-step-active {
    background: #FEF3C7;
    border-color: #FCD34D;
    color: #92400E;
}
.cs-skeleton {
    height: 14px;
    border-radius: 6px;
    background: linear-gradient(90deg, #F1EFEA 25%, #E7E5E4 50%, #F1EFEA 75%);
    background-size: 200% 100%;
    animation: csSkeletonSweep 1.6s ease-in-out infinite;
}
.cs-insp-art {
    position: relative;
    height: 86px;
    border-radius: 8px;
    margin-bottom: 10px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    padding: 10px 12px;
    overflow: hidden;
}
.cs-insp-badge {
    background: rgba(255, 255, 255, 0.94);
    color: #1C1917 !important;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
}
.cs-showcase-stage {
    position: relative;
    width: 100%;
    height: 175px;
    border-radius: 10px;
    overflow: hidden;
    background: #1C1917;
    margin-bottom: 8px;
}
.cs-showcase-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
}

@media (prefers-reduced-motion: reduce) {
    div[data-testid="stVerticalBlockBorderWrapper"],
    .cs-skeleton {
        animation: none !important;
    }
    button[kind="primary"],
    button[kind="secondary"] {
        transition: none !important;
    }
}
</style>
"""
st.markdown(_EDITORIAL_STUDIO_CSS, unsafe_allow_html=True)


def _render_continuous_wave_background() -> None:
    """Render one single continuous flowing wave canvas behind the single-page studio."""
    st.markdown('<canvas id="cs-wave-bg-canvas" aria-hidden="true"></canvas>', unsafe_allow_html=True)
    st.html(
        """
        <script>
        (function () {
          const win = window.parent || window;
          const doc = win.document || document;
          const canvas = doc.getElementById("cs-wave-bg-canvas") || document.getElementById("cs-wave-bg-canvas");
          if (!canvas) return;

          if (win.__csWaveRaf) {
            win.cancelAnimationFrame(win.__csWaveRaf);
            win.__csWaveRaf = null;
          }

          const ctx = canvas.getContext("2d");
          if (!ctx) return;

          const reduceMotion = win.matchMedia && win.matchMedia("(prefers-reduced-motion: reduce)").matches;
          if (typeof win.__csWavePhase !== "number") win.__csWavePhase = 0;

          function resize() {
            const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
            const w = Math.max(1, win.innerWidth || 1280);
            const h = Math.max(1, win.innerHeight || 720);
            if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
              canvas.width = Math.floor(w * dpr);
              canvas.height = Math.floor(h * dpr);
            }
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          }

          function drawFrame(t) {
            const w = Math.max(1, win.innerWidth || 1280);
            const h = Math.max(1, win.innerHeight || 720);

            const bg = ctx.createLinearGradient(0, 0, 0, h);
            bg.addColorStop(0, "#0B1324");
            bg.addColorStop(0.56, "#162442");
            bg.addColorStop(1, "#243656");
            ctx.fillStyle = bg;
            ctx.fillRect(0, 0, w, h);

            const glowX = w * (0.5 + 0.06 * Math.sin(t * 0.12));
            const glowY = h * 0.44;
            const mist = ctx.createRadialGradient(glowX, glowY, 12, glowX, glowY, Math.max(w, h) * 0.58);
            mist.addColorStop(0, "rgba(217, 119, 6, 0.14)");
            mist.addColorStop(0.45, "rgba(56, 102, 168, 0.12)");
            mist.addColorStop(1, "rgba(11, 19, 36, 0)");
            ctx.fillStyle = mist;
            ctx.fillRect(0, 0, w, h);

            const ribbons = [
              { baseY: 0.56, amp: 34, freq: 1.55, speed: 0.24, phase: 0.0, fill: "rgba(30, 58, 95, 0.46)" },
              { baseY: 0.65, amp: 42, freq: 1.95, speed: 0.31, phase: 1.3, fill: "rgba(23, 44, 78, 0.58)" },
              { baseY: 0.74, amp: 36, freq: 2.35, speed: 0.39, phase: 2.7, fill: "rgba(17, 32, 60, 0.72)" },
              { baseY: 0.84, amp: 26, freq: 2.85, speed: 0.47, phase: 4.1, fill: "rgba(11, 20, 40, 0.88)" },
            ];

            for (let i = 0; i < ribbons.length; i++) {
              const r = ribbons[i];
              ctx.fillStyle = r.fill;
              ctx.beginPath();
              ctx.moveTo(0, h);
              const step = Math.max(12, Math.floor(w / 72));
              for (let x = 0; x <= w + step; x += step) {
                const nx = (x / w) * Math.PI * r.freq;
                const y = h * r.baseY
                  + Math.sin(nx + t * r.speed + r.phase) * r.amp
                  + Math.cos(nx * 0.55 - t * (r.speed * 0.65) + r.phase) * (r.amp * 0.42);
                ctx.lineTo(x, y);
              }
              ctx.lineTo(w, h);
              ctx.closePath();
              ctx.fill();
            }
          }

          let lastTs = null;
          function tick(ts) {
            if (reduceMotion || doc.hidden) {
              win.__csWaveRaf = null;
              lastTs = null;
              return;
            }
            if (lastTs !== null) {
              const dt = Math.min((ts - lastTs) * 0.001, 0.05);
              win.__csWavePhase += dt;
            }
            lastTs = ts;
            drawFrame(win.__csWavePhase);
            win.__csWaveRaf = win.requestAnimationFrame(tick);
          }

          function start() {
            resize();
            drawFrame(win.__csWavePhase);
            if (!reduceMotion && !doc.hidden && !win.__csWaveRaf) {
              lastTs = null;
              win.__csWaveRaf = win.requestAnimationFrame(tick);
            }
          }

          if (!win.__csWaveListenersBound) {
            win.__csWaveListenersBound = true;
            win.addEventListener("resize", () => {
              const c = doc.getElementById("cs-wave-bg-canvas");
              if (c) resize();
            });
            doc.addEventListener("visibilitychange", () => {
              if (doc.hidden && win.__csWaveRaf) {
                win.cancelAnimationFrame(win.__csWaveRaf);
                win.__csWaveRaf = null;
                lastTs = null;
              } else if (!doc.hidden && !reduceMotion && !win.__csWaveRaf) {
                lastTs = null;
                win.__csWaveRaf = win.requestAnimationFrame(tick);
              }
            });
          }

          start();
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _new_project_id() -> str:
    return f"project_{int(time.time()) % 1000000}"


# --- Clean Session Initialization (Always starts in a blank New Project workspace) ---
if "project_id" not in st.session_state:
    st.session_state.project_id = _new_project_id()
    st.session_state.blueprint = None
    st.session_state.source_bundle = None

st.session_state.setdefault("source_bundle", None)
st.session_state.setdefault("blueprint", None)
st.session_state.setdefault("last_error", None)
st.session_state.setdefault("hero_count", DEFAULT_HERO_COUNT)
st.session_state.setdefault("kaggle_worker_slug", DEFAULT_WORKER_SLUG)
st.session_state.setdefault("active_tab", "1. Create")
st.session_state.setdefault("_last_valid_tab", "1. Create")
st.session_state.setdefault("opened_archive_folder", None)
st.session_state.setdefault("_loaded_bp_mtime", 0.0)
st.session_state.setdefault("_last_done_build_ts", 0.0)
st.session_state.setdefault("scene1_preview", None)

# Durable shadow keys (survive Streamlit unmounting widgets on tab switches!)
st.session_state.setdefault("_draft_prompt", "")
st.session_state.setdefault("_draft_title", "")
st.session_state.setdefault("_draft_lang", "en")
st.session_state.setdefault("_draft_duration", "5 min")
st.session_state.setdefault("_draft_style", "3D Pixar")
st.session_state.setdefault("_draft_clips", "6 Clips ($0)")
st.session_state.setdefault("_draft_shorts", 3)
st.session_state.setdefault("_draft_music", True)
st.session_state.setdefault("_draft_use_imgs", True)
st.session_state.setdefault("_draft_translate", False)

# Always seed widget keys from durable shadow keys BEFORE widget instantiation
st.session_state["global_target_lang"] = st.session_state["_draft_lang"]
st.session_state["hero_lang_select"] = st.session_state["_draft_lang"]
st.session_state.setdefault("hero_project_select", "+ New Project")
st.session_state["story_prompt_input"] = st.session_state["_draft_prompt"]
st.session_state["project_title_input"] = st.session_state["_draft_title"]
st.session_state["hero_duration_select"] = st.session_state["_draft_duration"]
st.session_state["hero_style_select"] = st.session_state["_draft_style"]
st.session_state["hero_clips_select"] = st.session_state["_draft_clips"]
st.session_state["hero_shorts_count"] = st.session_state["_draft_shorts"]
st.session_state["hero_music_enabled"] = st.session_state["_draft_music"]
st.session_state["use_imgs_kf"] = st.session_state["_draft_use_imgs"]
st.session_state["translate_toggle"] = st.session_state["_draft_translate"]
st.session_state.setdefault("studio_shot_pacing_slider", 4.0)
st.session_state.setdefault("studio_atmosphere_slider", 35)
st.session_state.setdefault("vo_warmth_slider", 1.5)
st.session_state.setdefault("visual_director_style", "pixar_3d")
st.session_state.setdefault("keyframe_first_gate_toggle", True)
st.session_state.setdefault("upscale_1080p_toggle", True)
st.session_state.setdefault("vo_phrase_sync_toggle", True)
st.session_state.setdefault("colab_auto_shutdown_toggle", True)
st.session_state.setdefault("language_lock_mode_select", "English Only")
st.session_state.setdefault("preferred_compute_backend", "auto")
st.session_state.setdefault("_compute_health_state", None)
st.session_state.setdefault("_vo_workbench_state", None)
st.session_state.setdefault("_lyria_music_state", None)
st.session_state.setdefault("_qa_report_state", None)


@st.cache_data(ttl=45)
def _cached_kaggle_status() -> dict:
    return get_kaggle_status_and_quota(fetch_quota=False)


@st.cache_data(ttl=15)
def _list_saved_projects() -> list[str]:
    if not PROJECTS_DIR.exists():
        return []
    return sorted(
        [
            d.name
            for d in PROJECTS_DIR.iterdir()
            if d.is_dir() and ((d / "blueprint.json").exists() or (d / "draft.json").exists())
        ],
        key=lambda name: (PROJECTS_DIR / name).stat().st_mtime,
        reverse=True,
    )


def _format_project_label(pid: str) -> str:
    if pid in ("Select a project...", "+ New Project", ""):
        return pid
    pdir = PROJECTS_DIR / pid
    exp_ok = (EXPORTS_DIR / pid / "youtube_long_16x9.mp4").exists()
    draft = load_project_draft(pid) or {}
    name = (draft.get("display_name") or pid).strip()
    if exp_ok:
        return f"{name} · Ready"
    if (pdir / "blueprint.json").exists():
        return f"{name} · In Progress"
    return f"{name} · Draft"


def _autosave_draft_to_disk() -> None:
    pid = st.session_state.get("project_id", "")
    prompt_v = (st.session_state.get("_draft_prompt") or "").strip()
    title_v = (st.session_state.get("_draft_title") or "").strip()
    if not pid or (not prompt_v and not title_v and not (PROJECTS_DIR / pid / "draft.json").exists()):
        return
    save_project_draft(
        pid,
        {
            "display_name": title_v or pid,
            "prompt": st.session_state.get("_draft_prompt") or "",
            "lang": st.session_state.get("_draft_lang") or "en",
            "duration": st.session_state.get("_draft_duration") or "5 min",
            "style": st.session_state.get("_draft_style") or "3D Pixar",
            "clips": st.session_state.get("_draft_clips") or "6 Clips ($0)",
            "shorts": int(st.session_state.get("_draft_shorts") or 3),
            "music": bool(st.session_state.get("_draft_music", True)),
            "use_imgs": bool(st.session_state.get("_draft_use_imgs", True)),
            "translate": bool(st.session_state.get("_draft_translate", False)),
        },
    )
    _list_saved_projects.clear()


def _list_export_archives() -> list[dict]:
    if not EXPORTS_DIR.exists():
        return []
    out: list[dict] = []
    for d in sorted(EXPORTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        has_media = (
            (d / "youtube_long_16x9.mp4").exists()
            or ((d / "youtube_shorts").exists() and any((d / "youtube_shorts").glob("*.mp4")))
            or ((d / "thumbnails").exists() and any((d / "thumbnails").glob("*.png")))
        )
        if has_media:
            dt = datetime.datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            out.append({"name": d.name, "date": dt, "label": f"{d.name} · {dt}"})
    return out


@st.cache_data(ttl=60)
def _thumb_preview_b64(img_path: str) -> str:
    try:
        with Image.open(img_path) as im:
            im_r = im.convert("RGB").resize((640, 360), Image.LANCZOS)
            buf = io.BytesIO()
            im_r.save(buf, format="JPEG", quality=86)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return ""


def _find_showcase_assets() -> dict:
    """Dynamically locate available local sample MP4s & thumbnail from exports/ (zero hardcoded names)."""
    assets: dict[str, str | None] = {"master_mp4": None, "short_mp4": None, "thumb_png": None}
    if not EXPORTS_DIR.exists():
        return assets
    for d in sorted(EXPORTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        if assets["master_mp4"] is None and (d / "youtube_long_16x9.mp4").exists():
            assets["master_mp4"] = str(d / "youtube_long_16x9.mp4")
        if assets["short_mp4"] is None and (d / "youtube_shorts").exists():
            shs = sorted((d / "youtube_shorts").glob("*.mp4"))
            if shs:
                assets["short_mp4"] = str(shs[0])
        if assets["thumb_png"] is None and (d / "thumbnails").exists():
            ths = [p for p in sorted((d / "thumbnails").glob("yt_thumb_*.png")) if not p.name.endswith("_clean.png")]
            if ths:
                assets["thumb_png"] = str(ths[0])
        if all(assets.values()):
            break
    return assets


def _save_upload(uploaded, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / Path(uploaded.name).name
    dst.write_bytes(uploaded.getbuffer())
    return dst


def _list_project_attached_files(pid: str) -> list[Path]:
    """List user-attached files persisted on disk under `projects/<pid>/inputs/`."""
    in_dir = PROJECTS_DIR / pid / "inputs"
    if not in_dir.exists():
        return []
    return [
        p
        for p in sorted(in_dir.iterdir(), key=lambda f: f.name.lower())
        if p.is_file() and p.name != "user_prompt.txt"
    ]


def _hydrate_project_from_disk_if_ready(pid: str) -> None:
    """Keep active `blueprint` and `source_bundle` synced when detached background builder updates disk."""
    bp_file = PROJECTS_DIR / pid / "blueprint.json"
    if not bp_file.exists():
        return
    try:
        mtime = bp_file.stat().st_mtime
        cur_bp = st.session_state.get("blueprint")
        if cur_bp is None or getattr(cur_bp, "project_id", None) != pid or mtime > float(st.session_state.get("_loaded_bp_mtime", 0.0)):
            loaded_bp = ProjectBlueprint.model_validate_json(bp_file.read_text(encoding="utf-8"))
            st.session_state.blueprint = loaded_bp
            st.session_state._loaded_bp_mtime = mtime
            sb_file = PROJECTS_DIR / pid / "source_bundle.json"
            if sb_file.exists():
                st.session_state.source_bundle = json.loads(sb_file.read_text(encoding="utf-8"))
            _list_saved_projects.clear()
    except Exception:
        pass


def _fmt_duration(sec: float) -> str:
    total = max(0, int(round(sec)))
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}"


def _compute_project_analytics(pid: str, bp: ProjectBlueprint | None) -> dict:
    """Compute live KPI metrics directly from active ProjectBlueprint and project_state.json."""
    if bp is None:
        return {"scenes": 0, "duration": "0:00", "completion_pct": 0, "shorts_ready": 0}

    total_sc = len(bp.scenes)
    total_sec = sum(float(s.locked_audio_duration_sec or s.estimated_duration_sec) for s in bp.scenes)
    dur_str = _fmt_duration(total_sec)

    state_file = PROJECTS_DIR / pid / "project_state.json"
    done_scenes = 0
    if state_file.exists():
        try:
            st_data = json.loads(state_file.read_text(encoding="utf-8"))
            done_scenes = sum(1 for v in st_data.get("scenes", {}).values() if v.get("video") == "done")
        except Exception:
            done_scenes = 0

    pct = int(round((done_scenes / max(1, total_sc)) * 100)) if total_sc > 0 else 0
    kjob = read_kaggle_job_state(pid)
    ljob = read_local_job_state(pid)
    if kjob and kjob.get("status") not in ("error", "cancelled", ""):
        pct = max(pct, int(kjob.get("progress_pct") or 0))
    if ljob and ljob.get("status") == "running":
        pct = max(pct, int(round(float(ljob.get("progress") or 0.0) * 100)))
    elif ljob and ljob.get("status") == "complete":
        pct = 100

    exp_d = EXPORTS_DIR / pid
    shorts_cnt = len(list((exp_d / "youtube_shorts").glob("*.mp4"))) if (exp_d / "youtube_shorts").exists() else 0
    reels_cnt = len(list((exp_d / "instagram_reels").glob("*.mp4"))) if (exp_d / "instagram_reels").exists() else 0
    if (exp_d / "youtube_long_16x9.mp4").exists() and pct < 100 and done_scenes >= total_sc and total_sc > 0:
        pct = 100

    return {
        "scenes": total_sc,
        "duration": dur_str,
        "completion_pct": min(100, max(0, pct)),
        "shorts_ready": shorts_cnt + reels_cnt,
    }


# --- Dialogs ---
@st.dialog("Connect Kaggle GPU", width="large", icon=":material/bolt:")
def _open_kaggle_dialog() -> None:
    kinfo = get_kaggle_status_and_quota(fetch_quota=True)
    if kinfo["connected"]:
        rem = (
            f" · {kinfo['gpu_remaining_h']:.1f}h / {kinfo['gpu_total_h']:.0f}h left"
            if kinfo.get("gpu_remaining_h") is not None
            else ""
        )
        st.success(f"Connected as @{kinfo['username']}{rem}", title="Kaggle Connected", icon=":material/check_circle:")
    else:
        st.caption("Sign in once to unlock 30 hours/week of free Kaggle GPU rendering.")

    dc1, dc2 = st.columns(2)
    if dc1.button("Browser Login", type="primary", icon=":material/open_in_new:", width="stretch"):
        start_kaggle_browser_oauth()
        st.toast("Approve access in your browser, then click Verify.", icon=":material/open_in_new:")
    if dc2.button("Verify Status", icon=":material/sync:", width="stretch"):
        _cached_kaggle_status.clear()
        st.rerun()

    st.space("small")
    k_json = st.file_uploader("Upload kaggle.json", type=["json"], key="dlg_kag_json")
    kc1, kc2 = st.columns(2)
    k_user = kc1.text_input("Username", key="dlg_kag_user")
    k_tok = kc2.text_input("API Token", type="password", key="dlg_kag_tok")
    if st.button("Save Credentials", icon=":material/check:", width="stretch"):
        try:
            if k_json is not None:
                save_kaggle_credentials(kaggle_json_bytes=k_json.getvalue())
            else:
                save_kaggle_credentials(username=k_user, key_or_token=k_tok)
            _cached_kaggle_status.clear()
            st.toast("Kaggle credentials saved.", icon=":material/check_circle:")
            st.rerun()
        except Exception as exc:
            st.error(str(exc), title="Sign-in Failed", icon=":material/error:")


@st.dialog("Add Project Character", width="large", icon=":material/face:")
def _open_character_dialog(project_id: str) -> None:
    st.caption(f"Describe a character for project `{project_id}` — every scene featuring them will lock this appearance.")
    c_name = st.text_input("Character Name", placeholder="e.g. Captain Aria, Maya, Robot K9")
    c_role = st.selectbox("Role", options=["Lead Hero", "Companion", "Mentor", "Antagonist", "Supporting"], index=0)
    c_dna = st.text_area(
        "Describe Appearance (face, eyes, outfit, vibe)",
        height=110,
        placeholder="Pixar 3D determined explorer with warm tan skin, bright dark brown eyes, cobalt space jacket...",
    )
    dc1, dc2 = st.columns(2)
    c_alias = dc1.text_input("Aliases / Short Names (optional)", placeholder="aria, captain")
    c_img = dc2.file_uploader("Reference Portrait (optional)", type=["jpg", "jpeg", "png", "webp"])
    save_lib = st.checkbox("Also save to reusable library for future projects", value=False)
    if st.button("Add Character to Project", type="primary", icon=":material/person_add:", width="stretch"):
        if not c_name.strip() or not c_dna.strip():
            st.error("Enter both a character name and description.", title="Missing Fields", icon=":material/error:")
        else:
            aliases = [a.strip() for a in (c_alias or c_name).split(",") if a.strip()]
            saved = upsert_project_character(
                project_id=project_id,
                name=c_name.strip(),
                visual_dna=c_dna.strip(),
                role=c_role,
                aliases=aliases,
                portrait_image_bytes=c_img.getvalue() if c_img is not None else None,
                also_save_to_vault=save_lib,
            )
            st.toast(f"Added {saved['name']} to this project.", icon=":material/check_circle:")
            st.rerun()


@st.dialog("Cloud API Settings", icon=":material/tune:")
def _open_pro_keys_dialog() -> None:
    st.caption("Local Zero-Token Mode runs free by default. Enable cloud APIs only for Gemini Search grounding or paid endpoints.")
    allow = st.toggle("Enable Cloud APIs", value=is_cloud_api_allowed(), key="dlg_allow_cloud")
    os.environ["ALLOW_CLOUD_APIS"] = "1" if allow else "0"
    gem_in = st.text_input("Gemini API Key", value=os.environ.get("GEMINI_API_KEY", ""), type="password")
    fal_in = st.text_input("fal.ai API Key", value=os.environ.get("FAL_KEY", ""), type="password")
    if st.button("Save Settings", type="primary", width="stretch"):
        os.environ["GEMINI_API_KEY"] = gem_in.strip()
        os.environ["FAL_KEY"] = fal_in.strip()
        st.toast("API settings updated.", icon=":material/check_circle:")
        st.rerun()


@st.dialog("Create New Project", icon=":material/add_circle:")
def _open_new_project_dialog() -> None:
    st.caption("Give your episode a name (or leave blank for an auto ID) and start fresh on 1. Create.")
    np_name = st.text_input("Project Name", placeholder="e.g. Mars Crystal Mystery", key="dlg_new_proj_name")
    if st.button("Start Project", type="primary", icon=":material/rocket_launch:", width="stretch", key="dlg_start_new_proj"):
        clean_name = (np_name or "").strip()
        if clean_name:
            base = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean_name.lower()).strip("_") or _new_project_id()
            cand = base
            n = 2
            while (PROJECTS_DIR / cand).exists():
                cand = f"{base}_{n}"
                n += 1
            pid_new = cand
        else:
            pid_new = _new_project_id()

        st.session_state.project_id = pid_new
        st.session_state.blueprint = None
        st.session_state.source_bundle = None
        st.session_state.scene1_preview = None
        st.session_state._loaded_bp_mtime = 0.0
        st.session_state.last_error = None
        st.session_state.opened_archive_folder = None
        st.session_state._draft_prompt = ""
        st.session_state._draft_title = clean_name
        st.session_state.story_prompt_input = ""
        st.session_state.project_title_input = clean_name
        st.session_state.hero_project_select = "+ New Project"
        st.session_state.active_tab = "1. Create"
        st.session_state._last_valid_tab = "1. Create"
        if clean_name:
            save_project_draft(pid_new, {"display_name": clean_name, "prompt": "", "lang": st.session_state.get("_draft_lang", "en")})
            _list_saved_projects.clear()
        st.rerun()


@st.dialog("Rename Project", icon=":material/edit:")
def _open_rename_project_dialog(pid: str) -> None:
    cur_draft = load_project_draft(pid) or {}
    cur_bp = st.session_state.get("blueprint")
    cur_label = cur_draft.get("display_name") or (getattr(cur_bp, "title", None) if cur_bp else None) or pid
    rn_in = st.text_input("New Project Name", value=cur_label, key="dlg_rename_input")
    if st.button("Save Name", type="primary", icon=":material/check:", width="stretch", key="dlg_rename_save"):
        try:
            new_pid, disp_title = rename_project_workspace(pid, rn_in)
            st.session_state.project_id = new_pid
            st.session_state._draft_title = disp_title
            st.session_state.project_title_input = disp_title
            st.session_state.hero_project_select = new_pid if new_pid in _list_saved_projects() else "+ New Project"
            if cur_bp is not None:
                cur_bp.project_id = new_pid
                cur_bp.title = disp_title
                st.session_state.blueprint = cur_bp
            _list_saved_projects.clear()
            st.toast(f"Renamed to '{disp_title}'.", icon=":material/check_circle:")
            st.rerun()
        except Exception as exc:
            st.error(str(exc), title="Rename Failed", icon=":material/error:")


# --- Callback Helpers (Never mutate widget keys after instantiation) ---
def _go_to_tab(tab_name: str) -> None:
    if tab_name in STUDIO_TABS:
        st.session_state.active_tab = tab_name
        st.session_state._last_valid_tab = tab_name


def _guard_active_tab() -> None:
    val = st.session_state.get("active_tab")
    if val in STUDIO_TABS:
        st.session_state._last_valid_tab = val
    else:
        st.session_state.active_tab = st.session_state.get("_last_valid_tab", "1. Create")


def _sync_shadow(shadow_key: str, widget_key: str) -> None:
    st.session_state[shadow_key] = st.session_state.get(widget_key)
    _autosave_draft_to_disk()


def _load_project_into_session(chosen: str) -> None:
    bp_file = PROJECTS_DIR / chosen / "blueprint.json"
    sb_file = PROJECTS_DIR / chosen / "source_bundle.json"
    draft = load_project_draft(chosen)
    loaded_bp = None
    if bp_file.exists():
        loaded_bp = ProjectBlueprint.model_validate_json(bp_file.read_text(encoding="utf-8"))
        st.session_state._loaded_bp_mtime = bp_file.stat().st_mtime
    else:
        st.session_state._loaded_bp_mtime = 0.0

    st.session_state.project_id = chosen
    st.session_state.blueprint = loaded_bp
    st.session_state.source_bundle = json.loads(sb_file.read_text(encoding="utf-8")) if sb_file.exists() else None
    st.session_state.scene1_preview = None
    st.session_state.last_error = None

    if draft:
        st.session_state._draft_prompt = draft.get("prompt", "")
        st.session_state._draft_title = draft.get("display_name", "")
        if draft.get("lang") in LANGUAGES:
            st.session_state._draft_lang = draft["lang"]
        if draft.get("duration") in DURATION_OPTIONS:
            st.session_state._draft_duration = draft["duration"]
        if draft.get("style") in STYLE_PRESETS:
            st.session_state._draft_style = draft["style"]
        if draft.get("clips") in HERO_CLIP_OPTIONS:
            st.session_state._draft_clips = draft["clips"]
        st.session_state.story_prompt_input = st.session_state._draft_prompt
        st.session_state.project_title_input = st.session_state._draft_title
    elif loaded_bp is not None:
        st.session_state._draft_title = loaded_bp.title
        st.session_state.project_title_input = loaded_bp.title

    if loaded_bp is not None and loaded_bp.language in LANGUAGES:
        st.session_state._draft_lang = loaded_bp.language
    st.session_state.global_target_lang = st.session_state._draft_lang
    st.session_state.hero_lang_select = st.session_state._draft_lang
    st.session_state.hero_project_select = chosen


def _on_new_project_click() -> None:
    st.session_state.project_id = _new_project_id()
    st.session_state.blueprint = None
    st.session_state.source_bundle = None
    st.session_state.scene1_preview = None
    st.session_state._loaded_bp_mtime = 0.0
    st.session_state.last_error = None
    st.session_state.opened_archive_folder = None
    st.session_state._draft_prompt = ""
    st.session_state._draft_title = ""
    st.session_state.story_prompt_input = ""
    st.session_state.project_title_input = ""
    st.session_state.hero_project_select = "+ New Project"
    st.session_state.active_tab = "1. Create"
    st.session_state._last_valid_tab = "1. Create"


def _on_open_project_click() -> None:
    chosen = st.session_state.get("load_project_select", "")
    if not chosen or chosen == "Select a project...":
        return
    _load_project_into_session(chosen)


def _on_delete_project_click(target_pid: str) -> None:
    if not target_pid:
        return
    delete_project_workspace(target_pid, include_exports=True)
    _list_saved_projects.clear()
    st.session_state["chk_confirm_del_proj"] = False
    st.session_state["load_project_select"] = "Select a project..."
    if target_pid == st.session_state.get("project_id"):
        _on_new_project_click()
    st.session_state._pending_delete_toast = f"Deleted '{target_pid}'."


def _on_hero_project_select() -> None:
    chosen = st.session_state.get("hero_project_select", "+ New Project")
    if chosen == "+ New Project":
        _on_new_project_click()
    else:
        _load_project_into_session(chosen)


def _on_sidebar_lang_change() -> None:
    lang = st.session_state.get("global_target_lang", "en")
    st.session_state._draft_lang = lang
    st.session_state.hero_lang_select = lang
    _autosave_draft_to_disk()


def _on_hero_lang_change() -> None:
    lang = st.session_state.get("hero_lang_select", "en")
    st.session_state._draft_lang = lang
    st.session_state.global_target_lang = lang
    _autosave_draft_to_disk()


def _apply_inspiration_card(card: dict) -> None:
    st.session_state._draft_prompt = card["prompt"]
    st.session_state._draft_duration = card["duration_label"]
    st.session_state._draft_style = card["style_label"]
    st.session_state.story_prompt_input = card["prompt"]
    st.session_state.hero_duration_select = card["duration_label"]
    st.session_state.hero_style_select = card["style_label"]
    st.session_state._pending_insp_toast = f"Loaded '{card['title']}' into your story builder!"
    _autosave_draft_to_disk()


@st.dialog("Preview Story Animation", width="large", icon=":material/play_circle:")
def _open_inspiration_preview_dialog(card: dict) -> None:
    st.subheader(card["title"], anchor=False)
    st.caption(f"{card['badge']} • {card['style_label']} • 1080p Master + 9:16 Shorts + 4K Thumbnails")

    mp4_path = INSPIRATION_DIR / f"{card['id']}.mp4"
    if mp4_path.exists():
        st.video(str(mp4_path), autoplay=True, loop=True, muted=True, alt=f"{card['title']} animated preview")
    else:
        st.markdown(
            f'<div class="cs-showcase-stage" style="height:260px; background: {card["gradient"]};">'
            f'<div class="cs-showcase-img" style="background: radial-gradient(circle at 60% 40%, rgba(255,255,255,0.35), transparent 60%);"></div>'
            f'<div class="cs-showcase-flare"></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown("**Sample Story Prompt**")
        st.write(card["prompt"])

    if st.button(
        "Use This Story",
        type="primary",
        icon=":material/arrow_forward:",
        width="stretch",
        key=f"btn_use_modal_{card['id']}",
        on_click=_apply_inspiration_card,
        args=(card,),
    ):
        st.rerun()


def _trigger_zip_stitch(up_zip, up_aud, active_bp: ProjectBlueprint | None, fallback_lang: str) -> None:
    target_pid = st.session_state.project_id
    in_dir = PROJECTS_DIR / target_pid / "inputs"
    z_saved = _save_upload(up_zip, in_dir)
    a_saved = _save_upload(up_aud, in_dir) if up_aud is not None else None
    resolved_bp, _ = prepare_project_from_kaggle_zip(
        z_saved,
        target_project_id=target_pid,
        current_bp=active_bp,
        target_lang=fallback_lang,
        uploaded_audio_path=a_saved,
    )
    (PROJECTS_DIR / target_pid / "blueprint.json").write_text(resolved_bp.model_dump_json(indent=2), encoding="utf-8")
    st.session_state.blueprint = resolved_bp
    _list_saved_projects.clear()
    launch_detached_local_stitch(
        project_id=target_pid,
        zip_path=z_saved,
        audio_path=a_saved,
        fallback_lang=fallback_lang,
    )
    st.toast("Stitching started.", icon=":material/rocket_launch:")
    st.rerun()


def _render_milestone_stepper(step_num: int, is_complete: bool = False) -> None:
    labels = [
        "1. Story & Audio Locked",
        "2. Keyframes",
        "3. Hero Animation",
        "4. Final 1080p Stitch",
    ]
    cells: list[str] = []
    for idx, lbl in enumerate(labels, start=1):
        if is_complete or idx < step_num:
            cls = "cs-step cs-step-done"
            prefix = "✓ "
        elif idx == step_num:
            cls = "cs-step cs-step-active"
            prefix = "● "
        else:
            cls = "cs-step"
            prefix = ""
        cells.append(f'<div class="{cls}">{prefix}{lbl}</div>')
    st.markdown(f'<div class="cs-stepper">{"".join(cells)}</div>', unsafe_allow_html=True)


def _draw_progress_panel(pid: str, bp: ProjectBlueprint | None, voice_gender: str) -> None:
    """Clean visual progress bar, 4-step milestone indicator, and 15-min Kaggle Queue Watchdog (zero raw logs)."""
    kstate = read_kaggle_job_state(pid)
    lstate = read_local_job_state(pid)

    if lstate and lstate.get("status") in ("running", "complete", "error", "cancelled"):
        lst = lstate.get("status", "")
        pct = 100 if lst == "complete" else max(2, int(round(float(lstate.get("progress") or 0.0) * 100)))
        elap_min = float(lstate.get("elapsed_sec") or 0.0) / 60.0
        step = 4 if pct >= 70 else (2 if pct >= 25 else 1)
        label = (
            "Complete"
            if lst == "complete"
            else ("Stopped" if lst == "cancelled" else ("Stitching 1080p" if pct >= 60 else "Rendering Local 2.5D"))
        )

        with st.container(border=True):
            c_l, c_r, c_s = st.columns([2.6, 1.0, 0.9], vertical_alignment="center")
            c_l.subheader("Render Progress", anchor=False)
            c_r.caption(f"Elapsed: {elap_min:.1f} min")
            if lst == "running" and c_s.button("Stop", icon=":material/stop_circle:", width="stretch", key="btn_stop_local"):
                cancel_local_job_locally(pid)
                st.toast("Stopped local render — completed scenes saved.", icon=":material/pause_circle:")
                st.rerun()
            st.progress(min(1.0, max(0.0, pct / 100.0)), text=f"{pct}% · {label}")
            _render_milestone_stepper(step, is_complete=(lst == "complete"))
            if lst == "complete":
                s1, s2 = st.columns([3, 1.4], vertical_alignment="center")
                s1.success("1080p Master & Shorts ready in Watch & Post.", title="Render Complete", icon=":material/check_circle:")
                s2.button(
                    "Watch & Download →",
                    type="primary",
                    width="stretch",
                    key="btn_go_watch_local",
                    on_click=_go_to_tab,
                    args=("4. Watch & Post",),
                )
            elif lst == "cancelled":
                st.info(lstate.get("message") or "Stopped by user — completed scenes saved for resume.", title="Render Stopped", icon=":material/pause_circle:")
            elif lst == "error":
                st.error(lstate.get("message") or "Render paused.", title="Render Paused", icon=":material/error:")
        return

    if not kstate:
        return

    kst = kstate.get("status", "")
    pct = int(kstate.get("progress_pct") or 0)
    step = int(kstate.get("milestone_step") or 1)
    label = kstate.get("live_state_label") or kstate.get("message") or "Preparing Project"
    elap_m = float(kstate.get("elapsed_min") or 0.0)
    if kst not in ("complete", "error", "cancelled", "") and kstate.get("started_at"):
        elap_m = max(elap_m, round((time.time() - float(kstate["started_at"])) / 60.0, 1))
    est_m = float(kstate.get("estimated_min") or 35.0)
    eta_str = compute_live_eta_label(pct, elap_m, est_m, kst)
    _upd_ts = float(kstate.get("updated_at") or 0.0)
    _stale_sec = max(0.0, time.time() - _upd_ts) if _upd_ts else 0.0
    if kst in ("running_on_kaggle", "starting", "pushing", "downloading_zip") and kstate.get("kernel_ref") and _stale_sec > 120.0:
        if float(st.session_state.get("_auto_resumed_upd_ts", 0.0)) != _upd_ts:
            st.session_state._auto_resumed_upd_ts = _upd_ts
            try:
                resume_kaggle_job_tracking(pid)
                st.toast("Reconnected live tracker to Kaggle GPU.", icon=":material/sync:")
                st.rerun(scope="app")
            except Exception:
                pass

    with st.container(border=True):
        top1, top2, top3, top4 = st.columns([2.4, 0.9, 0.9, 1.0], vertical_alignment="center")
        top1.subheader("Render Progress", anchor=False)
        top2.metric("Elapsed", f"{elap_m:.1f} min")
        top3.metric("Est. Left", eta_str)
        if kst not in ("complete", "error", "cancelled", "") and top4.button("Stop", icon=":material/stop_circle:", width="stretch", key="btn_stop_kaggle"):
            cancel_kaggle_job_locally(pid, cancel_remote=True)
            st.toast("Stopped local tracking and sent stop signal to Kaggle GPU.", icon=":material/pause_circle:")
            st.rerun(scope="app")

        st.progress(min(1.0, max(0.0, pct / 100.0)), text=f"{pct}% · {label}")
        _render_milestone_stepper(step, is_complete=(kst == "complete"))
        _live_log_f = PROJECTS_DIR / pid / "kaggle_live.log"
        _kurl = kstate.get("kernel_url") or ""
        _tele_src = "Live SSE telemetry" if kstate.get("telemetry_source") == "live_stream" else "Waiting for first Kaggle log milestone"
        _last_milestone = ""
        if _live_log_f.exists():
            try:
                _lines = [ln.strip() for ln in _live_log_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if _lines:
                    _last_milestone = _lines[-1][:110]
            except Exception:
                _last_milestone = ""
        if _last_milestone or _kurl:
            _link_part = f" · [Live Kaggle Logs ↗]({_kurl})" if _kurl else ""
            _msg_part = f"Latest: `{_last_milestone}`" if _last_milestone else _tele_src
            st.caption(f"{_msg_part}{_link_part}")
        if kst in ("running_on_kaggle", "starting", "pushing", "downloading_zip") and kstate.get("kernel_ref") and _stale_sec > 90.0:
            if st.button("Reconnect Tracker", icon=":material/sync:", width="stretch", key="btn_reconnect_stale_kag"):
                resume_kaggle_job_tracking(pid)
                st.toast("Reconnected live tracker to Kaggle GPU.", icon=":material/sync:")
                st.rerun(scope="app")

        watchdog = compute_queue_watchdog_state(kstate)
        if watchdog["queue_stalled"]:
            st.warning(
                f"Kaggle GPU has stayed queued for {watchdog['queue_minutes']:.0f} min. Retry on an available GPU or switch to instant local 2.5D rendering.",
                title="Kaggle Queue Delayed",
                icon=":material/schedule:",
            )
            w1, w2 = st.columns(2)
            nb_path = EXPORTS_DIR / pid / f"{pid}_Wan22_14B_Kaggle.ipynb"
            if w1.button("Retry / Re-push Kernel", type="primary", icon=":material/refresh:", width="stretch", key="btn_watchdog_retry"):
                if bp is not None and not nb_path.exists():
                    export_wan22_kaggle_notebook(bp, nb_path, hero_count=st.session_state.hero_count)
                retry_kaggle_job(
                    project_id=pid,
                    ipynb_path=nb_path,
                    current_job_state=kstate,
                    fallback_default_gpu=True,
                    estimated_min=est_m,
                    total_scenes=len(bp.scenes) if bp else 0,
                    hero_count=st.session_state.hero_count,
                    voice_gender=voice_gender,
                )
                st.toast("Re-pushed to an open Kaggle GPU.", icon=":material/rocket_launch:")
                st.rerun()
            if w2.button("Switch to Instant Local 2.5D Render", icon=":material/bolt:", width="stretch", key="btn_watchdog_local"):
                cancel_kaggle_job_locally(pid)
                launch_detached_local_stitch(
                    project_id=pid,
                    fallback_lang=bp.language if bp else "en",
                    voice_gender=voice_gender,
                )
                st.toast("Switched to Instant Local 2.5D Render.", icon=":material/play_circle:")
                st.rerun()
        elif kst == "complete":
            s1, s2 = st.columns([3, 1.4], vertical_alignment="center")
            s1.success("1080p video, Shorts & thumbnails ready.", title="Render Complete", icon=":material/check_circle:")
            s2.button(
                "Watch & Download →",
                type="primary",
                width="stretch",
                key="btn_go_watch_kag",
                on_click=_go_to_tab,
                args=("4. Watch & Post",),
            )
        elif kst == "cancelled":
            k_url = kstate.get("kernel_url") or ""
            stop_msg = kstate.get("message") or "Stopped by user."
            if k_url:
                stop_msg = f"{stop_msg} ([View Kaggle Kernel]({k_url}))"
            st.info(stop_msg, title="Render Stopped", icon=":material/pause_circle:")
        elif kst == "error":
            st.error(kstate.get("error") or kstate.get("message") or "Cloud job paused.", title="Render Paused", icon=":material/error:")
            if kstate.get("kernel_ref"):
                if st.button("Reconnect & Resume Download", type="primary", icon=":material/sync:", width="stretch", key="btn_resume_kag_track"):
                    resume_kaggle_job_tracking(pid)
                    st.toast("Reconnected to your running Kaggle GPU job — no GPU time lost!", icon=":material/sync:")
                    st.rerun(scope="app")


@st.fragment(run_every="10s")
def _live_render_fragment(pid: str, voice_gender: str) -> None:
    _draw_progress_panel(pid, st.session_state.get("blueprint"), voice_gender)


@st.fragment(run_every="2s")
def _live_build_job_fragment(pid: str) -> None:
    bstate = read_build_job_state(pid)
    if not bstate:
        return
    bst = bstate.get("status", "")
    pct = int(bstate.get("progress_pct") or 0)
    lbl = bstate.get("step_label") or "Building story & hero cast..."
    started_ts = float(bstate.get("started_at") or time.time())
    elap = max(0.0, time.time() - started_ts) if bst == "running" else float(bstate.get("elapsed_sec") or 0.0)
    if bst == "running":
        bc1, bc2 = st.columns([4.4, 0.9], vertical_alignment="center")
        bc1.progress(
            min(1.0, max(0.0, pct / 100.0)),
            text=f"{pct}% · {lbl} ({elap:.0f}s · Safe to switch tabs)",
        )
        if bc2.button("Stop", icon=":material/stop_circle:", width="stretch", key="btn_stop_build"):
            cancel_build_job_locally(pid)
            st.toast("Build stopped — your prompt and uploaded files are saved.", icon=":material/pause_circle:")
            st.rerun(scope="app")
    elif bst == "complete":
        _hydrate_project_from_disk_if_ready(pid)
        st.rerun(scope="app")
    elif bst == "error":
        st.error(bstate.get("error") or lbl, title="Build Paused", icon=":material/error:")


def _render_export_showcase(exp_dir: Path, title_prefix: str = "") -> None:
    """Render master 1080p player, Shorts, Reels, thumbnails, and SEO copy for one folder."""
    yt_mp4 = exp_dir / "youtube_long_16x9.mp4"
    yt_srt = exp_dir / "youtube_long_16x9.srt"
    pub_json = exp_dir / "publishing_pack.json"

    if yt_mp4.exists():
        top1, top2, top3 = st.columns([3.2, 1.4, 1.1], vertical_alignment="center")
        top1.subheader(f"{title_prefix}1080p Master Video", anchor=False, icon=":material/smart_display:")
        with top2:
            with open(yt_mp4, "rb") as vf_h:
                st.download_button(
                    "Download 1080p (.mp4)",
                    data=vf_h,
                    file_name=f"{exp_dir.name}_1080p.mp4",
                    mime="video/mp4",
                    icon=":material/download:",
                    width="stretch",
                    key=f"dl_master_{exp_dir.name}",
                )
        if sys.platform == "win32" and top3.button("Open Folder", icon=":material/folder_open:", width="stretch", key=f"open_{exp_dir.name}"):
            os.startfile(str(exp_dir.resolve()))
        with st.container(border=True):
            st.video(str(yt_mp4), subtitles=str(yt_srt) if yt_srt.exists() else None, alt="1080p Master Video")

    shorts_files = sorted((exp_dir / "youtube_shorts").glob("*.mp4")) if (exp_dir / "youtube_shorts").exists() else []
    reels_files = sorted((exp_dir / "instagram_reels").glob("*.mp4")) if (exp_dir / "instagram_reels").exists() else []
    if shorts_files or reels_files:
        v1, v2 = st.columns(2)
        with v1:
            with st.container(border=True):
                st.subheader("YouTube Shorts", anchor=False, icon=":material/bolt:")
                for sf_p in shorts_files:
                    st.video(str(sf_p), alt=f"Short {sf_p.name}")
                    with open(sf_p, "rb") as sf_h:
                        st.download_button(
                            f"Download {sf_p.name}",
                            data=sf_h,
                            file_name=sf_p.name,
                            mime="video/mp4",
                            icon=":material/download:",
                            width="stretch",
                            key=f"dl_{exp_dir.name}_{sf_p.name}",
                        )
        with v2:
            with st.container(border=True):
                st.subheader("Instagram Reels", anchor=False, icon=":material/photo_camera:")
                for rf_p in reels_files:
                    st.video(str(rf_p), alt=f"Reel {rf_p.name}")
                    with open(rf_p, "rb") as rf_h:
                        st.download_button(
                            f"Download {rf_p.name}",
                            data=rf_h,
                            file_name=rf_p.name,
                            mime="video/mp4",
                            icon=":material/download:",
                            width="stretch",
                            key=f"dl_{exp_dir.name}_{rf_p.name}",
                        )

    thumb_files = (
        sorted([p for p in (exp_dir / "thumbnails").glob("*.png") if not p.name.endswith("_clean.png")])
        if (exp_dir / "thumbnails").exists()
        else []
    )
    if thumb_files:
        with st.container(border=True):
            st.subheader("Thumbnails & Covers", anchor=False, icon=":material/image:")
            with st.grid(min(4, len(thumb_files))):
                for tf_p in thumb_files:
                    st.image(str(tf_p), caption=tf_p.name, alt=f"Thumbnail {tf_p.name}", width="stretch")

    if pub_json.exists():
        pack = json.loads(pub_json.read_text(encoding="utf-8"))
        pub_md = exp_dir / "publishing_pack.md"
        yt_srt = exp_dir / "youtube_long_16x9.srt"
        with st.container(border=True):
            sh_a, sh_b, sh_c = st.columns([2.8, 1.1, 1.1], vertical_alignment="center")
            sh_a.subheader("YouTube SEO Packager (Titles, Chapters, Captions & Tags)", anchor=False, icon=":material/content_copy:")
            if pub_md.exists():
                sh_b.download_button(
                    "Download SEO (.md)",
                    data=pub_md.read_bytes(),
                    file_name=f"{exp_dir.name}_publishing_pack.md",
                    mime="text/markdown",
                    icon=":material/download:",
                    width="stretch",
                    key=f"dl_seo_md_{exp_dir.name}",
                )
            if yt_srt.exists():
                sh_c.download_button(
                    "Download .srt",
                    data=yt_srt.read_bytes(),
                    file_name=f"{exp_dir.name}.srt",
                    mime="text/plain",
                    icon=":material/subtitles:",
                    width="stretch",
                    key=f"dl_seo_srt_{exp_dir.name}",
                )
            mc1, mc2 = st.columns(2)
            with mc1:
                st.caption(f"Clickable Titles ({len(pack.get('seo_titles', []))})")
                st.code("\n".join(pack.get("seo_titles", [])), language="text")
                st.caption(f"Focused Tags ({len(pack.get('youtube_tags', []))})")
                st.code(", ".join(pack.get("youtube_tags", [])), language="text")
            with mc2:
                st.caption("Structured Description & >=10s Chapters (Primary keyword in first 125 chars)")
                st.code(pack.get("youtube_description", ""), language="text")
                if yt_srt.exists():
                    st.caption("Aligned Captions (.srt preview)")
                    st.code(yt_srt.read_text(encoding="utf-8")[:1200], language="text")


def _render_compute_bar() -> dict:
    """Colab + Hugging Face Compute Bar: runtime status, auto-shutdown toggle, 1080p upscale & fallback badge."""
    router = ComputeRouter()
    pref = st.session_state.get("preferred_compute_backend", "auto")
    auto_sd = bool(st.session_state.get("colab_auto_shutdown_toggle", True))
    colab_mgr = ColabRuntimeManager(auto_shutdown_idle=auto_sd)

    cached_health = st.session_state.get("_compute_health_state")
    if cached_health is None:
        cached_health = router.select_active_backend(preferred=pref, probe_network=False)
        st.session_state._compute_health_state = cached_health

    backend = cached_health.get("backend", "local_25d")
    backend_labels = {
        "colab": "Colab GPU Worker",
        "huggingface": "Hugging Face",
        "kaggle": "Kaggle GPU",
        "local_25d": "Local 2.5D Fallback",
    }
    is_gpu = backend in ("colab", "huggingface", "kaggle")
    pill_cls = "cs-pill cs-pill-ok" if is_gpu else "cs-pill cs-pill-warn"
    colab_state = "Ready" if cached_health.get("colab_healthy") else colab_mgr.state
    colab_cls = "cs-pill cs-pill-ok" if colab_state == "Ready" else "cs-pill"

    with st.container(border=True):
        c_stat, c_up, c_sd, c_chk, c_cfg = st.columns([2.7, 1.0, 1.1, 0.9, 1.0], vertical_alignment="center")
        c_stat.markdown(
            f'<span class="{pill_cls}">Backend: <strong>{backend_labels.get(backend, backend)}</strong></span> '
            f'<span class="{colab_cls}">Colab: {colab_state}</span>',
            unsafe_allow_html=True,
        )
        c_up.toggle("1080p Upscale", key="upscale_1080p_toggle")
        c_sd.toggle("Auto-Shutdown Idle", key="colab_auto_shutdown_toggle")
        if c_chk.button("Check Health", icon=":material/health_and_safety:", width="stretch", key="btn_check_compute_health"):
            fresh = router.select_active_backend(preferred=pref, probe_network=True)
            st.session_state._compute_health_state = fresh
            st.toast(fresh.get("reason", "Compute status updated."), icon=":material/check_circle:")
            st.rerun()
        with c_cfg.popover("Compute Router", icon=":material/dns:", width="stretch"):
            ccfg = get_colab_config()
            hcfg = get_hf_config()
            new_pref = st.selectbox(
                "Routing Priority",
                options=["auto", "colab", "huggingface", "kaggle", "local_25d"],
                index=["auto", "colab", "huggingface", "kaggle", "local_25d"].index(pref)
                if pref in ("auto", "colab", "huggingface", "kaggle", "local_25d")
                else 0,
                key="sel_compute_pref",
            )
            colab_u = st.text_input("Colab Worker URL", value=ccfg["url"], placeholder="https://xxxx.ngrok-free.app", key="in_colab_url")
            colab_k = st.text_input("Colab Auth Key (Bearer)", value=ccfg["api_key"], type="password", key="in_colab_key")
            colab_oa = st.text_input("Colab OAuth Token (optional)", value=os.environ.get("COLAB_OAUTH_TOKEN", ""), type="password", key="in_colab_oauth")
            hf_u = st.text_input("HF Worker URL (optional)", value=hcfg["worker_url"], placeholder="https://your-space.hf.space", key="in_hf_url")
            hf_t = st.text_input("Hugging Face Token", value=hcfg["token"], type="password", key="in_hf_tok")
            if st.button("Apply & Probe", type="primary", width="stretch", key="btn_apply_compute_cfg"):
                os.environ["COLAB_WORKER_URL"] = colab_u.strip()
                os.environ["COLAB_API_KEY"] = colab_k.strip()
                os.environ["COLAB_OAUTH_TOKEN"] = colab_oa.strip()
                os.environ["COLAB_AUTO_SHUTDOWN_IDLE"] = "1" if st.session_state.get("colab_auto_shutdown_toggle", True) else "0"
                os.environ["HF_WORKER_URL"] = hf_u.strip()
                os.environ["HF_TOKEN"] = hf_t.strip()
                st.session_state.preferred_compute_backend = new_pref
                r_new = ComputeRouter()
                st.session_state._compute_health_state = r_new.select_active_backend(preferred=new_pref, probe_network=True)
                st.toast("Compute router settings updated.", icon=":material/check_circle:")
                st.rerun()
    return cached_health


def _render_human_vo_workbench(pid: str, bp: ProjectBlueprint | None) -> None:
    """Audio Studio Strip: Raw vs Human-Refined VO A/B player + Lyria music ducking + Translation SRT preview."""
    with st.container(border=True):
        with st.container(horizontal=True):
            h_col_1, h_col_2 = st.columns([2.2, 1.4], vertical_alignment="center")
            h_col_1.subheader("Audio Studio Strip — Human VO, Lyria Score & Subtitles", anchor=False, icon=":material/mic:")
            h_col_2.toggle("Sync Shots to Speech Phrases (3-5s)", key="vo_phrase_sync_toggle")

        sl1, sl2, sl3 = st.columns(3)
        shot_pace = float(sl1.slider("Shot Pacing Target (sec)", min_value=3.0, max_value=5.0, step=0.25, key="studio_shot_pacing_slider"))
        atmo_val = int(sl2.slider("Space <-> Desert Tone", min_value=0, max_value=100, key="studio_atmosphere_slider"))
        vo_warmth = float(sl3.slider("Voiceover Warmth EQ (dB)", min_value=0.0, max_value=3.0, step=0.25, key="vo_warmth_slider"))
        _ = (shot_pace, atmo_val)

        st.caption(
            "Human Voiceover keeps natural breath and warmth (~75 Hz HPF, light denoise, warmth EQ, soft 2:1 compression, -16 LUFS / -1.0 dBTP). "
            "Lyria score auto-ducks between -22 and -26 LUFS beneath speech."
        )
        up_vo = st.file_uploader(
            "Upload Human Voiceover (.wav, .mp3, .m4a, .ogg)",
            type=["wav", "mp3", "m4a", "ogg"],
            key="human_vo_uploader",
        )
        vo_state = st.session_state.get("_vo_workbench_state")
        if up_vo is not None:
            in_dir = PROJECTS_DIR / pid / "inputs" / "voiceover"
            raw_saved = _save_upload(up_vo, in_dir)
            refined_out = PROJECTS_DIR / pid / "cache" / "audio" / f"refined_{raw_saved.stem}.wav"
            c_ref, c_info = st.columns([1.4, 2.6], vertical_alignment="center")
            if c_ref.button("Refine Human Voiceover", type="primary", icon=":material/tune:", width="stretch", key="btn_refine_vo"):
                res = refine_human_voiceover_file(
                    raw_saved,
                    refined_out,
                    config={"warmth_eq_gain_db": float(st.session_state.get("vo_warmth_slider", 1.5))},
                    max_phrase_sec=float(st.session_state.get("studio_shot_pacing_slider", 4.5)),
                )
                res["pid"] = pid
                res["filter_valid"] = validate_human_vo_filter(res["filter_chain"])
                st.session_state._vo_workbench_state = res
                if bp is not None and st.session_state.get("vo_phrase_sync_toggle", True):
                    win_list = res.get("phrase_windows") or []
                    if bp.scenes and win_list:
                        per_sc = max(1, len(win_list) // max(1, len(bp.scenes)))
                        for idx_s, sc in enumerate(bp.scenes):
                            sl = win_list[idx_s * per_sc : (idx_s + 1) * per_sc] or [win_list[min(idx_s, len(win_list) - 1)]]
                            shifted = [(round(a - sl[0][0], 3), round(b - sl[0][0], 3)) for a, b in sl]
                            sc.locked_audio_duration_sec = round(shifted[-1][1], 3)
                            sc.sub_shots = slice_scene_into_micro_shots(sc, phrase_windows=shifted)
                        st.session_state.blueprint = bp
                st.toast("Human voiceover refined at -16 LUFS / -1.0 dBTP.", icon=":material/check_circle:")
                st.rerun()
            c_info.caption(f"Loaded `{raw_saved.name}` ({max(1, raw_saved.stat().st_size // 1024)} KB)")
            vo_state = st.session_state.get("_vo_workbench_state")

        if isinstance(vo_state, dict) and vo_state.get("pid") == pid:
            raw_p = Path(vo_state.get("raw_path", ""))
            ref_p = Path(vo_state.get("refined_path", ""))
            if raw_p.exists() and ref_p.exists():
                p1, p2 = st.columns(2)
                p1.caption("Raw Original")
                p1.audio(str(raw_p))
                p2.caption("Human-Refined Master (-16 LUFS / -1.0 dBTP)")
                p2.audio(str(ref_p))
                wins = vo_state.get("phrase_windows") or []
                fchk = vo_state.get("filter_valid") or {"ok": True}
                st.caption(
                    f"Duration: {vo_state.get('duration_sec', 0):.2f}s • "
                    f"Speech Phrase Windows (3-5s): {len(wins)} • "
                    f"Natural Breath Check: {'Passed' if fchk.get('ok') else 'Warning'}"
                )

        # Lyria Adaptive Background Score + Ducking Controls
        with st.expander("Lyria Adaptive Music & Live Subtitle Preview", expanded=False):
            m1, m2, m3 = st.columns([1.4, 1.0, 1.4], vertical_alignment="bottom")
            lyria_stage = m1.selectbox("Story Beat Mood", options=list(BEAT_MOOD_PRESETS.keys()), index=1, key="lyria_stage_sel")
            lyria_seed = int(m2.number_input("Seed", min_value=1, max_value=99999, value=42, step=1, key="lyria_seed_in"))
            lyria_lufs = float(m3.slider("Music Duck Target (LUFS)", min_value=-26.0, max_value=-22.0, value=-24.0, step=0.5, key="lyria_lufs_sl"))

            l_btn1, l_btn2 = st.columns(2)
            if l_btn1.button("Generate Lyria Score & Duck", icon=":material/music_note:", width="stretch", key="btn_gen_lyria"):
                gen = LyriaMusicGenerator()
                score_wav = PROJECTS_DIR / pid / "cache" / "audio" / f"lyria_{lyria_stage.lower()}_{lyria_seed}.wav"
                dur_t = float(vo_state.get("duration_sec", 8.0)) if isinstance(vo_state, dict) else 8.0
                g_res = gen.generate_score(score_wav, duration_sec=dur_t, beat_stage=lyria_stage, seed=lyria_seed)
                mix_out = score_wav
                if isinstance(vo_state, dict) and vo_state.get("pid") == pid and Path(vo_state.get("refined_path", "")).exists():
                    mix_p = PROJECTS_DIR / pid / "cache" / "audio" / f"mixed_vo_lyria_{lyria_seed}.wav"
                    m_res = mix_vo_with_lyria_ducking(vo_state["refined_path"], score_wav, mix_p, music_target_lufs=lyria_lufs)
                    mix_out = Path(m_res["output_path"])
                    g_res["mixed_path"] = str(mix_out)
                    g_res["music_lufs"] = m_res["music_lufs"]
                g_res["pid"] = pid
                st.session_state._lyria_music_state = g_res
                st.toast(f"Lyria {lyria_stage} score ready ({lyria_lufs:.1f} LUFS).", icon=":material/music_note:")
                st.rerun()

            if bp is not None and l_btn2.button("Preview Locked Subtitles (.srt)", icon=":material/subtitles:", width="stretch", key="btn_preview_srt"):
                lock_mode = st.session_state.get("language_lock_mode_select", "English Only")
                srt_p = EXPORTS_DIR / pid / "preview_locked.srt"
                s_res = generate_locked_subtitles_srt(bp.scenes, srt_p, mode=lock_mode, target_lang=bp.language)
                st.session_state._subtitle_preview_state = {"pid": pid, **s_res}
                st.rerun()

            l_state = st.session_state.get("_lyria_music_state")
            if isinstance(l_state, dict) and l_state.get("pid") == pid:
                play_p = Path(l_state.get("mixed_path") or l_state.get("output_path", ""))
                if play_p.exists():
                    st.caption(f"Prompt: `{l_state.get('mood_prompt', '')}`")
                    st.audio(str(play_p))

            sub_state = st.session_state.get("_subtitle_preview_state")
            if isinstance(sub_state, dict) and sub_state.get("pid") == pid and Path(sub_state.get("srt_path", "")).exists():
                srt_txt = Path(sub_state["srt_path"]).read_text(encoding="utf-8")
                st.caption(f"Subtitle Mode: **{sub_state.get('mode')}** • Lock OK: **{sub_state.get('language_lock_ok')}**")
                st.code(srt_txt[:1500], language="text")


def _render_beat_grounding_inspector(bp: ProjectBlueprint) -> ProjectBlueprint:
    """Story Beat & Grounding Board: Hook->Setup->Plan->Action->Reveal->Moral + Language Lock + Action Checks."""
    with st.container(border=True):
        top_l, top_lock, top_fix = st.columns([2.6, 1.7, 1.3], vertical_alignment="center")
        top_l.subheader("Story Beat & Grounding Board", anchor=False, icon=":material/account_tree:")
        lock_mode = top_lock.selectbox(
            "Language Lock Mode",
            options=list(LANGUAGE_LOCK_MODES),
            key="language_lock_mode_select",
            label_visibility="collapsed",
        )
        if top_fix.button("Auto-Order & Ground", icon=":material/fact_check:", width="stretch", key="btn_auto_ground"):
            bp.scenes = [ground_scene_visual_to_narration(s) for s in assign_and_order_beats(bp.scenes)]
            st.session_state.blueprint = bp
            proj_dir = PROJECTS_DIR / bp.project_id
            proj_dir.mkdir(parents=True, exist_ok=True)
            (proj_dir / "blueprint.json").write_text(bp.model_dump_json(indent=2), encoding="utf-8")
            st.toast("Beats ordered chronologically and visuals grounded to narration.", icon=":material/check_circle:")
            st.rerun()

        leaks = detect_early_spoiler_leaks(bp.scenes)
        if leaks:
            st.warning(
                f"{len(leaks)} early scene(s) hint at late reveal phrasing. Click Auto-Order & Ground to tighten tension.",
                title="Early Spoiler Warning",
                icon=":material/warning:",
            )

        lang_leaks = [validate_language_lock(s.narration, mode=lock_mode) for s in bp.scenes]
        bad_lang = [r for r in lang_leaks if not r["ok"]]
        st.caption(
            f"Canonical Progression: `{' -> '.join(CANONICAL_BEAT_STAGES)}` • "
            f"Language Lock (`{lock_mode}`): {'Clean' if not bad_lang else f'{len(bad_lang)} leak warning(s)'}"
        )

        cols = st.columns(min(4, max(1, len(bp.scenes))))
        for idx, sc in enumerate(bp.scenes[:8]):
            g = validate_beat_grounding(sc)
            badge_cls = "cs-pill cs-pill-ok" if g["ok"] else "cs-pill cs-pill-warn"
            status_lbl = "Grounded" if g["ok"] else f"{len(g['warnings'])} Check(s)"
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    st.markdown(f"**Scene {sc.scene_id} · {getattr(sc, 'beat_stage', 'Action')}**")
                    st.markdown(f'<span class="{badge_cls}">{status_lbl}</span>', unsafe_allow_html=True)
                    st.caption(sc.narration[:90] + ("..." if len(sc.narration) > 90 else ""))
                    if not g["ok"]:
                        st.caption(g["warnings"][0])
    return bp


def _render_qa_report_panel(bp: ProjectBlueprint | None, pid: str) -> None:
    """Interactive Run Report exporter & inline viewer."""
    if bp is None:
        return
    with st.container(border=True):
        q1, q2 = st.columns([3.4, 1.4], vertical_alignment="center")
        q1.subheader("Shareable Episode QA Report", anchor=False, icon=":material/analytics:")
        rep_out = EXPORTS_DIR / pid / f"{pid}_qa_report.html"
        if q2.button("Generate QA Report", icon=":material/assessment:", width="stretch", key=f"btn_gen_qa_{pid}_{st.session_state.get('active_tab', 'x')}"):
            st_file = PROJECTS_DIR / pid / "project_state.json"
            p_state = json.loads(st_file.read_text(encoding="utf-8")) if st_file.exists() else {}
            r_meta = generate_episode_run_report(
                bp,
                p_state,
                rep_out,
                audio_metrics={"vo_lufs": -16.0, "music_lufs": float(st.session_state.get("lyria_lufs_sl", -24.0))},
                compute_telemetry=st.session_state.get("_compute_health_state") or {"backend": "local_25d"},
                subtitle_summary={"mode": st.session_state.get("language_lock_mode_select", "English Only"), "language_lock_ok": True},
            )
            st.session_state._qa_report_state = {"pid": pid, **r_meta}
            st.toast("Standalone HTML QA Run Report generated.", icon=":material/check_circle:")
            st.rerun()

        if rep_out.exists():
            html_bytes = rep_out.read_bytes()
            d_c1, d_c2 = st.columns([1.4, 2.6], vertical_alignment="center")
            d_c1.download_button(
                "Download QA Report (.html)",
                data=html_bytes,
                file_name=rep_out.name,
                mime="text/html",
                icon=":material/download:",
                width="stretch",
                key=f"dl_qa_rep_{pid}_{st.session_state.get('active_tab', 'x')}",
            )
            d_c2.caption(f"Saved standalone report: `{rep_out}`")


def _render_shot_contact_sheet(bp: ProjectBlueprint, key_prefix: str = "tab2") -> None:
    """Shot Contact Sheet with 4-mode Style Director, Keyframe-First Gate, Motion Scores & Animate/Regenerate."""
    gate_mgr = KeyframeGateManager(bp.project_id)
    active_style_id = resolve_style_id(st.session_state.get("visual_director_style") or getattr(bp, "style_id", "pixar_3d"))

    with st.container(border=True):
        s_l, s_gate, s_all, s_r = st.columns([2.2, 1.3, 1.3, 1.0], vertical_alignment="center")
        s_l.subheader("Shot Contact Sheet (Keyframe-First)", anchor=False, icon=":material/grid_view:")
        require_gate = bool(s_gate.toggle("Keyframe-First Gate", key=f"kf_gate_{key_prefix}", value=bool(st.session_state.get("keyframe_first_gate_toggle", True))))
        st.session_state.keyframe_first_gate_toggle = require_gate
        if s_all.button("Approve All Frames", icon=":material/done_all:", width="stretch", key=f"btn_approve_all_{key_prefix}"):
            n_app = gate_mgr.approve_all_generated()
            st.toast(f"Approved {n_app} generated keyframe(s).", icon=":material/check_circle:")
            st.rerun()
        s_r.caption(f"Props: {len(getattr(bp, 'prop_registry', []) or [])}")

        shots_flat: list[tuple[int, object]] = []
        for sc in bp.scenes:
            subs = getattr(sc, "sub_shots", None) or slice_scene_into_micro_shots(sc)
            sc.sub_shots = subs
            for sh in subs:
                shots_flat.append((sc.scene_id, sh))

        if not shots_flat:
            st.caption("No micro-shots planned yet.")
            return

        for row_start in range(0, min(12, len(shots_flat)), 3):
            row = shots_flat[row_start : row_start + 3]
            rcols = st.columns(3)
            for col_i, (sc_id, sh) in enumerate(row):
                with rcols[col_i]:
                    with st.container(border=True):
                        kstate = gate_mgr.get_shot_state(sh.shot_id)
                        kf_stat = kstate.get("status", "pending")
                        kf_path = Path(kstate.get("keyframe_path") or "") if kstate.get("keyframe_path") else None
                        if kf_path and kf_path.exists():
                            st.image(str(kf_path), alt=f"Keyframe {sh.shot_id}", width="stretch")

                        m_score = getattr(sh, "motion_score", None)
                        m_warn = bool(getattr(sh, "motion_warning", False))
                        motion_txt = "Pending" if m_score is None else (f"Static ({m_score:.2f})" if m_warn else f"Motion {m_score:.2f}")
                        motion_cls = "cs-pill cs-pill-bad" if m_warn else ("cs-pill cs-pill-ok" if m_score is not None else "cs-pill")
                        kf_cls = "cs-pill cs-pill-ok" if kf_stat == "approved" else ("cs-pill cs-pill-warn" if kf_stat == "generated" else "cs-pill")

                        st.markdown(f"**{sh.shot_id}** · `{sh.duration_sec:.1f}s`")
                        st.markdown(
                            f'<span class="{kf_cls}">KF: {kf_stat}</span> '
                            f'<span class="cs-pill">{sh.camera_move}</span> '
                            f'<span class="{motion_cls}">{motion_txt}</span>',
                            unsafe_allow_html=True,
                        )
                        locks_txt = ", ".join([*(sh.character_locks or []), *(sh.prop_locks or [])]) or "Scene defaults"
                        st.caption(f"Locks: {locks_txt}")

                        kb1, kb2 = st.columns(2)
                        if kb1.button("Gen Frame", icon=":material/image:", width="stretch", key=f"btn_gen_kf_{key_prefix}_{sh.shot_id}"):
                            gate_mgr.generate_keyframe(
                                shot_id=sh.shot_id,
                                visual_prompt=sh.visual_prompt,
                                style_id=active_style_id,
                                scene_id=sc_id,
                                character_locks=sh.character_locks,
                                prop_locks=sh.prop_locks,
                            )
                            st.toast(f"Generated {sh.shot_id} still keyframe ({active_style_id}).", icon=":material/image:")
                            st.rerun()
                        if kb2.button("Approve", icon=":material/check:", width="stretch", disabled=(kf_stat not in ("generated", "approved")), key=f"btn_app_kf_{key_prefix}_{sh.shot_id}"):
                            gate_mgr.approve_keyframe(sh.shot_id)
                            st.toast(f"Approved {sh.shot_id} for video animation.", icon=":material/check_circle:")
                            st.rerun()

                        gate_chk = gate_mgr.can_animate_shot(sh.shot_id, require_approval=require_gate)
                        if st.button(
                            "Animate / Regenerate Shot",
                            icon=":material/refresh:",
                            width="stretch",
                            disabled=not gate_chk["allowed"],
                            key=f"btn_regen_{key_prefix}_{sh.shot_id}",
                        ):
                            try:
                                anim_res = gate_mgr.animate_shot(
                                    shot_id=sh.shot_id,
                                    duration_sec=sh.duration_sec,
                                    camera_move=sh.camera_move,
                                    scene_id=sc_id,
                                    require_approval=require_gate,
                                    upscale_1080p=bool(st.session_state.get("upscale_1080p_toggle", True)),
                                )
                                sh.motion_score = anim_res["motion_score"]
                                sh.motion_warning = anim_res["is_static"]
                                sh.status = "done"
                                st.session_state.blueprint = bp
                                st.toast(
                                    f"Animated {sh.shot_id} on {anim_res['backend_used']} (motion {anim_res['motion_score']:.2f}).",
                                    icon=":material/check_circle:",
                                )
                                st.rerun()
                            except KeyframeApprovalRequiredError as exc:
                                st.warning(str(exc), title="Keyframe Approval Needed", icon=":material/lock:")
        if len(shots_flat) > 12:
            st.caption(f"Showing first 12 of {len(shots_flat)} micro-shots.")


# ==============================================================================
# SINGLE-PAGE CONTINUOUS FLOWING WAVE BACKGROUND
# ==============================================================================
_render_continuous_wave_background()


# ==============================================================================
# CLEAN SIDEBAR (ZERO AUTO-LOAD, EXPLICIT OPEN)
# ==============================================================================
with st.sidebar:
    st.subheader(":material/movie_edit: Creator Studio", anchor=False)
    if st.session_state.get("_pending_delete_toast"):
        st.toast(st.session_state.pop("_pending_delete_toast"), icon=":material/delete:")
    kag_info = _cached_kaggle_status()
    with st.container(horizontal=True):
        st.badge("Zero-Token" if not is_cloud_api_allowed() else "Cloud Search", color="orange")
        if kag_info["connected"]:
            _kbadge = f"@{kag_info['username']}" if kag_info.get("username") else "Kaggle Ready"
            st.badge(_kbadge, color="green")
        else:
            st.badge("Local Mode", color="gray")

    if kag_info["connected"] and kag_info.get("gpu_remaining_h") is not None:
        rem_h = float(kag_info["gpu_remaining_h"])
        tot_h = max(1.0, float(kag_info["gpu_total_h"] or 30.0))
        st.progress(min(1.0, rem_h / tot_h), text=f"GPU Quota: {rem_h:.1f}h / {tot_h:.0f}h")

    st.space("small")
    if st.button("New Project", type="primary", icon=":material/add_circle:", width="stretch", key="btn_new_proj"):
        _open_new_project_dialog()

    saved_projects = _list_saved_projects()
    load_opts = ["Select a project...", *saved_projects]
    if st.session_state.get("load_project_select") not in load_opts:
        st.session_state["load_project_select"] = "Select a project..."
    st.selectbox("Load Existing Project", options=load_opts, format_func=_format_project_label, key="load_project_select")
    st.button("Open", icon=":material/folder_open:", width="stretch", on_click=_on_open_project_click, key="btn_open_proj")

    with st.popover("Manage Project", icon=":material/folder_managed:", width="stretch"):
        _sel_drop = st.session_state.get("load_project_select", "Select a project...")
        _target_pid = _sel_drop if (_sel_drop and _sel_drop != "Select a project...") else st.session_state.project_id
        st.caption(f"Managing: **{_format_project_label(_target_pid)}**")
        _sb_rename_val = st.text_input("Project Name", value=(load_project_draft(_target_pid) or {}).get("display_name", ""), placeholder="Rename project...", key="sb_rename_input")
        if st.button("Apply Rename", icon=":material/edit:", width="stretch", key="btn_sb_rename"):
            if _sb_rename_val.strip():
                _new_id, _clean_title = rename_project_workspace(_target_pid, _sb_rename_val.strip())
                _list_saved_projects.clear()
                if _target_pid == st.session_state.project_id:
                    st.session_state.project_id = _new_id
                    st.session_state.project_title_input = _clean_title
                    st.session_state._draft_title = _clean_title
                    _hydrate_project_from_disk_if_ready(_new_id)
                st.toast(f"Renamed to {_clean_title}", icon=":material/check_circle:")
                st.rerun()
        if st.button("Duplicate Project", icon=":material/content_copy:", width="stretch", key="btn_sb_dup"):
            _dup_id = duplicate_project_workspace(_target_pid)
            _list_saved_projects.clear()
            _load_project_into_session(_dup_id)
            st.toast(f"Duplicated to {_dup_id}", icon=":material/content_copy:")
            st.rerun()
        st.divider()
        _confirm_del = st.checkbox("Confirm permanent delete", key="chk_confirm_del_proj")
        st.button(
            f"Delete '{_target_pid}'",
            icon=":material/delete:",
            width="stretch",
            disabled=not _confirm_del,
            on_click=_on_delete_project_click,
            args=(_target_pid,),
            key="btn_del_proj",
        )

    st.space("small")
    st.caption(f"Workspace ID: `{st.session_state.project_id}`")
    lang_options = {k: f"{v.name} ({v.native_name})" for k, v in LANGUAGES.items()}
    st.session_state.setdefault("global_target_lang", "en")
    target_lang = st.selectbox(
        "Output Language",
        options=list(lang_options.keys()),
        format_func=lambda k: lang_options[k],
        key="global_target_lang",
        on_change=_on_sidebar_lang_change,
    )

    st.space("small")
    if st.button(
        "Kaggle Connected" if kag_info["connected"] else "Connect Kaggle GPU",
        icon=":material/cloud_done:" if kag_info["connected"] else ":material/bolt:",
        width="stretch",
        key="btn_kag_dlg",
    ):
        _open_kaggle_dialog()

    if st.button("Cloud API Settings", type="tertiary", icon=":material/tune:", width="stretch", key="btn_api_dlg"):
        _open_pro_keys_dialog()


# ==============================================================================
# LIVE PROJECT ANALYTICS DASHBOARD + STRICT SEGMENTED TAB NAVIGATION
# ==============================================================================
_hydrate_project_from_disk_if_ready(st.session_state.project_id)
bp_cur: ProjectBlueprint | None = st.session_state.blueprint

_h_title, _h_rename = st.columns([5.4, 1.1], vertical_alignment="bottom")
with _h_title:
    st.markdown(
        f'<div class="cs-top-bar-card">'
        f'<h1 class="cs-top-bar-title">Creator Studio</h1>'
        f'<p class="cs-top-bar-sub">Active Workspace: <strong>{_format_project_label(st.session_state.project_id)}</strong></p>'
        f'</div>',
        unsafe_allow_html=True,
    )
with _h_rename:
    if st.button("Rename", icon=":material/edit:", width="stretch", key="btn_hdr_rename"):
        _open_rename_project_dialog(st.session_state.project_id)


def _render_kpi_strip(pid: str, bp: ProjectBlueprint | None) -> None:
    kpi_data = _compute_project_analytics(pid, bp)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="cs-kpi-card"><div class="cs-kpi-label">Total Scenes</div><div class="cs-kpi-value">{kpi_data["scenes"]}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="cs-kpi-card"><div class="cs-kpi-label">Exact Duration</div><div class="cs-kpi-value">{kpi_data["duration"]}</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="cs-kpi-card"><div class="cs-kpi-label">Render Completion</div><div class="cs-kpi-value">{kpi_data["completion_pct"]}%</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="cs-kpi-card"><div class="cs-kpi-label">Shorts & Reels Ready</div><div class="cs-kpi-value">{kpi_data["shorts_ready"]}</div></div>',
        unsafe_allow_html=True,
    )


@st.fragment(run_every="10s")
def _live_kpi_strip_fragment(pid: str) -> None:
    _render_kpi_strip(pid, st.session_state.get("blueprint"))


_kpi_kjob = read_kaggle_job_state(st.session_state.project_id)
_kpi_ljob = read_local_job_state(st.session_state.project_id)
_kpi_live = (_kpi_kjob and _kpi_kjob.get("status") not in ("complete", "error", "cancelled", "")) or (
    _kpi_ljob and _kpi_ljob.get("status") == "running"
)
if _kpi_live:
    _live_kpi_strip_fragment(st.session_state.project_id)
else:
    _render_kpi_strip(st.session_state.project_id, bp_cur)

_active_compute = _render_compute_bar()

st.space("small")
active_tab = st.segmented_control(
    "Studio Navigation",
    options=STUDIO_TABS,
    key="active_tab",
    label_visibility="collapsed",
    width="stretch",
    on_change=_guard_active_tab,
)
if active_tab not in STUDIO_TABS:
    active_tab = st.session_state.get("_last_valid_tab", "1. Create")

# Global Non-Blocking Story & Hero Build Status Banner (Persists across ALL tabs!)
_active_build = read_build_job_state(st.session_state.project_id)
if _active_build:
    _b_stat = _active_build.get("status", "")
    if _b_stat == "running":
        _live_build_job_fragment(st.session_state.project_id)
    elif _b_stat == "cancelled":
        st.info(
            _active_build.get("step_label") or "Build stopped by user.",
            title="Build Stopped",
            icon=":material/stop_circle:",
        )
    elif _b_stat == "error":
        st.error(_active_build.get("error") or _active_build.get("step_label"), title="Build Paused", icon=":material/error:")
    elif _b_stat == "complete":
        _done_ts = float(_active_build.get("updated_at") or 0.0)
        if _done_ts > float(st.session_state.get("_last_done_build_ts", 0.0)):
            st.session_state._last_done_build_ts = _done_ts
            st.success(
                _active_build.get("step_label") or "Story, hero cast & audio locked!",
                title="Project Ready",
                icon=":material/check_circle:",
            )
        if active_tab == "1. Create" and bp_cur is not None:
            _nx1, _nx2 = st.columns(2)
            _nx1.button("Review Cast & Scenes →", icon=":material/movie_filter:", width="stretch", on_click=_go_to_tab, args=("2. Story & Cast",), key="btn_build_to_tab2")
            _nx2.button("Go to Render →", type="primary", icon=":material/bolt:", width="stretch", on_click=_go_to_tab, args=("3. Render",), key="btn_build_to_tab3")


# ==============================================================================
# VIEW 1: EDITORIAL STUDIO WORKSPACE, VOICEOVER WORKBENCH & SHOWCASE
# ==============================================================================
if active_tab == "1. Create":
    if st.session_state.get("_pending_insp_toast"):
        st.toast(st.session_state.pop("_pending_insp_toast"), icon=":material/check_circle:")

    st.markdown(
        """
        <div class="cs-editorial-masthead">
          <div class="cs-masthead-eyebrow">Editorial Production Studio</div>
          <h2 class="cs-masthead-title">What story will you direct today?</h2>
          <p class="cs-masthead-sub">Shape structured narrative beats, refine human voiceover with natural room warmth, and render 1080p episodes plus vertical Shorts across Colab and Hugging Face.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        # Priority 1: Story Prompt / Script Input
        user_prompt_text = st.text_area(
            "Story Prompt",
            height=120,
            placeholder="Describe your story, paste a script, or upload a PDF / audio file below...",
            label_visibility="collapsed",
            key="story_prompt_input",
            on_change=_sync_shadow,
            args=("_draft_prompt", "story_prompt_input"),
        )
        st.session_state._draft_prompt = user_prompt_text or ""
        if (user_prompt_text or "").strip():
            _pc_lang = st.session_state.get("hero_lang_select", st.session_state.get("global_target_lang", "en"))
            _pc_words = count_spoken_units(user_prompt_text, _pc_lang)
            _pc_spec = get_language_spec(_pc_lang)
            _pc_min = _pc_words / max(60.0, float(_pc_spec.wpm))
            st.caption(f"{_pc_words} words · ~{_pc_min:.1f} min spoken ({_pc_spec.name}) · Auto-saved")

        # Priority 2: Direct Source File Uploader + Disk-Backed Persistent Attachment List
        uploaded_files = st.file_uploader(
            "Upload PDF, Audio, Script, or Images (optional)",
            type=None,
            accept_multiple_files=True,
            key="source_uploader",
        )
        if uploaded_files:
            in_dir_persist = PROJECTS_DIR / st.session_state.project_id / "inputs"
            bad_files: list[str] = []
            for up_f in uploaded_files:
                ext_chk = Path(up_f.name).suffix.lower()
                if ext_chk == ".zip":
                    st.warning(
                        "ZIP archives belong in 3. Render -> Stitch a Kaggle.zip.",
                        title="Wrong Tab for ZIP Archive",
                        icon=":material/folder_zip:",
                    )
                elif ext_chk not in SUPPORTED_SOURCE_EXTS:
                    bad_files.append(ext_chk or up_f.name)
                else:
                    _save_upload(up_f, in_dir_persist)
            if bad_files:
                st.error(
                    f"Unsupported file format: {', '.join(bad_files)}. Upload a PDF, audio, script, or image.",
                    title="Unsupported File",
                    icon=":material/error:",
                )

        persisted_files = _list_project_attached_files(st.session_state.project_id)
        if persisted_files:
            st.caption(f"Attached Files ({len(persisted_files)}) — saved across tab switches:")
            for pf in persisted_files:
                fc1, fc2 = st.columns([5, 1], vertical_alignment="center")
                kb_sz = max(1, pf.stat().st_size // 1024)
                fc1.markdown(f":material/description: **{pf.name}** ({kb_sz:,} KB)")
                if fc2.button("Remove", key=f"rm_up_{pf.name}", width="stretch"):
                    pf.unlink(missing_ok=True)
                    st.rerun()

        # Priority 3: Single Compact Row of Primary Settings + Secondary Settings Popover
        d1, d2, d3, d4, d5, d6 = st.columns([1.25, 1.15, 0.9, 1.05, 1.15, 1.0], vertical_alignment="bottom")
        hero_proj_opts = ["+ New Project", *saved_projects]
        if st.session_state.get("hero_project_select") not in hero_proj_opts:
            st.session_state.hero_project_select = "+ New Project"
        d1.selectbox("Project", options=hero_proj_opts, key="hero_project_select", on_change=_on_hero_project_select)
        hero_lang = d2.selectbox(
            "Language",
            options=list(lang_options.keys()),
            format_func=lambda k: LANGUAGES[k].name,
            key="hero_lang_select",
            on_change=_on_hero_lang_change,
        )
        dur_choice = d3.selectbox(
            "Duration",
            options=list(DURATION_OPTIONS.keys()),
            key="hero_duration_select",
            on_change=_sync_shadow,
            args=("_draft_duration", "hero_duration_select"),
        )
        style_choice = d4.selectbox(
            "Style",
            options=list(STYLE_PRESETS.keys()),
            key="hero_style_select",
            on_change=_sync_shadow,
            args=("_draft_style", "hero_style_select"),
        )
        clips_choice = d5.selectbox(
            "Hero Clips",
            options=list(HERO_CLIP_OPTIONS.keys()),
            key="hero_clips_select",
            on_change=_sync_shadow,
            args=("_draft_clips", "hero_clips_select"),
        )

        with d6.popover("Settings", icon=":material/tune:", width="stretch"):
            proj_title_in = st.text_input(
                "Project Title (optional)",
                placeholder="e.g. Mars Crystal Ruins",
                key="project_title_input",
                on_change=_sync_shadow,
                args=("_draft_title", "project_title_input"),
            )
            use_imgs_as_keyframes = st.checkbox(
                "Use uploaded images as keyframes",
                key="use_imgs_kf",
                on_change=_sync_shadow,
                args=("_draft_use_imgs", "use_imgs_kf"),
            )
            shorts_count = st.selectbox(
                "Shorts + Reels Count",
                options=[2, 3, 4, 5],
                key="hero_shorts_count",
                on_change=_sync_shadow,
                args=("_draft_shorts", "hero_shorts_count"),
            )
            music_enabled = st.toggle(
                "Background Music Bed",
                key="hero_music_enabled",
                on_change=_sync_shadow,
                args=("_draft_music", "hero_music_enabled"),
            )
            translate_on_ingest = st.toggle(
                f"Auto-translate to {LANGUAGES[hero_lang].name}",
                key="translate_toggle",
                on_change=_sync_shadow,
                args=("_draft_translate", "translate_toggle"),
            )
            cloud_on = st.toggle("Enable Cloud APIs (Gemini Search)", value=is_cloud_api_allowed(), key="more_opt_cloud_toggle")
            os.environ["ALLOW_CLOUD_APIS"] = "1" if cloud_on else "0"
            if st.button("Add Custom Character", icon=":material/person_add:", width="stretch", key="btn_add_cast_tab1"):
                _open_character_dialog(st.session_state.project_id)

        target_lang = hero_lang
        target_minutes = DURATION_OPTIONS[dur_choice]
        visual_style = STYLE_PRESETS[style_choice]
        st.session_state.hero_count = HERO_CLIP_OPTIONS[clips_choice]

        # 4-Mode Visual Director Engine Strip
        vd_opts = list(VISUAL_STYLE_DIRECTORS.keys())
        vd_sid = st.segmented_control(
            "4-Mode Visual Director",
            options=vd_opts,
            format_func=lambda k: VISUAL_STYLE_DIRECTORS[k]["label"],
            key="visual_director_style",
            width="stretch",
        ) or "pixar_3d"
        vd_spec = VISUAL_STYLE_DIRECTORS[vd_sid]
        st.caption(f"**{vd_spec['label']}** · Lighting: {vd_spec['lighting']} · Lens: {vd_spec['color_lens']}")

        # Priority 4: Primary Conversion CTA (Builds Story + Cast + Refined Audio first; user renders from Tab 2/3)
        cta1, cta2 = st.columns([3, 1])
        start_btn = cta1.button(
            "Build Story & Cast",
            type="primary",
            icon=":material/movie_edit:",
            width="stretch",
            key="btn_generate_start",
        )
        draft_btn = cta2.button(
            "Quick Draft",
            icon=":material/edit_note:",
            width="stretch",
            key="btn_draft_only",
        )

    if start_btn or draft_btn:
        has_prompt = bool(user_prompt_text and user_prompt_text.strip())
        attached_now = _list_project_attached_files(st.session_state.project_id)
        if not attached_now and not has_prompt and bp_cur is None:
            st.error("Enter a story prompt, preview an inspiration story below, or attach a file first.", title="Story Needed", icon=":material/error:")
        else:
            prev_pid = st.session_state.project_id
            if proj_title_in and proj_title_in.strip():
                clean_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", proj_title_in.strip().lower()).strip("_")
                if clean_slug:
                    st.session_state.project_id = clean_slug
                    if clean_slug != prev_pid:
                        pre_cast = load_project_characters(prev_pid)
                        if pre_cast and not load_project_characters(clean_slug):
                            save_project_characters(clean_slug, pre_cast)
                        old_in_dir = PROJECTS_DIR / prev_pid / "inputs"
                        new_in_dir = PROJECTS_DIR / clean_slug / "inputs"
                        if old_in_dir.exists():
                            new_in_dir.mkdir(parents=True, exist_ok=True)
                            for old_f in old_in_dir.iterdir():
                                if old_f.is_file() and old_f.name != "user_prompt.txt":
                                    shutil.copy2(str(old_f), str(new_in_dir / old_f.name))

            pid_run = st.session_state.project_id
            final_inputs = [str(p) for p in _list_project_attached_files(pid_run)]
            build_cfg = {
                "project_id": pid_run,
                "project_title": (proj_title_in or "").strip(),
                "prompt_text": (user_prompt_text or "").strip(),
                "input_files": final_inputs,
                "target_lang": target_lang,
                "target_minutes": float(target_minutes),
                "visual_style": visual_style,
                "shorts_count": int(shorts_count),
                "hero_count": int(st.session_state.hero_count),
                "use_imgs_as_keyframes": bool(use_imgs_as_keyframes),
                "music_enabled": bool(music_enabled),
                "translate_on_ingest": bool(translate_on_ingest),
                "mode": "draft",
                "worker_slug": st.session_state.kaggle_worker_slug,
            }
            launch_detached_project_build(pid_run, build_cfg)
            st.toast("Building story, hero cast & audio in the background — safe to switch tabs!", icon=":material/rocket_launch:")
            st.rerun()

    # --- Human Voiceover Workbench (Upload, A/B Preview, Phrase Timing Sync) ---
    _render_human_vo_workbench(st.session_state.project_id, bp_cur)

    # --- 1-Click Inspiration Previews ---
    st.space("small")
    st.subheader("Story Starters", anchor=False, icon=":material/tips_and_updates:")
    insp_cols = st.columns(4)
    for idx, card in enumerate(INSPIRATION_CARDS):
        with insp_cols[idx]:
            with st.container(border=True):
                poster_p = INSPIRATION_DIR / f"{card['id']}.jpg"
                if poster_p.exists():
                    st.image(str(poster_p), alt=card["title"], width="stretch")
                else:
                    st.markdown(
                        f'<div class="cs-insp-art" style="background: {card["gradient"]};">'
                        f'<span class="cs-insp-badge">{card["tag"]}</span>'
                        f'<span class="cs-insp-badge">{card["badge"]}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(f"**{card['title']}**")
                st.badge(card["badge"], color="orange")
                st.caption(card["prompt"])
                if st.button(
                    "Preview Story",
                    icon=":material/play_arrow:",
                    key=f"btn_preview_{card['id']}",
                    width="stretch",
                ):
                    _open_inspiration_preview_dialog(card)

    # --- Editorial Output Reference Strip ---
    st.space("small")
    st.subheader("Deliverable Specifications", anchor=False, icon=":material/auto_awesome_motion:")
    showcase = _find_showcase_assets()
    sc1, sc2, sc3 = st.columns(3)

    with sc1:
        with st.container(border=True):
            if showcase["master_mp4"]:
                st.video(showcase["master_mp4"], autoplay=True, loop=True, muted=True, alt="16:9 Full Episode Master Showcase")
            else:
                st.markdown(
                    '<div class="cs-showcase-stage" style="background: linear-gradient(135deg, #1C1917 0%, #44403C 55%, #9A3412 100%);">'
                    '</div>',
                    unsafe_allow_html=True,
                )
            st.markdown("**16:9 Full Episode Master**")
            st.caption("1920x1080 • -14 LUFS broadcast audio")

    with sc2:
        with st.container(border=True):
            if showcase["short_mp4"]:
                st.video(showcase["short_mp4"], autoplay=True, loop=True, muted=True, alt="9:16 Vertical Short Showcase")
            else:
                st.markdown(
                    '<div class="cs-showcase-stage" style="background: linear-gradient(135deg, #292524 0%, #57534E 55%, #B45309 100%);">'
                    '</div>',
                    unsafe_allow_html=True,
                )
            st.markdown("**9:16 Vertical Short**")
            st.caption("Safe-zone timed captions")

    with sc3:
        with st.container(border=True):
            b64_th = _thumb_preview_b64(showcase["thumb_png"]) if showcase["thumb_png"] else ""
            if b64_th:
                st.markdown(
                    f'<div class="cs-showcase-stage">'
                    f'<img class="cs-showcase-img" src="data:image/jpeg;base64,{b64_th}" alt="Editorial Thumbnail Frame"/>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="cs-showcase-stage" style="background: linear-gradient(135deg, #14532D 0%, #3F6212 52%, #B45309 100%);">'
                    '</div>',
                    unsafe_allow_html=True,
                )
            st.markdown("**16:9 & 9:16 Cover Art**")
            st.caption("High-contrast Unicode typography")


# ==============================================================================
# VIEW 2: STORY & CAST (STRICTLY PROJECT-SCOPED HERO CAST)
# ==============================================================================
elif active_tab == "2. Story & Cast":
    cur_pid = st.session_state.project_id
    proj_chars = load_project_characters(cur_pid)
    if bp_cur is not None and not proj_chars:
        proj_chars = extract_project_heroes_from_sources(bp_cur.project_id, bp_cur, st.session_state.get("source_bundle"))

    with st.container(border=True):
        c1, c2, c3 = st.columns([3.4, 1.1, 1.1], vertical_alignment="center")
        cast_title = f"Project Cast ({len(proj_chars)})" if proj_chars else "Project Cast"
        c1.subheader(cast_title, anchor=False, icon=":material/face:")
        if c2.button("Add Character", type="primary", icon=":material/person_add:", width="stretch", key="btn_add_cast"):
            _open_character_dialog(cur_pid)
        if c3.button(
            "Auto-Detect Heroes",
            icon=":material/auto_awesome:",
            width="stretch",
            disabled=(bp_cur is None),
            key="btn_auto_heroes",
        ):
            proj_chars = extract_project_heroes_from_sources(bp_cur.project_id, bp_cur, st.session_state.get("source_bundle"))
            st.toast(f"Detected {len(proj_chars)} hero(es) for this project.", icon=":material/check_circle:")
            st.rerun()

        if not proj_chars:
            st.info(
                "Select an existing project or create a new story from a prompt, PDF, or audio file to auto-generate its heroes — or click Add Character to describe one now.",
                title="No Project Characters Yet",
                icon=":material/group_add:",
            )
        else:
            for row_start in range(0, len(proj_chars), 4):
                row_items = proj_chars[row_start : row_start + 4]
                row_cols = st.columns(4)
                for col_i, vch in enumerate(row_items):
                    with row_cols[col_i]:
                        with st.container(border=True):
                            p_img = get_project_character_portrait_path(cur_pid, vch)
                            if p_img is not None:
                                st.image(str(p_img), alt=vch["name"], width="stretch")
                            st.markdown(f"**{vch['name']}**")
                            st.badge(vch.get("role") or "Hero", color="orange")
                            st.caption(vch["visual_dna"][:80] + ("..." if len(vch["visual_dna"]) > 80 else ""))
                            ca1, ca2 = st.columns(2)
                            with ca1.popover("Edit Face", width="stretch"):
                                ed_name = st.text_input("Name", value=vch["name"], key=f"ed_cn_{vch['char_id']}")
                                ed_role = st.text_input("Role", value=vch.get("role") or "Hero", key=f"ed_cr_{vch['char_id']}")
                                ed_dna = st.text_area("Appearance", value=vch["visual_dna"], height=90, key=f"ed_cd_{vch['char_id']}")
                                ed_img = st.file_uploader("Upload Face", type=["png", "jpg", "jpeg", "webp"], key=f"ed_ci_{vch['char_id']}")
                                if st.button("Save", type="primary", width="stretch", key=f"ed_cs_{vch['char_id']}"):
                                    upsert_project_character(
                                        project_id=cur_pid,
                                        name=ed_name.strip() or vch["name"],
                                        visual_dna=ed_dna.strip() or vch["visual_dna"],
                                        role=ed_role.strip() or "Hero",
                                        aliases=vch.get("aliases"),
                                        portrait_image_bytes=ed_img.getvalue() if ed_img else None,
                                        char_id=vch["char_id"],
                                    )
                                    st.toast(f"Updated {ed_name.strip() or vch['name']}.", icon=":material/check_circle:")
                                    st.rerun()
                            if ca2.button("Remove", key=f"rm_char_{vch['char_id']}", width="stretch"):
                                delete_project_character(cur_pid, vch["char_id"])
                                st.rerun()

    if bp_cur is None:
        st.info("Create or open a project to edit hooks and scenes.", title="No Active Project", icon=":material/edit_note:")
    else:
        bp_cur = _render_beat_grounding_inspector(bp_cur)
        _render_shot_contact_sheet(bp_cur, key_prefix="tab2")
        _render_human_vo_workbench(cur_pid, bp_cur)

        with st.container(border=True):
            seo_col1, seo_col2 = st.columns([3.4, 1.4], vertical_alignment="center")
            seo_col1.subheader("YouTube SEO Preview (Titles, Chapters & Tags)", anchor=False, icon=":material/trending_up:")
            if seo_col2.button("Refresh SEO Package", icon=":material/auto_awesome:", width="stretch", key="btn_gen_seo_tab2"):
                seo_out = generate_youtube_seo_package(
                    bp_cur,
                    style_id=st.session_state.get("visual_director_style", "pixar_3d"),
                    language_lock_mode=st.session_state.get("language_lock_mode_select", "English Only"),
                )
                bp_cur.seo_title_variants = seo_out["titles"]
                bp_cur.youtube_description = seo_out["description"]
                bp_cur.youtube_tags = seo_out["tags"]
                st.session_state._tab2_seo_preview = {"pid": bp_cur.project_id, **seo_out}
                st.toast("Generated SEO titles, >=10s chapters, .srt & focused tags.", icon=":material/check_circle:")
            _seo_prev = st.session_state.get("_tab2_seo_preview")
            if isinstance(_seo_prev, dict) and _seo_prev.get("pid") == bp_cur.project_id:
                st.code("\n".join(_seo_prev["titles"]), language="text")
                st.code(_seo_prev["description"], language="text")
                st.code(", ".join(_seo_prev["tags"]), language="text")

        with st.container(border=True):
            st.subheader("Opening Hook", anchor=False, icon=":material/local_fire_department:")
            chosen_idx = st.segmented_control(
                "Hook Style",
                options=list(range(len(bp_cur.cold_open_hooks))),
                format_func=lambda i: f"#{i + 1} {bp_cur.cold_open_hooks[i].style}",
                default=bp_cur.selected_hook_index,
                key="hook_picker",
            )
            if chosen_idx is not None:
                bp_cur.selected_hook_index = int(chosen_idx)
            active_h = bp_cur.cold_open_hooks[bp_cur.selected_hook_index]
            hc1, hc2 = st.columns([3, 1])
            active_h.cold_open_narration = hc1.text_input("Opening Line", value=active_h.cold_open_narration, key=f"hk_n_{bp_cur.selected_hook_index}")
            active_h.on_screen_text = hc2.text_input("Title Card", value=active_h.on_screen_text, key=f"hk_t_{bp_cur.selected_hook_index}")

        with st.container(border=True):
            st.subheader(f"Storyboard ({len(bp_cur.scenes)} Scenes)", anchor=False, icon=":material/view_carousel:")
            edited_scenes = st.data_editor(
                [s.model_dump() for s in bp_cur.scenes],
                width="stretch",
                hide_index=True,
                alt="Storyboard scenes editor",
                column_order=["scene_id", "chapter", "visual_tier", "estimated_duration_sec", "narration", "visual_prompt"],
                column_config={
                    "scene_id": st.column_config.NumberColumn("#", disabled=True, width="small"),
                    "chapter": st.column_config.TextColumn("Chapter", width="small"),
                    "visual_tier": st.column_config.SelectboxColumn("Motion", options=["parallax_25d", "standard_video", "hero_video"], required=True, width="small"),
                    "estimated_duration_sec": st.column_config.NumberColumn("Sec", format="%.1f", width="small"),
                    "narration": st.column_config.TextColumn("Narration", width="large"),
                    "visual_prompt": st.column_config.TextColumn("Visual Prompt", width="large"),
                },
                key="scenes_editor",
            )
            act_save, act_prev, act_next = st.columns([2, 1.5, 1.5])
            if act_save.button("Save Changes", type="primary", icon=":material/save:", width="stretch", key="btn_save_sb"):
                from planning.schemas import SceneSpec

                bp_cur.scenes = [SceneSpec.model_validate(r) for r in edited_scenes]
                bp_cur = recalculate_blueprint_timing(bp_cur)
                st.session_state.blueprint = bp_cur
                proj_dir = PROJECTS_DIR / bp_cur.project_id
                proj_dir.mkdir(parents=True, exist_ok=True)
                (proj_dir / "blueprint.json").write_text(bp_cur.model_dump_json(indent=2), encoding="utf-8")
                nb_out = EXPORTS_DIR / bp_cur.project_id / f"{bp_cur.project_id}_Wan22_14B_Kaggle.ipynb"
                export_wan22_kaggle_notebook(bp_cur, nb_out, hero_count=st.session_state.hero_count)
                st.toast("Storyboard saved.", icon=":material/check_circle:")

            if act_prev.button("Preview Scene 1", icon=":material/play_arrow:", width="stretch", key="btn_preview_s1"):
                if bp_cur.scenes:
                    from audio.tts_pipeline import synthesize_scene_audio
                    from render.motion_25d import generate_stylized_keyframe

                    s1 = bp_cur.scenes[0]
                    prev_dir = PROJECTS_DIR / bp_cur.project_id / "cache" / "previews"
                    prev_dir.mkdir(parents=True, exist_ok=True)
                    prev_img = PROJECTS_DIR / bp_cur.project_id / "cache" / "keyframes" / "scene_001.jpg"
                    prev_wav = prev_dir / "preview_s1.wav"
                    with st.spinner("Generating Scene 1 preview..."):
                        if not prev_img.exists():
                            generate_stylized_keyframe(
                                s1.visual_prompt,
                                prev_img,
                                size=(1280, 720),
                                seed_index=1,
                                subtitle_hint=s1.narration,
                            )
                        synthesize_scene_audio(
                            s1.narration,
                            prev_wav,
                            language=bp_cur.language,
                            voice_gender=st.session_state.get("voice_gender_choice", "female"),
                        )
                    st.session_state.scene1_preview = {
                        "pid": bp_cur.project_id,
                        "img": str(prev_img),
                        "wav": str(prev_wav),
                        "text": s1.narration,
                    }

            act_next.button("Continue to Render →", icon=":material/arrow_forward:", width="stretch", on_click=_go_to_tab, args=("3. Render",), key="btn_sb_to_render")

            _s1p = st.session_state.get("scene1_preview")
            if isinstance(_s1p, dict) and _s1p.get("pid") == bp_cur.project_id:
                _p_img = Path(_s1p.get("img", ""))
                _p_wav = Path(_s1p.get("wav", ""))
                if _p_img.exists() or _p_wav.exists():
                    with st.container(border=True):
                        st.caption("Scene 1 Instant Preview")
                        _pi_c, _pa_c = st.columns([1.2, 2])
                        if _p_img.exists():
                            _pi_c.image(str(_p_img), alt="Scene 1 visual preview", width="stretch")
                        if _p_wav.exists():
                            _pa_c.audio(str(_p_wav))
                        if _s1p.get("text"):
                            _pa_c.caption(_s1p["text"])


# ==============================================================================
# VIEW 3: RENDER (PROGRESS BAR + 4 MILESTONES + WATCHDOG + ZIP TOGGLE)
# ==============================================================================
elif active_tab == "3. Render":
    voice_gender = "female"
    if bp_cur is None:
        with st.container(border=True):
            st.subheader("Cloud & Local Render", anchor=False, icon=":material/bolt:")
            st.info("Generate a story in 1. Create or open a saved project to render.", title="No Project Active", icon=":material/movie:")
    else:
        with st.container(border=True):
            st.subheader("Render Controls", anchor=False, icon=":material/bolt:")
            max_h = len(bp_cur.scenes)
            cur_h = min(int(st.session_state.hero_count), max_h)
            c_sl, c_vg = st.columns([3, 1])
            new_h = c_sl.slider("Hero Motion Scenes", min_value=0, max_value=max_h, value=cur_h, key="hero_slider")
            st.session_state.hero_count = int(new_h)
            voice_gender = c_vg.segmented_control("Voiceover", options=["female", "male"], default="female", key="voice_seg") or "female"

            k_est = estimate_kaggle_minutes(bp_cur, hero_count=st.session_state.hero_count)
            nb_tab3 = EXPORTS_DIR / bp_cur.project_id / f"{bp_cur.project_id}_Wan22_14B_Kaggle.ipynb"

            b_cloud, b_local = st.columns(2)
            if b_cloud.button("Start Cloud Render", type="primary", icon=":material/cloud_upload:", width="stretch", key="btn_cloud_render"):
                k_now = get_kaggle_status_and_quota()
                if not k_now["connected"]:
                    _open_kaggle_dialog()
                else:
                    eng_r = ProjectRenderEngine(bp_cur)
                    eng_r.run_pipeline(provider_mode="fast_25d", tts_provider="edge_tts", voice_gender=voice_gender, stop_after_scene=0)
                    st.session_state.blueprint = eng_r.bp
                    export_wan22_kaggle_notebook(eng_r.bp, nb_tab3, hero_count=st.session_state.hero_count)
                    launch_detached_kaggle_auto_job(
                        project_id=eng_r.bp.project_id,
                        ipynb_path=nb_tab3,
                        worker_slug=st.session_state.kaggle_worker_slug,
                        estimated_min=k_est["total"],
                        total_scenes=len(eng_r.bp.scenes),
                        hero_count=st.session_state.hero_count,
                        voice_gender=voice_gender,
                    )
                    st.toast("Cloud render started.", icon=":material/rocket_launch:")
                    st.rerun()

            _done_cnt = 0
            _st_p = PROJECTS_DIR / bp_cur.project_id / "project_state.json"
            if _st_p.exists():
                try:
                    _st_data = json.loads(_st_p.read_text(encoding="utf-8"))
                    _done_cnt = len(_st_data.get("completed_scenes", []))
                except Exception:
                    _done_cnt = 0
            _tot_cnt = len(bp_cur.scenes)
            _rem_cnt = max(0, _tot_cnt - _done_cnt)
            _local_btn_label = f"Resume Local Render ({_rem_cnt} left)" if (0 < _done_cnt < _tot_cnt) else "Render Locally (2.5D)"
            if b_local.button(_local_btn_label, icon=":material/play_circle:", width="stretch", key="btn_local_render"):
                launch_detached_local_stitch(
                    project_id=bp_cur.project_id,
                    fallback_lang=bp_cur.language,
                    voice_gender=voice_gender,
                )
                st.toast("Local 2.5D render started.", icon=":material/play_circle:")
                st.rerun()

        kjob_now = read_kaggle_job_state(bp_cur.project_id)
        ljob_now = read_local_job_state(bp_cur.project_id)
        is_active = (kjob_now and kjob_now.get("status") not in ("complete", "error", "cancelled", "")) or (
            ljob_now and ljob_now.get("status") == "running"
        )
        if is_active:
            _live_render_fragment(bp_cur.project_id, voice_gender)
        elif kjob_now or ljob_now:
            _draw_progress_panel(bp_cur.project_id, bp_cur, voice_gender)

        _render_shot_contact_sheet(bp_cur, key_prefix="tab3")
        _render_qa_report_panel(bp_cur, bp_cur.project_id)

    st.space("small")
    with st.container(border=True):
        stitch_zip_on = st.toggle("Stitch a Kaggle.zip", value=False, key="stitch_kaggle_zip_toggle")
        if stitch_zip_on:
            st.subheader("Manual Kaggle ZIP Stitch", anchor=False, icon=":material/folder_zip:")
            z_up = st.file_uploader("Upload rendered_clips.zip", type=["zip"], key="zip_up_manual")
            a_up = st.file_uploader("Master Audio (optional)", type=["m4a", "mp3", "wav"], key="aud_up_manual")
            if st.button("Stitch & Master Now", type="primary", icon=":material/movie_filter:", width="stretch", disabled=(z_up is None), key="btn_stitch_manual"):
                _trigger_zip_stitch(z_up, a_up, bp_cur, target_lang)


# ==============================================================================
# VIEW 4: WATCH & POST (ACTIVE PROJECT ONLY + ON-DEMAND FOLDER ARCHIVE)
# ==============================================================================
else:
    active_exp_dir = EXPORTS_DIR / st.session_state.project_id
    active_yt = active_exp_dir / "youtube_long_16x9.mp4"
    active_shorts = sorted((active_exp_dir / "youtube_shorts").glob("*.mp4")) if (active_exp_dir / "youtube_shorts").exists() else []
    active_reels = sorted((active_exp_dir / "instagram_reels").glob("*.mp4")) if (active_exp_dir / "instagram_reels").exists() else []

    if not active_yt.exists() and not active_shorts and not active_reels:
        st.info(
            "Finish rendering your active project to preview the 1080p master, Shorts, Reels, and thumbnails here.",
            title="No Active Exports Yet",
            icon=":material/movie:",
        )
    else:
        _render_export_showcase(active_exp_dir)
        _render_qa_report_panel(bp_cur, st.session_state.project_id)

    st.space("medium")
    with st.expander("Browse Past Project Folders", expanded=False):
        archives = _list_export_archives()
        if not archives:
            st.caption("No past project exports found.")
        else:
            label_by_name = {a["name"]: a["label"] for a in archives}
            sel_col, open_col, close_col = st.columns([3, 1, 1], vertical_alignment="bottom")
            chosen_arch = sel_col.selectbox(
                "Archived Folder",
                options=[a["name"] for a in archives],
                format_func=lambda n: label_by_name.get(n, n),
                key="archive_folder_select",
            )
            if open_col.button("Open Folder", type="primary", icon=":material/folder_open:", width="stretch", key="btn_open_archive"):
                st.session_state.opened_archive_folder = chosen_arch
            if close_col.button("Close Preview", icon=":material/close:", width="stretch", key="btn_close_archive"):
                st.session_state.opened_archive_folder = None

            opened_name = st.session_state.get("opened_archive_folder")
            if opened_name and (EXPORTS_DIR / opened_name).exists():
                st.divider()
                _render_export_showcase(EXPORTS_DIR / opened_name, title_prefix=f"{opened_name} · ")
