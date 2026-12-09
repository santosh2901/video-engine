"""Audio-First Multilingual Narration, Exact `ffprobe` Timing Lock, Human VO, Lyria Score & Translation Locks."""
from .lyria_music import (
    BEAT_MOOD_PRESETS,
    DEFAULT_LYRIA_NEGATIVE_PROMPT,
    LyriaMusicGenerator,
    mix_vo_with_lyria_ducking,
)
from .translation_subtitles import (
    LANGUAGE_LOCK_MODES,
    generate_locked_subtitles_srt,
    translate_line_with_lock,
    validate_language_lock,
)
from .tts_pipeline import (
    HUMAN_VO_FILTER_CONFIG,
    build_human_vo_filter_chain,
    build_srt_from_locked_scenes,
    extract_speech_phrase_windows,
    master_project_audio,
    probe_media_duration,
    refine_human_voiceover_file,
    split_audio_into_n_breath_windows,
    synthesize_scene_audio,
    validate_human_vo_filter,
)

__all__ = [
    "BEAT_MOOD_PRESETS",
    "DEFAULT_LYRIA_NEGATIVE_PROMPT",
    "LyriaMusicGenerator",
    "mix_vo_with_lyria_ducking",
    "LANGUAGE_LOCK_MODES",
    "validate_language_lock",
    "translate_line_with_lock",
    "generate_locked_subtitles_srt",
    "HUMAN_VO_FILTER_CONFIG",
    "build_human_vo_filter_chain",
    "probe_media_duration",
    "split_audio_into_n_breath_windows",
    "extract_speech_phrase_windows",
    "refine_human_voiceover_file",
    "synthesize_scene_audio",
    "master_project_audio",
    "build_srt_from_locked_scenes",
    "validate_human_vo_filter",
]
