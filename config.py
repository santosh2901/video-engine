"""Central Configuration, All-Language Registry, Unicode Font Resolver, and Hardware Probes.

Supports 100+ world and Indian languages for PDF/Audio ingestion, translation, WPM/CPM pacing,
multilingual neural TTS voice selection, and non-tofu Unicode rendering in Pillow & FFmpeg libass.
"""
from __future__ import annotations

import os
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
PROJECTS_DIR = ROOT_DIR / "projects"
EXPORTS_DIR = ROOT_DIR / "exports"
DEFAULT_MUSIC_BED = ROOT_DIR / "sanjeevani-hanuman" / "work" / "indian_classical_divine_score.wav"

PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT_DIR / ".env", override=False)


def is_cloud_api_allowed() -> bool:
    """Zero-token default: paid cloud LLM/vision APIs stay strictly disabled unless explicitly enabled."""
    return os.environ.get("ALLOW_CLOUD_APIS", "0").strip() == "1"


def get_colab_config() -> dict[str, str]:
    return {
        "url": os.environ.get("COLAB_WORKER_URL", "").strip().rstrip("/"),
        "api_key": os.environ.get("COLAB_API_KEY", "").strip(),
    }


def get_hf_config() -> dict[str, str]:
    return {
        "token": os.environ.get("HF_TOKEN", "").strip(),
        "worker_url": os.environ.get("HF_WORKER_URL", "").strip().rstrip("/"),
        "inference_model": os.environ.get("HF_INFERENCE_MODEL", "black-forest-labs/FLUX.1-schnell").strip(),
        "space_id": os.environ.get("SPACE_ID", "").strip(),
    }


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    name: str
    native_name: str
    wpm: int                  # Spoken words per minute (or effective units/min for CJK)
    edge_voice_female: str
    edge_voice_male: str
    font_family: str          # Windows font family name for libass
    font_file: str            # Windows C:\Windows\Fonts filename for Pillow
    is_cjk: bool = False
    is_rtl: bool = False


# Comprehensive All-Languages Catalog (Indian + Global Scripts) with fallback for any ISO-639 code
LANGUAGES: dict[str, LanguageSpec] = {
    "en": LanguageSpec("en", "English", "English", 145, "en-IN-NeerjaNeural", "en-US-ChristopherNeural", "Segoe UI", "segoeuib.ttf"),
    "te": LanguageSpec("te", "Telugu", "తెలుగు", 102, "te-IN-ShrutiNeural", "te-IN-MohanNeural", "Nirmala UI", "Nirmala.ttc"),
    "hi": LanguageSpec("hi", "Hindi", "हिन्दी", 128, "hi-IN-SwaraNeural", "hi-IN-MadhurNeural", "Nirmala UI", "Nirmala.ttc"),
    "ta": LanguageSpec("ta", "Tamil", "தமிழ்", 98, "ta-IN-PallaviNeural", "ta-IN-ValluvarNeural", "Nirmala UI", "Nirmala.ttc"),
    "kn": LanguageSpec("kn", "Kannada", "ಕನ್ನಡ", 100, "kn-IN-SapnaNeural", "kn-IN-GaganNeural", "Nirmala UI", "Nirmala.ttc"),
    "ml": LanguageSpec("ml", "Malayalam", "മലയാളം", 95, "ml-IN-SobhanaNeural", "ml-IN-MidhunNeural", "Nirmala UI", "Nirmala.ttc"),
    "bn": LanguageSpec("bn", "Bengali", "বাংলা", 118, "bn-IN-TanishaaNeural", "bn-IN-BashkarNeural", "Nirmala UI", "Nirmala.ttc"),
    "mr": LanguageSpec("mr", "Marathi", "मराठी", 115, "mr-IN-AarohiNeural", "mr-IN-ManoharNeural", "Nirmala UI", "Nirmala.ttc"),
    "gu": LanguageSpec("gu", "Gujarati", "ગુજરાતી", 118, "gu-IN-DhwaniNeural", "gu-IN-NiranjanNeural", "Nirmala UI", "Nirmala.ttc"),
    "pa": LanguageSpec("pa", "Punjabi", "ਪੰਜਾਬੀ", 122, "pa-IN-OjasNeural", "pa-IN-OjasNeural", "Nirmala UI", "Nirmala.ttc"),
    "ur": LanguageSpec("ur", "Urdu", "اردو", 125, "ur-IN-GulNeural", "ur-PK-AsadNeural", "Tahoma", "tahomabd.ttf", is_rtl=True),
    "sa": LanguageSpec("sa", "Sanskrit", "संस्कृतम्", 96, "hi-IN-SwaraNeural", "hi-IN-MadhurNeural", "Nirmala UI", "Nirmala.ttc"),
    "es": LanguageSpec("es", "Spanish", "Español", 150, "es-ES-ElviraNeural", "es-MX-JorgeNeural", "Segoe UI", "segoeuib.ttf"),
    "fr": LanguageSpec("fr", "French", "Français", 148, "fr-FR-DeniseNeural", "fr-FR-HenriNeural", "Segoe UI", "segoeuib.ttf"),
    "de": LanguageSpec("de", "German", "Deutsch", 132, "de-DE-KatjaNeural", "de-DE-ConradNeural", "Segoe UI", "segoeuib.ttf"),
    "pt": LanguageSpec("pt", "Portuguese", "Português", 145, "pt-BR-FranciscaNeural", "pt-BR-AntonioNeural", "Segoe UI", "segoeuib.ttf"),
    "it": LanguageSpec("it", "Italian", "Italiano", 148, "it-IT-ElsaNeural", "it-IT-DiegoNeural", "Segoe UI", "segoeuib.ttf"),
    "ru": LanguageSpec("ru", "Russian", "Русский", 130, "ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural", "Segoe UI", "segoeuib.ttf"),
    "ar": LanguageSpec("ar", "Arabic", "العربية", 120, "ar-SA-ZariyahNeural", "ar-SA-HamedNeural", "Tahoma", "tahomabd.ttf", is_rtl=True),
    "zh-cn": LanguageSpec("zh-cn", "Chinese (Simplified)", "简体中文", 230, "zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural", "Microsoft YaHei", "msyhbd.ttc", is_cjk=True),
    "zh-tw": LanguageSpec("zh-tw", "Chinese (Traditional)", "繁體中文", 220, "zh-TW-HsiaoChenNeural", "zh-TW-YunJheNeural", "Microsoft YaHei", "msyhbd.ttc", is_cjk=True),
    "ja": LanguageSpec("ja", "Japanese", "日本語", 260, "ja-JP-NanamiNeural", "ja-JP-KeitaNeural", "Yu Gothic", "YuGothB.ttc", is_cjk=True),
    "ko": LanguageSpec("ko", "Korean", "한국어", 125, "ko-KR-SunHiNeural", "ko-KR-InJoonNeural", "Malgun Gothic", "malgunbd.ttf"),
    "id": LanguageSpec("id", "Indonesian", "Bahasa Indonesia", 135, "id-ID-GadisNeural", "id-ID-ArdiNeural", "Segoe UI", "segoeuib.ttf"),
    "vi": LanguageSpec("vi", "Vietnamese", "Tiếng Việt", 145, "vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural", "Segoe UI", "segoeuib.ttf"),
    "th": LanguageSpec("th", "Thai", "ไทย", 135, "th-TH-PremwadeeNeural", "th-TH-NiwatNeural", "Tahoma", "tahomabd.ttf"),
    "tr": LanguageSpec("tr", "Turkish", "Türkçe", 130, "tr-TR-EmelNeural", "tr-TR-AhmetNeural", "Segoe UI", "segoeuib.ttf"),
    "nl": LanguageSpec("nl", "Dutch", "Nederlands", 142, "nl-NL-ColetteNeural", "nl-NL-MaartenNeural", "Segoe UI", "segoeuib.ttf"),
    "pl": LanguageSpec("pl", "Polish", "Polski", 132, "pl-PL-ZofiaNeural", "pl-PL-MarekNeural", "Segoe UI", "segoeuib.ttf"),
}


def get_language_spec(code: str | None) -> LanguageSpec:
    if not code:
        return LANGUAGES["en"]
    norm = code.strip().lower()
    if norm in LANGUAGES:
        return LANGUAGES[norm]
    short = norm.split("-")[0]
    if short == "zh":
        return LANGUAGES["zh-cn"]
    if short in LANGUAGES:
        return LANGUAGES[short]
    return LanguageSpec(norm, norm.upper(), norm.upper(), 135, "en-US-AriaNeural", "en-US-GuyNeural", "Segoe UI", "segoeuib.ttf")


def detect_script_font(text: str, fallback_lang: str = "en") -> tuple[str, str]:
    """Inspect actual Unicode codepoints in `text` so mixed-language or auto-detected strings
    always pick a Windows font that renders native glyphs cleanly (zero tofu boxes).
    """
    for ch in text:
        cp = ord(ch)
        # Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam, Sinhala
        if 0x0900 <= cp <= 0x0DFF:
            return ("Nirmala UI", _resolve_win_font("Nirmala.ttc"))
        # CJK Unified Ideographs / Hiragana / Katakana
        if (0x3040 <= cp <= 0x30FF) or (0x4E00 <= cp <= 0x9FFF):
            if 0x3040 <= cp <= 0x30FF:
                return ("Yu Gothic", _resolve_win_font("YuGothB.ttc"))
            return ("Microsoft YaHei", _resolve_win_font("msyhbd.ttc"))
        # Hangul
        if 0xAC00 <= cp <= 0xD7AF:
            return ("Malgun Gothic", _resolve_win_font("malgunbd.ttf"))
        # Arabic / Hebrew / Thai
        if (0x0590 <= cp <= 0x06FF) or (0x0E00 <= cp <= 0x0E7F):
            return ("Tahoma", _resolve_win_font("tahomabd.ttf"))
    spec = get_language_spec(fallback_lang)
    return (spec.font_family, _resolve_win_font(spec.font_file))


def _resolve_font(filename: str) -> str:
    """Resolve Unicode-capable font path across Windows, Linux/Docker (DejaVu/Noto), and macOS."""
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    linux_fonts = [
        Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansTelugu-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    mac_fonts = [
        Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
    ]
    for cand in (filename, "segoeuib.ttf", "arialbd.ttf", "arial.ttf"):
        p = win_fonts / cand
        if p.exists():
            return str(p)
    for lp in [*linux_fonts, *mac_fonts]:
        if lp.exists():
            return str(lp)
    return filename


def _resolve_win_font(filename: str) -> str:
    return _resolve_font(filename)


def count_spoken_units(text: str, lang_code: str = "en") -> int:
    """Count words (or CJK characters for Chinese/Japanese) for accurate duration pacing."""
    cleaned = unicodedata.normalize("NFC", text or "").strip()
    if not cleaned:
        return 0
    spec = get_language_spec(lang_code)
    if spec.is_cjk:
        cjk_chars = sum(1 for c in cleaned if not c.isspace() and unicodedata.category(c)[0] != "P")
        return max(1, cjk_chars)
    return len(cleaned.split())


_NVENC_CACHE: bool | None = None


def probe_nvenc_available() -> bool:
    """Live runtime check whether `h264_nvenc` actually encodes frames on this host/driver."""
    global _NVENC_CACHE
    if _NVENC_CACHE is not None:
        return _NVENC_CACHE
    try:
        r = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2:r=24",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=6,
        )
        _NVENC_CACHE = (r.returncode == 0)
    except Exception:
        _NVENC_CACHE = False
    return _NVENC_CACHE


def get_h264_encoder_args(quality: str = "high") -> list[str]:
    """Return hardware NVENC flags if operational, else mastering-grade libx264 flags."""
    if probe_nvenc_available():
        cq = "17" if quality == "high" else "19"
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", cq, "-pix_fmt", "yuv420p"]
    preset = "slow" if quality == "high" else "medium"
    return ["-c:v", "libx264", "-preset", preset, "-crf", "17", "-pix_fmt", "yuv420p"]


def estimate_project_cost(scenes: list[dict], provider_mode: str, tts_provider: str) -> dict:
    """Estimate API cost in USD before rendering so 30-minute episodes have zero surprise bills."""
    tts_chars = sum(len(s.get("narration", "")) for s in scenes)
    tts_usd = (tts_chars / 1000.0) * 0.18 if tts_provider == "elevenlabs" else 0.0

    vid_usd = 0.0
    tier_counts = {"parallax_25d": 0, "standard_video": 0, "hero_video": 0}
    for s in scenes:
        t = s.get("visual_tier", "parallax_25d")
        tier_counts[t] = tier_counts.get(t, 0) + 1
        if provider_mode in ("fast_25d", "local_comfyui", "kaggle_free_bundle"):
            continue
        if t == "standard_video":
            vid_usd += 0.18
        elif t == "hero_video":
            vid_usd += 0.45

    return {
        "tts_usd": round(tts_usd, 2),
        "video_usd": round(vid_usd, 2),
        "total_usd": round(tts_usd + vid_usd, 2),
        "tier_counts": tier_counts,
    }
