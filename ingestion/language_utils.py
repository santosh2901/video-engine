"""All-Language Detection, Legacy Garbled-Font Detection, and Multi-Provider Translation."""
from __future__ import annotations

import os
import re
import unicodedata
from langdetect import LangDetectException, detect

SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0C00, 0x0C7F, "te"),     # Telugu
    (0x0900, 0x097F, "hi"),     # Devanagari (Hindi / Marathi / Sanskrit)
    (0x0B80, 0x0BFF, "ta"),     # Tamil
    (0x0C80, 0x0CFF, "kn"),     # Kannada
    (0x0D00, 0x0D7F, "ml"),     # Malayalam
    (0x0980, 0x09FF, "bn"),     # Bengali
    (0x0A80, 0x0AFF, "gu"),     # Gujarati
    (0x0A00, 0x0A7F, "pa"),     # Gurmukhi (Punjabi)
    (0x0600, 0x06FF, "ar"),     # Arabic / Urdu / Persian
    (0x0E00, 0x0E7F, "th"),     # Thai
    (0x3040, 0x30FF, "ja"),     # Hiragana / Katakana
    (0xAC00, 0xD7AF, "ko"),     # Hangul
    (0x4E00, 0x9FFF, "zh-cn"),  # CJK Unified Ideographs
    (0x0400, 0x04FF, "ru"),     # Cyrillic
]


def normalize_unicode(text: str) -> str:
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\x00", "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_language_safe(text: str, default: str = "en") -> str:
    """Detect language across 100+ scripts using Unicode block heuristics + langdetect."""
    sample = (text or "").strip()
    if not sample:
        return default

    # Fast exact check for distinct non-Latin scripts (handles even 2-word headings cleanly)
    counts: dict[str, int] = {}
    alpha_total = 0
    for ch in sample[:2000]:
        if ch.isalpha():
            alpha_total += 1
        cp = ord(ch)
        for lo, hi, code in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[code] = counts.get(code, 0) + 1
                break
    if counts and sum(counts.values()) >= max(3, int(0.2 * max(1, alpha_total))):
        best_script = max(counts.items(), key=lambda kv: kv[1])[0]
        if best_script in ("hi", "ar", "ru") and len(sample) >= 40:
            try:
                ld = detect(sample[:1500]).lower()
                if ld in ("hi", "mr", "ne", "sa", "ar", "ur", "fa", "ru", "uk", "bg"):
                    return ld
            except LangDetectException:
                pass
        return best_script

    try:
        code = detect(sample[:2000]).lower()
        return "zh-cn" if code.startswith("zh") else code
    except LangDetectException:
        return default


def is_garbled_pdf_text(text: str) -> bool:
    """Detect broken ToUnicode maps / Private-Use-Area glyphs common in legacy Indic/foreign PDFs."""
    non_ws = [c for c in (text or "") if not c.isspace()]
    if not non_ws:
        return True
    bad = 0
    for ch in non_ws:
        cp = ord(ch)
        cat = unicodedata.category(ch)
        if ch == "\ufffd" or (0xE000 <= cp <= 0xF8FF) or cat in ("Cc", "Cs", "Co"):
            bad += 1
    return (bad / len(non_ws)) > 0.06


_NET_CHECK_CACHE: bool | None = None


def _can_reach_translator() -> bool:
    global _NET_CHECK_CACHE
    if _NET_CHECK_CACHE is not None:
        return _NET_CHECK_CACHE
    import socket

    old_to = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(1.5)
        socket.getaddrinfo("translate.googleapis.com", 443)
        _NET_CHECK_CACHE = True
    except Exception:
        _NET_CHECK_CACHE = False
    finally:
        socket.setdefaulttimeout(old_to)
    return _NET_CHECK_CACHE


def translate_text(text: str, target_lang: str, source_lang: str = "auto") -> str:
    """Translate text from ANY language into `target_lang` via Gemini (if key set) or deep-translator."""
    cleaned = normalize_unicode(text)
    if not cleaned or not target_lang or target_lang.lower() == "auto":
        return cleaned

    tgt = target_lang.strip().lower()
    detected = detect_language_safe(cleaned, default="") if source_lang == "auto" else source_lang.lower()
    if detected and detected.split("-")[0] == tgt.split("-")[0] and detected != "zh-tw":
        return cleaned

    if not _can_reach_translator():
        return cleaned

    from config import is_cloud_api_allowed

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() if is_cloud_api_allowed() else ""
    if gemini_key:
        try:
            from google import genai

            client = genai.Client(api_key=gemini_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=(
                    f"Translate the following text accurately and naturally into language code '{tgt}'. "
                    "Preserve paragraph breaks, names, numbers, and storytelling tone. Output ONLY the translation:\n\n"
                    f"{cleaned}"
                ),
            )
            if resp and resp.text:
                return normalize_unicode(resp.text)
        except Exception:
            pass

    # Free 133-language fallback via deep-translator (chunked <= 4200 chars per request)
    try:
        from deep_translator import GoogleTranslator

        gt_tgt = "zh-CN" if tgt == "zh-cn" else ("zh-TW" if tgt == "zh-tw" else tgt)
        translator = GoogleTranslator(source="auto", target=gt_tgt)
        chunks: list[str] = []
        buf = ""
        for para in cleaned.split("\n"):
            if len(buf) + len(para) + 1 > 4000 and buf:
                chunks.append(translator.translate(buf) or buf)
                buf = para
            else:
                buf = f"{buf}\n{para}" if buf else para
        if buf:
            chunks.append(translator.translate(buf) or buf)
        return normalize_unicode("\n".join(chunks))
    except Exception:
        return cleaned
