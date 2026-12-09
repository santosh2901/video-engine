"""Image Ingestor (`.png`, `.jpg`, `.jpeg`, `.webp`) for Scene Keyframe Animation & Vision OCR."""
from __future__ import annotations

import os
from pathlib import Path
from PIL import Image

from .language_utils import detect_language_safe, normalize_unicode, translate_text

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def ingest_image(
    image_path: str | Path,
    extract_ocr_or_caption: bool = True,
    target_language: str | None = None,
) -> dict:
    """Ingest an uploaded image as a visual keyframe asset + optional Gemini Vision OCR/scene description."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(str(path)) as im:
        width, height = im.size

    from config import is_cloud_api_allowed

    extracted_text = ""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip() if is_cloud_api_allowed() else ""
    if extract_ocr_or_caption and api_key:
        try:
            from google import genai
            from google.genai import types

            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            buf_path = path
            data_bytes = buf_path.read_bytes()
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    types.Part.from_bytes(data=data_bytes, mime_type=mime),
                    (
                        "If this image contains readable text in any language, transcribe all text faithfully. "
                        "If it is an illustration, character, or scene without text, describe the scene vividly in 2 sentences."
                    ),
                ],
            )
            extracted_text = normalize_unicode(resp.text or "")
        except Exception:
            extracted_text = ""

    if not extracted_text:
        stem_clean = path.stem.replace("_", " ").replace("-", " ").strip()
        extracted_text = f"Visual scene from uploaded image '{stem_clean}' ({width}x{height})."

    detected_lang = detect_language_safe(extracted_text, default="en")
    if target_language and target_language.lower() not in ("auto", "same", detected_lang):
        extracted_text = translate_text(extracted_text, target_language, source_lang=detected_lang)

    return {
        "source_type": "image",
        "source_file": path.name,
        "source_path": str(path.resolve()),
        "width": width,
        "height": height,
        "detected_language": detected_lang,
        "target_language": target_language or detected_lang,
        "segments_count": 1,
        "segments": [{"start": 0.0, "end": 5.0, "text": extracted_text, "words": []}],
    }
