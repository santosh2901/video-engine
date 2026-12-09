"""Multilingual PDF Ingestor (`PyMuPDF` + Automatic Scanned/Garbled Page Vision OCR Fallback).

Features:
  - Optional 1-indexed page-range selection (e.g., '1-15', '1,4,8-12', or None for all pages).
  - Extracts selectable Unicode text in any language/script (Telugu, Hindi, Tamil, Arabic, CJK, Latin...).
  - Automatically detects scanned image-only pages (< `min_chars_per_page`) OR broken legacy font maps
    and routes those page slices to Gemini Multimodal Vision OCR so scanned books never return empty text.
  - Preserves chapter/section boundaries from PDF TOC bookmarks + heading heuristics and page numbers.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable

import pymupdf as fitz  # PyMuPDF

from .language_utils import (
    detect_language_safe,
    is_garbled_pdf_text,
    normalize_unicode,
    translate_text,
)


def parse_page_range(page_range: str | tuple[int, int] | None, total_pages: int) -> list[int]:
    """Return sorted 0-based page indices from 1-based user specification (e.g. '1-5, 8')."""
    if total_pages <= 0:
        return []
    if page_range is None or (isinstance(page_range, str) and not page_range.strip()):
        return list(range(total_pages))
    if isinstance(page_range, tuple) and len(page_range) == 2:
        a = max(1, int(page_range[0]))
        b = min(total_pages, int(page_range[1]))
        return list(range(a - 1, b)) if a <= b else []

    selected: set[int] = set()
    for part in str(page_range).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
             lo_s, hi_s = tok.split("-", 1)
             lo = max(1, int(lo_s.strip() or 1))
             hi = min(total_pages, int(hi_s.strip() or total_pages))
             for p in range(lo, hi + 1):
                 selected.add(p - 1)
        else:
            p = int(tok)
            if 1 <= p <= total_pages:
                selected.add(p - 1)
    return sorted(selected)


def _build_chapter_lookup(doc: fitz.Document) -> dict[int, str]:
    """Map 0-based page index -> active TOC chapter/section title."""
    toc = doc.get_toc(simple=True) or []
    if not toc:
        return {}
    page_to_chapter: dict[int, str] = {}
    current = "Introduction"
    toc_by_page: dict[int, list[str]] = {}
    for _lvl, title, page_1based in toc:
        idx = max(0, int(page_1based) - 1)
        if title and title.strip():
            toc_by_page.setdefault(idx, []).append(title.strip())
    for p_idx in range(len(doc)):
        if p_idx in toc_by_page:
            current = " — ".join(toc_by_page[p_idx][:2])
        page_to_chapter[p_idx] = current
    return page_to_chapter


def _infer_heading_from_page(page: fitz.Page, text: str) -> str | None:
    """Fallback heading detector when PDF lacks embedded bookmarks."""
    try:
        blocks = page.get_text("dict").get("blocks", [])
        best_line = ""
        best_size = 0.0
        for b in blocks[:5]:
            for ln in b.get("lines", [])[:3]:
                spans = ln.get("spans", [])
                if not spans:
                    continue
                sz = max(float(s.get("size", 0.0)) for s in spans)
                line_txt = "".join(s.get("text", "") for s in spans).strip()
                if sz >= 14.5 and 3 <= len(line_txt) <= 100 and sz > best_size:
                    best_size = sz
                    best_line = line_txt
        if best_line:
            return normalize_unicode(best_line)
    except Exception:
        pass
    first_ln = (text or "").splitlines()[0].strip() if text else ""
    if re.match(r"^(chapter|part|section|అధ్యాయం|अध्याय)\b", first_ln, flags=re.IGNORECASE):
        return first_ln[:100]
    return None


def _default_gemini_vision_ocr(png_bytes: bytes, page_num: int) -> str:
    """Extract text from a scanned or garbled PDF page image in ANY language via Gemini Vision."""
    from config import is_cloud_api_allowed

    api_key = os.environ.get("GEMINI_API_KEY", "").strip() if is_cloud_api_allowed() else ""
    if not api_key:
        return ""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                (
                    f"Perform high-accuracy multilingual OCR on page {page_num}. "
                    "Extract ALL visible text faithfully in its original language and script "
                    "(including Indic scripts like Telugu/Hindi/Tamil, CJK, Arabic, or Latin), "
                    "preserving headings and paragraph breaks. Do not add commentary."
                ),
            ],
        )
        return normalize_unicode(resp.text or "")
    except Exception:
        return ""


def ingest_pdf(
    pdf_path: str | Path,
    page_range: str | tuple[int, int] | None = None,
    min_chars_per_page: int = 40,
    target_language: str | None = None,
    vision_ocr_fn: Callable[[bytes, int], str] | None = None,
) -> dict:
    """Ingest a PDF in any language with automatic scanned/garbled page Vision OCR routing."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    ocr_callable = vision_ocr_fn or _default_gemini_vision_ocr
    pages_out: list[dict] = []
    scanned_pages: list[int] = []

    with fitz.open(str(path)) as doc:
        total_pages = len(doc)
        indices = parse_page_range(page_range, total_pages)
        chapter_map = _build_chapter_lookup(doc)
        running_chapter = "Document Start"

        for p_idx in indices:
            page = doc[p_idx]
            page_num = p_idx + 1
            raw_text = normalize_unicode(page.get_text("text") or "")
            non_ws_count = sum(1 for c in raw_text if not c.isspace())
            has_images = len(page.get_images(full=False)) > 0

            needs_ocr = (non_ws_count < min_chars_per_page) or (
                non_ws_count > 0 and is_garbled_pdf_text(raw_text)
            )
            extraction_method = "native_text"

            if needs_ocr:
                scanned_pages.append(page_num)
                pix = page.get_pixmap(dpi=200, alpha=False)
                png_bytes = pix.tobytes("png")
                ocr_text = normalize_unicode(ocr_callable(png_bytes, page_num))
                if ocr_text:
                    raw_text = ocr_text
                    extraction_method = "vision_ocr"
                else:
                    extraction_method = "vision_ocr_pending_key" if (has_images or non_ws_count == 0) else "low_text_native"

            chapter = chapter_map.get(p_idx) or _infer_heading_from_page(page, raw_text) or running_chapter
            running_chapter = chapter

            detected_lang = detect_language_safe(raw_text, default="en") if raw_text else "und"
            final_text = raw_text
            translated = False
            if raw_text and target_language and target_language.lower() not in ("auto", "same", detected_lang):
                final_text = translate_text(raw_text, target_language, source_lang=detected_lang)
                translated = (final_text != raw_text)

            pages_out.append({
                "page_number": page_num,
                "chapter": chapter,
                "extraction_method": extraction_method,
                "is_scanned_or_garbled": needs_ocr,
                "detected_language": detected_lang,
                "translated_to": target_language if translated else None,
                "original_text": raw_text if translated else None,
                "text": final_text,
                "char_count": len(final_text),
            })

    all_langs = [p["detected_language"] for p in pages_out if p["detected_language"] != "und"]
    primary_lang = max(set(all_langs), key=all_langs.count) if all_langs else "en"

    return {
        "source_type": "pdf",
        "source_file": path.name,
        "source_path": str(path.resolve()),
        "total_pages_in_pdf": total_pages,
        "ingested_pages_count": len(pages_out),
        "scanned_pages_detected": scanned_pages,
        "primary_detected_language": primary_lang,
        "target_language": target_language or primary_lang,
        "pages": pages_out,
    }
