"""Unified Source Context Builder (`source_bundle.json`).

Combines multiple ingested PDFs, audio files, and transcripts (in any mix of languages),
deduplicates overlapping paragraphs, preserves exact page/chapter/timestamp provenance,
and produces LLM-safe semantic chunks (~1,200 words max per chunk) so 300-page books or
60-minute recordings never overflow context windows.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from .language_utils import detect_language_safe, normalize_unicode


def _fingerprint(text: str) -> str:
    norm = re.sub(r"\W+", "", (text or "").lower(), flags=re.UNICODE)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def build_source_bundle(
    ingested_items: list[dict],
    output_json_path: str | Path | None = None,
    max_chars_per_chunk: int = 4800,
) -> dict:
    """Merge PDF and audio/transcript records into a clean, deduplicated `source_bundle.json`."""
    seen_hashes: set[str] = set()
    atomic_blocks: list[dict] = []
    source_manifest: list[dict] = []
    duplicates_removed = 0

    for item in ingested_items:
        stype = item.get("source_type", "unknown")
        sfile = item.get("source_file", "unknown")
        source_manifest.append({
            "source_file": sfile,
            "source_path": item.get("source_path", ""),
            "source_type": stype,
            "detected_language": item.get("primary_detected_language") or item.get("detected_language", "en"),
        })

        if stype == "pdf":
            for pg in item.get("pages", []):
                txt = normalize_unicode(pg.get("text", ""))
                if not txt:
                    continue
                fp = _fingerprint(txt)
                if len(txt) > 30 and fp in seen_hashes:
                    duplicates_removed += 1
                    continue
                seen_hashes.add(fp)
                atomic_blocks.append({
                    "source_file": sfile,
                    "source_type": "pdf",
                    "chapter": pg.get("chapter", ""),
                    "page_number": pg.get("page_number"),
                    "start_sec": None,
                    "end_sec": None,
                    "language": pg.get("target_language") or pg.get("detected_language", "en"),
                    "text": txt,
                })
        else:
            for seg in item.get("segments", []):
                txt = normalize_unicode(seg.get("text", ""))
                if not txt:
                    continue
                fp = _fingerprint(txt)
                if len(txt) > 40 and fp in seen_hashes:
                    duplicates_removed += 1
                    continue
                seen_hashes.add(fp)
                atomic_blocks.append({
                    "source_file": sfile,
                    "source_type": stype,
                    "chapter": "Spoken Transcript",
                    "page_number": None,
                    "start_sec": seg.get("start"),
                    "end_sec": seg.get("end"),
                    "language": item.get("target_language") or item.get("detected_language", "en"),
                    "text": txt,
                })

    # Pack atomic blocks into bounded context chunks preserving provenance ranges
    chunks: list[dict] = []
    cur_texts: list[str] = []
    cur_len = 0
    cur_meta: list[dict] = []

    def _flush_chunk():
        nonlocal cur_texts, cur_len, cur_meta
        if not cur_texts:
            return
        combined = "\n\n".join(cur_texts)
        pages = [m["page_number"] for m in cur_meta if m["page_number"] is not None]
        starts = [m["start_sec"] for m in cur_meta if m["start_sec"] is not None]
        ends = [m["end_sec"] for m in cur_meta if m["end_sec"] is not None]
        chapters = list(dict.fromkeys(m["chapter"] for m in cur_meta if m.get("chapter")))
        chunks.append({
            "chunk_id": len(chunks) + 1,
            "sources": sorted(set(m["source_file"] for m in cur_meta)),
            "chapters": chapters,
            "page_range": [min(pages), max(pages)] if pages else None,
            "time_range_sec": [min(starts), max(ends)] if (starts and ends) else None,
            "char_count": len(combined),
            "text": combined,
        })
        cur_texts, cur_len, cur_meta = [], 0, []

    for blk in atomic_blocks:
        t = blk["text"]
        # Never merge `user_prompt.txt` instructions into the same chunk as an uploaded script/PDF/audio file
        prompt_boundary = cur_meta and (
            (blk["source_file"] == "user_prompt.txt") != (cur_meta[-1]["source_file"] == "user_prompt.txt")
        )
        if cur_texts and (prompt_boundary or cur_len + len(t) + 2 > max_chars_per_chunk):
            _flush_chunk()
        cur_texts.append(t)
        cur_len += len(t) + 2
        cur_meta.append(blk)
    _flush_chunk()

    full_sample = " ".join(c["text"][:400] for c in chunks[:5])
    dominant_lang = detect_language_safe(full_sample, default="en") if full_sample else "en"

    bundle = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dominant_language": dominant_lang,
        "sources": source_manifest,
        "stats": {
            "sources_count": len(source_manifest),
            "atomic_blocks": len(atomic_blocks),
            "duplicates_removed": duplicates_removed,
            "chunks_count": len(chunks),
            "total_chars": sum(c["char_count"] for c in chunks),
        },
        "chunks": chunks,
    }

    if output_json_path:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    return bundle
