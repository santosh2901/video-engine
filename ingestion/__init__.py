"""Multimodal Ingestion Package (PDFs in any language + Scanned Vision OCR + Audio/Transcripts)."""
from .pdf_ingestor import ingest_pdf, parse_page_range
from .audio_ingestor import ingest_audio_or_transcript
from .image_ingestor import IMAGE_EXTS, ingest_image
from .context_builder import build_source_bundle

__all__ = [
    "IMAGE_EXTS",
    "ingest_image",
    "ingest_pdf",
    "parse_page_range",
    "ingest_audio_or_transcript",
    "build_source_bundle",
]
