"""ASGI Entrypoint for Hugging Face Spaces, Docker, and local `uvicorn` with `/health` check & temp cleanup."""
from __future__ import annotations

import os
import shutil
import time
from contextlib import asynccontextmanager

import streamlit as st
from starlette.responses import JSONResponse
from starlette.routing import Route

from config import ROOT_DIR, get_colab_config, get_hf_config
from render.compute_router import ComputeRouter
from render.video_assembler import cleanup_temp_workspace_files

STUDIO_VERSION = "2026.12.07.v22"
_START_MONO = time.monotonic()


def build_health_payload(probe_network: bool = False) -> dict:
    """Assemble lightweight host-readiness & compute status payload for `GET /health`."""
    ffmpeg_ok = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
    ccfg = get_colab_config()
    hcfg = get_hf_config()
    router = ComputeRouter()
    selection = router.select_active_backend(preferred="auto", probe_network=probe_network)
    return {
        "status": "ok" if ffmpeg_ok else "degraded",
        "service": "creator-studio",
        "version": STUDIO_VERSION,
        "uptime_sec": round(time.monotonic() - _START_MONO, 1),
        "ffmpeg_ok": ffmpeg_ok,
        "active_backend": selection["backend"],
        "colab_configured": bool(ccfg["url"]),
        "hf_space": bool(hcfg["space_id"]),
        "hf_configured": bool(hcfg["token"] or hcfg["worker_url"]),
    }


async def health_endpoint(request) -> JSONResponse:
    probe = request.query_params.get("probe") == "1"
    payload = build_health_payload(probe_network=probe)
    return JSONResponse(payload, status_code=200)


@asynccontextmanager
async def _studio_lifespan(app_instance):
    max_age = float(os.environ.get("TEMP_CLEANUP_MAX_AGE_HOURS", "24"))
    cleanup_temp_workspace_files(max_age_hours=max_age)
    yield {"version": STUDIO_VERSION}


app = st.App(
    str(ROOT_DIR / "story_studio" / "app.py"),
    routes=[Route("/health", health_endpoint, methods=["GET"])],
    lifespan=_studio_lifespan,
)
