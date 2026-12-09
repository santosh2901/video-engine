# Creator Video Engine — Architecture & Core Behavior Reference

Complete technical documentation of **Creator Video Engine**, covering system architecture, audio-first timing synchronization, the Hybrid FLUX + Wan 2.2 Dual-GPU cloud pipeline, local FFmpeg DSP/rendering, multilingual Indic script shaping, checkpoint fault tolerance, and readiness for GitHub + multi-user auth.

---

## 1. High-Level System Architecture

The engine splits heavy diffusion compute onto **ephemeral Kaggle `GPU T4 x2` workers** while keeping planning, neural TTS, ASR, 2.5D motion synthesis, audio mastering, subtitle shaping, and multi-platform packaging **100% local, deterministic, and zero-token**.

```mermaid
flowchart TD
    subgraph UI["Local Studio Layer (Streamlit - Zero AI Tokens)"]
        APP["story_studio/app.py (4-Tab UI)"]
        LAUNCH["story_studio/start_studio_app.pyw"]
    end

    subgraph CORE["Local Core Pipeline (CPU + FFmpeg + Local ONNX/Whisper)"]
        ING["ingestion/ (PDF, OCR, Faster-Whisper, SRT, Images)"]
        PLAN["planning/ (Pydantic Blueprint, Hooks, Chapters, SEO)"]
        TTS["audio/tts_pipeline.py (Edge-TTS, Breath Slicer, -14 LUFS Ducking)"]
        EXP["render/kaggle_exporter.py (Hybrid Notebook Builder)"]
        ASM["render/video_assembler.py (Staged Concat, Shorts, Reels)"]
        M25D["render/motion_25d.py (5-Mode Ken Burns + Cinema FX)"]
        CAP["render/captions_and_thumbs.py (Safe-Zone ASS + HarfBuzz Thumbs)"]
    end

    subgraph AUTO["Detached Cloud Orchestration"]
        BRG["render/kaggle_bridge.py (OAuth / Token / Quota / Push)"]
        WRK["render/kaggle_auto_worker.py (Detached Poll & Auto-Stitch)"]
    end

    subgraph KAG["Kaggle Ephemeral Dual-GPU Cloud (NvidiaTeslaT4 = T4 x2)"]
        FLUX["Phase 0: FLUX.1-Kontext-dev Q5_K_S + ReferenceLatent (Constant Character Keyframes)"]
        UMT5["Phase 1: UMT5-XXL Q4_K_M (Hero Prompt Tensors)"]
        WAN["Phase 2: Wan 2.2 I2V 14B + 4-Step Lightning LoRA (Top-N Heroes)"]
        ZIP["rendered_clips.zip (All .jpg + Hero .mp4 + storyboard.json)"]
    end

    LAUNCH --> APP
    APP --> ING --> PLAN --> TTS
    TTS --> EXP --> BRG --> WRK
    WRK -->|"kernels_push (acc=NvidiaTeslaT4)"| FLUX
    FLUX --> UMT5 --> WAN --> ZIP
    ZIP -->|"kernels_output auto-download"| WRK
    WRK --> ASM
    ASM --> M25D
    ASM --> CAP
```

---

## 2. End-to-End Automated Execution Sequence

Audio duration is **always locked before visual generation** so scene boundaries never drift across 1–30 minute timelines.

```mermaid
sequenceDiagram
    actor User as Creator
    participant UI as Studio UI (app.py)
    participant Plan as Planner & TTS
    participant Worker as Detached Auto-Worker
    participant Kaggle as Kaggle GPU T4 x2
    participant FFmpeg as Local Render Engine

    User->>UI: Enter script/files + Hero count (N=6) + Click 1-Click Auto-Produce
    UI->>Plan: Ingest sources & build ProjectBlueprint
    Plan->>Plan: Synthesize/slice per-scene WAVs & lock exact durations
    UI->>UI: Export Hybrid .ipynb (embedded storyboard + user keyframes)
    UI->>Worker: Spawn detached kaggle_auto_worker.py (writes kaggle_job.json)
    Worker->>Kaggle: kernels_push (machine_shape=NvidiaTeslaT4, internet=True)
    loop Every 30s (UI reads local kaggle_job.json via 15s fragment)
        Worker->>Kaggle: kernels_status(username/creator-engine-worker)
    end
    Note over Kaggle: GPU0 + GPU1 render FLUX keyframes (all scenes) then Wan 2.2 (N heroes) & auto-shutdown
    Kaggle-->>Worker: Status = COMPLETE
    Worker->>Kaggle: kernels_output -> rendered_clips.zip
    Worker->>FFmpeg: import_kaggle_clips_zip (Wan 1.18x + tail extend + FLUX 2.5D FX)
    FFmpeg->>FFmpeg: Master -14 LUFS audio w/ sidechain ducking + staged -c copy concat
    FFmpeg->>FFmpeg: Render 9:16 YT Shorts, IG Reels (safe-zone ASS) & 16:9/9:16 Thumbnails
    Worker-->>UI: kaggle_job.json status = complete (ready in Tab 4)
```

---

## 3. Core Engine Behaviors & Algorithms

### 3.1 Zero-Token Security Boundary (`config.py`)
- [config.py](file:///c:/Users/Navaneetha/Desktop/face-less/config.py) enforces `is_cloud_api_allowed()` (`ALLOW_CLOUD_APIS == "1"`, defaulting to `"0"`).
- Even if `GEMINI_API_KEY` or `OPENAI_API_KEY` exists in the host Windows environment, [content_planner.py](file:///c:/Users/Navaneetha/Desktop/face-less/planning/content_planner.py), [pdf_ingestor.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/pdf_ingestor.py), [image_ingestor.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/image_ingestor.py), and [language_utils.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/language_utils.py) bypass all paid cloud calls unless the user explicitly flips **Enable optional paid cloud APIs** in the sidebar.
- Offline resilience: [language_utils.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/language_utils.py) performs a fast `1.5s` socket reachability check before invoking `deep-translator`, preventing DNS hangs when offline.

### 3.2 Hybrid Hero Scene Selection & Slow-Motion Prevention
In [kaggle_exporter.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/kaggle_exporter.py) and [video_assembler.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/video_assembler.py):

```mermaid
flowchart LR
    S["Scene i (Locked Audio Duration D sec)"] --> H{"Is Scene in Top-N Hero List?"}
    H -->|"Yes (Action Score + Hook Priority)"| W["Kaggle Renders 1 Wan 2.2 Clip (49..81 frames @ 16fps)"]
    H -->|"No (Dialogue / Atmosphere)"| F["Kaggle Renders FLUX.1-schnell 1280x720 Keyframe Only"]
    W --> L{"Is D > 1.18 * RawClipDur + 0.65s?"}
    L -->|"No"| ST["Smooth setpts Stretch (<= 1.25x) to Exact D sec"]
    L -->|"Yes"| EX["Play Wan at 1.18x + Extract Last Frame + 2.5D Push-In Tail for Remainder"]
    F --> KB["Local 5-Mode 2.5D Ken Burns + Contrast/Vignette + 0.16s Micro-Fade"]
    ST --> C["Standardized 1920x1080 @ 24fps Scene Cache"]
    EX --> C
    KB --> C
```

1. **Hero Scoring (`select_hero_scene_ids`):** Ranks every scene using action-verb density (`leap`, `fly`, `battle`, `roar`, `strike`, `transform`, `victory`, etc.), visual tier weight (`hero_video = +1.5`, `standard_video = +0.5`), and a `+2.0` Cold-Open Hook bonus on Scene 1 so the first 5 seconds of every YouTube video always feature genuine 3D character motion.
2. **Dual-GPU Greedy Load Balancing (`run_split`):** On Kaggle `T4 x2`, scenes are greedily assigned across `GPU0` and `GPU1` by frame-cost weight (`WAN_MIN_PER_CLIP`), with a 15-second staggered worker launch to avoid CPU RAM spikes during GGUF weight mapping. ComfyUI runs inside `/tmp/ComfyUI` so `/kaggle/working/` stays clean and never hits Kaggle's output file-count limit.
3. **Zero Slow-Motion Tail Extension:** Each hero scene generates **one** Wan clip (`3.06s–5.06s` raw). If a scene's locked narration is `9.5s`, naively stretching `5.0s -> 9.5s` would cause unnatural `0.52x` slow motion. Instead, [video_assembler.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/video_assembler.py) plays the Wan clip at `1.18x`, extracts its final decoded frame via `extract_last_frame`, renders the remaining `3.6s` from that exact frame with a seamless 2.5D push-in, and losslessly concatenates both segments (`max_scene_err <= 0.02s`).

### 3.3 Checkpointed State & Crash Recovery

```mermaid
stateDiagram-v2
    [*] --> Pending: Blueprint Created
    Pending --> AudioLocked: Stage 1 WAV Synthesized / Sliced
    AudioLocked --> KagglePushed: Optional Auto-Kaggle Worker Started
    KagglePushed --> KaggleRunning: Poll Status every 30s
    KaggleRunning --> ZipDownloaded: Status == COMPLETE
    KaggleRunning --> KaggleError: Status == ERROR / Network Timeout
    KaggleError --> KagglePushed: Retry or Fetch-Only Recovery
    ZipDownloaded --> SceneCached: import_kaggle_clips_zip (Wan + FLUX 2.5D)
    AudioLocked --> SceneCached: Direct Local 2.5D Render
    SceneCached --> MasteredExport: -14 LUFS Ducking + Staged Concat + Shorts/Reels/Thumbs
    MasteredExport --> [*]
```

- **Per-scene disk checkpoints (`projects/<id>/project_state.json`):** Every scene tracks `audio` (`pending`/`done`/`failed`) and `video` (`pending`/`done`/`failed`). Re-running a 140-scene 30-minute episode after an interruption at Scene 72 skips Scenes 1–71 in milliseconds.
- **Constant-memory assembly (`staged_concat_mp4s`):** Joins scenes in staged batches of `<= 25` files using FFmpeg's concat demuxer (`-c copy`), avoiding massive multi-input filtergraphs.

### 3.4 Broadcast Audio Mastering & Multilingual Script Shaping
- **EBU R128 `-14 LUFS` + Sidechain Voice Ducking ([tts_pipeline.py](file:///c:/Users/Navaneetha/Desktop/face-less/audio/tts_pipeline.py)):** Loops and trims (`atrim` before `loudnorm`) the royalty-free Indian classical score ([indian_classical_divine_score.wav](file:///c:/Users/Navaneetha/Desktop/face-less/sanjeevani-hanuman/work/indian_classical_divine_score.wav)), automatically ducks background music whenever speech is active via `sidechaincompress`, and masters final loudness to `-14.0 LUFS` / `-1.5 dBTP` at `48 kHz` AAC.
- **Complex Indic & Global Typography ([captions_and_thumbs.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/captions_and_thumbs.py)):**
  - Pillow's default text draw breaks complex Indic conjuncts (Telugu *ottulu*, Hindi/Tamil ligatures) when Raqm is absent. Our thumbnail engine automatically routes non-ASCII titles through a temporary `.ass` script rendered by FFmpeg's `libass` + HarfBuzz shaper (`Nirmala UI`, `Spacing=0`) with relative paths (`cwd=tmp` to avoid Windows drive-letter colon escaping bugs).
  - Asymmetric vertical safe zones protect captions from UI overlays on both **YouTube Shorts** and **Instagram Reels** (`MarginL=90, MarginR=220, MarginV=480` on `1080x1920`).

---

## 4. Repository Module Map

| Module | Primary Responsibility |
| :--- | :--- |
| [config.py](file:///c:/Users/Navaneetha/Desktop/face-less/config.py) | 28+ language registry (WPM, neural voices, fonts), `is_cloud_api_allowed()` zero-token guard, NVENC/`libx264` hardware probe, cost estimator |
| [pdf_ingestor.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/pdf_ingestor.py) | PyMuPDF native Unicode text extraction + TOC chapter detection + rasterized scanned-page detection |
| [audio_ingestor.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/audio_ingestor.py) | `faster-whisper` local ASR (16 kHz WAV via FFmpeg + `soundfile` to avoid PyAV bugs) + `.srt`/`.vtt`/`.txt` parser |
| [image_ingestor.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/image_ingestor.py) | Multi-image natural sorting & keyframe asset ingestion |
| [context_builder.py](file:///c:/Users/Navaneetha/Desktop/face-less/ingestion/context_builder.py) | Paragraph deduplication and unified `source_bundle.json` packaging |
| [character_bible.py](file:///c:/Users/Navaneetha/Desktop/face-less/planning/character_bible.py) | Persistent Series Character Vault (`characters/`) + `FLUX.1-Kontext` portrait matching + bow/eye/skin-tone/prop anatomical prompt sanitizer |
| [schemas.py](file:///c:/Users/Navaneetha/Desktop/face-less/planning/schemas.py) & [content_planner.py](file:///c:/Users/Navaneetha/Desktop/face-less/planning/content_planner.py) | Pydantic `ProjectBlueprint`, 4 Cold-Open Hook variants, visual tier assignment, Shorts/Reels & SEO metadata generation |
| [tts_pipeline.py](file:///c:/Users/Navaneetha/Desktop/face-less/audio/tts_pipeline.py) | `edge-tts` / `kokoro` / uploaded-audio breath-window slicer, EBU R128 `-14 LUFS` mastering + music ducking, `.srt` builder |
| [kaggle_exporter.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/kaggle_exporter.py) | Self-contained Hybrid `.ipynb` generator (embedded WebP keyframes + dual-GPU `FLUX_WORKER` + `WAN_WORKER` + AST verifier) |
| [kaggle_bridge.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/kaggle_bridge.py) & [kaggle_auto_worker.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/kaggle_auto_worker.py) | Kaggle OAuth/token link, weekly GPU quota reader, `NvidiaTeslaT4` push, detached 30s status poller, auto-download & stitch |
| [motion_25d.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/motion_25d.py) | Single-frame oversampled `zoompan` (5 camera moves, 20x faster than `-loop 1`) + cinema contrast/vignette/micro-fade FX |
| [video_assembler.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/video_assembler.py) | Checkpointed `ProjectRenderEngine`, Hybrid ZIP importer with Wan tail-extension, staged MP4 concat, Shorts/Reels/Thumbnail packager |
| [captions_and_thumbs.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/captions_and_thumbs.py) | Safe-zone `.ass` subtitle & 3s hook-card burner + HarfBuzz-accurate 16:9 & 9:16 thumbnail renderer |
| [app.py](file:///c:/Users/Navaneetha/Desktop/face-less/story_studio/app.py) & [start_studio_app.pyw](file:///c:/Users/Navaneetha/Desktop/face-less/story_studio/start_studio_app.pyw) | 4-tab Streamlit production studio, live 15s Kaggle job fragment, windowless 1-click desktop launcher |
| [test_creator_engine_e2e.py](file:///c:/Users/Navaneetha/Desktop/face-less/tests/test_creator_engine_e2e.py) | 7-stage automated verification suite (syntax, multilingual PDF/OCR, 30-min blueprint, checkpoint resume, Hybrid ZIP, Kaggle auto-worker) |

---

## 5. GitHub Hosting & Next-Phase Multi-User Login Readiness

To ensure zero rework when we add user logins and push to GitHub after your test run:
1. **Clean Repository Hygiene ([.gitignore](file:///c:/Users/Navaneetha/Desktop/face-less/.gitignore)):** Excludes `.env`, `.kaggle/`, `kaggle.json`, `.streamlit/secrets.toml`, `ComfyUI/` (16.4 GB), `projects/`, and `exports/` while keeping source code, tests, docs, and the default music bed clean and portable.
2. **Per-Project Isolation:** All mutable state already lives under `projects/<project_id>/` and `exports/<project_id>/` (no hardcoded single-project globals), so scoping projects to `projects/<user_id>/<project_id>/` with Streamlit OIDC (`st.login` / `st.user` in `.streamlit/secrets.toml`) or Auth0 will drop directly onto the existing `ProjectRenderEngine(bp, projects_root=..., exports_root=...)` parameters without rewriting any core pipeline module.
