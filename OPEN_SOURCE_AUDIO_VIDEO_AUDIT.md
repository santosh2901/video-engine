# Open-Source Video & Audio Stack Audit + Zero-Cost Enhancement Roadmap

**System profiled:** Windows · NVIDIA GeForce GTX 1660 Ti Max-Q (`6 GB VRAM`, Turing `sm_75`, no native `bf16`) · `32 GB RAM` · `~1.9 TB` free disk.

---

## 1. Current System Audit: What Is Open Source vs. Closed / Cloud

| Component | Location / Tool | License / Open Source? | Cost | Role & Verdict |
|---|---|---|---|---|
| **ComfyUI 0.47.0** | `ComfyUI/` | **Open Source (GPL-3.0)** | Free | Local GPU workflow engine (`--lowvram --force-fp16`). Keep. |
| **LTX-Video 2B Distilled 0.9.8 + 2x Spatial Upscaler** | `ComfyUI/models/checkpoints/` | **Open Weights** (LTX-Video Community License — free for commercial/personal use under revenue cap) | Free | Fast local I2V on 6 GB VRAM. Best with `--lock-end` on wind/water/fire/action; weak on complex character limb turns. |
| **Depth-Anything-V2-Small** | `ComfyUI/parallax_shot.py` | **Open Source (Apache-2.0)** | Free | **New.** True 2.5D depth camera moves + embers. 100% anatomy-safe, preserves full Pixar keyframe crispness, ~15s/shot on GPU. |
| **ACE-Step 1.5 Turbo** | `ComfyUI/run_acestep_music.py` | **Open Source (Apache-2.0)** | Free | **New.** Generates 48 kHz stereo Indian classical devotional scores (Tanpura, temple bells, Bansuri, Raag Yaman) locally. |
| **RealESRGAN_x2plus** | `ComfyUI/models/upscale_models/` | **Open Source (BSD-3-Clause)** | Free | Neural 2x upscaler for wide/environment shots (avoid on soft Pixar faces where native 2-stage LTX looks cleaner). |
| **faster-whisper 1.2.1** | `story_studio/make_video.py`, `audit_pronunciation.py` | **Open Source (MIT)** | Free | **New.** Local speech-to-text for uploaded audio -> auto-subtitles AND automated pronunciation QA. |
| **Kokoro-82M v1.0** | `kokoro-v1.0.onnx` | **Open Source (Apache-2.0)** | Free | 100% offline TTS engine. Needs IPA for Sanskrit names; great offline fallback. |
| **edge-tts (`en-IN-NeerjaExpressiveNeural`)** | `generate_indian_devotional_voice.py` | **Hybrid** (LGPL-3.0 client, **Microsoft closed cloud voice**) | Free | Best free native Indian English pronunciation right now, but requires internet and relies on Microsoft's service. |
| **FFmpeg 9.0.2** | System PATH | **Open Source (LGPL/GPL)** | Free | Mastering, subtitle burn-in, H.264 1080p cinema encoding. |
| **youtube-agent plugin** | `~/.gemini/config/plugins/youtube-agent/` | **Open Source (MIT)** | Free | Packaging, hooks, titles, SEO, chapters, Shorts, retention scripts. |
| **gemini-api plugin** | `~/.gemini/config/plugins/gemini-api/` | **Closed Cloud API** (needs paid `GEMINI_API_KEY`) | Paid | Installed but unused in our local pipeline. |
| **kling-ai plugin** | `~/.gemini/config/plugins/kling-ai/` | **Closed Cloud Service** (paid credits) | Paid | Installed but unused; optional only if you later buy credits for 2–3 hero shots. |

---

## 2. Key Elements That Were Missing (Now Fixed)

1. **No Automated Pronunciation & Pace QA:** Previously, fast spikes (`150–180 WPM`) and slurred words (*"vowed"*, *"bowed"*, *"shockwaves"*, *"Bharata wept in awe"*, *"Dronagiri"*, *"dying"*) slipped through. Added `audit_pronunciation.py` (local `faster-whisper`) + adaptive WPM pace-capping (`<= 136 WPM`).
2. **No Limb-Safe Animation Mode:** Single-frame I2V on a 2B model lets far limbs blend into backgrounds on 3-second clips. Added **two fixes**:
   - **First+Last Frame Lock (`--lock-end`)** in `ComfyUI/run_ltx_i2v.py` using ComfyUI's native `LTXVAddGuide` + `LTXVCropGuides`.
   - **Depth-Anything-V2 2.5D Parallax (`ComfyUI/parallax_shot.py`)** for character close-ups where Pixar detail and anatomy must stay 100% spotless.
3. **No Uploaded-Audio or Reusable Text-Prompt Studio:** Added `story_studio/` (`make_video.py` + `web_ui.py` + `launch_studio.bat`) so you can drop in your own recorded narration and/or music, or paste a text script, and build a finished 1080p subtitled video with **zero AI tokens**.
4. **Synthetic Background Music:** Replaced simple Karplus-Strong plucks with **ACE-Step 1.5 Turbo** generating authentic 48 kHz Indian classical devotional ambience (Tanpura drone + sacred temple bells + Raag Yaman resonance) with voice-triggered sidechain ducking.

---

## 3. Best Open-Source GitHub Repos to Upgrade Further (Free / Minimal Cost)

### A. Video & Pixar-Level Visuals
| Repo | License | Why It Matters for Your 6 GB GTX 1660 Ti |
|---|---|---|
| [`city96/ComfyUI-GGUF`](https://github.com/city96/ComfyUI-GGUF) | Apache-2.0 | Lets ComfyUI load **GGUF Q4/Q5** video & image models on 6 GB VRAM (halves VRAM usage vs FP16). |
| [`Wan-Video/Wan2.2`](https://github.com/Wan-Video/Wan2.2) (`Wan2.2-TI2V-5B` GGUF) | Apache-2.0 | Major leap in character anatomy & Pixar-like coherence over LTX-Video 2B. Runs slowly locally via `ComfyUI-GGUF` (~15–25 min/clip) — OR run **Wan 2.2 14B** for **\$0** on **Kaggle's free 30 hrs/week GPU quota** (`2x T4 30 GB` / `P100`). |
| [`Fannovel16/ComfyUI-Frame-Interpolation`](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) (RIFE v4.9) | MIT | Generate AI video at `12 fps` (2x faster!) and interpolate cleanly to silky `24 fps` with RIFE. |
| [`comfyanonymous/ComfyUI`](https://github.com/comfyanonymous/ComfyUI) + **FLUX.1-schnell GGUF Q4** / **SDXL Juggernaut** | Apache-2.0 | Generate unlimited Pixar-style 16:9 keyframes **100% locally for \$0** (zero cloud image-gen quotas or AI tokens!). |
| [`Blender`](https://www.blender.org/) | GPL-3.0 | The only truly free tool capable of real studio Pixar-level 3D character animation if you ever build reusable 3D rigs. |

### B. 100% Open-Source Indian Vocals (If You Want to Replace Microsoft Neerja Completely Offline)
| Repo | License | Best Use Case |
|---|---|---|
| [`AI4Bharat/IndicF5`](https://github.com/AI4Bharat/IndicF5) | Open Source | Record (or supply) one clean 10-second Indian storyteller clip and clone that exact natural voice, pace, and Indian pronunciation across unlimited videos — 100% offline! |
| [`ai4bharat/indic-parler-tts`](https://huggingface.co/ai4bharat/indic-parler-tts) | Apache-2.0 | Prompt-driven Indian English & Hindi TTS (type *"calm, slow, devotional Indian female storyteller"* directly). |
| [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 | Already installed locally; fastest offline option (`82M` params). |

### C. Indian Classical Music & Sound Design
| Repo | License | Best Use Case |
|---|---|---|
| [`ace-step/ACE-Step-1.5`](https://github.com/ace-step/ACE-Step-1.5) | Apache-2.0 | **Already installed** natively in ComfyUI (`run_acestep_music.py`). Generates 48 kHz copyright-free Indian classical devotional tracks locally. |

---

## 4. How to Minimize AI Token Spend on Future Videos (90%+ Reduction)

1. **Zero tokens for audio, subtitles, music, motion, and rendering:** Double-click `story_studio/launch_studio.bat` (or run `story_studio/make_video.py`) to handle transcription (`faster-whisper`), voiceover, ACE-Step music, 2.5D Parallax / Locked LTX motion, subtitle burn-in, and 1080p MP4 mastering locally.
2. **Zero tokens for keyframes:** Install `ComfyUI-GGUF` + `FLUX.1-schnell-Q4_K_S.gguf` (Apache-2.0) into ComfyUI to generate all future 16:9 Pixar keyframes locally for free.
3. **Zero-cost hero shots beyond 6 GB VRAM:** Use **Kaggle Notebooks** (free 30 hours/week GPU) with a reusable Wan 2.2 I2V notebook for your 3–4 toughest character action shots per video, then drop those clips into `story_studio/` alongside your local 2.5D parallax shots.
