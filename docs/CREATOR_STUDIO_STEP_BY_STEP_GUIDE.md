# Creator Video Engine — End-to-End Step-by-Step User Guide

Produce **30+ multilingual 1080p Pixar-style episodes, YouTube Shorts, Instagram Reels, and thumbnails per month** at **\$0 cost** and **0 AI tokens**.

> [!IMPORTANT]
> **Zero-Token Guarantee:** By default, the desktop studio runs in **Local Zero-Token Mode** (`ALLOW_CLOUD_APIS=0`). Launching the app, writing/ingesting scripts, generating neural voiceovers (`edge-tts`), transcribing audio (`faster-whisper`), orchestrating Kaggle GPUs, and mastering 1080p/9:16 videos consume **0 Antigravity/LLM tokens** and **\$0 in API bills**.

---

## 1. Launching the Studio & One-Time Kaggle Link

### Step 1.1 — Open Creator Video Engine
- Double-click the **Creator Video Engine** shortcut on your Desktop (which runs [start_studio_app.pyw](file:///c:/Users/Navaneetha/Desktop/face-less/story_studio/start_studio_app.pyw) silently without a console box and opens `http://localhost:8501`), **or** run from PowerShell:
  ```powershell
  cd C:\Users\Navaneetha\Desktop\face-less
  streamlit run story_studio\app.py
  ```

### Step 1.2 — Link Your Free Kaggle Account Once (Stays Logged In)
1. In the **left sidebar**, click **Kaggle auto-GPU link (\$0 · stays logged in)**.
2. Choose **either** sign-in option (you only do this once on your PC):
   - **Option A — 1-Click Browser Sign-In (Recommended):** Click **Browser sign-in**. Approve access in the browser tab that opens, then click **Verify** in the sidebar. Kaggle caches an OAuth refresh credential locally so you never need to keep a browser tab open.
   - **Option B — API Token or `kaggle.json`:** Go to `https://www.kaggle.com/settings/api`, generate a token (`KGAT_...` or `kaggle.json`), upload/paste it in the sidebar, and click **Save Kaggle credentials**.
3. Once connected, the sidebar displays:
   - Your handle (`@your_username`)
   - Your **live remaining weekly Kaggle GPU quota** (for example, `28.5h / 30h GPU left`).

> [!TIP]
> Credentials are saved outside the project folder under `C:\Users\Navaneetha\.kaggle\` and excluded by [.gitignore](file:///c:/Users/Navaneetha/Desktop/face-less/.gitignore), so they will never be uploaded when we push the project to GitHub.

---

## 2. Choosing Your Production Workflow

```mermaid
flowchart LR
    A["Your Story Idea, Script, PDF, Images, or Audio"] --> B{"Choose Workflow in Tab 1"}
    B -->|"30+ Pixar Videos / Month ($0)"| C["Workflow A: 1-Click Auto-Kaggle T4 x2 + Auto-Stitch"]
    B -->|"Have Your Own Images + Audio"| D["Workflow B: Instant Local Sync & Render (2-4 min)"]
    B -->|"Review / Customize Before GPU Run"| E["Workflow C: Build Storyboard First -> Edit in Tab 2 -> Launch in Tab 3"]
    C --> F["Tab 4: Upload-Ready 16:9 MP4 + SRT + Shorts + Reels + Thumbnails"]
    D --> F
    E --> F
```

---

## 3. Workflow A — 1-Click Hands-Free Pixar Production (Recommended)

Use this workflow to turn a topic, script, PDF, or audio narration into a complete Pixar 3D episode automatically.

1. **Select Language & Project ID (Left Sidebar):**
   - Enter a memorable **Project ID** (for example, `krishna_govardhana_telugu` or `ramayana_ep02`).
   - Pick your **Target output language** (for example, `Telugu (తెలుగు)`, `Hindi (हिन्दी)`, `English`, `Tamil`, or 25+ other supported languages).
2. **Enter Your Story & Sources (Tab 1 — Upload & ingest):**
   - Paste your story prompt or full narration script into **Prompt, topic, or story script**.
   - *(Optional)* Upload supporting PDFs, `.srt`/`.txt` transcripts, custom starting images, or your own recorded `.wav`/`.m4a`/`.mp3` voiceover.
3. **Set Duration & Kaggle Quota Budget (Right Card in Tab 1):**
   - **Target episode duration (minutes):** `1` to `30` minutes (if you upload an audio file, the engine automatically matches your exact audio length).
   - **Vertical Shorts / Reels clips to extract:** `2` to `5` vertical 9:16 clips.
   - **Hero animated scenes on Kaggle (Wan 2.2 14B):** Default is **`6`** (~35–47 min on Kaggle `GPU T4 x2`, fitting **30–40 videos/month** on Kaggle's free quota). Every scene still gets a genuine **FLUX.1-schnell** Pixar 3D keyframe; the top `N` climax scenes get full **Wan 2.2 14B** character motion, and the remaining scenes get smooth local 2.5D camera motion + cinema light FX.
4. **Click the Primary Button:**
   - Click **1-click auto-produce on Kaggle T4 x2 & stitch YouTube + Shorts + thumbnails (\$0)**.
5. **Walk Away (Hands-Free Execution):**
   - Within seconds, the engine builds your storyboard, synthesizes/locks exact per-scene audio, exports the Hybrid notebook, pushes it to Kaggle `GPU T4 x2` (`NvidiaTeslaT4`), and launches a detached background worker ([kaggle_auto_worker.py](file:///c:/Users/Navaneetha/Desktop/face-less/render/kaggle_auto_worker.py)).
   - **You can close the browser window**—the background worker polls Kaggle every 30 seconds, downloads `rendered_clips.zip` the instant Kaggle finishes (Kaggle automatically shuts off the GPU on completion, wasting 0 minutes), and stitches your entire export package locally.
6. **Monitor & Publish (Tab 3 & Tab 4):**
   - Open **Tab 3 (Render queue & telemetry)** anytime to see live status updates every 15 seconds.
   - Open **Tab 4 (Export & publishing hub)** once complete to preview videos, click **Open export folder in Explorer**, and copy SEO titles, chapters, and tags into YouTube Studio.

---

## 4. Workflow B — Sync Your Own Multiple Images + Audio Locally (No Cloud Needed)

When you already have scene illustrations (`scene_01.jpg`, `scene_02.jpg`, ...) and a narration audio file (or text script):

1. In **Tab 1**, upload all your images (`.jpg`/`.png`/`.webp`) and your audio file (`.mp3`/`.wav`/`.m4a`) together.
2. Keep **Use uploaded images directly as starting scene keyframes to animate** checked.
   - Images are sorted naturally (`scene_1`, `scene_2`, ..., `scene_10`), and if you upload 3 or more images, the scene count locks **1-to-1** to your uploaded images.
3. Click **Instant local render (uploaded images + audio, or fast 2.5D)**.
4. Your laptop slices/aligns the audio on natural breath pauses, applies 5 varied 2.5D camera moves + cinema glow/vignette, mixes the `-14 LUFS` classical background score with voice ducking, and exports your 1080p video, Shorts, Reels, and thumbnails in **2–4 minutes** locally.

---

## 5. Workflow C — Review & Customize Storyboard Before Rendering

If you want full creative control over dialogue, hooks, and prompts before spending Kaggle GPU minutes:

1. In **Tab 1**, click **Build storyboard, voiceover & Kaggle notebook only (\$0)**.
2. Switch to **Tab 2 (Script, hooks & storyboard)**:
   - **Cold-open hook variants:** Pick from 4 retention hook styles for your `0:00–0:30` opening and edit the spoken hook or pattern-interrupt text.
   - **Scene-by-scene table:** Edit any scene's narration, visual prompt, or `visual_tier` (`hero_video`, `standard_video`, `parallax_25d`).
   - **Replace single scene image:** Upload a custom image for any specific `Scene #` and click **Apply scene image**.
   - **Thumbnail & Shorts editors:** Customize the 2–4 word thumbnail overlay text (supports Telugu, Hindi, Tamil, and English natively without broken conjuncts) and Shorts titles.
   - Click **Save storyboard & recalculate timing**.
3. Switch to **Tab 3 (Render queue & telemetry)**:
   - Adjust the **Hero animated scenes** slider if desired, then click **Auto-run on Kaggle T4 x2 & stitch (\$0)**.

---

## 6. Monthly Free Kaggle GPU Budget Planner (~30 hr/week = ~120 hr/month)

| Hero Animated Scenes (`N`) | FLUX Pixar Keyframes | Wan 2.2 14B Motion Clips | Est. Kaggle `T4 x2` Time | Videos / Month at \$0 | Best Used For |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`0` (Keyframes Only)** | All scenes | 0 | **~8–11 min** | **100+ videos/mo** | Daily shorts/stories with crisp Pixar art + fast local 2.5D camera motion |
| **`4` Heroes** | All scenes | Top 4 climax scenes | **~24–30 min** | **45–55 videos/mo** | 3–5 min episodes on a tight daily upload schedule |
| **`6` Heroes (Default)** | All scenes | Cold-open + 5 climax scenes | **~35–47 min** | **30–40 videos/mo** | Ideal daily YouTube channel balance (rich character motion at key beats) |
| **`10` Heroes** | All scenes | Top 10 action scenes | **~55–70 min** | **18–22 videos/mo** | Special weekend flagship episodes |

---

## 7. Recovery & Troubleshooting Cheat Sheet

- **Laptop slept or restarted while Kaggle was running?**
  Kaggle finishes the GPU run on its own servers and saves `rendered_clips.zip`. Reopen the Studio, load your project from the **left sidebar (Load checkpointed project)**, go to **Tab 3**, and click **Fetch finished Kaggle output & stitch**—it immediately downloads the completed ZIP and stitches your video without re-running Kaggle.
- **Want to import a manually downloaded `rendered_clips.zip`?**
  In **Tab 3**, drop `rendered_clips.zip` into **Import Kaggle rendered_clips.zip** and click **Import Kaggle clips & keyframes into cache**, then click **Resume render from checkpoint**.
- **Render interrupted mid-way on your PC?**
  Every scene's audio WAV and MP4 is checkpointed in `projects/<project_id>/project_state.json`. Clicking **Resume render from checkpoint** skips completed scenes instantly.
- **Where are my final upload files saved?**
  Inside `C:\Users\Navaneetha\Desktop\face-less\exports\<project_id>\`:
  - `youtube_long_16x9.mp4` + `youtube_long_16x9.srt` + `chapters.txt`
  - `youtube_shorts\short_01_9x16.mp4` .. `short_0N_9x16.mp4`
  - `instagram_reels\reel_01_9x16.mp4` .. `reel_0N_9x16.mp4`
  - `thumbnails\yt_thumb_01..03.png` + `vertical_cover_01.png`
  - `publishing_pack.md` & `publishing_pack.json`
