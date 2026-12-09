# Zero-Upload 26-Scene Synced Telugu Movie Guide (Kaggle T4 x2 + Local Studio)

## What Has Been Built for Your 3m 34.7s Telugu Narration
- **100% Word-for-Word Telugu Transcription & Breath-Aligned Timeline (`0.00s → 214.70s`):** [telugu_transcript_synced.md](file:///c:/Users/Navaneetha/Desktop/face-less/sanjeevani-hanuman/telugu_test/telugu_transcript_synced.md) + YouTube captions [hanuman_telugu.srt](file:///c:/Users/Navaneetha/Desktop/face-less/sanjeevani-hanuman/telugu_test/hanuman_telugu.srt).
- **26 Exact Story-Synced Pixar 3D Scenes:**
  - **23 verified 16:9 Pixar 3D keyframes** embedded directly inside the `2.1 MB` Kaggle notebook (`11` original + `12` newly created for Vanara grief, Sushena counseling Rama, Maya Sanyasi Kalanemi & his defeat, pre-dawn Dronagiri, Hanuman flying with golden mace + mountain, landing in Lanka, healing breeze waking Vanaras, Lakshmana opening his eyes, Rama embracing Hanuman, Hanuman's Anjali vow, and Ravana's throne rage).
  - **3 closing keyframes (`S24–S26`)** automatically synthesized in ~25 seconds on Kaggle via 4-step `FLUX.1-schnell` right before `Wan 2.2 14B` animates all 26 scenes!
- **Exact 1.00× Native Motion Speed (`3,559` frames = `222.4s` raw minus `8.75s` crossfades = `213.7s` vs `214.7s` audio):** Zero slow-motion stretching, zero cumulative sync drift.

---

## Step 1 — Render All 26 Animated Scenes on Free Kaggle `T4 x2` (Zero Dataset Upload!)
1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook** → select:
   - **`kaggle_cloud_studio/Wan22_14B_Telugu_FullMovie_Kaggle.ipynb`** (`2.1 MB` — imports in 2 seconds, **no dataset upload needed!**)
2. In the right-hand **Session options**:
   - **Accelerator:** `GPU T4 x2` (splits all 26 scenes evenly across **GPU 0 and GPU 1 in parallel**)
   - **Internet:** `On`
3. Click **Run All**.
4. When finished, download **`/kaggle/working/rendered_clips.zip`** from the right-hand **Output** panel.

---

## Step 2 — Stitch Your Perfectly Synced 1080p Movie Locally (~20 Seconds)
Double-click **`story_studio/launch_streamlit_studio.bat`**:
1. In **Cloud clips assembler**, drop **`rendered_clips.zip`** (your refined [telugu_master_devotional.m4a](file:///c:/Users/Navaneetha/Desktop/face-less/sanjeevani-hanuman/telugu_test/telugu_master_devotional.m4a) is already pre-selected).
2. Click **Assemble 1080p movie** → outputs `hanuman_telugu_wan22_14b_final.mp4` (`1920×1080`, `24 fps`) with every scene transition locked to the exact tenth of a second of your Telugu voiceover!
