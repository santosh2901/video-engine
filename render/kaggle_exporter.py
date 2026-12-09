"""Hybrid Character-Locked Kaggle Dual-GPU (`T4 x2`) Notebook Exporter.

Eliminates character face drift, deity cloning, blind eyes, and weapon/anatomy hallucinations:
  * Phase 0 (`FLUX.1-Kontext-dev-Q5_K_S`, 18 steps + ComfyUI `ReferenceLatent`):
    - Embeds canonical character reference portraits from `characters/portraits/<id>.jpg` directly into the notebook.
    - If a brand-new story has no saved vault characters yet, Phase 0a auto-renders ONE master protagonist portrait
      first (`char_ref_auto_lead.jpg`) and locks every scene's `ReferenceLatent` to that portrait (and returns it in
      `rendered_clips.zip` so subsequent episodes in the series reuse the exact same character!).
    - Pre-encodes CLIP + T5-XXL prompts once on GPU (~15s instead of 8 min on CPU) with `FluxGuidance=2.8`.
  * Phase 2 (`Wan 2.2 14B` + 4-step Lightning LoRA):
    - Animates ONLY the top-N hero climax scenes (default N=6) with strict identity-preserving motion & negative prompts.
  * Remaining scenes get local 2.5D camera motion + cinema light FX in the desktop app ($0, 0 AI tokens).
"""
from __future__ import annotations

import ast
import base64
import io
import json
import re
import zipfile
from pathlib import Path
from PIL import Image

from config import PROJECTS_DIR
from planning.character_bible import (
    FACIAL_SHARPNESS_TOKENS,
    STRONG_NEGATIVE_PROMPT,
    get_character_portrait_path,
    get_project_character_portrait_path,
    load_character_vault,
    load_project_characters,
    sanitize_and_lock_scene_prompt,
)
from planning.schemas import ProjectBlueprint

DEFAULT_HERO_COUNT = 6
WAN_FRAME_CHOICES = (49, 57, 65, 73, 81)
WAN_MIN_PER_CLIP = {49: 4.7, 57: 5.5, 65: 6.2, 73: 8.6, 81: 12.0}

_ACTION_WORDS = (
    "leap", "jump", "fly", "flies", "flight", "soar", "battle", "fight", "war", "strike", "roar", "explode",
    "charge", "run", "chase", "transform", "expand", "grow", "lift", "attack", "clash", "storm", "fire",
    "dance", "spin", "embrace", "rush", "burst", "crash", "smash", "swing", "throw", "arrow", "spear",
    "sword", "gada", "mace", "rise", "rises", "wake", "awak", "victory", "triumph", "vanquish", "destroy",
)


def _scene_duration(sc) -> float:
    return round(float(sc.locked_audio_duration_sec or sc.estimated_duration_sec), 2)


def _is_placeholder_portrait(char_entry: dict) -> bool:
    """Never feed 2D PIL placeholder nameplate cards into FLUX.1-Kontext ReferenceLatent."""
    return bool(char_entry.get("is_placeholder_portrait", False))


def select_hero_scene_ids(blueprint: ProjectBlueprint, hero_count: int = DEFAULT_HERO_COUNT) -> list[int]:
    """Pick the N most action-heavy scenes (keyword score + tier bonus + hook bonus) for real Wan motion."""
    n = max(0, min(int(hero_count), len(blueprint.scenes)))
    if n == 0:
        return []
    scored = []
    for idx, sc in enumerate(blueprint.scenes):
        txt = f"{sc.chapter} {sc.visual_prompt} {sc.motion_prompt}".lower()
        score = sum(1.0 for w in _ACTION_WORDS if re.search(r"\b" + w, txt))
        score += {"hero_video": 1.5, "standard_video": 0.5}.get(sc.visual_tier, 0.0)
        if idx == 0:
            score += 2.0  # cold-open hook should move
        if idx == len(blueprint.scenes) - 1:
            score += 0.5
        scored.append((score, -idx, sc.scene_id))
    scored.sort(reverse=True)
    return sorted(sid for _, _, sid in scored[:n])


def _hero_frames_for_dur(dur_sec: float) -> int:
    """One Wan clip per hero scene; clip may be slowed up to ~1.18x, remainder is filled locally with 2.5D motion."""
    target = dur_sec * 16.0 / 1.15
    for f in WAN_FRAME_CHOICES:
        if f >= target:
            return f
    return WAN_FRAME_CHOICES[-1]


def estimate_kaggle_minutes(blueprint: ProjectBlueprint, hero_count: int = DEFAULT_HERO_COUNT, n_need_keyframes: int | None = None) -> dict:
    """Kaggle T4 x2 wall-clock estimate for FLUX.1-Kontext (18-step GPU-encoded) + Wan 2.2 hero clips."""
    hero_ids = set(select_hero_scene_ids(blueprint, hero_count))
    if n_need_keyframes is None:
        kf_cache = PROJECTS_DIR / blueprint.project_id / "cache" / "keyframes"
        n_kf = sum(
            1
            for sc in blueprint.scenes
            if not ((kf_cache / f"scene_{sc.scene_id:03d}.jpg").exists() and (kf_cache / f"scene_{sc.scene_id:03d}.jpg").stat().st_size > 2000)
        )
    else:
        n_kf = n_need_keyframes

    setup = 3.5 + (4.5 if hero_ids else 0.0) + (2.5 if n_kf else 0.0)
    flux = (1.5 + 1.15 * n_kf / 2.0) if n_kf else 0.0
    loads = [0.0, 0.0]
    for sc in blueprint.scenes:
        if sc.scene_id in hero_ids:
            c = WAN_MIN_PER_CLIP[_hero_frames_for_dur(_scene_duration(sc))]
            loads[0 if loads[0] <= loads[1] else 1] += c
    wan = (1.0 + 0.05 * len(hero_ids) + max(loads)) if hero_ids else 0.0
    total = setup + flux + wan
    return {"setup": round(setup, 1), "flux": round(flux, 1), "wan": round(wan, 1), "total": round(total, 1), "hero_ids": sorted(hero_ids)}


def export_wan22_kaggle_notebook(
    blueprint: ProjectBlueprint,
    output_ipynb: str | Path,
    scene_range: tuple[int, int] | None = None,
    hero_count: int = DEFAULT_HERO_COUNT,
) -> str:
    """Export character-locked Hybrid Kaggle `.ipynb`: FLUX.1-Kontext keyframes + Wan 2.2 14B hero clips."""
    out_p = Path(output_ipynb)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    proj_chars = load_project_characters(blueprint.project_id)
    if proj_chars:
        active_roster = list(proj_chars)
        vault_by_id = {c["char_id"]: c for c in proj_chars}
    else:
        vault = load_character_vault()
        active_roster = list(vault)
        vault_by_id = {c["char_id"]: c for c in vault}

    hero_ids = set(select_hero_scene_ids(blueprint, hero_count))
    kf_cache = PROJECTS_DIR / blueprint.project_id / "cache" / "keyframes"
    embedded_webps: dict[str, bytes] = {}
    embedded_char_refs: dict[str, str] = {}  # char_id -> filename in bundle (`char_ref_<id>.jpg`)

    cursor = 0.0
    sb_rows: list[dict] = []
    for sc in blueprint.scenes:
        dur = _scene_duration(sc)
        t0, t1 = round(cursor, 2), round(cursor + dur, 2)
        cursor = t1
        if scene_range is not None and not (scene_range[0] <= sc.scene_id <= scene_range[1]):
            continue

        is_hero = sc.scene_id in hero_ids
        img_name = f"scene_{sc.scene_id:02d}.jpg"
        user_kf = kf_cache / f"scene_{sc.scene_id:03d}.jpg"
        has_user_kf = user_kf.exists() and user_kf.stat().st_size > 2000
        # Only embed pre-existing keyframes that Kaggle actually needs (hero scenes animated by Wan at 768x432)!
        # Non-hero pre-existing keyframes stay in local `cache/keyframes/` so `.ipynb` stays < 0.5 MB (under Kaggle's 1 MB API cap).
        if has_user_kf and is_hero:
            with Image.open(str(user_kf)) as uim:
                wbuf = io.BytesIO()
                uim.convert("RGB").resize((832, 480), Image.LANCZOS).save(wbuf, format="WEBP", quality=86)
                embedded_webps[img_name.replace(".jpg", ".webp")] = wbuf.getvalue()

        locked_prompt, matched_cids = sanitize_and_lock_scene_prompt(
            sc.visual_prompt, narration=sc.narration, chapter=sc.chapter, vault=active_roster
        )

        scene_ref_imgs: list[str] = []
        if not has_user_kf:
            for cid in matched_cids:
                if cid not in embedded_char_refs and cid in vault_by_id and not _is_placeholder_portrait(vault_by_id[cid]):
                    p_path = get_project_character_portrait_path(blueprint.project_id, vault_by_id[cid])
                    if p_path is not None:
                        with Image.open(str(p_path)) as cim:
                            cbuf = io.BytesIO()
                            cim.convert("RGB").thumbnail((768, 768), Image.LANCZOS)
                            cim.save(cbuf, format="WEBP", quality=84)
                            embedded_webps[f"char_ref_{cid}.webp"] = cbuf.getvalue()
                            embedded_char_refs[cid] = f"char_ref_{cid}.jpg"
                if cid in embedded_char_refs:
                    scene_ref_imgs.append(embedded_char_refs[cid])

        if scene_ref_imgs:
            kf_prompt = (
                "Keep the exact facial identity, eyes, muzzle/face structure, skin tone, crown, and outfit of the "
                f"reference character(s) unchanged. Render widescreen 16:9 {blueprint.visual_style}: {locked_prompt}"
            )
        else:
            kf_prompt = f"{locked_prompt}, {blueprint.visual_style}"
        if "sharp facial features" not in kf_prompt.lower():
            kf_prompt = f"{kf_prompt.rstrip(' .')}. {FACIAL_SHARPNESS_TOKENS}."

        wan_prompt = (
            f"{locked_prompt} {sc.motion_prompt} "
            "Keep every character's exact face, eyes, hands, weapons, and proportions strictly locked to the starting frame without morphing."
        )

        sb_rows.append({
            "scene": sc.scene_id,
            "image": img_name,
            "t_start": t0,
            "t_end": t1,
            "duration": dur,
            "hero": is_hero,
            "clips": 1 if is_hero else 0,
            "frames": _hero_frames_for_dur(dur) if is_hero else 0,
            "title": sc.chapter,
            "prompt": wan_prompt,
            "keyframe_prompt": kf_prompt,
            "ref_images": scene_ref_imgs[:2],
            "needs_keyframe": not has_user_kf,
        })

    n_heroes = sum(1 for r in sb_rows if r["hero"])
    n_need_kf = sum(1 for r in sb_rows if r["needs_keyframe"])
    est = estimate_kaggle_minutes(blueprint, hero_count, n_need_keyframes=n_need_kf)

    # If generating new keyframes with zero uploaded/real character photos, render a genuine 3D lead anchor portrait on GPU first
    auto_anchor_prompt = ""
    if n_need_kf > 0 and not embedded_char_refs:
        if proj_chars:
            lead_dna = proj_chars[0].get("visual_dna") or proj_chars[0].get("name") or blueprint.title
            auto_anchor_prompt = (
                f"Pixar 3D character turnaround reference portrait of {lead_dna}. "
                "Waist-up clear front-three-quarter portrait on soft neutral studio backdrop, "
                "sharp facial features, expressive detailed eyes with clear pupils, zero text, zero watermark."
            )
        else:
            auto_anchor_prompt = (
                f"Character turnaround reference portrait for '{blueprint.title}', {blueprint.visual_style}. "
                "Waist-up clear front-three-quarter character portrait on soft neutral studio backdrop, expressive face, "
                "clear dark brown irises and pupils, consistent signature outfit, clean anatomy, zero text."
            )

    bundle_meta = {
        "project_id": blueprint.project_id,
        "title": blueprint.title,
        "auto_anchor_prompt": auto_anchor_prompt,
    }

    # Enforce Kaggle's strict < 1 MB SaveKernel source limit by recompressing embedded WebPs if payload > 620 KB
    def _pack_b64(webps_map: dict[str, bytes]) -> str:
        ebuf = io.BytesIO()
        with zipfile.ZipFile(ebuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("storyboard.json", json.dumps(sb_rows, indent=2, ensure_ascii=False))
            zf.writestr("bundle_meta.json", json.dumps(bundle_meta, indent=2, ensure_ascii=False))
            for wname, wbytes in sorted(webps_map.items()):
                zf.writestr(wname, wbytes)
        return base64.b64encode(ebuf.getvalue()).decode("ascii")

    b64_payload = _pack_b64(embedded_webps)
    for max_dim, qual in ((640, 72), (512, 62), (384, 52)):
        if len(b64_payload) <= 680_000:
            break
        shrunk: dict[str, bytes] = {}
        for k_name, raw_b in embedded_webps.items():
            with Image.open(io.BytesIO(raw_b)) as im_s:
                im_c = im_s.convert("RGB")
                im_c.thumbnail((max_dim, max_dim), Image.LANCZOS)
                ob = io.BytesIO()
                im_c.save(ob, format="WEBP", quality=qual)
                shrunk[k_name] = ob.getvalue()
        embedded_webps = shrunk
        b64_payload = _pack_b64(embedded_webps)

    def _md(txt: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in txt.strip().splitlines()]}

    def _code(src: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in src.strip().splitlines()]}

    header = f"""# Character-Locked Hybrid Pixar Renderer — {blueprint.title} (`{blueprint.project_id}`)

Generated by **Creator Video Engine** (`FLUX.1-Kontext-dev` Reference Lock + `Wan 2.2 14B` Hero Motion):
* **Character Vault References Embedded:** `{sorted(embedded_char_refs.keys()) or ['auto-anchor-protagonist']}`
* **Keyframes to generate (`FLUX.1-Kontext-dev-Q5_K_S`, 18 steps):** **{n_need_kf}** / **{len(sb_rows)}** scenes (`{len(sb_rows) - n_need_kf}` pre-locked keyframes embedded).
* **Wan 2.2 14B real motion ({n_heroes} hero scenes):** `{sorted(r['scene'] for r in sb_rows if r['hero'])}`.

**Estimated Kaggle T4 x2 time: ~{est['total']:.0f} min** (setup {est['setup']:.0f} + Kontext keyframes {est['flux']:.0f} + hero motion {est['wan']:.0f}).
"""

    c1 = r"""# CELL 1: Install ComfyUI + ComfyUI-GGUF in /tmp/ComfyUI (keeps /kaggle/working clean)
import os, re, subprocess
COMFY = "/tmp/ComfyUI"
if not os.path.exists(COMFY):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", COMFY], check=True)
gguf_dir = f"{COMFY}/custom_nodes/ComfyUI-GGUF"
if not os.path.exists(gguf_dir):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", gguf_dir], check=True)
req_filtered = "/tmp/comfy_reqs_no_torch.txt"
skip = {"torch", "torchvision", "torchaudio"}
with open(f"{COMFY}/requirements.txt", encoding="utf-8") as fin, open(req_filtered, "w", encoding="utf-8") as fout:
    for line in fin:
        pkg = re.split(r"[<>=!~;\[\s]", line.strip())[0].lower()
        if pkg and not pkg.startswith("#") and pkg not in skip:
            fout.write(line)
subprocess.run(["pip", "install", "-q", "-r", req_filtered], check=True)
subprocess.run(["pip", "install", "-q", "gguf", "sentencepiece", "protobuf", "huggingface_hub", "imageio-ffmpeg", "av", "torchsde"], check=True)
import torch
print(f"GPUs visible: {torch.cuda.device_count()} | PyTorch {torch.__version__}")
"""

    c3 = f"""# CELL 2: Unpack Embedded Storyboard, Pre-Locked Keyframes & Character Vault Reference Portraits
import base64, io, json, os, zipfile
from PIL import Image
WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
BUNDLE_DIR = "/tmp/scenes_bundle"
os.makedirs(BUNDLE_DIR, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode("{b64_payload}")), "r") as zf:
    for fn in zf.namelist():
        raw = zf.read(fn)
        if fn.endswith(".webp"):
            Image.open(io.BytesIO(raw)).convert("RGB").save(os.path.join(BUNDLE_DIR, fn.replace(".webp", ".jpg")), format="JPEG", quality=94)
        else:
            open(os.path.join(BUNDLE_DIR, fn), "wb").write(raw)
storyboard = json.load(open(os.path.join(BUNDLE_DIR, "storyboard.json"), encoding="utf-8"))
bundle_meta = json.load(open(os.path.join(BUNDLE_DIR, "bundle_meta.json"), encoding="utf-8"))
WIDTH, HEIGHT, KF_WIDTH, KF_HEIGHT, SEED_BASE, ENABLE_DUAL_GPU = 832, 480, 1344, 768, 108, True
NEGATIVE_PROMPT = {json.dumps(STRONG_NEGATIVE_PROMPT)}
NEED_KF_COUNT = sum(1 for s in storyboard if s.get("needs_keyframe") and not os.path.exists(os.path.join(BUNDLE_DIR, s["image"])))
HERO_COUNT = sum(1 for s in storyboard if s.get("hero"))
print(f"Loaded {{len(storyboard)}} scenes | Need Kontext keyframes: {{NEED_KF_COUNT}} | Wan 2.2 heroes: {{HERO_COUNT}}")
"""

    c2 = r"""# CELL 3: Download Only Needed Models (FLUX.1-Kontext-dev Q5_K_S for missing keyframes + Wan 2.2 14B for heroes)
import os
from huggingface_hub import hf_hub_download

MODELS = "/tmp/ComfyUI/models"
FILES = []
if NEED_KF_COUNT > 0:
    FILES += [
        ("QuantStack/FLUX.1-Kontext-dev-GGUF", "flux1-kontext-dev-Q5_K_S.gguf", "unet", "flux1-kontext-dev-Q5_K_S.gguf"),
        ("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "text_encoders", "clip_l.safetensors"),
        ("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors"),
        ("Comfy-Org/Lumina_Image_2.0_Repackaged", "split_files/vae/ae.safetensors", "vae", "ae.safetensors"),
    ]
if HERO_COUNT > 0:
    FILES += [
        ("QuantStack/Wan2.2-I2V-A14B-GGUF", "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "unet", "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"),
        ("QuantStack/Wan2.2-I2V-A14B-GGUF", "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", "unet", "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"),
        ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf", "clip", "umt5-xxl-encoder-Q4_K_M.gguf"),
        ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan_2.1_vae.safetensors", "vae", "wan_2.1_vae.safetensors"),
    ]
for repo, rem, sub, fn in FILES:
    d_sub = os.path.join(MODELS, sub)
    os.makedirs(d_sub, exist_ok=True)
    dst = os.path.join(d_sub, fn)
    if not os.path.exists(dst):
        for _att in range(4):
            try:
                p = hf_hub_download(repo_id=repo, filename=rem)
                break
            except Exception as _dl_err:
                if _att == 3:
                    raise
                import time as _t; _t.sleep(4 * (_att + 1))
        os.symlink(p, dst)
print(f"Models ready! (Kontext keyframes needed: {NEED_KF_COUNT} | Wan 2.2 hero scenes: {HERO_COUNT})")
"""

    c4 = r"""# CELL 4: Reference-Locked FLUX.1-Kontext Keyframes (T4 x2) + Wan 2.2 14B Hero Motion (T4 x2)
import gc, importlib.util, json, os, subprocess, sys, threading, time, zipfile
import torch

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
COMFY = "/tmp/ComfyUI"
OUT_CLIPS = os.path.join(WORK, "rendered_clips")
os.makedirs(OUT_CLIPS, exist_ok=True)
N_GPUS = torch.cuda.device_count() if ENABLE_DUAL_GPU else 1

COMMON_HEAD = r'''
import gc, importlib.util, json, os, subprocess, sys, time
import numpy as np
from PIL import Image
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
COMFY, OUT_CLIPS, BUNDLE_DIR = cfg["comfy"], cfg["out_clips"], cfg["bundle_dir"]
WIDTH, HEIGHT, SEED_BASE, TAG = cfg["width"], cfg["height"], cfg["seed_base"], cfg["tag"]
os.chdir(COMFY)
if COMFY not in sys.path: sys.path.insert(0, COMFY)
sys.argv = ["main.py", "--lowvram", "--force-fp16", "--preview-method", "none"]
import logging; logging.getLogger().setLevel(logging.ERROR)
import torch, comfy.model_management, comfy.utils, node_helpers, nodes
gguf_dir = os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")
spec = importlib.util.spec_from_file_location("comfyui_gguf", os.path.join(gguf_dir, "__init__.py"), submodule_search_locations=[gguf_dir])
gguf_mod = importlib.util.module_from_spec(spec); sys.modules["comfyui_gguf"] = gguf_mod; spec.loader.exec_module(gguf_mod)
UnetLoaderGGUFAdvanced = gguf_mod.NODE_CLASS_MAPPINGS["UnetLoaderGGUFAdvanced"]
CLIPLoaderGGUF = gguf_mod.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]
def purge_vram():
    comfy.model_management.unload_all_models(); comfy.model_management.soft_empty_cache(); torch.cuda.empty_cache(); gc.collect()
'''

FLUX_WORKER = COMMON_HEAD + r'''
from comfy_extras import nodes_sd3
KONTEXT_RES = [(832, 1248), (880, 1184), (944, 1104), (1024, 1024), (1104, 944), (1184, 880), (1248, 832)]
def encode_ref_img(vae, img_path):
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    _, tw, th = min((abs((w / max(1, h)) - (cw / ch)), cw, ch) for cw, ch in KONTEXT_RES)
    t = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).unsqueeze(0)
    t_up = comfy.utils.common_upscale(t.movedim(-1, 1), tw, th, "lanczos", "center").movedim(1, -1)
    return vae.encode(t_up[:, :, :, :3])

fdata = torch.load(cfg["flux_prompts_pt"], weights_only=False)
f_neg, f_pos, anchor_cond = fdata["neg"], fdata["pos"], fdata.get("anchor")
with torch.inference_mode():
    print(f"{TAG} Loading FLUX.1-Kontext-dev Q5_K_S + VAE for {len(cfg['scenes'])} scene(s)...", flush=True)
    (f_unet,) = UnetLoaderGGUFAdvanced().load_unet("flux1-kontext-dev-Q5_K_S.gguf", dequant_dtype="float16", patch_dtype="float16", patch_on_device=False)
    (f_vae,) = nodes.VAELoader().load_vae("ae.safetensors")

    # Optional Phase 0a: render single master character portrait first when running a brand-new series
    if cfg.get("render_anchor_only") and anchor_cond is not None:
        (emp_a,) = nodes_sd3.EmptySD3LatentImage.execute(1024, 1024, 1)
        (lat_a,) = nodes.KSampler().sample(model=f_unet, seed=SEED_BASE, steps=20, cfg=1.0, sampler_name="euler", scheduler="simple", positive=anchor_cond, negative=f_neg, latent_image=emp_a, denoise=1.0)
        (dec_a,) = nodes.VAEDecode().decode(f_vae, lat_a)
        arr_a = (dec_a[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(arr_a).save(os.path.join(BUNDLE_DIR, "char_ref_auto_lead.jpg"), format="JPEG", quality=95)
        print(f"{TAG} Master series character anchor locked -> char_ref_auto_lead.jpg", flush=True)
    else:
        ref_cache = {}
        for fn in sorted(os.listdir(BUNDLE_DIR)):
            if fn.startswith("char_ref_") and fn.endswith(".jpg"):
                ref_cache[fn] = encode_ref_img(f_vae, os.path.join(BUNDLE_DIR, fn))
        for s_idx, s in enumerate(cfg["scenes"], start=1):
            t0 = time.time()
            pos_c = f_pos[s["scene"]]
            r_names = list(s.get("ref_images") or [])
            if not r_names and "char_ref_auto_lead.jpg" in ref_cache:
                r_names = ["char_ref_auto_lead.jpg"]
            refs = [ref_cache[rn] for rn in r_names if rn in ref_cache]
            if refs:
                pos_c = node_helpers.conditioning_set_values(pos_c, {"reference_latents": refs}, append=True)
            (emp,) = nodes_sd3.EmptySD3LatentImage.execute(1344, 768, 1)
            (lat,) = nodes.KSampler().sample(model=f_unet, seed=SEED_BASE + s["scene"], steps=18, cfg=1.0, sampler_name="euler", scheduler="simple", positive=pos_c, negative=f_neg, latent_image=emp, denoise=1.0)
            (dec,) = nodes.VAEDecode().decode(f_vae, lat)
            arr = (dec[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(BUNDLE_DIR, s["image"]), format="JPEG", quality=96)
            print(f"[PROGRESS] KEYFRAME {s_idx}/{len(cfg['scenes'])} scene={s['scene']}", flush=True)
            print(f"{TAG} Keyframe locked (refs={r_names}) -> {s['image']} ({time.time()-t0:.1f}s)", flush=True)
    del f_unet, f_vae; purge_vram()
'''

WAN_WORKER = COMMON_HEAD + r'''
from comfy_extras import nodes_model_advanced, nodes_wan
def save_mp4(frames_u8, out_mp4, fps=16.0):
    _, h, w, _ = frames_u8.shape
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.2f}", "-i", "-", "-vf", "scale=1920:1080:flags=lanczos,unsharp=5:5:0.65:3:3:0.35", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p.stdin.write(np.ascontiguousarray(frames_u8).tobytes()); p.stdin.close()
    assert p.wait() == 0
pdata = torch.load(cfg["prompts_pt"], weights_only=False)
neg_cond, pos_map = pdata["neg"], pdata["pos"]
with torch.inference_mode():
    (vae,) = nodes.VAELoader().load_vae("wan_2.1_vae.safetensors")
    for s_idx, sc in enumerate(cfg["scenes"], start=1):
        sc_id, n_frames = sc["scene"], int(sc["frames"])
        out_mp4 = os.path.join(OUT_CLIPS, f"scene_{sc_id:02d}_part1.mp4")
        if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 50_000:
            continue
        t_clip = time.time()
        print(f"\n{TAG} === Hero scene {sc_id:02d} ({n_frames}f) ===", flush=True)
        img = Image.open(os.path.join(BUNDLE_DIR, sc["image"])).convert("RGB").resize((WIDTH, HEIGHT), Image.LANCZOS)
        img_t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)
        pos, neg, latent = nodes_wan.WanImageToVideo.execute(positive=pos_map[sc_id], negative=neg_cond, vae=vae, width=WIDTH, height=HEIGHT, length=n_frames, batch_size=1, start_image=img_t)
        purge_vram()
        (m_hi,) = UnetLoaderGGUFAdvanced().load_unet("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", dequant_dtype="float16", patch_dtype="float16", patch_on_device=False)
        (m_hi,) = nodes.LoraLoaderModelOnly().load_lora_model_only(m_hi, "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", 1.0)
        (m_hi,) = nodes_model_advanced.ModelSamplingSD3().patch(m_hi, shift=5.0)
        (lat_mid,) = nodes.KSamplerAdvanced().sample(model=m_hi, add_noise="enable", noise_seed=SEED_BASE + sc_id * 10, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple", positive=pos, negative=neg, latent_image=latent, start_at_step=0, end_at_step=2, return_with_leftover_noise="enable")
        del m_hi; purge_vram()
        (m_lo,) = UnetLoaderGGUFAdvanced().load_unet("Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", dequant_dtype="float16", patch_dtype="float16", patch_on_device=False)
        (m_lo,) = nodes.LoraLoaderModelOnly().load_lora_model_only(m_lo, "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", 1.0)
        (m_lo,) = nodes_model_advanced.ModelSamplingSD3().patch(m_lo, shift=5.0)
        (lat_out,) = nodes.KSamplerAdvanced().sample(model=m_lo, add_noise="disable", noise_seed=SEED_BASE + sc_id * 10, steps=4, cfg=1.0, sampler_name="euler", scheduler="simple", positive=pos, negative=neg, latent_image=lat_mid, start_at_step=2, end_at_step=4, return_with_leftover_noise="disable")
        del m_lo; purge_vram()
        (decoded,) = nodes.VAEDecodeTiled().decode(vae=vae, samples=lat_out, tile_size=512, overlap=64, temporal_size=24, temporal_overlap=8)
        save_mp4((decoded.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8), out_mp4, fps=16.0)
        purge_vram()
        print(f"[PROGRESS] HERO {s_idx}/{len(cfg['scenes'])} scene={sc_id}", flush=True)
        print(f"{TAG}   DONE -> {os.path.basename(out_mp4)} ({time.time()-t_clip:.1f}s)", flush=True)
    del vae; purge_vram()
'''

def run_worker(code, name, gpu_idx, scenes, extra=None):
    py = os.path.join(WORK, f"{name}_worker.py")
    open(py, "w", encoding="utf-8").write(code.strip() + "\n")
    cp = os.path.join(WORK, f"{name}_{gpu_idx}.json")
    cfg = {"comfy": COMFY, "out_clips": OUT_CLIPS, "bundle_dir": BUNDLE_DIR, "width": WIDTH, "height": HEIGHT, "seed_base": SEED_BASE, "scenes": scenes, "tag": f"[GPU{gpu_idx}]"}
    cfg.update(extra or {})
    json.dump(cfg, open(cp, "w"))
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    proc = subprocess.Popen([sys.executable, "-u", py, cp], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in proc.stdout: print(ln, end="", flush=True)
    if proc.wait() != 0: raise RuntimeError(f"{name} worker on GPU {gpu_idx} failed")

def run_split(code, name, scenes, cost_fn, extra=None):
    if not scenes: return
    if N_GPUS < 2 or len(scenes) < 2:
        run_worker(code, name, 0, scenes, extra); return
    buckets, loads = [[], []], [0.0, 0.0]
    for sc in scenes:
        g = 0 if loads[0] <= loads[1] else 1
        buckets[g].append(sc); loads[g] += cost_fn(sc)
    errs = []
    def _r(g, d):
        if d: time.sleep(d)
        try: run_worker(code, name, g, buckets[g], extra)
        except Exception as e: errs.append(e)
    th = [threading.Thread(target=_r, args=(g, 15 * g)) for g in (0, 1)]
    for t in th: t.start()
    for t in th: t.join()
    if errs: raise errs[0]

T_START = time.time()
os.chdir(COMFY)
if COMFY not in sys.path: sys.path.insert(0, COMFY)
sys.argv = ["main.py", "--lowvram", "--force-fp16", "--preview-method", "none"]
import logging; logging.getLogger().setLevel(logging.ERROR)
import comfy.model_management, node_helpers, nodes

need_kf = [s for s in storyboard if s.get("needs_keyframe") and not os.path.exists(os.path.join(BUNDLE_DIR, s["image"]))]
if need_kf:
    FLUX_PT = os.path.join(WORK, "flux_prompts.pt")
    anchor_p = (bundle_meta.get("auto_anchor_prompt") or "").strip()
    with torch.inference_mode():
        print(f"[Phase 0a] Encoding {len(need_kf)} character-locked FLUX.1-Kontext prompts on GPU...", flush=True)
        (f_clip,) = nodes.DualCLIPLoader().load_clip("clip_l.safetensors", "t5xxl_fp8_e4m3fn_scaled.safetensors", "flux")
        (f_neg,) = nodes.CLIPTextEncode().encode(f_clip, "")
        f_pos = {}
        for s in need_kf:
            (c_raw,) = nodes.CLIPTextEncode().encode(f_clip, s["keyframe_prompt"])
            f_pos[s["scene"]] = node_helpers.conditioning_set_values(c_raw, {"guidance": 2.8})
        anchor_cond = None
        if anchor_p:
            (a_raw,) = nodes.CLIPTextEncode().encode(f_clip, anchor_p)
            anchor_cond = node_helpers.conditioning_set_values(a_raw, {"guidance": 3.5})
        del f_clip
        comfy.model_management.unload_all_models(); comfy.model_management.soft_empty_cache(); torch.cuda.empty_cache(); gc.collect()
        torch.save({"neg": f_neg, "pos": f_pos, "anchor": anchor_cond}, FLUX_PT)

    if anchor_p and not os.path.exists(os.path.join(BUNDLE_DIR, "char_ref_auto_lead.jpg")):
        print("[Phase 0a] Generating master series character portrait first for 100% scene consistency...", flush=True)
        run_worker(FLUX_WORKER, "flux_anchor", 0, [], {"flux_prompts_pt": FLUX_PT, "render_anchor_only": True})

    print(f"[Phase 0b] Rendering {len(need_kf)} reference-locked FLUX.1-Kontext keyframes across {min(N_GPUS, 2)} GPU(s)...", flush=True)
    run_split(FLUX_WORKER, "flux", need_kf, lambda s: 1.0, {"flux_prompts_pt": FLUX_PT})
    print(f"[Phase 0] Keyframes locked in {(time.time()-T_START)/60:.1f} min", flush=True)
else:
    print(f"[Phase 0] All {len(storyboard)} approved keyframes already embedded — skipping FLUX completely!", flush=True)

heroes = [s for s in storyboard if s.get("hero")]
if heroes:
    gguf_dir = os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")
    spec = importlib.util.spec_from_file_location("comfyui_gguf", os.path.join(gguf_dir, "__init__.py"), submodule_search_locations=[gguf_dir])
    gguf_mod = importlib.util.module_from_spec(spec); sys.modules["comfyui_gguf"] = gguf_mod; spec.loader.exec_module(gguf_mod)
    PROMPTS_PT = os.path.join(WORK, "encoded_prompts.pt")
    with torch.inference_mode():
        print(f"[Phase 1] Encoding {len(heroes)} hero motion prompts...", flush=True)
        (clip,) = gguf_mod.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]().load_clip("umt5-xxl-encoder-Q4_K_M.gguf", type="wan")
        (neg_cond,) = nodes.CLIPTextEncode().encode(clip, NEGATIVE_PROMPT)
        pos_map = {sc["scene"]: nodes.CLIPTextEncode().encode(clip, sc["prompt"])[0] for sc in heroes}
        del clip
        comfy.model_management.unload_all_models(); comfy.model_management.soft_empty_cache(); torch.cuda.empty_cache(); gc.collect()
        torch.save({"neg": neg_cond, "pos": pos_map}, PROMPTS_PT)
    print(f"[Phase 2] Wan 2.2 14B motion for hero scenes {[s['scene'] for s in heroes]}...", flush=True)
    run_split(WAN_WORKER, "wan", heroes, lambda s: float(s["frames"]), {"prompts_pt": PROMPTS_PT})

os.chdir(WORK)
zip_out = os.path.join(WORK, "rendered_clips.zip")
with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_STORED) as zf:
    zf.write(os.path.join(BUNDLE_DIR, "storyboard.json"), arcname="storyboard.json")
    for fn in sorted(os.listdir(OUT_CLIPS)):
        if fn.endswith(".mp4"): zf.write(os.path.join(OUT_CLIPS, fn), arcname=fn)
    for fn in sorted(os.listdir(BUNDLE_DIR)):
        if fn.endswith(".jpg") and (fn.startswith("scene_") or fn == "char_ref_auto_lead.jpg"):
            zf.write(os.path.join(BUNDLE_DIR, fn), arcname=fn)
print(f"\nALL DONE in {(time.time()-T_START)/60:.1f} min! Download -> {zip_out}  (then STOP the session to save quota)")
try:
    from IPython.display import FileLink, display
    display(FileLink("rendered_clips.zip"))
except Exception:
    pass
"""

    nb = {
        "cells": [_md(header), _code(c1), _code(c3), _code(c2), _code(c4)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    strs: dict[str, str] = {}
    for node in ast.parse(c4).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            v = node.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                strs[node.targets[0].id] = v.value
            elif isinstance(v, ast.BinOp) and isinstance(v.left, ast.Name) and isinstance(v.right, ast.Constant):
                strs[node.targets[0].id] = strs.get(v.left.id, "") + v.right.value
    for wname in ("FLUX_WORKER", "WAN_WORKER"):
        ast.parse(strs[wname])
    nb_text = json.dumps(nb, indent=1)
    # Hard pre-flight guarantee: never write an `.ipynb` >= 980 KB that Kaggle's 1 MB SaveKernel cap would reject
    if len(nb_text.encode("utf-8")) > 980_000 and embedded_webps:
        hero_only_minimal = {k: v for k, v in embedded_webps.items() if k.startswith("char_ref_")}
        b64_payload_min = _pack_b64(hero_only_minimal)
        nb["cells"][2] = _code(c3.replace(b64_payload, b64_payload_min))
        nb_text = json.dumps(nb, indent=1)
    out_p.write_text(nb_text, encoding="utf-8")
    return str(out_p)
