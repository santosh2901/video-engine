"""Persistent Series Character Vault & Anatomical / Mythological Prompt Guardrails.

Ensures 100% constant character faces, skin tones, outfits, eye pupils, props, and weapon geometry
across all scenes in a video AND across multi-episode YouTube series:
  1. `characters/character_vault.json` + `characters/portraits/<char_id>.jpg`:
     Stores canonical Pixar 3D visual DNA + reference portrait images used by `FLUX.1-Kontext-dev`
     (`ReferenceLatent`) on Kaggle so every scene renders the exact same character face & costume.
  2. `sanitize_and_lock_scene_prompt(...)`:
     Injects exact character visual DNA, enforces strict skin-tone separation when multiple deities/heroes
     share a frame (preventing cloned blue avatars), fixes bow/arrow weapon geometry, enforces clear dark
     pupils on elderly characters (no rolled-back blind eyes), preserves prop continuity (rocky mountain vs pot),
     and frames multi-headed characters cleanly with a full torso.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from config import PROJECTS_DIR, ROOT_DIR

CHARACTERS_DIR = ROOT_DIR / "characters"
PORTRAITS_DIR = CHARACTERS_DIR / "portraits"
VAULT_FILE = CHARACTERS_DIR / "character_vault.json"

CHARACTERS_DIR.mkdir(parents=True, exist_ok=True)
PORTRAITS_DIR.mkdir(parents=True, exist_ok=True)

FACIAL_SHARPNESS_TOKENS = (
    "sharp facial features, expressive detailed eyes, crisp 3D Pixar skin and fabric texture, "
    "medium close-up framing, high-detail global illumination"
)

ANTI_DRIFT_NEGATIVE_CONSTRAINTS = (
    "duplicate character, identical clone, twin copy, vanishing beard, disappearing mustache, "
    "inconsistent facial hair, floating prop, detached hovering object, unheld weapon, "
    "levitating pot, disconnected hands"
)

STRONG_NEGATIVE_PROMPT = (
    "pixelated, blurry face, low-res, JPEG artifacts, distant tiny faces, mosaic, smudged eyes, "
    "blurry, low quality, bad anatomy, deformed face, changing character face, inconsistent costume, "
    "lion mane, Narasimha lion face, werewolf, hyena snout, human beard on monkey, white beard on Hanuman, "
    "blind white eyes, rolled-back eyes, missing pupils, cataracts, sword used as arrow, sword on bowstring, "
    "backward bow, floating disembodied heads, missing torso, four-legged chair monster, duplicate blue-skinned deity, "
    "peacock feather on Rama, clay pot instead of mountain, extra limbs, extra arms, extra fingers, fused bodies, "
    "morphing, watermark, text, letters, subtitles, "
    + ANTI_DRIFT_NEGATIVE_CONSTRAINTS
)

DEFAULT_CHARACTER_VAULT: list[dict] = [
    {
        "char_id": "hanuman",
        "name": "Lord Hanuman",
        "aliases": ["hanuman", "anjaney", "maruti", "bajrang", "హనుమంతుడు", "హనుమ", "हनुमान"],
        "visual_dna": (
            "Lord Hanuman (anthropomorphic golden-amber furred Pixar 3D Vanara monkey deity with a warm friendly "
            "clean-shaven rounded simian monkey muzzle, strictly NO human beard, NO white beard, NO lion mane, "
            "expressive kind dark brown eyes with clear pupils, long curved golden monkey tail, tall ornate gold "
            "mukut crown with circular solar halo, pearl and ruby necklaces, crimson-gold silk shoulder sash, "
            "and saffron-orange dhoti)"
        ),
        "portrait_file": "portraits/hanuman.jpg",
    },
    {
        "char_id": "lord_rama",
        "name": "Lord Rama",
        "aliases": ["lord rama", "shri rama", "sri rama", "rama", "రాముడు", "శ్రీరాముడు", "राम", "श्रीराम"],
        "visual_dna": (
            "Lord Rama (noble youthful Pixar 3D prince with serene luminous sky-blue skin, clean-shaven face, "
            "white-and-red Urdhva Pundra tilak on forehead, dark wavy shoulder-length hair under a tall ornate "
            "golden kiritamukuta crown, NO peacock feather, golden necklaces, saffron-gold royal dhoti, and "
            "traditional wooden Kodanda bow)"
        ),
        "portrait_file": "portraits/lord_rama.jpg",
    },
    {
        "char_id": "lakshmana",
        "name": "Prince Lakshmana",
        "aliases": ["lakshmana", "lakshman", "లక్ష్మణుడు", "लक्ष्मण"],
        "visual_dna": (
            "Prince Lakshmana (athletic young Pixar 3D warrior prince with warm fair golden-tan HUMAN skin tone — "
            "strictly NOT blue skin — neat dark hair tied in a royal topknot without halo crown, red tilak on forehead, "
            "gleaming sculpted golden chest kavacha armor, and saffron warrior dhoti)"
        ),
        "portrait_file": "portraits/lakshmana.jpg",
    },
    {
        "char_id": "sushena",
        "name": "Physician Sushena",
        "aliases": ["sushena", "royal physician", "vaidya", "సుషేణుడు", "सुषेण"],
        "visual_dna": (
            "Royal Physician Sushena (wise elderly Pixar 3D healer with warm tan human skin, clear focused dark brown "
            "irises and visible pupils looking attentively — strictly NO white or blind eyes — neat white beard, "
            "maroon-and-gold turban, and long embroidered maroon robe)"
        ),
        "portrait_file": "portraits/sushena.jpg",
    },
    {
        "char_id": "ravana",
        "name": "Demon King Ravana",
        "aliases": ["ravana", "ravan", "dashanana", "రావణుడు", "रावण"],
        "visual_dna": (
            "Demon Emperor Ravana (muscular broad-shouldered Pixar 3D warrior king standing upright on two legs with "
            "a complete heavy gold-armored human torso, fierce thick black mustache, glowing red-amber eyes, one large "
            "central crowned royal head flanked neatly by smaller symmetrical crowned heads along his collar, dark crimson dhoti)"
        ),
        "portrait_file": "portraits/ravana.jpg",
    },
    {
        "char_id": "lord_krishna",
        "name": "Lord Krishna",
        "aliases": ["krishna", "govinda", "gopala", "కృష్ణుడు", "శ్రీకృష్ణుడు", "कृष्ण"],
        "visual_dna": (
            "Lord Krishna (radiant youthful Pixar 3D deity with soft sky-blue skin, single iridescent peacock feather "
            "in wavy dark hair with golden crown, yellow silk pitambara dhoti, Vaijayanti flower garland, and bamboo flute)"
        ),
        "portrait_file": "",
    },
]


def load_character_vault() -> list[dict]:
    """Load persistent Series Character Vault (auto-creating defaults on first run)."""
    if not VAULT_FILE.exists():
        save_character_vault(DEFAULT_CHARACTER_VAULT)
        return list(DEFAULT_CHARACTER_VAULT)
    try:
        data = json.loads(VAULT_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    except Exception:
        pass
    save_character_vault(DEFAULT_CHARACTER_VAULT)
    return list(DEFAULT_CHARACTER_VAULT)


def save_character_vault(characters: list[dict]) -> None:
    CHARACTERS_DIR.mkdir(parents=True, exist_ok=True)
    VAULT_FILE.write_text(json.dumps(characters, indent=2, ensure_ascii=False), encoding="utf-8")


def upsert_character_in_vault(
    name: str,
    visual_dna: str,
    aliases: list[str] | None = None,
    portrait_image_bytes: bytes | None = None,
    char_id: str | None = None,
) -> dict:
    """Add or update a recurring character + optional reference portrait for cross-episode consistency."""
    from PIL import Image
    import io

    cid = char_id or re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "hero_character"
    vault = load_character_vault()
    rel_portrait = ""
    if portrait_image_bytes:
        PORTRAITS_DIR.mkdir(parents=True, exist_ok=True)
        dst = PORTRAITS_DIR / f"{cid}.jpg"
        with Image.open(io.BytesIO(portrait_image_bytes)) as im:
            im.convert("RGB").save(str(dst), format="JPEG", quality=95)
        rel_portrait = f"portraits/{cid}.jpg"

    clean_aliases = sorted({a.strip().lower() for a in (aliases or [name]) if a.strip()})
    updated_entry = {
        "char_id": cid,
        "name": name.strip(),
        "aliases": clean_aliases,
        "visual_dna": visual_dna.strip(),
        "portrait_file": rel_portrait,
    }
    replaced = False
    for idx, item in enumerate(vault):
        if item.get("char_id") == cid:
            if not rel_portrait and item.get("portrait_file"):
                updated_entry["portrait_file"] = item["portrait_file"]
            vault[idx] = updated_entry
            replaced = True
            break
    if not replaced:
        vault.append(updated_entry)
    save_character_vault(vault)
    return updated_entry


def _contains_whole_token(text: str, token: str) -> bool:
    """Return True iff `token` appears in `text` as a whole word/phrase across Latin & Indic scripts."""
    low_t = (text or "").lower()
    low_k = (token or "").strip().lower()
    if not low_k or not low_t:
        return False
    start = 0
    klen = len(low_k)
    tlen = len(low_t)
    while True:
        idx = low_t.find(low_k, start)
        if idx < 0:
            return False
        before_ok = idx == 0 or not unicodedata.category(low_t[idx - 1]).startswith(("L", "M", "N"))
        after_idx = idx + klen
        after_ok = after_idx >= tlen or not unicodedata.category(low_t[after_idx]).startswith(("L", "M", "N"))
        if before_ok and after_ok:
            return True
        start = idx + 1


def detect_scene_characters(text: str, vault: list[dict] | None = None) -> list[dict]:
    """Return all Character Vault entries mentioned in `text` (strict whole-word boundary across Latin + Indic)."""
    chars = vault if vault is not None else load_character_vault()
    matched: list[dict] = []
    for ch in chars:
        candidates = [ch.get("name", ""), *ch.get("aliases", [])]
        for alias in candidates:
            if _contains_whole_token(text, alias):
                matched.append(ch)
                break
    return matched


_VAULT_TRAIT_MARKERS: dict[str, set[str]] = {
    "hanuman": {"vanara", "monkey", "tail", "sanjeevani", "gada", "mace", "ramayana", "lanka", "simian", "anjaney"},
    "lord_rama": {"sky-blue", "kodanda", "bow", "kiritamukuta", "ayodhya", "ramayana", "sita", "hanuman", "lanka"},
    "lakshmana": {"kavacha", "ramayana", "rama", "ayodhya", "lanka", "sanjeevani"},
    "sushena": {"physician", "vaidya", "sanjeevani", "herbs", "lanka", "ramayana"},
    "ravana": {"demon", "ten-headed", "lanka", "ramayana", "dashanana"},
    "lord_krishna": {"peacock", "flute", "pitambara", "dwarka", "radha", "gita", "sky-blue", "mahabharata", "govinda"},
}

_CONFLICTING_ROLE_MARKERS: set[str] = {
    "poet", "scholar", "minister", "tenali", "vijayanagara", "thief", "burglar", "wife",
    "astronaut", "detective", "inventor", "cyberpunk", "hacker", "comedic", "wit", "farmer",
    "robot", "spaceship", "scientist",
}

_GENERIC_TRAIT_STOP: set[str] = {
    "pixar", "animated", "feature", "film", "cinema", "skin", "eyes", "warm", "dark", "golden",
    "royal", "traditional", "sharp", "expressive", "dhoti", "tilak", "prince", "king", "human",
    "face", "hair", "consistent", "features", "detailed", "outfit", "style", "studio", "lighting",
    "noble", "youthful", "clean", "wears", "across", "scenes", "with", "under",
}


def does_character_match_vault_entry(
    name: str,
    description: str,
    source_text: str,
    vault_entry: dict,
) -> bool:
    """Reuse an existing Character Vault entry ONLY when both name AND visual/story description match."""
    aliases = [a.strip().lower() for a in [vault_entry.get("name", ""), *vault_entry.get("aliases", [])] if a and a.strip()]
    clean_name = (name or "").strip().lower()

    if clean_name:
        if clean_name not in aliases:
            return False
    else:
        if not any(_contains_whole_token(source_text, al) for al in aliases):
            return False

    desc_low = f"{name} {description}".lower()
    src_low = (source_text or "").lower()
    if any(_contains_whole_token(desc_low, bad) for bad in _CONFLICTING_ROLE_MARKERS):
        return False

    cid = vault_entry.get("char_id", "")
    markers = set(_VAULT_TRAIT_MARKERS.get(cid, set()))
    if not markers:
        dna_words = re.findall(r"[a-zA-Z0-9-]{4,}", (vault_entry.get("visual_dna") or "").lower())
        markers = {w for w in dna_words if w not in _GENERIC_TRAIT_STOP}

    if (description or "").strip():
        hits = sum(1 for m in markers if m in desc_low)
        return hits >= 2

    src_hits = sum(1 for m in markers if _contains_whole_token(src_low, m))
    return src_hits >= 2


def get_character_portrait_path(char_entry: dict) -> Path | None:
    rel = (char_entry.get("portrait_file") or "").strip()
    if not rel:
        return None
    p = CHARACTERS_DIR / rel
    return p if (p.exists() and p.stat().st_size > 1500) else None


def sanitize_and_lock_scene_prompt(
    visual_prompt: str,
    narration: str = "",
    chapter: str = "",
    vault: list[dict] | None = None,
) -> tuple[str, list[str]]:
    """Apply strict character DNA locks + weapon/prop/eye/multi-character anatomical guardrails.

    Returns `(locked_prompt, matched_char_ids)`.
    """
    chars = vault if vault is not None else load_character_vault()
    combined_ctx = f"{chapter} {visual_prompt} {narration}"
    matched = detect_scene_characters(combined_ctx, chars)
    matched_ids = [c["char_id"] for c in matched]

    p = (visual_prompt or "").strip()

    # 0. Prevent distant tiny faces (<10% of frame) by replacing extreme wide framing with medium foreground framing
    p = re.sub(
        r"\b(extreme\s+wide\s+shot|wide\s+establishing\s+shot|distant\s+figure|tiny\s+silhouette)\b",
        "medium shot with clear foreground character faces",
        p,
        flags=re.IGNORECASE,
    )

    # 1. Fix bow-and-arrow weapon hallucinations (prevents sword-on-bowstring & backward bow)
    if re.search(r"\b(bow|bowstring|arrow|archery)\b", p, flags=re.IGNORECASE):
        p = re.sub(
            r"drawing a radiant golden bowstring",
            "holding a tall curved wooden-and-gold Kodanda bow in his left hand while pulling the taut bowstring with one thin straight feathered wooden arrow cleanly nocked (strictly a thin feathered arrow, NO sword)",
            p,
            flags=re.IGNORECASE,
        )
        if "no sword" not in p.lower():
            p += " Traditional curved bow with thin feathered wooden arrow only (NO sword)."

    # 2. Fix multi-headed Ravana floating-heads / lion-chair fusion bug
    if "ravana" in matched_ids or re.search(r"\bten[- ]headed\b", p, flags=re.IGNORECASE):
        p = re.sub(
            r"ten-headed,\s*ten-crowned Demon King Ravana surges furiously upward from his golden lion throne,\s*all ten faces roaring in rage",
            "muscular gold-armored Demon King Ravana standing upright on two legs with a complete broad human torso in front of an ornate carved throne, one large central fierce mustached royal face flanked neatly by smaller symmetrical crowned heads along his shoulders",
            p,
            flags=re.IGNORECASE,
        )

    # 3. Fix eye/pupil clarity on physicians, sages, and elders (prevents white rolled-back blind eyes)
    if "sushena" in matched_ids or re.search(r"\b(elderly|physician|sage|hermit|old|ascetic)\b", p, flags=re.IGNORECASE):
        if "visible pupils" not in p.lower():
            p += " All characters have clear dark brown irises and focused visible pupils looking directly at the action (NO white or blind eyes)."

    # 4. Fix Sanjeevani Mountain vs Bowl/Pot continuity & Scene 19 patient attribution
    if re.search(r"\b(dronagiri|mountain|himalayan peak|emerald mountain)\b", p, flags=re.IGNORECASE):
        p += " The Sanjeevani mountain is a massive jagged snow-and-rock mountain peak glowing with green herbs (NOT a pot or bowl)."
    if "sushena" in matched_ids and "lakshmana" in matched_ids and re.search(r"\b(bowl|revive|herbal)\b", p, flags=re.IGNORECASE):
        p = (
            "Pixar 3D medium shot at dawn: on the left, elderly maroon-robed Physician Sushena with clear focused dark brown eyes "
            "kneels beside fair human-skinned Prince Lakshmana lying on a mat in golden chest armor, holding a small stone mortar of "
            "glowing green herbs toward Lakshmana as Lakshmana opens his eyes; on the right, sky-blue-skinned Lord Rama watches joyfully."
        )

    # 5. Strict Ramayana anti-Krishna & skin-tone separation guard (prevents AI from turning Rama/Lakshmana into Krishna!)
    if "lord_rama" in matched_ids and "lord_krishna" not in matched_ids:
        p += (
            " STRICT RAMAYANA ACCURACY: Lord Rama is the ONLY sky-blue-skinned character, carrying a bow (strictly NO peacock feather, "
            "NO flute, NOT Krishna); all other human princes including Lakshmana have warm fair human tan skin (NEVER blue skin)."
        )

    # 6. Prepend concise Character DNA lock block for every matched character (without duplicating)
    if matched and "character consistency lock:" not in p.lower():
        dna_clauses = [c["visual_dna"] for c in matched[:3]]
        p = f"CHARACTER CONSISTENCY LOCK: {'; '.join(dna_clauses)}. SCENE ACTION: {p}"

    # 7. Guarantee crisp 1080p facial sharpness & medium close-up pixel density tokens
    if "sharp facial features" not in p.lower():
        p = f"{p.rstrip(' .')}. {FACIAL_SHARPNESS_TOKENS}."

    return p, matched_ids


# ==============================================================================
# PROJECT-SCOPED CHARACTER CAST & AUTO-HERO EXTRACTOR
# ==============================================================================
_STOP_ENTITY_WORDS = {
    "The", "This", "That", "There", "Here", "When", "While", "Where", "After", "Before",
    "During", "Act", "Scene", "Chapter", "Cold", "Open", "Hook", "Finale", "Story",
    "Mars", "Tokyo", "Lanka", "Himalayas", "Earth", "Ocean", "Mountain", "Forest",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December", "Pixar", "Youtube", "Instagram",
    "Shorts", "Reels", "Strict", "Ramayana", "Accuracy", "Character", "Consistency",
    "Medium", "Sharp", "Create", "Make", "Generate", "English", "Telugu", "Hindi",
    "Beneath", "Understanding", "Futuristic", "Target", "Audio", "Voice", "Over",
    "Spoiler", "Visual", "Visuals", "Daytime", "Nighttime", "Midnight", "Dawn",
    "Behind", "Step", "Every", "Just", "What", "Instead", "Realizing", "Looking",
    "One", "Two", "Three", "Hour", "Back", "Cut", "Tight", "Production", "Overview",
    "Bible", "Runtime", "Split", "Dialogue", "Cameo", "Intro", "Moral", "Closing",
    "Punch", "Vijayanagara", "Empire", "Garden", "House", "Well", "Court", "Meanwhile",
    "Suddenly", "Tonight", "Someone", "Everyone", "Nobody", "Everything", "Nothing",
}

_NON_CHAR_LABELS = {
    "target runtime", "runtime", "audio split", "audio", "voice over", "voiceover", "vo",
    "narrator", "visual", "visuals", "scene", "scenes", "title", "duration", "style",
    "tone", "format", "note", "notes", "music", "sfx", "moral", "language", "script",
    "hook", "act", "chapter", "overview", "production overview", "character bible",
    "spoiler alert", "closing moral", "punch", "punchy beat", "setting", "location",
    "camera", "lighting", "genre", "logline", "synopsis", "episode",
}


def parse_character_bible_from_text(raw_text: str) -> list[dict]:
    """Extract explicit characters & descriptions from a script's Character Bible / Overview section."""
    if not raw_text or not raw_text.strip():
        return []

    text = raw_text
    scene_cut = re.search(r"(?:^|\n)\s*(?:scene[- ]by[- ]scene(?:\s+script)?|scene\s+(\d+)\b)", text, flags=re.IGNORECASE)
    first_scene_num = int(scene_cut.group(1)) if (scene_cut and scene_cut.group(1)) else None
    has_bible_hdr = bool(re.search(r"(?:character\s+bible|production\s+overview|cast\s+list|characters?\s*:)", text[: scene_cut.start() if scene_cut else 1500], flags=re.IGNORECASE))
    if first_scene_num is not None and first_scene_num > 1 and not has_bible_hdr:
        return []
    header_block = text[: scene_cut.start()] if scene_cut else text[:4000]

    # Join wrapped lines inside bullets/entries
    entries: list[str] = []
    cur = ""
    for raw_ln in header_block.splitlines():
        ln = raw_ln.strip()
        if not ln:
            if cur:
                entries.append(cur.strip())
                cur = ""
            continue
        if ln in ("•", "-", "*"):
            if cur:
                entries.append(cur.strip())
                cur = ""
            continue
        starts_new = bool(
            re.match(r"^(?:[•\-*]\s+)?[A-Za-z][A-Za-z0-9'’\-\.\s\(\)/]{1,48}:\s*", ln)
        )
        if starts_new:
            if cur:
                entries.append(cur.strip())
            cur = re.sub(r"^[•\-*]\s*", "", ln)
        elif cur:
            cur = f"{cur} {ln}"
        else:
            cur = re.sub(r"^[•\-*]\s*", "", ln)
    if cur:
        entries.append(cur.strip())

    parsed: list[dict] = []
    seen_ids: set[str] = set()
    _extra_bad = {"one problem", "first problem", "next step", "spoiler alert"}
    for ent in entries:
        m = re.match(r"^([A-Za-z][A-Za-z0-9'’\-\.\s]{1,42}?)(?:\s*\(([^)]{1,45})\))?\s*:\s*(.{10,600})$", ent)
        if not m:
            continue
        cname = " ".join(m.group(1).split()).strip(" .,-")
        ctag = (m.group(2) or "").strip()
        cdesc = " ".join(m.group(3).split()).strip()
        clow = cname.lower()
        if (
            not cname
            or len(cname.split()) > 5
            or cdesc.startswith("(")
            or (cname.isupper() and len(cname) >= 3)
            or clow in _extra_bad
            or clow in _NON_CHAR_LABELS
            or any(clow.startswith(lbl + " ") for lbl in _NON_CHAR_LABELS)
        ):
            continue
        cid = re.sub(r"[^a-z0-9]+", "_", clow).strip("_") or f"hero_{len(parsed) + 1}"
        if cid in seen_ids:
            continue
        seen_ids.add(cid)

        role = "Lead Hero" if not parsed else "Supporting Hero"
        tag_low = f"{ctag} {cdesc}".lower()
        if any(w in tag_low for w in ("mentor", "guru", "teacher", "physician", "sage", "advisor")):
            role = "Mentor"
        elif any(w in tag_low for w in ("thief", "burglar", "villain", "antagonist", "greedy", "rival")):
            role = "Antagonist / Comic"
        elif any(w in tag_low for w in ("cameo", "king", "queen", "ruler")):
            role = "Supporting Royal"

        aliases = [clow]
        parts = [p for p in re.split(r"[\s'’]+", clow) if len(p) >= 3 and p not in ("king", "queen", "prince", "princess", "the", "wife")]
        for pt in parts:
            if pt not in aliases and not re.match(r"^(thief|\d+)$", pt):
                aliases.append(pt)
        if "’" in clow:
            aliases.append(clow.replace("’", "'"))

        full_desc = f"{ctag}; {cdesc}" if ctag else cdesc
        parsed.append({"char_id": cid, "name": cname, "role": role, "description": full_desc, "aliases": sorted(set(aliases))})
    return parsed


def get_project_characters_dir(project_id: str, projects_root: Path | None = None) -> Path:
    return (projects_root or PROJECTS_DIR) / project_id / "characters"


def load_project_characters(project_id: str, projects_root: Path | None = None) -> list[dict]:
    """Load characters belonging ONLY to `project_id` (returns `[]` for fresh/unpopulated projects)."""
    if not project_id:
        return []
    cast_file = get_project_characters_dir(project_id, projects_root) / "cast.json"
    if not cast_file.exists():
        return []
    try:
        data = json.loads(cast_file.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_project_characters(project_id: str, characters: list[dict], projects_root: Path | None = None) -> None:
    cdir = get_project_characters_dir(project_id, projects_root)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "cast.json").write_text(json.dumps(characters, indent=2, ensure_ascii=False), encoding="utf-8")


def try_generate_ai_character_portrait(
    name: str,
    visual_dna: str,
    out_path: Path,
) -> bool:
    """Optional Cloud AI Pixar-style character portrait generator when Cloud APIs & key are explicitly enabled."""
    import io
    import os
    from PIL import Image
    from config import is_cloud_api_allowed

    if not is_cloud_api_allowed():
        return False
    gkey = os.environ.get("GEMINI_API_KEY", "").strip()
    if gkey:
        try:
            from google import genai

            client = genai.Client(api_key=gkey)
            resp = client.models.generate_images(
                model="imagen-3.0-generate-002",
                prompt=(
                    f"Pixar 3D animated character portrait bust centered looking at camera, sharp expressive eyes, "
                    f"clean soft studio backdrop, high-detail skin & fabric texture, no text: {name}, {visual_dna}"
                ),
                config={"number_of_images": 1, "aspect_ratio": "1:1"},
            )
            gen_imgs = getattr(resp, "generated_images", None) or []
            if gen_imgs and getattr(gen_imgs[0], "image", None) and gen_imgs[0].image.image_bytes:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(io.BytesIO(gen_imgs[0].image.image_bytes)) as pim:
                    pim.convert("RGB").resize((512, 512), Image.LANCZOS).save(str(out_path), format="JPEG", quality=94)
                return True
        except Exception:
            pass
    return False


def generate_character_avatar_image(name: str, role: str, out_path: Path, seed_index: int = 0) -> str:
    """Render a stylized 512x512 studio portrait card with character silhouette & nameplate when no custom photo is uploaded."""
    from PIL import Image, ImageDraw, ImageFont

    out_path.parent.mkdir(parents=True, exist_ok=True)
    palettes = [
        ((67, 56, 202), (14, 165, 233), (196, 181, 253), (245, 194, 147)),
        ((154, 52, 18), (245, 158, 11), (254, 240, 138), (236, 179, 130)),
        ((6, 95, 70), (14, 116, 144), (167, 243, 208), (229, 172, 128)),
        ((131, 24, 67), (109, 40, 217), (249, 168, 212), (241, 187, 144)),
    ]
    c1, c2, halo, skin = palettes[seed_index % len(palettes)]
    w, h = 512, 512
    img = Image.new("RGB", (w, h), c1)
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / (h - 1)
        r = int(c1[0] * (1 - t) + c2[0] * t)
        g = int(c1[1] * (1 - t) + c2[1] * t)
        b = int(c1[2] * (1 - t) + c2[2] * t)
        draw.line([(0, y), (w, y)], fill=(r, g, b))

    # Warm spotlight aura & 3D stylized character bust silhouette (no giant single-letter circle)
    draw.ellipse([96, 48, 416, 368], fill=halo)
    draw.ellipse([112, 64, 400, 352], fill=(248, 250, 252))
    # Shoulders & tunic silhouette
    coat = (max(20, c1[0] - 20), max(20, c1[1] - 10), min(240, c2[2] + 20))
    draw.pieslice([116, 258, 396, 470], start=180, end=360, fill=coat, outline=(255, 255, 255), width=4)
    # Neck + Head + Hair crown arc + expressive eyes
    draw.rectangle([232, 224, 280, 278], fill=skin)
    draw.ellipse([186, 108, 326, 248], fill=skin, outline=(255, 255, 255), width=4)
    draw.chord([184, 98, 328, 190], start=185, end=355, fill=(30, 41, 59))
    # Eyes + gentle smile
    draw.ellipse([216, 168, 234, 186], fill=(255, 255, 255))
    draw.ellipse([278, 168, 296, 186], fill=(255, 255, 255))
    draw.ellipse([222, 173, 231, 182], fill=(15, 23, 42))
    draw.ellipse([284, 173, 293, 182], fill=(15, 23, 42))
    draw.arc([234, 198, 278, 222], start=15, end=165, fill=(120, 53, 15), width=3)

    # Bottom clean glass nameplate
    draw.rounded_rectangle([28, 362, w - 28, 484], radius=22, fill=(255, 255, 255), outline=halo, width=3)
    try:
        font_name = ImageFont.truetype("segoeuib.ttf", 28)
        font_sub = ImageFont.truetype("segoeui.ttf", 19)
    except Exception:
        font_name = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    disp_name = (name or "Character").strip()[:24]
    nb = draw.textbbox((0, 0), disp_name, font=font_name)
    nw = nb[2] - nb[0]
    draw.text(((w - nw) // 2, 382), disp_name, fill=(15, 23, 42), font=font_name)

    role_txt = f"{(role or 'Hero')[:18]} · Custom / AI Face Ready"
    rb = draw.textbbox((0, 0), role_txt, font=font_sub)
    rw = rb[2] - rb[0]
    draw.text(((w - rw) // 2, 434), role_txt, fill=(71, 85, 105), font=font_sub)

    img.save(str(out_path), format="JPEG", quality=94)
    return str(out_path)


def get_project_character_portrait_path(
    project_id: str,
    char_entry: dict,
    projects_root: Path | None = None,
) -> Path | None:
    rel = (char_entry.get("portrait_file") or "").strip()
    if not rel:
        return None
    pdir = get_project_characters_dir(project_id, projects_root)
    cand = pdir / rel
    if cand.exists() and cand.stat().st_size > 1500:
        return cand
    return get_character_portrait_path(char_entry)


def upsert_project_character(
    project_id: str,
    name: str,
    visual_dna: str,
    role: str = "Lead Hero",
    aliases: list[str] | None = None,
    portrait_image_bytes: bytes | None = None,
    char_id: str | None = None,
    also_save_to_vault: bool = False,
    projects_root: Path | None = None,
) -> dict:
    """Add or update a character specifically inside `projects/<project_id>/characters/cast.json`."""
    from PIL import Image
    import io

    cid = char_id or re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "hero_character"
    cast = load_project_characters(project_id, projects_root=projects_root)
    pdir = get_project_characters_dir(project_id, projects_root) / "portraits"
    pdir.mkdir(parents=True, exist_ok=True)
    dst = pdir / f"{cid}.jpg"

    is_placeholder = False
    if portrait_image_bytes:
        with Image.open(io.BytesIO(portrait_image_bytes)) as im:
            im.convert("RGB").save(str(dst), format="JPEG", quality=95)
        is_placeholder = False
    elif not dst.exists():
        if try_generate_ai_character_portrait(name.strip(), visual_dna.strip(), dst):
            is_placeholder = False
        else:
            generate_character_avatar_image(name.strip(), role, dst, seed_index=len(cast))
            is_placeholder = True

    clean_aliases = sorted({a.strip().lower() for a in (aliases or [name]) if a.strip()})
    entry = {
        "char_id": cid,
        "name": name.strip(),
        "role": role.strip() or "Lead Hero",
        "aliases": clean_aliases,
        "visual_dna": visual_dna.strip(),
        "portrait_file": f"portraits/{cid}.jpg",
        "is_placeholder_portrait": is_placeholder,
    }

    replaced = False
    for idx, item in enumerate(cast):
        if item.get("char_id") == cid:
            if not portrait_image_bytes and item.get("portrait_file"):
                entry["portrait_file"] = item["portrait_file"]
                if "is_placeholder_portrait" in item:
                    entry["is_placeholder_portrait"] = bool(item["is_placeholder_portrait"])
            cast[idx] = entry
            replaced = True
            break
    if not replaced:
        cast.append(entry)
    save_project_characters(project_id, cast, projects_root=projects_root)

    if also_save_to_vault:
        upsert_character_in_vault(
            name=name,
            visual_dna=visual_dna,
            aliases=clean_aliases,
            portrait_image_bytes=portrait_image_bytes,
            char_id=cid,
        )
    return entry


def delete_project_character(project_id: str, char_id: str, projects_root: Path | None = None) -> None:
    cast = load_project_characters(project_id, projects_root=projects_root)
    filtered = [c for c in cast if c.get("char_id") != char_id]
    save_project_characters(project_id, filtered, projects_root=projects_root)


def extract_project_heroes_from_sources(
    project_id: str,
    blueprint,
    source_bundle: dict | None = None,
    projects_root: Path | None = None,
    use_vault_matching: bool = True,
) -> list[dict]:
    """Build a strictly project-scoped cast from script Character Bible / dialogue / story text.

    Never scans visual prompts or style labels, and ONLY reuses a global Character Vault entry
    when BOTH the character's name AND its visual/story description genuinely match.
    """
    existing = load_project_characters(project_id, projects_root=projects_root)
    by_id: dict[str, dict] = {c["char_id"]: dict(c) for c in existing}

    # Build source text strictly from real uploaded documents/narrations (NEVER from visual_prompt or visual_style)
    chunks = (source_bundle or {}).get("chunks", []) or []
    doc_chunks = [c for c in chunks if (c.get("sources") or []) != ["user_prompt.txt"]]
    active_chunks = doc_chunks or chunks
    source_parts: list[str] = [ch.get("text", "") or "" for ch in active_chunks]
    if not any(p.strip() for p in source_parts):
        source_parts.append(getattr(blueprint, "title", "") or "")
        for sc in getattr(blueprint, "scenes", []) or []:
            source_parts.append(getattr(sc, "narration", "") or "")
    source_text = "\n".join(source_parts)

    vis_style_raw = getattr(blueprint, "visual_style", "Pixar 3D animated cinematic feature film")
    vis_style = vis_style_raw.split(",")[0].strip() or "Pixar 3D animated"
    vault = load_character_vault() if use_vault_matching else []

    def _find_strict_vault_match(cname: str, desc: str) -> dict | None:
        for v in vault:
            if does_character_match_vault_entry(cname, desc, source_text, v):
                return v
        return None

    # 1. Structured Character Bible section takes top priority (preserves multi-word names & exact descriptions)
    bible_chars = parse_character_bible_from_text(source_text)
    for idx, bc in enumerate(bible_chars):
        cid = bc["char_id"]
        if cid in by_id:
            continue
        matched_v = _find_strict_vault_match(bc["name"], bc["description"])
        if matched_v is not None:
            entry = dict(matched_v)
            entry["role"] = bc["role"]
            pdir = get_project_characters_dir(project_id, projects_root) / "portraits"
            pdir.mkdir(parents=True, exist_ok=True)
            dst = pdir / f"{entry['char_id']}.jpg"
            src_vp = get_character_portrait_path(matched_v)
            if src_vp is not None and not dst.exists():
                import shutil
                shutil.copy2(str(src_vp), str(dst))
                entry["portrait_file"] = f"portraits/{entry['char_id']}.jpg"
                entry["is_placeholder_portrait"] = False
            elif not get_project_character_portrait_path(project_id, entry, projects_root):
                if try_generate_ai_character_portrait(entry["name"], entry["visual_dna"], dst):
                    entry["is_placeholder_portrait"] = False
                else:
                    generate_character_avatar_image(entry["name"], entry["role"], dst, seed_index=idx)
                    entry["is_placeholder_portrait"] = True
                entry["portrait_file"] = f"portraits/{entry['char_id']}.jpg"
            by_id[entry["char_id"]] = entry
        else:
            dna = (
                f"{bc['name']} ({vis_style}, {bc['description']}, "
                "sharp facial features, expressive detailed eyes, clear pupils, consistent outfit locked across all scenes)"
            )
            created = upsert_project_character(
                project_id=project_id,
                name=bc["name"],
                visual_dna=dna,
                role=bc["role"],
                aliases=bc["aliases"],
                char_id=cid,
                projects_root=projects_root,
            )
            by_id[created["char_id"]] = created

    # 2. If no Character Bible section was present, parse dialogue speakers, titled names, multi-word names & action subjects
    if not bible_chars and not by_id:
        speaker_hits = re.findall(
            r"(?:^|\n)\s*(?:[•\-*]\s*)?([A-Z][A-Za-z0-9'’\-\s]{1,28}?)\s*:",
            source_text,
        )
        titled_hits = re.findall(
            r"\b((?:Captain|Dr\.|Doctor|Professor|Princess|Prince|King|Queen|Detective|Agent|Astronaut|Sir|Lady|Sage|Master)\s+[A-Z][a-z]{1,18})\b",
            source_text,
        )
        multi_word_hits: dict[str, int] = {}
        for m_mw in re.findall(r"\b([A-Z][a-z]{2,15}\s+[A-Z][a-z]{2,15})\b", source_text):
            toks = m_mw.split()
            if toks[0] not in _STOP_ENTITY_WORDS and toks[1] not in _STOP_ENTITY_WORDS and m_mw.lower() not in _NON_CHAR_LABELS:
                multi_word_hits[m_mw] = multi_word_hits.get(m_mw, 0) + 1
        repeated_multi = [k for k, cnt in multi_word_hits.items() if cnt >= 2]

        verb_hits = re.findall(
            r"\b([A-Z][a-z]{2,15})\b(?=\s+(?:discovers|finds|leaps|stands|leads|explores|builds|fights|whispers|speaks|travels|activates|awaits|saves|watches|asked|said|replied|crossed|grins|smiles|rushes))",
            source_text,
        )

        discovered_names: list[str] = []
        seen_low: set[str] = {c["name"].lower() for c in by_id.values()}

        def _is_subname_of_existing(cand_low: str) -> bool:
            if cand_low in seen_low:
                return True
            return any(re.search(rf"(?<!\w){re.escape(cand_low)}(?!\w)", prev) for prev in seen_low)

        for raw_name in [*titled_hits, *repeated_multi, *speaker_hits, *verb_hits]:
            clean_n = " ".join(raw_name.split()).strip(".,:;!?")
            tokens = clean_n.split()
            if (
                not clean_n
                or len(tokens) > 4
                or clean_n.lower() in _NON_CHAR_LABELS
                or any(t in _STOP_ENTITY_WORDS or t.title() in _STOP_ENTITY_WORDS for t in tokens)
            ):
                continue
            low_n = clean_n.lower()
            if _is_subname_of_existing(low_n):
                continue
            # Also replace earlier single-word token if a fuller multi-word name arrives first (we put titled & multi first!)
            seen_low.add(low_n)
            discovered_names.append(clean_n)
            if len(discovered_names) >= 6:
                break

        for idx, cname in enumerate(discovered_names):
            matched_v = _find_strict_vault_match(cname, "")
            if matched_v is not None:
                entry = dict(matched_v)
                entry.setdefault("role", "Lead Hero" if idx == 0 else "Supporting Hero")
                if not get_project_character_portrait_path(project_id, entry, projects_root):
                    dst = get_project_characters_dir(project_id, projects_root) / "portraits" / f"{entry['char_id']}.jpg"
                    if try_generate_ai_character_portrait(entry["name"], entry["visual_dna"], dst):
                        entry["is_placeholder_portrait"] = False
                    else:
                        generate_character_avatar_image(entry["name"], entry["role"], dst, seed_index=len(by_id))
                        entry["is_placeholder_portrait"] = True
                    entry["portrait_file"] = f"portraits/{entry['char_id']}.jpg"
                by_id[entry["char_id"]] = entry
            else:
                role = "Lead Hero" if (idx == 0 and not by_id) else "Supporting Hero"
                if cname.startswith(("Dr.", "Doctor", "Professor", "Sage")):
                    role = "Mentor"
                dna = (
                    f"{cname} ({vis_style}, expressive detailed eyes, clear focused pupils, "
                    "consistent facial features, signature hero outfit locked across all scenes)"
                )
                created = upsert_project_character(
                    project_id=project_id,
                    name=cname,
                    visual_dna=dna,
                    role=role,
                    aliases=[cname, cname.split()[-1]] if len(cname.split()) > 1 else [cname],
                    projects_root=projects_root,
                )
                by_id[created["char_id"]] = created

        # Check explicit strict vault matches in pure topic/Indic prose when no named entities were found
        if not by_id and vault:
            for v in vault:
                if does_character_match_vault_entry("", "", source_text, v):
                    entry = dict(v)
                    entry.setdefault("role", "Lead Hero")
                    pdir = get_project_characters_dir(project_id, projects_root) / "portraits"
                    pdir.mkdir(parents=True, exist_ok=True)
                    dst = pdir / f"{entry['char_id']}.jpg"
                    src_vp = get_character_portrait_path(v)
                    if src_vp is not None and not dst.exists():
                        import shutil
                        shutil.copy2(str(src_vp), str(dst))
                        entry["portrait_file"] = f"portraits/{entry['char_id']}.jpg"
                        entry["is_placeholder_portrait"] = False
                    elif not get_project_character_portrait_path(project_id, entry, projects_root):
                        generate_character_avatar_image(entry["name"], entry["role"], dst, seed_index=len(by_id))
                        entry["portrait_file"] = f"portraits/{entry['char_id']}.jpg"
                        entry["is_placeholder_portrait"] = True
                    by_id[entry["char_id"]] = entry

    # 3. If project still has zero cast (purely topical idea), synthesize 1 tailored Lead Hero from topic
    if not by_id:
        low_c = source_text.lower()
        if any(w in low_c for w in ("space", "mars", "astronaut", "planet", "galaxy")):
            h_name, h_dna = "Lead Explorer", "Pixar 3D determined astronaut in crisp white-and-cobalt space suit with expressive dark eyes"
        elif any(w in low_c for w in ("cyberpunk", "tokyo", "neon", "drone", "robot")):
            h_name, h_dna = "Young Inventor", "Pixar 3D creative young inventor in futuristic indigo jacket with glowing cyan visor and expressive eyes"
        elif any(w in low_c for w in ("forest", "autumn", "lantern", "village", "guardian")):
            h_name, h_dna = "Forest Guardian", "Pixar 3D warm-hearted guardian in emerald-and-amber cloak with expressive golden-lit eyes"
        else:
            title_short = (getattr(blueprint, "title", "") or "Story").split()[:3]
            h_name = f"{' '.join(title_short)} Hero"
            h_dna = f"{vis_style} expressive protagonist for '{getattr(blueprint, 'title', 'Story')}', crisp facial features and consistent attire"
        created = upsert_project_character(
            project_id=project_id,
            name=h_name,
            visual_dna=h_dna,
            role="Lead Hero",
            aliases=[h_name],
            projects_root=projects_root,
        )
        by_id[created["char_id"]] = created

    cast_list = list(by_id.values())
    save_project_characters(project_id, cast_list, projects_root=projects_root)
    return cast_list


# ==============================================================================
# CANONICAL PROP REGISTRY & CHARACTER + PROP LOCKING
# ==============================================================================
DEFAULT_PROP_TEMPLATES: dict[str, dict] = {
    "iron_trunk": {
        "name": "Heavy Iron-Bound Trunk",
        "keywords": ("trunk", "chest", "iron box", "heavy box", "treasure box"),
        "visual_dna": "heavy dark weathered teakwood trunk reinforced with forged brass straps and thick iron padlock resting solidly on ground or gripped firmly with both hands",
        "negative_constraints": ["floating trunk", "levitating chest", "box hovering in mid-air"],
    },
    "stone_well": {
        "name": "Stone Courtyard Well & Rope Bucket",
        "keywords": ("well", "bucket", "rope", "courtyard water"),
        "visual_dna": "circular carved sandstone courtyard well with mossy rim, sturdy wooden windlass beam, hemp rope, and hammered copper water bucket",
        "negative_constraints": ["floating bucket", "disconnected rope", "vanishing well"],
    },
    "brass_lantern": {
        "name": "Warm Brass Oil Lantern",
        "keywords": ("lantern", "lamp", "torch"),
        "visual_dna": "antique warm brass framed oil lantern emitting steady amber flame carried cleanly by handle",
        "negative_constraints": ["floating lantern", "detached flame"],
    },
    "kodanda_bow": {
        "name": "Traditional Wooden Bow & Arrow",
        "keywords": ("bow", "bowstring", "arrow", "kodanda"),
        "visual_dna": "carved golden-wood curved recurve bow held upright with bowstring taut and fletched feathered arrow properly nocked",
        "negative_constraints": ["sword used as arrow", "backward bow", "floating bow"],
    },
    "herbal_mountain": {
        "name": "Glowing Sanjeevani Herbal Mountain",
        "keywords": ("mountain", "sanjeevani", "hillock", "herbs", "summit"),
        "visual_dna": "craggy emerald-and-granite Himalayan mountain slab glowing with luminous golden-green medicinal herbs balanced squarely on uplifted palm",
        "negative_constraints": ["clay pot instead of mountain", "tiny pebble instead of mountain", "floating mountain without hand support"],
    },
    "ancient_scroll": {
        "name": "Inscribed Palm-Leaf Scroll",
        "keywords": ("scroll", "parchment", "manuscript", "ledger", "letter"),
        "visual_dna": "unrolled cream-parchment royal scroll tied with crimson silk cord resting smoothly in character fingers or on desk",
        "negative_constraints": ["floating scroll", "garbled floating glyphs"],
    },
    "royal_crown": {
        "name": "Jewelled Gold Royal Crown",
        "keywords": ("crown", "mukut", "tiara", "throne"),
        "visual_dna": "intricately filigree-carved solid gold royal crown set with ruby and emerald cabochons seated snugly on head",
        "negative_constraints": ["floating crown above head", "melting gold"],
    },
    "explorer_compass": {
        "name": "Brass Expedition Compass & Crystal",
        "keywords": ("compass", "crystal", "beacon", "scanner"),
        "visual_dna": "precision brass compass housing with glowing sapphire crystal dial held firmly inside palm",
        "negative_constraints": ["floating crystal", "unheld compass"],
    },
}


def extract_project_props(text: str, scenes: list | None = None) -> list[dict]:
    """Scan story text + scenes to lock canonical physical prop specs & anti-float constraints."""
    combined_parts = [text or ""]
    for sc in scenes or []:
        combined_parts.append(getattr(sc, "narration", "") or "")
        combined_parts.append(getattr(sc, "visual_prompt", "") or "")
    combined_low = " ".join(combined_parts).lower()

    props: list[dict] = []
    for prop_id, spec in DEFAULT_PROP_TEMPLATES.items():
        if any(_contains_whole_token(combined_low, kw) for kw in spec["keywords"]):
            props.append({
                "prop_id": prop_id,
                "name": spec["name"],
                "visual_dna": spec["visual_dna"],
                "negative_constraints": list(spec["negative_constraints"]),
            })
    return props


def lock_character_and_prop_prompt(
    visual_prompt: str,
    narration: str = "",
    chapter: str = "",
    characters: list[dict] | None = None,
    props: list[dict] | None = None,
    vault: list[dict] | None = None,
) -> dict:
    """Apply canonical character traits, prop continuity locks, and anti-clone / anti-float negative constraints."""
    effective_vault = list(characters) if characters is not None else list(vault if vault is not None else [])
    locked_prompt, char_ids = sanitize_and_lock_scene_prompt(
        visual_prompt=visual_prompt,
        narration=narration,
        chapter=chapter,
        vault=effective_vault,
    )

    combined = f"{narration} {chapter} {visual_prompt}".lower()
    prop_catalog = list(props) if props is not None else extract_project_props(f"{narration} {chapter} {visual_prompt}")
    matched_prop_ids: list[str] = []
    prop_clauses: list[str] = []
    neg_extras: list[str] = [ANTI_DRIFT_NEGATIVE_CONSTRAINTS]

    for pr in prop_catalog:
        pid = pr.get("prop_id", "")
        tmpl = DEFAULT_PROP_TEMPLATES.get(pid, {})
        kws = pr.get("keywords") or tmpl.get("keywords") or [pr.get("name", "").lower()]
        if any(kw and _contains_whole_token(combined, kw) for kw in kws):
            matched_prop_ids.append(pid)
            prop_clauses.append(f"{pr.get('name', pid)} ({pr.get('visual_dna', '')})")
            neg_extras.extend(pr.get("negative_constraints") or [])

    if prop_clauses and "PROP CONTINUITY LOCK:" not in locked_prompt:
        locked_prompt = f"{locked_prompt.rstrip(' .')}. PROP CONTINUITY LOCK: {'; '.join(prop_clauses)}."

    # Explicitly preserve facial hair & prevent clone duplication inside prompt locks
    if any(w in combined for w in ("mustache", "moustache", "beard", "whiskers")) and "facial hair preserved" not in locked_prompt.lower():
        locked_prompt = f"{locked_prompt.rstrip(' .')}. Keep canonical beard/mustache facial hair preserved consistently."
    if "no duplicate clones" not in locked_prompt.lower():
        locked_prompt = f"{locked_prompt.rstrip(' .')}. Single distinct anatomy per named character, no duplicate clones."

    neg_str = ", ".join(dict.fromkeys([STRONG_NEGATIVE_PROMPT, *neg_extras]))
    return {
        "prompt": locked_prompt,
        "negative_prompt": neg_str,
        "character_ids": char_ids,
        "prop_ids": matched_prop_ids,
    }
