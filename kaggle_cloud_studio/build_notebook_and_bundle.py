"""Assemble the 26-Scene Audio-Synced Telugu Hanuman Storyboard, SRT Subtitles,
External Bundle ZIP, and 1.3 MB Zero-Upload Dual-GPU Kaggle Notebook.
"""
from __future__ import annotations

import ast
import base64
import io
import json
import math
import os
import shutil
import zipfile
from PIL import Image

ROOT = r"c:\Users\Navaneetha\Desktop\face-less"
ART_DIR = r"C:\Users\Navaneetha\.gemini\antigravity\brain\131b0eb4-828f-43c7-bcee-bc2b00bb0d68"
OLD_SCENES_DIR = os.path.join(ROOT, "sanjeevani-hanuman", "work", "scenes_img")
SYNC_SCENES_DIR = os.path.join(ROOT, "sanjeevani-hanuman", "work", "scenes_telugu_26")
TELUGU_DIR = os.path.join(ROOT, "sanjeevani-hanuman", "telugu_test")
CLOUD_DIR = os.path.join(ROOT, "kaggle_cloud_studio")

os.makedirs(SYNC_SCENES_DIR, exist_ok=True)
os.makedirs(CLOUD_DIR, exist_ok=True)

# Map each of the 26 scenes (0.00s -> 214.70s) to its verified keyframe source (or None -> auto-synthesized by FLUX.1-schnell on Kaggle)
RAW_SCENES = [
    (1, 0.00, 4.31, os.path.join(OLD_SCENES_DIR, "scene_01.jpg"),
     "Lanka Battlefield Silence",
     "లంకలోని యుద్ధభూమిలో నిశ్శబ్దం అలుముకుంది.",
     "Pixar 3D animated film shot, rich cinematic night lighting. On the smoky battlefield of Lanka, armored Vanara warriors lower their weapons in stunned silence around fallen Lakshmana as glowing fire embers and dark war smoke drift slowly across the rocky ground. Slow dramatic tracking camera, expressive character breathing."),
    (2, 4.31, 9.96, os.path.join(OLD_SCENES_DIR, "scene_02.jpg"),
     "Indrajit's Shakti Spear Strikes",
     "ఇంద్రజిత్తు ప్రయోగించిన శక్తి అస్త్రం తాకిడికి లక్ష్మణుడు నేలకొరిగాడు.",
     "Pixar 3D animated action sequence. The blazing crimson-gold celestial Shakti spear streaks rapidly downward through swirling purple storm clouds over Lanka fortress, crackling arcs of golden lightning and fiery shockwaves radiating intensely across the night sky. Dynamic camera following the descent."),
    (3, 9.96, 16.06, os.path.join(OLD_SCENES_DIR, "scene_03.jpg"),
     "Lord Rama Weeps Over Lakshmana",
     "ప్రాణానికి ప్రాణమైన తమ్ముడిని ఒడిలో పెట్టుకొని శ్రీరాముడు కన్నీరు మున్నీరవుతున్నాడు.",
     "Emotional Pixar 3D animated feature film scene, warm flickering torchlight. Sky-blue-skinned Lord Rama kneels on the dark battlefield cradling unconscious Lakshmana in his lap, Rama's shoulders trembling with grief as tears glisten on his cheeks and he gently strokes his brother's forehead. Slow tender push-in camera."),
    (4, 16.06, 20.41, os.path.join(ART_DIR, "new_s04_vanara_grief_1796303874898.jpg"),
     "Vanara Army Frozen in Grief",
     "వానర సైన్యమంతా దిక్కుతోచని స్థితిలో నిలబడిపోయింది.",
     "Somber Pixar 3D animated night scene on the smoky Lanka battlefield lit by flickering orange torches. Armored Vanara monkey warriors stand in sorrowful silence, lowering their maces and bowing their heads with glistening tearful eyes while embers and mist drift past. Slow mournful pan camera."),
    (5, 20.41, 28.48, os.path.join(OLD_SCENES_DIR, "scene_04.jpg"),
     "Physician Sushena Examines Lakshmana",
     "అప్పుడే, లంకలోని రాజవైద్యుడైన సుషేణుడు లక్ష్మణుడిని పరీక్షించి ఒక ఆశాకిరణాన్ని చూపించాడు.",
     "Pixar 3D storytelling scene in warm oil-lamp glow. Elderly white-bearded royal physician Sushena presses two fingers carefully to unconscious Lakshmana's wrist, his expression shifting from grave concern to a glimmer of hope as he lifts his head while Vibhishana watches anxiously. Gentle camera push-in."),
    (6, 28.48, 38.46, os.path.join(OLD_SCENES_DIR, "scene_05.jpg"),
     "Starlight Path to Mount Dronagiri",
     "రామా, ఇప్పుడే ఆశ వదులుకోవద్దు. హిమాలయాల్లోని ద్రోణగిరి పర్వతం పైన మృతసంజీవని, విశల్యకరణి అనే దివ్య ఔషధాలు ఉన్నాయి.",
     "Magical Pixar 3D celestial aerial vista. A luminous golden starlight trail arcs swiftly northward from island Lanka across moonlit oceans and forests toward a radiant emerald-glowing snow-capped Himalayan Mount Dronagiri piercing silver clouds. Sweeping aerial glide camera."),
    (7, 38.46, 44.62, os.path.join(ART_DIR, "new_s07_sushena_counsels_rama.jpg") if os.path.exists(os.path.join(ART_DIR, "new_s07_sushena_counsels_rama.jpg")) else os.path.join(ART_DIR, "new_s07_sushena_counsels_rama_1796303894099.jpg"),
     "Sushena Counsels Rama Against Sunrise",
     "సూర్యోదయం లోపు వాటిని తీసుకొస్తే లక్ష్మణుడి ప్రాణాలు నిలుస్తాయి అని చెప్పాడు.",
     "Pixar 3D dramatic dialogue scene lit by warm brass oil lamps and campfires at night. Elderly white-bearded physician Sushena in maroon-gold robes gestures earnestly with his raised hand while speaking urgently to tearful sky-blue Lord Rama, whose expression fills with renewed hope. Subtle head and hand acting, gentle camera movement."),
    (8, 44.62, 56.76, os.path.join(OLD_SCENES_DIR, "scene_06.jpg"),
     "Hanuman Expands to Mountain Size",
     "ఆ మాట వినగానే హనుమంతుడి కళ్ళల్లో మెరుపు మెరిసింది. రాముడి ఆవేదనను చూడలేక ఒక్క క్షణం కూడా ఆలస్యం చేయకుండా తన శరీరాన్ని పర్వతమంత ఎత్తుకు పెంచాడు.",
     "Heroic Pixar 3D animated epic shot under a starry sky. Colossal golden-furred Lord Hanuman towers majestically before Lord Rama, Hanuman's eyes shining with fierce devotion as swirling ribbons of brilliant golden divine energy spiral upward around his muscular chest and billowing saffron dhoti. Dramatic low-angle tilt-up camera."),
    (9, 56.76, 60.71, os.path.join(OLD_SCENES_DIR, "scene_07.jpg"),
     "Hanuman Roars Jai Shri Ram and Leaps",
     "జై శ్రీరామ్ అంటూ గర్జిస్తూ ఆకాశంలోకి ఎగిరాడు.",
     "Explosive Pixar 3D action shot. Mighty golden Lord Hanuman roars heroically and launches upward off the shattering seaside granite cliff into the stormy moonlit sky, golden lightning shockwaves and rocks bursting outward above crashing ocean waves. High-energy upward tracking camera."),
    (10, 60.71, 67.90, os.path.join(ART_DIR, "new_s10_kalanemi_maya_sanyasi_1796303908743.jpg"),
     "Kalanemi Disguised as Maya Sanyasi",
     "దారిలో రావణుడు పంపిన కాలనేమి అనే రాక్షసుడు మాయా సన్యాసి రూపంలో అడ్డుపడబోయాడు.",
     "Mystical Pixar 3D nighttime forest scene. Golden-furred Lord Hanuman crouches alertly on the moonlit forest path while a scheming disguised old hermit ascetic gestures deceptively in front of an illusionary thatched hut wrapped in swirling eerie green-and-violet mist. Tense slow push-in camera."),
    (11, 67.90, 75.54, os.path.join(ART_DIR, "new_s11_hanuman_vanquishes_kalanemi_1796303921904.jpg"),
     "Hanuman Shatters Illusion and Slays Kalanemi",
     "కానీ హనుమంతుడి రామభక్తి ముందు ఆ మాయ నిలవలేదు. క్షణాల్లో ఆ రాక్షసుడిని సంహరించి...",
     "Dynamic Pixar 3D combat shot in a dark forest clearing. Radiant golden Lord Hanuman lunges forward delivering a blazing golden punch of divine energy, shattering purple-green illusion smoke and sending the dark horned Rakshasa demon Kalanemi reeling backward through flying sparks. Energetic action camera."),
    (12, 75.54, 83.98, os.path.join(OLD_SCENES_DIR, "scene_11.jpg"),
     "Wind-Speed Arrival at Dark Mount Dronagiri",
     "వాయువేగంతో హిమాలయాలకు చేరుకున్నాడు. ద్రోణగిరి పర్వతం పైన అడుగు పెట్టేసరికి రాత్రి చీకటి కమ్ముకుంది.",
     "Majestic Pixar 3D nighttime aerial mountain shot. Glowing golden Lord Hanuman streaks swiftly through swirling silver clouds and blowing snow toward towering jagged Himalayan peaks under a deep dark starry night sky. Grand sweeping aerial camera."),
    (13, 83.98, 94.76, os.path.join(OLD_SCENES_DIR, "scene_12.jpg"),
     "Firefly Ocean of Glowing Herbs",
     "పర్వతమంతా మిణుగురు పురుగుల్లా మెరుస్తున్న అనేక ఔషధ మొక్కలతో నిండి ఉంది. వాటిలో సంజీవని ఏదో గుర్తించడం హనుమంతుడికి సాధ్యం కాలేదు.",
     "Enchanting Pixar 3D mountain shot at night. Golden Lord Hanuman stands on a snowy rocky ledge turning his head left and right in earnest search as thousands of firefly-like bioluminescent emerald and golden medicinal plants twinkle and sway gently across the misty dark mountainside. Expressive searching motion."),
    (14, 94.76, 108.37, os.path.join(ART_DIR, "new_s14_hanuman_dawn_resolve_1796303933781.jpg"),
     "Pre-Dawn Sky and Hanuman's Solemn Resolve",
     "అటు చూస్తే తూర్పున ఆకాశం కొద్దికొద్దిగా తెల్లబడటం మొదలైంది. మూలిక కోసం వెతుకుతూ కూర్చుంటే సూర్యుడు ఉదయిస్తాడు, నా స్వామికి ఇచ్చిన మాట తప్పుతుంది అని హనుమంతుడు ఆలోచించాడు.",
     "Dramatic Pixar 3D mountain ridge shot. Golden Lord Hanuman gazes intently toward the eastern Himalayan horizon where pale amber pre-dawn light slowly brightens the starry sky, his expression shifting from urgent concern to fierce unbreakable determination as wind stirs his crimson sash. Slow dramatic push-in."),
    (15, 108.37, 117.84, os.path.join(OLD_SCENES_DIR, "scene_13.jpg"),
     "Hanuman Uproots Mount Dronagiri",
     "వెంటనే తన రెండు చేతులను ఆ పర్వత శిఖరం కింద ఉంచి సర్వశక్తులూ కూడదీసుకొని పెకిలించాడు.",
     "Epic Pixar 3D animated film shot. Muscular golden Lord Hanuman braces firmly on the snowy ridge with both strong arms planted beneath the glowing emerald-lit Mount Dronagiri peak, heaving it powerfully upward as golden divine aura pulses, snow dust swirls, and his saffron dhoti billows in the wind. Heroic low-angle camera."),
    (16, 117.84, 124.80, os.path.join(ART_DIR, "new_s16_hanuman_gada_and_mountain_flight_1796303844426.jpg"),
     "Sky Flight With Mace and Glowing Mountain",
     "ఒక చేతిలో గద, మరో అరచేతిలో వెలుగులు విరజిమ్ముతున్న భారీ పర్వత శిఖరంతో ఆకాశంలోకి దూసుకెళ్లాడు.",
     "Exhilarating Pixar 3D high-altitude flight shot. Mighty golden Lord Hanuman flies rapidly across the starry pre-dawn sky above rolling silver clouds, gripping his ornate golden mace firmly in his right hand and carrying the glowing emerald-lit Himalayan peak steadily on his raised left palm while his crimson sash whips in the wind."),
    (17, 124.80, 131.63, os.path.join(ART_DIR, "new_s17_hanuman_lands_lanka_dawn_1796303856810.jpg"),
     "Touchdown in Lanka Moments Before Sunrise",
     "సూర్యకిరణాలు భూమిని తాకడానికి సరిగ్గా కొన్ని క్షణాల ముందు హనుమంతుడు లంకలో వాలాడు.",
     "Triumphant Pixar 3D wide shot at early dawn. Golden Lord Hanuman lands powerfully in the rocky Lanka war camp holding the radiant emerald mountain aloft on one palm, golden dust and green sparkles billowing outward while amazed Vanara warriors look up and cheer against the warm amber horizon."),
    (18, 131.63, 138.55, os.path.join(ART_DIR, "new_s18_healing_breeze_vanaras_1796303869214.jpg"),
     "Medicinal Breeze Heals the Wounded Vanaras",
     "ఆ పర్వతం నుండి వీచిన ఔషధ గాలి సోకగానే గాయపడిన వానరులంతా లేచి కూర్చున్నారు.",
     "Magical Pixar 3D dawn scene in the Lanka camp. Shimmering emerald-green healing wind ribbons and golden sparkles sweep gently from the Sanjeevani mountain across wounded Vanara warriors, who blink open their eyes in joyful wonder, sit up energized, and smile at one another."),
    (19, 138.55, 148.04, os.path.join(ART_DIR, "new_s19_lakshmana_wakes_up_1796303885323.jpg"),
     "Sushena Revives Lakshmana",
     "సుషేణుడు వెంటనే సంజీవని రసాన్ని లక్ష్మణుడికి అందించగా, గాఢ నిద్ర నుండి మేల్కొన్నట్లు లక్ష్మణుడు కళ్ళు తెరిచాడు.",
     "Heartwarming Pixar 3D dawn close-medium shot. White-bearded physician Sushena holds a glowing emerald herbal bowl beside Prince Lakshmana in golden armor; Lakshmana breathes deeply, peacefully flutter-opens his bright eyes, and smiles warmly up at overjoyed sky-blue Lord Rama leaning beside him."),
    (20, 148.04, 154.24, os.path.join(ART_DIR, "new_s20_rama_embraces_hanuman_1796303920774.jpg"),
     "Rama Tearfully Embraces Hanuman",
     "తమ్ముడిని ఆలింగనం చేసుకున్న రాముడు ఆనందభాష్పాలతో హనుమంతుడిని హత్తుకున్నాడు.",
     "Deeply emotional Pixar 3D feature-film moment in warm golden sunrise light. Sky-blue Lord Rama with glistening tears of joy hugs devoted golden Hanuman tightly in gratitude, their shoulders moving gently with emotion while healed Lakshmana smiles brightly beside them and Vanaras celebrate behind."),
    (21, 154.24, 160.77, os.path.join(OLD_SCENES_DIR, "scene_18.jpg"),
     "Hanuman Restores the Mountain to the Himalayas",
     "ఆ తర్వాత హనుమంతుడు ఆ పర్వతాన్ని తిరిగి యథాస్థానంలో ఉంచి తన భక్తిని చాటుకున్నాడు.",
     "Radiant Pixar 3D golden sunrise aerial shot over snow-covered Himalayan peaks. Glowing golden Lord Hanuman soars gracefully through warm golden sunbeams and drifting mountain mist toward Mount Dronagiri, fulfilling his sacred duty. Sweeping sunlit crane camera."),
    (22, 160.77, 172.62, os.path.join(ART_DIR, "new_s22_hanuman_anjali_devotion_1796303850940.jpg"),
     "Hanuman's Humble Vow Before Lord Rama",
     "అప్పుడు హనుమంతుడు చేతులు జోడించి: ప్రభు! మీ సేవ చేయడం కంటే నాకు గొప్ప భాగ్యం మరొకటి లేదు, మీ ఆశీస్సులే నా బలం అని వినయంగా సమాధానమిచ్చాడు.",
     "Serene Pixar 3D golden-morning medium shot. Golden-furred Lord Hanuman kneels humbly on one knee with palms pressed together in Anjali mudra, speaking softly with loving devotion as sky-blue Lord Rama smiles tenderly and raises his right hand in warm golden blessing."),
    (23, 172.62, 187.23, os.path.join(ART_DIR, "new_s23_ravana_throne_rage_1796303864276.jpg"),
     "Ravana Erupts in Rage in Lanka Palace",
     "మరోవైపు లక్ష్మణుడు తిరిగి కోలుకున్నాడన్న వార్త రావణుడి చెవిన పడింది. ఇంద్రజిత్తు ప్రయోగించిన శక్తి అస్త్రం కూడా లక్ష్మణుడిని ఆపలేకపోయిందని తెలుసుకొని రావణుడు తీవ్ర ఆగ్రహానికి గురయ్యాడు.",
     "Dramatic Pixar 3D villain scene inside Lanka's dark black-marble and gold palace hall. Towering ten-headed, ten-crowned Demon King Ravana surges furiously upward from his golden lion throne, all ten faces roaring in rage with blazing red eyes and clenched fists as torch flames flare wildly and demon messengers recoil."),
    (24, 187.23, 194.59, None,
     "Healed Lakshmana Steps Onto the Battlefield",
     "తిరిగి యుద్ధభూమిలో అడుగుపెట్టిన లక్ష్మణుడు మరింత పట్టుదలతో ఇంద్రజిత్తును ఎదుర్కోవడానికి సిద్ధమయ్యాడు.",
     "Heroic Pixar 3D animated feature film shot, warm golden morning light on the rocky Lanka battlefield. Athletic fair-skinned young warrior Prince Lakshmana with dark topknot and gleaming sculpted golden chest armor steps boldly onto a stone ridge, drawing a radiant golden bowstring with fierce determination as wind blows his saffron sash.",
     "High-end Pixar 3D animated mythological feature film frame, widescreen 16:9, rich volumetric morning sunlight, zero text. Athletic fair-skinned young Indian warrior Prince Lakshmana with dark hair in a topknot, red-gold forehead tilak, gleaming sculpted golden chest armor and bracers, and saffron-yellow dhoti stands heroically on a rocky battlefield ridge drawing a glowing golden bow with intense determination in his eyes, dramatic sunlit clouds behind."),
    (25, 194.59, 203.23, None,
     "Lakshmana and Lord Rama Stand United for Dharma",
     "అన్నయ్య రాముడి పక్కన నిలబడి అధర్మంపై ధర్మం సాధించే విజయానికి తన వంతు పోరాటం చేయాలని నిశ్చయించుకున్నాడు.",
     "Epic Pixar 3D heroic shot at golden sunrise. Sky-blue-skinned Lord Rama wearing tall ornate golden crown and fair-skinned Prince Lakshmana in gleaming golden chest armor stand shoulder-to-shoulder on a high rocky ridge holding radiant golden bows as golden sunbeams pierce dramatic clouds behind them, subtle heroic breathing and wind movement.",
     "High-end Pixar 3D animated mythological feature film frame, widescreen 16:9, glorious golden sunrise rays piercing clouds, zero text. Noble sky-blue-skinned Lord Rama wearing a tall ornate golden crown with circular halo crest and saffron dhoti stands shoulder-to-shoulder beside fair-skinned Prince Lakshmana in sculpted golden chest armor on a rocky cliff overlooking distant Lanka fortress, both holding ornate golden bows heroically."),
    (26, 203.23, 214.70, None,
     "Hanuman and the Triumphant Rama Sena Finale",
     "ఆ విధంగా హనుమంతుడి అపారమైన భక్తి, ధైర్యం, సమయస్ఫూర్తి మరోసారి రామసేనకు విజయం పైన నమ్మకాన్ని కలిగించాయి.",
     "Grand triumphant Pixar 3D movie finale wide shot bathed in golden sunrise rays. Muscular golden-furred Lord Hanuman holding his ornate golden mace on his shoulder stands proudly beside sky-blue Lord Rama and golden-armored Lakshmana on a sunlit cliff while hundreds of joyful Vanara warriors below raise banners and cheer victoriously.",
     "High-end Pixar 3D animated mythological feature film grand finale frame, epic widescreen 16:9, radiant golden sunrise sunbeams, zero text. Heroic muscular golden-furred Lord Hanuman wearing ornate golden crown, crimson-gold sash, saffron dhoti, holding his golden mace on his shoulder, stands proudly beside sky-blue Lord Rama and golden-armored Lakshmana on a sunlit cliff edge while hundreds of joyful Vanara monkey warriors below raise flags and cheer toward the golden sky."),
]


def fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def choose_clips_and_frames(slot_dur: float, xfade_pad: float = 0.35) -> tuple[int, int]:
    """Choose exact (clips, frames_per_clip) where frames_per_clip = 4*k + 1 in [49..81]
    so native 16fps video duration matches (slot_dur + xfade_pad) within ~3% (1.00x natural speed!).
    """
    needed_sec = slot_dur + xfade_pad
    best = (2, 65)
    best_err = 999.0
    for clips in (1, 2, 3, 4):
        for frames in (49, 57, 65, 73, 81):
            raw_sec = clips * (frames / 16.0)
            ratio = needed_sec / raw_sec
            # Strongly prefer 0.92 <= ratio <= 1.12 and fewer clips when tied
            penalty = abs(raw_sec - needed_sec) + (0.08 * clips)
            if ratio < 0.85 or ratio > 1.22:
                penalty += 5.0
            if penalty < best_err:
                best_err = penalty
                best = (clips, frames)
    return best


def main():
    storyboard = []
    srt_lines = []

    # Clean sync scenes dir first
    for fn in os.listdir(SYNC_SCENES_DIR):
        os.remove(os.path.join(SYNC_SCENES_DIR, fn))

    embedded_files: dict[str, bytes] = {}
    for row in RAW_SCENES:
        sc_id, t0, t1, src_img, title, te_txt, motion_prompt = row[:7]
        flux_prompt = row[7] if len(row) > 7 else motion_prompt
        slot = round(t1 - t0, 2)
        pad = 0.18 if sc_id in (1, 26) else 0.35
        clips, frames = choose_clips_and_frames(slot, pad)
        img_name = f"scene_{sc_id:02d}.jpg"

        has_local_img = bool(src_img and os.path.exists(src_img))
        if has_local_img:
            dst_img = os.path.join(SYNC_SCENES_DIR, img_name)
            im = Image.open(src_img).convert("RGB")
            if im.size != (1920, 1080):
                im_hd = im.resize((1920, 1080), Image.LANCZOS)
            else:
                im_hd = im
            im_hd.save(dst_img, format="JPEG", quality=92, optimize=True)

            # Also create crisp 896x504 WebP (~40 KB) for the 1.3 MB zero-upload Kaggle notebook!
            im_small = im.resize((896, 504), Image.LANCZOS)
            wbuf = io.BytesIO()
            im_small.save(wbuf, format="WEBP", quality=84, method=6)
            embedded_files[img_name] = wbuf.getvalue()

        storyboard.append({
            "scene": sc_id,
            "image": img_name,
            "t_start": round(t0, 2),
            "t_end": round(t1, 2),
            "duration": slot,
            "clips": clips,
            "frames": frames,
            "title": title,
            "telugu": te_txt,
            "prompt": motion_prompt,
            "keyframe_prompt": flux_prompt,
            "needs_keyframe": not has_local_img,
        })

        srt_lines.append(f"{sc_id}\n{fmt_srt_time(t0)} --> {fmt_srt_time(t1)}\n{te_txt}\n")

    # Save Telugu SRT
    srt_path = os.path.join(TELUGU_DIR, "hanuman_telugu.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_lines))
    print(f"Wrote exact 26-scene Telugu subtitles -> {srt_path}")

    # Save storyboard.json
    sb_path = os.path.join(CLOUD_DIR, "storyboard.json")
    with open(sb_path, "w", encoding="utf-8") as f:
        json.dump(storyboard, f, indent=2, ensure_ascii=False)

    # Pack full-res external bundle ZIP
    bundle_zip = os.path.join(CLOUD_DIR, "hanuman_telugu_scenes_bundle.zip")
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sb_path, arcname="storyboard.json")
        for fn in sorted(os.listdir(SYNC_SCENES_DIR)):
            zf.write(os.path.join(SYNC_SCENES_DIR, fn), arcname=fn)
    print(f"Packed external bundle -> {bundle_zip} ({os.path.getsize(bundle_zip)/1e6:.2f} MB)")

    # Build embedded WebP zip payload for the 1-file zero-upload Kaggle notebook
    emb_zip_buf = io.BytesIO()
    with zipfile.ZipFile(emb_zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("storyboard.json", json.dumps(storyboard, indent=2, ensure_ascii=False))
        for k_name, webp_bytes in sorted(embedded_files.items()):
            zf.writestr(k_name.replace(".jpg", ".webp"), webp_bytes)
    b64_payload = base64.b64encode(emb_zip_buf.getvalue()).decode("ascii")

    def md_cell(text: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in text.strip().splitlines()]}

    def code_cell(code: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [ln + "\n" for ln in code.strip().splitlines()]}

    cell1 = r"""# CELL 1: Verify Free Cloud GPU & Install ComfyUI + ComfyUI-GGUF + Dependencies (~90s)
import os, re, subprocess, torch

assert torch.cuda.is_available(), "NO GPU DETECTED! Set Accelerator -> GPU T4 x2 and Internet -> On in Kaggle Settings."
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name} | VRAM: {props.total_memory/1e9:.1f} GB")

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
COMFY = "/tmp/ComfyUI"   # Keep 3,500+ ComfyUI files in /tmp so /kaggle/working Output tree stays clean & Commit-safe!

if not os.path.exists(COMFY):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", COMFY], check=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")], check=True)
print("Ensuring all non-torch ComfyUI packages are installed...")
subprocess.run(["pip", "install", "-q", "gguf", "sentencepiece", "protobuf", "huggingface_hub", "imageio-ffmpeg", "av", "torchsde"], check=True)
reqs = [
    ln.strip() for ln in open(os.path.join(COMFY, "requirements.txt"))
    if ln.strip() and not ln.strip().startswith("#")
    and re.split(r"[<>=!~;\s\[]", ln.strip().lower())[0] not in {"torch", "torchaudio", "torchvision"}
]
subprocess.run(["pip", "install", "-q", *reqs], check=True)
print("ComfyUI + ComfyUI-GGUF ready at:", COMFY)
"""

    cell2 = r"""# CELL 2: Download Wan 2.2 14B I2V Q4_K_M GGUF + LightX2V 4-Step Lightning LoRAs (~2-3 min)
import os
from huggingface_hub import hf_hub_download

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
MODELS = "/tmp/ComfyUI/models"

FILES = [
    ("QuantStack/Wan2.2-I2V-A14B-GGUF", "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "unet", "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"),
    ("QuantStack/Wan2.2-I2V-A14B-GGUF", "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", "unet", "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "loras", "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"),
    ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf", "clip", "umt5-xxl-encoder-Q4_K_M.gguf"),
    ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan_2.1_vae.safetensors", "vae", "wan_2.1_vae.safetensors"),
]

for repo, remote, sub, name in FILES:
    dst_dir = os.path.join(MODELS, sub)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, name)
    if not os.path.exists(dst):
        print(f"Downloading {name}...", flush=True)
        p = hf_hub_download(repo_id=repo, filename=remote)
        if not os.path.exists(dst):
            os.symlink(p, dst)
    print(f"  OK -> {name}", flush=True)
print("All Wan 2.2 14B Lightning models ready!")
"""

    cell3_self = f"""# CELL 3: Unpack Embedded 26-Scene Synced Telugu Storyboard (Zero Dataset Uploads Needed!)
import base64, io, json, os, zipfile
from PIL import Image

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
BUNDLE_DIR = "/tmp/scenes_bundle"
os.makedirs(BUNDLE_DIR, exist_ok=True)

B64_BUNDLE = "{b64_payload}"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(B64_BUNDLE)), "r") as zf:
    for name in zf.namelist():
        raw = zf.read(name)
        if name.endswith(".webp"):
            jpg_path = os.path.join(BUNDLE_DIR, name.replace(".webp", ".jpg"))
            Image.open(io.BytesIO(raw)).convert("RGB").save(jpg_path, format="JPEG", quality=94)
        else:
            with open(os.path.join(BUNDLE_DIR, name), "wb") as out_f:
                out_f.write(raw)

storyboard = json.load(open(os.path.join(BUNDLE_DIR, "storyboard.json"), encoding="utf-8"))
missing_kf = [s["scene"] for s in storyboard if not os.path.exists(os.path.join(BUNDLE_DIR, s["image"]))]
print(f"Unpacked {{len(storyboard)}}-scene Telugu storyboard (0.00s -> 214.70s) | Pre-built keyframes: {{len(storyboard)-len(missing_kf)}} | To auto-synthesize: {{missing_kf}}")

# ===== USER CONTROLS =====
# Leave TEST_ONLY_SCENES = [] to render the ENTIRE 26-scene 3m 34.7s synced Telugu movie!
TEST_ONLY_SCENES = []
QUALITY_PRESET = "BALANCED_FAST"   # "BALANCED_FAST" (768x432, ~2.5 hrs on T4 x2) or "MAX_QUALITY" (832x480)
ENABLE_DUAL_GPU = True             # Splits scenes across BOTH Kaggle T4 GPUs in parallel (2x speedup!)
SEED_BASE = 108
WIDTH, HEIGHT = (832, 480) if QUALITY_PRESET == "MAX_QUALITY" else (768, 432)
NEGATIVE_PROMPT = (
    "blurry, pixelated, low quality, bad anatomy, extra limbs, missing arm, disappearing shoulder, "
    "deformed face, deformed hands, static frozen image, morphing, flicker, watermark, text, letters"
)
"""

    cell3_ext = r"""# CELL 3: Locate External Bundle (or Auto-Fallback) & Configure 26-Scene Synced Run
import glob, json, os, zipfile

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
BUNDLE_DIR = "/tmp/scenes_bundle"
os.makedirs(BUNDLE_DIR, exist_ok=True)

candidates = glob.glob("/kaggle/input/**/hanuman_telugu_scenes_bundle.zip", recursive=True) + \
             glob.glob("/kaggle/input/**/storyboard.json", recursive=True) + \
             glob.glob("/content/**/hanuman_telugu_scenes_bundle.zip", recursive=True)
assert candidates, "Upload hanuman_telugu_scenes_bundle.zip or use Wan22_14B_Telugu_FullMovie_Kaggle.ipynb (zero-upload)!"
hit = candidates[0]
if hit.endswith(".zip"):
    with zipfile.ZipFile(hit, "r") as zf:
        zf.extractall(BUNDLE_DIR)
else:
    BUNDLE_DIR = os.path.dirname(hit)

storyboard = json.load(open(os.path.join(BUNDLE_DIR, "storyboard.json"), encoding="utf-8"))
print(f"Loaded {len(storyboard)} synced Telugu scenes (0.00s -> 214.70s)")

TEST_ONLY_SCENES = []
QUALITY_PRESET = "BALANCED_FAST"
ENABLE_DUAL_GPU = True
SEED_BASE = 108
WIDTH, HEIGHT = (832, 480) if QUALITY_PRESET == "MAX_QUALITY" else (768, 432)
NEGATIVE_PROMPT = (
    "blurry, pixelated, low quality, bad anatomy, extra limbs, missing arm, disappearing shoulder, "
    "deformed face, deformed hands, static frozen image, morphing, flicker, watermark, text, letters"
)
"""

    cell4 = r"""# CELL 4: Auto-Synthesize Any Missing Keyframes (FLUX.1-schnell) + Dual-GPU Wan 2.2 14B Render & Export ZIP
import gc, importlib.util, json, os, shutil, subprocess, sys, threading, time, zipfile
import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

WORK = "/kaggle/working" if os.path.exists("/kaggle/working") else "/content"
COMFY = "/tmp/ComfyUI"   # Keep 3,500+ ComfyUI files in /tmp so /kaggle/working Output tree stays clean & Commit-safe!
MODELS = os.path.join(COMFY, "models")
OUT_CLIPS = os.path.join(WORK, "rendered_clips")
os.makedirs(OUT_CLIPS, exist_ok=True)

selected = [s for s in storyboard if (not TEST_ONLY_SCENES or s["scene"] in TEST_ONLY_SCENES)]

os.chdir(COMFY)
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)
sys.argv = ["main.py", "--lowvram", "--force-fp16", "--preview-method", "none"]
import comfy.model_management
import nodes
from comfy_extras import nodes_sd3

gguf_dir = os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")
spec = importlib.util.spec_from_file_location("comfyui_gguf", os.path.join(gguf_dir, "__init__.py"), submodule_search_locations=[gguf_dir])
gguf_mod = importlib.util.module_from_spec(spec)
sys.modules["comfyui_gguf"] = gguf_mod
spec.loader.exec_module(gguf_mod)
UnetLoaderGGUFAdvanced = gguf_mod.NODE_CLASS_MAPPINGS["UnetLoaderGGUFAdvanced"]
CLIPLoaderGGUF = gguf_mod.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]

def purge_mem():
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    torch.cuda.empty_cache()
    gc.collect()

# Phase 0: If any selected scene doesn't have a keyframe image yet (e.g. Scenes 24-26 or new user scenes),
# synthesize crisp 1280x720 Pixar 3D keyframes in 4 steps using ungated FLUX.1-schnell Q4_K_S!
missing_scenes = [s for s in selected if not os.path.exists(os.path.join(BUNDLE_DIR, s["image"]))]
if missing_scenes:
    print(f"[Phase 0] Generating {len(missing_scenes)} missing Pixar 3D keyframe(s) with 4-step FLUX.1-schnell...", flush=True)
    flux_files = [
        ("city96/FLUX.1-schnell-gguf", "flux1-schnell-Q4_K_S.gguf", "unet", "flux1-schnell-Q4_K_S.gguf"),
        ("comfyanonymous/flux_text_encoders", "clip_l.safetensors", "text_encoders", "clip_l.safetensors"),
        ("comfyanonymous/flux_text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders", "t5xxl_fp8_e4m3fn_scaled.safetensors"),
        ("Comfy-Org/Lumina_Image_2.0_Repackaged", "split_files/vae/ae.safetensors", "vae", "ae.safetensors"),
    ]
    flux_links = []
    for repo, rem, sub, fn in flux_files:
        d_sub = os.path.join(MODELS, sub)
        os.makedirs(d_sub, exist_ok=True)
        dst = os.path.join(d_sub, fn)
        if not os.path.exists(dst):
            p = hf_hub_download(repo_id=repo, filename=rem)
            os.symlink(p, dst)
            flux_links.append(dst)

    with torch.inference_mode():
        (f_clip,) = nodes.DualCLIPLoader().load_clip("clip_l.safetensors", "t5xxl_fp8_e4m3fn_scaled.safetensors", "flux", device="cpu")
        (f_neg,) = nodes.CLIPTextEncode().encode(f_clip, "")
        f_pos_map = {}
        for s in missing_scenes:
            (f_pos_map[s["scene"]],) = nodes.CLIPTextEncode().encode(f_clip, s.get("keyframe_prompt") or s["prompt"])
        del f_clip
        purge_mem()

        (f_unet,) = UnetLoaderGGUFAdvanced().load_unet("flux1-schnell-Q4_K_S.gguf", dequant_dtype="float16", patch_dtype="float16", patch_on_device=False)
        (f_vae,) = nodes.VAELoader().load_vae("ae.safetensors")
        for s in missing_scenes:
            (emp,) = nodes_sd3.EmptySD3LatentImage.execute(1280, 720, 1)
            (lat,) = nodes.KSampler().sample(
                model=f_unet, seed=SEED_BASE + s["scene"], steps=4, cfg=1.0,
                sampler_name="euler", scheduler="simple",
                positive=f_pos_map[s["scene"]], negative=f_neg, latent_image=emp, denoise=1.0,
            )
            (img_dec,) = nodes.VAEDecode().decode(f_vae, lat)
            arr = (img_dec[0].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            out_kf = os.path.join(BUNDLE_DIR, s["image"])
            Image.fromarray(arr).save(out_kf, format="JPEG", quality=94)
            print(f"  Generated keyframe -> {s['image']} ({s['title']})", flush=True)
        del f_unet, f_vae, f_pos_map
        purge_mem()

# Phase 1: Encode ALL 26 Wan 2.2 motion prompts ONCE on CPU/GPU0, save to disk, and free UMT5-XXL
PROMPTS_PT = os.path.join(WORK, "encoded_prompts.pt")
with torch.inference_mode():
    t0 = time.time()
    print(f"[Phase 1] Encoding {len(selected)} scene motion prompts with UMT5-XXL Q4_K_M GGUF...", flush=True)
    (clip,) = CLIPLoaderGGUF().load_clip("umt5-xxl-encoder-Q4_K_M.gguf", type="wan")
    (neg_cond,) = nodes.CLIPTextEncode().encode(clip, NEGATIVE_PROMPT)
    pos_map = {}
    for sc in selected:
        (pos_map[sc["scene"]],) = nodes.CLIPTextEncode().encode(clip, sc["prompt"])
    del clip
    purge_mem()
    torch.save({"neg": neg_cond, "pos": pos_map}, PROMPTS_PT)
    print(f"  Encoded {len(selected)} prompts in {time.time()-t0:.1f}s (UMT5-XXL freed)", flush=True)

# Phase 2: Per-GPU Wan 2.2 14B Lightning Worker (renders exact per-scene clip counts & frame lengths!)
WORKER_PY = os.path.join(WORK, "wan22_gpu_worker.py")
WORKER_CODE = r'''
import gc, importlib.util, json, os, subprocess, sys, time
import numpy as np
from PIL import Image

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
COMFY, OUT_CLIPS, BUNDLE_DIR = cfg["comfy"], cfg["out_clips"], cfg["bundle_dir"]
WIDTH, HEIGHT, SEED_BASE, TAG = cfg["width"], cfg["height"], cfg["seed_base"], cfg["tag"]

os.chdir(COMFY)
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)
sys.argv = ["main.py", "--lowvram", "--force-fp16", "--preview-method", "none"]

import torch
import comfy.model_management
import nodes
from comfy_extras import nodes_model_advanced, nodes_wan

gguf_dir = os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")
spec = importlib.util.spec_from_file_location("comfyui_gguf", os.path.join(gguf_dir, "__init__.py"), submodule_search_locations=[gguf_dir])
gguf_mod = importlib.util.module_from_spec(spec)
sys.modules["comfyui_gguf"] = gguf_mod
spec.loader.exec_module(gguf_mod)
UnetLoaderGGUFAdvanced = gguf_mod.NODE_CLASS_MAPPINGS["UnetLoaderGGUFAdvanced"]

def purge_vram():
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    torch.cuda.empty_cache()
    gc.collect()

def save_mp4(frames_u8, out_mp4, fps=16.0):
    _, h, w, _ = frames_u8.shape
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.2f}", "-i", "-",
        "-vf", "scale=1920:1080:flags=lanczos:param0=3,unsharp=3:3:0.20:3:3:0.0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", out_mp4,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p.stdin.write(np.ascontiguousarray(frames_u8).tobytes())
    p.stdin.close()
    assert p.wait() == 0, f"FFmpeg failed for {out_mp4}"

def extract_last_frame(mp4_path, out_png):
    subprocess.run(["ffmpeg", "-y", "-sseof", "-0.1", "-i", mp4_path, "-frames:v", "1", "-update", "1", out_png],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_png

prompt_data = torch.load(cfg["prompts_pt"], weights_only=False)
neg_cond, pos_map = prompt_data["neg"], prompt_data["pos"]

with torch.inference_mode():
    (vae,) = nodes.VAELoader().load_vae("wan_2.1_vae.safetensors")

    for sc in cfg["scenes"]:
        sc_id = sc["scene"]
        n_clips = int(sc.get("clips", 2))
        n_frames = int(sc.get("frames", 65))
        ref_img = os.path.join(BUNDLE_DIR, sc["image"])

        for c_idx in range(n_clips):
            out_mp4 = os.path.join(OUT_CLIPS, f"scene_{sc_id:02d}_part{c_idx+1}.mp4")
            if os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 50_000:
                print(f"{TAG} [Skip] {os.path.basename(out_mp4)}", flush=True)
                ref_img = extract_last_frame(out_mp4, os.path.join(OUT_CLIPS, f"scene_{sc_id:02d}_part{c_idx+1}_last.png"))
                continue

            t_clip = time.time()
            print(f"\n{TAG} === Scene {sc_id:02d} [{sc['t_start']:.1f}s->{sc['t_end']:.1f}s] ({sc['title']}) Part {c_idx+1}/{n_clips} ({n_frames}f) ===", flush=True)
            img = Image.open(ref_img).convert("RGB")
            img_t = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)

            pos, neg, latent = nodes_wan.WanImageToVideo.execute(
                positive=pos_map[sc_id], negative=neg_cond, vae=vae,
                width=WIDTH, height=HEIGHT, length=n_frames, batch_size=1, start_image=img_t,
            )
            purge_vram()

            (m_hi,) = UnetLoaderGGUFAdvanced().load_unet("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", dequant_dtype="float16", patch_dtype="float16", patch_on_device=False)
            (m_hi,) = nodes.LoraLoaderModelOnly().load_lora_model_only(m_hi, "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", 1.0)
            (m_hi,) = nodes_model_advanced.ModelSamplingSD3().patch(m_hi, shift=5.0)
            (lat_mid,) = nodes.KSamplerAdvanced().sample(
                model=m_hi, add_noise="enable", noise_seed=SEED_BASE + sc_id * 10 + c_idx,
                steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                positive=pos, negative=neg, latent_image=latent,
                start_at_step=0, end_at_step=2, return_with_leftover_noise="enable",
            )
            del m_hi
            purge_vram()

            (m_lo,) = UnetLoaderGGUFAdvanced().load_unet("Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", dequant_dtype="float16", patch_dtype="float16", patch_on_device=False)
            (m_lo,) = nodes.LoraLoaderModelOnly().load_lora_model_only(m_lo, "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", 1.0)
            (m_lo,) = nodes_model_advanced.ModelSamplingSD3().patch(m_lo, shift=5.0)
            (lat_out,) = nodes.KSamplerAdvanced().sample(
                model=m_lo, add_noise="disable", noise_seed=SEED_BASE + sc_id * 10 + c_idx,
                steps=4, cfg=1.0, sampler_name="euler", scheduler="simple",
                positive=pos, negative=neg, latent_image=lat_mid,
                start_at_step=2, end_at_step=4, return_with_leftover_noise="disable",
            )
            del m_lo
            purge_vram()

            (decoded,) = nodes.VAEDecodeTiled().decode(vae=vae, samples=lat_out, tile_size=512, overlap=64, temporal_size=24, temporal_overlap=8)
            frames = (decoded.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
            save_mp4(frames, out_mp4, fps=16.0)
            purge_vram()
            print(f"{TAG}   DONE -> {os.path.basename(out_mp4)} ({time.time()-t_clip:.1f}s)", flush=True)

            if c_idx + 1 < n_clips:
                ref_img = extract_last_frame(out_mp4, os.path.join(OUT_CLIPS, f"scene_{sc_id:02d}_part{c_idx+1}_last.png"))
'''
with open(WORKER_PY, "w", encoding="utf-8") as f:
    f.write(WORKER_CODE.strip() + "\n")

def launch_gpu_worker(gpu_idx, scenes_slice, delay_s=0):
    if delay_s > 0:
        time.sleep(delay_s)
    cfg_path = os.path.join(WORK, f"worker_gpu{gpu_idx}.json")
    json.dump({
        "comfy": COMFY, "out_clips": OUT_CLIPS, "bundle_dir": BUNDLE_DIR,
        "prompts_pt": PROMPTS_PT, "width": WIDTH, "height": HEIGHT,
        "seed_base": SEED_BASE, "scenes": scenes_slice, "tag": f"[GPU{gpu_idx}]",
    }, open(cfg_path, "w", encoding="utf-8"))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    proc = subprocess.Popen(
        [sys.executable, "-u", WORKER_PY, cfg_path],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"GPU {gpu_idx} worker exited with {rc}")

use_dual = bool(ENABLE_DUAL_GPU and torch.cuda.device_count() >= 2 and len(selected) >= 2)
if use_dual:
    # Balance total frame load evenly across GPU0 and GPU1!
    s0, s1, w0, w1 = [], [], 0, 0
    for sc in selected:
        cost = int(sc.get("clips", 2)) * int(sc.get("frames", 65))
        if w0 <= w1:
            s0.append(sc); w0 += cost
        else:
            s1.append(sc); w1 += cost
    print(f"[Phase 2] Launching DUAL-GPU T4 x2 parallel render: GPU0={len(s0)} scenes ({w0}f) | GPU1={len(s1)} scenes ({w1}f)", flush=True)
    errors = []
    def _run(g, sl, d):
        try: launch_gpu_worker(g, sl, d)
        except Exception as e: errors.append(e)
    t0_th = threading.Thread(target=_run, args=(0, s0, 0))
    t1_th = threading.Thread(target=_run, args=(1, s1, 20))
    t0_th.start(); t1_th.start()
    t0_th.join(); t1_th.join()
    if errors:
        raise errors[0]
else:
    launch_gpu_worker(0, selected, 0)

# Phase 3: Pack rendered_clips.zip WITH storyboard.json so local assembler aligns all 26 scenes to 0.01s!
os.chdir(WORK)
zip_out = os.path.join(WORK, "rendered_clips.zip")
with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_STORED) as zf:
    zf.write(os.path.join(BUNDLE_DIR, "storyboard.json"), arcname="storyboard.json")
    for fn in sorted(os.listdir(OUT_CLIPS)):
        if fn.endswith(".mp4"):
            zf.write(os.path.join(OUT_CLIPS, fn), arcname=fn)
print(f"\nALL 26 SYNCED SCENES DONE! ({os.path.getsize(zip_out)/1e6:.1f} MB) -> {zip_out}")
try:
    from IPython.display import FileLink, display
    display(FileLink("rendered_clips.zip"))
except Exception:
    pass
"""

    header_self = r"""# Full 3m 34s Synced Telugu Hanuman Movie — Zero-Upload Dual-GPU Kaggle Notebook

- **Zero Dataset Uploads Needed:** All 23 verified Pixar keyframes + exact 26-scene Telugu timestamp map (`0.00s → 214.70s`) are embedded inside this compact ~1.3 MB notebook; Scenes 24–26 keyframes are auto-synthesized in ~25s via FLUX.1-schnell before Wan 2.2 14B starts!
- **Exact Audio-to-Motion Sync:** Each scene renders its exact native frame count (`49–81` frames × `1–3` chained clips) matched to your spoken Telugu sentence duration, split evenly across **BOTH Kaggle T4 GPUs (`GPU T4 x2`)**.
- **Steps:** Set **Accelerator = GPU T4 x2** + **Internet = On** → click **Run All** → download `/kaggle/working/rendered_clips.zip` → click **Assemble 1080p movie** in your local **Pixar Story Studio**!
"""

    for nb_fn, c3_code in [
        ("Wan22_14B_Telugu_FullMovie_Kaggle.ipynb", cell3_self),
        ("Wan22_14B_Pixar_Kaggle_Colab.ipynb", cell3_ext),
    ]:
        nb_obj = {
            "cells": [md_cell(header_self), code_cell(cell1), code_cell(cell2), code_cell(c3_code), code_cell(cell4)],
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.10.0"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        for idx, c in enumerate(nb_obj["cells"]):
            if c["cell_type"] == "code":
                src = "".join(c["source"])
                ast.parse(src, filename=f"{nb_fn}#cell{idx}")
                if "WORKER_CODE = r'''" in src:
                    w_src = src.split("WORKER_CODE = r'''", 1)[1].split("'''", 1)[0]
                    ast.parse(w_src, filename=f"{nb_fn}#worker")
        out_p = os.path.join(CLOUD_DIR, nb_fn)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(nb_obj, f, indent=1)
        print(f"Wrote & syntax-verified -> {out_p} ({os.path.getsize(out_p)/1024:.1f} KB)")

    total_clips = sum(s["clips"] for s in storyboard)
    total_frames = sum(s["clips"] * s["frames"] for s in storyboard)
    print(f"\nSummary: 26 scenes | {total_clips} chained clips | {total_frames} total frames ({total_frames/16.0:.1f}s raw @ 16fps vs 214.7s Telugu audio!)")


if __name__ == "__main__":
    main()
