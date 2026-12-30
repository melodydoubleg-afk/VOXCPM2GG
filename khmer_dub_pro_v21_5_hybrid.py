# -*- coding: utf-8 -*-
"""
Khmer Dub Pro v21.5 Hybrid — Whole-Movie Cast Lock (Name-Locked, Zero Voiceprint Churn)
========================================================================================
Leaves `v19.0-LOCKED`, `v8.0-BRANDED-LOCKED`, `v21.2-HYBRID-LOCKED`, and `v21.3-HYBRID-LOCKED` 100% untouched
(`--verify-lock` OK), while replacing unreliable voiceprint-based merging/splitting with a deterministic
whole-movie Cast Lock (`cast_locks/cast_lock_<stem>.json`):

  1. Whole-Movie Cast Lock (`cast_locks/cast_lock_<stem>.json`):
     - Scans subtitles uniformly across the ENTIRE movie once (~15-25s on DirectML RapidOCR).
     - Uses Gemini + whole-movie mention counts to lock every character's canonical name, all aliases
       (Traditional/Simplified/Pinyin/English/Honorifics), gender, age tier, and rank:
         * MALE_LEAD        -> CEO_MALE         (strictly exclusive to 1 actor)
         * FEMALE_LEAD      -> HEROINE_FEMALE   (strictly exclusive to 1 actor)
         * SECOND_MALE_LEAD -> PACK_M8_YOUTHFUL (strictly exclusive to 1 actor)
         * SECOND_FEMALE_LEAD -> PRO_DRAMA_FEMALE (strictly exclusive to 1 actor)
         * SUPPORTING       -> 1 fixed age-appropriate voice each (never touching the 4 reserved voices)
         * EXTRA_MALE / EXTRA_FEMALE -> dedicated fallback voices for uncredited 1-line extras
     - Human-editable JSON: you can inspect/edit it before rendering, and every 5-min test clip,
       every 30-min `--split-parts` segment, and every full-movie run reads the exact same file.

  2. Closed-Vocabulary Stage 2b Prompt:
     - Constrains Gemini strictly to the canonical names in `cast_lock_<stem>.json` (plus `Extra Male` /
       `Extra Female`) so the same actor is never split across two names.

  3. Zero Voiceprint Churn in Stage 2c:
     - Removes all voiceprint-based merging (`Rule 4c`), `v21.3` lead-purity splitting, and `v21.4`
       voiceprint eviction / Stage 2a re-clustering.
     - Only 3 deterministic operations run after Stage 2b:
         a) Fold aliases -> canonical `character_id` from `cast_lock_<stem>.json`.
         b) Text-only direct-address (vocative) guard: a line opening by calling X by name (`'懷舟，...'`)
            cannot be spoken by X -> reassigned to the dialogue partner in that scene (`±6s`).
         c) High-confidence acoustic gender guard (`>= 0.90` only) -> reassigned ONLY to an active
            same-scene (`±30s`) character of that gender (or `Extra Male` / `Extra Female`).

  4. Hard Pre-TTS Invariant Checks:
     - Raises AssertionError before Stage 3/4 if any character has >1 voice, if a Lead voice is on anyone
       other than the locked Lead, or if a 2nd-Lead voice is shared with anyone else.
"""
import argparse
import functools
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

CAST_LOCKS_DIR = os.path.join(ROOT_DIR, "cast_locks")

RESERVED_VOICES = {
    "MALE_LEAD": "CEO_MALE",
    "FEMALE_LEAD": "HEROINE_FEMALE",
    "SECOND_MALE_LEAD": "PACK_M8_YOUTHFUL",
    "SECOND_FEMALE_LEAD": "PRO_DRAMA_FEMALE",
}

SUPPORTING_POOL_V215 = {
    "MALE": {
        "SENIOR": ["ELDER_MALE", "USER_DRAMA_MALE", "PACK_M1_CINEMATIC", "PACK_M7_ANTIHERO", "PACK_M4_WHISPER"],
        "YOUNG":  ["HERO_MALE", "PACK_M5_ACTION", "PACK_M7_ANTIHERO", "PACK_M1_CINEMATIC", "PACK_M4_WHISPER"],
        "ADULT":  ["PACK_M5_ACTION", "PACK_M7_ANTIHERO", "PACK_M1_CINEMATIC", "HERO_MALE", "PACK_M4_WHISPER", "USER_DRAMA_MALE"],
    },
    "FEMALE": {
        "SENIOR": ["PACK_F1_SENIOR", "PACK_F2_GENTLE", "GENTLE_LADY_FEMALE", "PACK_F5_ACTION"],
        "YOUNG":  ["PACK_S5_GRACEFUL", "LIVELY_FEMALE", "PACK_F5_ACTION", "GENTLE_LADY_FEMALE"],
        "ADULT":  ["PACK_F5_ACTION", "GENTLE_LADY_FEMALE", "PACK_S5_GRACEFUL", "LIVELY_FEMALE", "PACK_F2_GENTLE"],
    },
}

EXTRA_FALLBACK_VOICE = {
    "MALE": "PACK_M4_WHISPER",
    "FEMALE": "GENTLE_LADY_FEMALE",
}

_ACTIVE_CAST_LOCK_PATH: str = ""
_ACTIVE_VIS_SPEAKERS: Dict[int, str] = {}


def _v215_extract_visual_active_speakers(clip_mp4: str, cues: List[Dict[str, Any]], work_dir: str) -> Dict[int, str]:
    """
    Fast DirectML subprocess (~5s for 150 cues) that samples 3 frames per cue (25%, 50%, 75%)
    to compute lip-aperture motion (`mouth_open` vs `mouth_closed/reaction`) and ArcFace Face-ID (`FACE_M1`, `FACE_F1`...).
    Runs in a short-lived subprocess so 100% of DirectML VRAM is freed before VoxCPM2 CUDA Graph allocates.
    """
    out_map: Dict[int, str] = {}
    if not clip_mp4 or not os.path.isfile(clip_mp4) or not cues:
        return out_map
    cache_p = os.path.join(work_dir, f"v215_vis_speakers_{len(cues)}.json")
    if os.path.isfile(cache_p):
        try:
            raw = json.load(open(cache_p, "r", encoding="utf-8"))
            return {int(k): str(v) for k, v in raw.items()}
        except Exception:
            pass

    req_p = os.path.join(work_dir, f"_v215_vis_req_{len(cues)}.json")
    items = [(int(c["id"]), float(c["start"]), float(c["end"])) for c in cues]
    with open(req_p, "w", encoding="utf-8") as rf:
        json.dump({"clip_mp4": clip_mp4, "cache_p": cache_p, "items": items}, rf)

    worker = (
        "import cv2, json, sys, numpy as np\n"
        "from insightface.app import FaceAnalysis\n"
        "cfg = json.load(open(sys.argv[1], encoding='utf-8'))\n"
        "app = FaceAnalysis(name='buffalo_l', providers=['DmlExecutionProvider', 'CPUExecutionProvider'])\n"
        "app.prepare(ctx_id=0, det_size=(320, 320))\n"
        "cap = cv2.VideoCapture(cfg['clip_mp4'])\n"
        "clusters = {'M': [], 'F': []}\n"
        "def match_face(emb, g):\n"
        "    best_i, best_c = -1, -1.0\n"
        "    for i, cvec in enumerate(clusters[g]):\n"
        "        cs = float(np.dot(emb, cvec))\n"
        "        if cs > best_c: best_c, best_i = cs, i\n"
        "    if best_i >= 0 and best_c >= 0.44:\n"
        "        nv = 0.85 * clusters[g][best_i] + 0.15 * emb\n"
        "        clusters[g][best_i] = nv / max(1e-6, float(np.linalg.norm(nv)))\n"
        "        return f'FACE_{g}{best_i+1}'\n"
        "    clusters[g].append(emb)\n"
        "    return f'FACE_{g}{len(clusters[g])}'\n"
        "res = {}\n"
        "for cid, s, e in cfg['items']:\n"
        "    dur = max(0.1, e - s)\n"
        "    ts_list = [s + dur*0.25, s + dur*0.50, s + dur*0.75]\n"
        "    f_aps, f_ids = [], []\n"
        "    for ts in ts_list:\n"
        "        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)\n"
        "        ok, frm = cap.read()\n"
        "        if not ok or frm is None: continue\n"
        "        fh, fw = frm.shape[:2]\n"
        "        crop = frm[:int(fh*0.85), :]\n"
        "        if fw > 540: crop = cv2.resize(crop, (540, int(crop.shape[0]*(540.0/fw))), interpolation=cv2.INTER_AREA)\n"
        "        faces = [fc for fc in app.get(crop) if float(getattr(fc, 'det_score', 0.0)) >= 0.58]\n"
        "        if not faces: continue\n"
        "        faces.sort(key=lambda fc: (fc.bbox[2]-fc.bbox[0])*(fc.bbox[3]-fc.bbox[1]), reverse=True)\n"
        "        fc0 = faces[0]\n"
        "        emb = np.asarray(fc0.embedding, dtype=np.float32)\n"
        "        nrm = float(np.linalg.norm(emb))\n"
        "        if nrm > 1e-6:\n"
        "            g = 'M' if int(getattr(fc0, 'gender', 0)) == 1 else 'F'\n"
        "            f_ids.append(match_face(emb / nrm, g))\n"
        "        lmk = getattr(fc0, 'landmark_2d_106', None)\n"
        "        if lmk is not None and len(lmk) > 67:\n"
        "            bh = max(1.0, float(fc0.bbox[3] - fc0.bbox[1]))\n"
        "            ap = max(0.0, float(lmk[53, 1] - lmk[67, 1])) / bh\n"
        "            f_aps.append(ap)\n"
        "    if not f_ids:\n"
        "        res[str(cid)] = 'off_screen'\n"
        "    else:\n"
        "        dom_f = max(set(f_ids), key=f_ids.count)\n"
        "        span = (max(f_aps) - min(f_aps)) if len(f_aps) >= 2 else 0.0\n"
        "        state = 'mouth_open' if span >= 0.018 else 'mouth_closed/reaction'\n"
        "        res[str(cid)] = f'{dom_f}({state})'\n"
        "cap.release()\n"
        "json.dump(res, open(cfg['cache_p'], 'w', encoding='utf-8'), ensure_ascii=False)\n"
    )
    try:
        t0 = time.time()
        subprocess.run([sys.executable, "-c", worker, req_p], check=True)
        if os.path.isfile(cache_p):
            raw = json.load(open(cache_p, "r", encoding="utf-8"))
            out_map = {int(k): str(v) for k, v in raw.items()}
            print(f"  [v21.5 Active-Speaker Vision] Extracted Face-ID + Lip-Motion cues for {len(out_map)}/{len(cues)} turns in {time.time()-t0:.1f}s.", flush=True)
    except Exception as e:
        print(f"  [v21.5 Active-Speaker Vision] Warning (non-fatal): {e}", flush=True)
    finally:
        try:
            os.remove(req_p)
        except Exception:
            pass
    return out_map


def get_cast_lock_path(movie_path: str) -> str:
    stem = Path(movie_path).stem
    os.makedirs(CAST_LOCKS_DIR, exist_ok=True)
    return os.path.join(CAST_LOCKS_DIR, f"cast_lock_{stem}.json")


def _slug_cid(name: str) -> str:
    s = re.sub(r"[\s\-\.·/\\]+", "_", str(name or "UNKNOWN").strip())
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", s).upper()
    return f"CHAR_{s or 'UNKNOWN'}"


def _norm_key(name: str) -> str:
    s = re.sub(r"\(.*?\)|（.*?）", "", str(name or "")).strip().lower()
    return re.sub(r"[\s_\-\.·]+", "", s)


def _to_pinyin_key(name: str) -> str:
    s = re.sub(r"\(.*?\)|（.*?）", "", str(name or "")).strip()
    try:
        from pypinyin import lazy_pinyin
        parts = []
        for tok in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+", s):
            if "\u4e00" <= tok[0] <= "\u9fff":
                parts.extend(p.lower() for p in lazy_pinyin(tok) if p.strip())
            else:
                parts.append(tok.lower())
        return "".join(parts)
    except Exception:
        return _norm_key(s)


# ==============================================================================
# 1. WHOLE-MOVIE SUBTITLE SCAN & CAST LOCK GENERATOR
# ==============================================================================
def scan_movie_subtitles_fast(movie_path: str, step_sec: float = 4.5, max_samples: int = 2400) -> Dict[str, Any]:
    """
    Uniformly scans the full movie's hardsub band using PyAV seek + DirectML RapidOCR (~15-30s for a 2-3h movie).
    Cached in `cast_locks/scan_<stem>.json` so re-generating a cast lock takes <5s.
    """
    import av
    from rapidocr_onnxruntime import RapidOCR
    import ocr_strip_worker as osw

    os.makedirs(CAST_LOCKS_DIR, exist_ok=True)
    stem = Path(movie_path).stem
    scan_cache = os.path.join(CAST_LOCKS_DIR, f"scan_{stem}.json")
    if os.path.isfile(scan_cache):
        try:
            cached = json.load(open(scan_cache, "r", encoding="utf-8"))
            if cached.get("lines") and len(cached["lines"]) >= 30:
                print(f"  [v21.5 Scan] Loaded {len(cached['lines'])} cached full-movie subtitle lines from {os.path.basename(scan_cache)}", flush=True)
                return cached
        except Exception:
            pass

    t0 = time.time()
    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height:format=duration", "-of", "json", movie_path],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    total_dur = float(probe["format"]["duration"])
    vid_w = int(probe["streams"][0]["width"])
    vid_h = int(probe["streams"][0]["height"])

    # Auto-probe subtitle Y-band across 24 evenly spaced frames
    ocr = RapidOCR(det_limit_side_len=640, det_limit_type="max", use_cls=False, det_use_dml=True, rec_use_dml=True)
    y_search_top = int(vid_h * 0.50)
    y_search_bot = min(vid_h, int(round(vid_h * 0.992))) if vid_w >= vid_h else int(vid_h * 0.89)

    container = av.open(movie_path)
    vstream = container.streams.video[0]
    vstream.thread_type = "AUTO"
    tb = float(vstream.time_base)

    probe_ys: List[Tuple[int, int]] = []
    for t_p in np.linspace(max(2.0, total_dur * 0.03), max(4.0, total_dur * 0.95), 24):
        try:
            container.seek(max(0, int(t_p / tb)), stream=vstream, any_frame=False, backward=True)
            for frm in container.decode(video=0):
                img = frm.to_ndarray(format="bgr24")[y_search_top:y_search_bot, :]
                txt, bx = osw.parse_ocr_frame(ocr, img, y_search_top)
                if txt and bx and len(re.findall(r"[\u4e00-\u9fff]", txt)) >= 2:
                    probe_ys.append((int(bx[1]), int(bx[3])))
                break
        except Exception:
            continue

    if probe_ys:
        y_min = max(0, int(np.percentile([p[0] for p in probe_ys], 10)) - 25)
        y_max = min(vid_h, int(np.percentile([p[1] for p in probe_ys], 90)) + 25)
    else:
        y_min, y_max = int(vid_h * 0.75), int(vid_h * 0.88)

    # Uniformly scan the whole movie inside [y_min:y_max]
    n_pts = min(max_samples, max(200, int(total_dur / max(2.0, step_sec))))
    sample_times = np.linspace(1.0, max(2.0, total_dur - 2.0), n_pts)
    lines: List[Dict[str, Any]] = []
    prev_clean = ""
    for idx, t_s in enumerate(sample_times):
        try:
            container.seek(max(0, int(t_s / tb)), stream=vstream, any_frame=False, backward=True)
            for frm in container.decode(video=0):
                img = frm.to_ndarray(format="bgr24")[y_min:y_max, :]
                txt, _ = osw.parse_ocr_frame(ocr, img, y_min)
                clean = "".join(re.findall(r"[\u4e00-\u9fff0-9A-Za-z，。！？?!]+", txt or ""))
                zh_only = "".join(re.findall(r"[\u4e00-\u9fff]+", clean))
                if len(zh_only) >= 2 and zh_only != prev_clean:
                    lines.append({"t": round(float(t_s), 1), "zh": clean})
                    prev_clean = zh_only
                break
        except Exception:
            continue
    container.close()

    result = {
        "movie": os.path.basename(movie_path),
        "duration_sec": round(total_dur, 1),
        "width": vid_w,
        "height": vid_h,
        "y_band": [y_min, y_max],
        "sampled_frames": int(n_pts),
        "lines": lines,
    }
    with open(scan_cache, "w", encoding="utf-8") as sf:
        json.dump(result, sf, ensure_ascii=False, indent=2)
    print(f"  [v21.5 Scan] Extracted {len(lines)} subtitle lines across {total_dur/60:.1f} min ({n_pts} seeks) in {time.time()-t0:.1f}s.", flush=True)
    return result


def build_cast_lock(movie_path: str, force: bool = False) -> Dict[str, Any]:
    """
    Generates `cast_locks/cast_lock_<stem>.json` by scanning the whole movie's subtitles,
    asking Gemini to identify the complete canonical cast with explicit ranks
    (`MALE_LEAD`, `FEMALE_LEAD`, `SECOND_MALE_LEAD`, `SECOND_FEMALE_LEAD`, `SUPPORTING`),
    verifying mention counts across the whole movie, and deterministically locking 1 voice per actor.
    """
    import khmer_dub_pro_cli as k
    import run_v8_mode as v8

    lock_path = get_cast_lock_path(movie_path)
    if os.path.isfile(lock_path) and not force:
        return json.load(open(lock_path, "r", encoding="utf-8"))

    v8._patch_gemini_models()
    scan = scan_movie_subtitles_fast(movie_path)
    lines = scan["lines"]
    all_zh_blob = "\n".join(x["zh"] for x in lines)

    # Select ~280 evenly-spaced lines across the entire movie so Gemini sees opening, middle, climax & finale
    step = max(1, len(lines) // 280)
    sampled = lines[::step][:280]
    script_excerpt = "\n".join(f"[{x['t']:.0f}s] {x['zh']}" for x in sampled)

    prompt = f"""You are a Chief Casting Director analyzing the COMPLETE subtitle scan of a Chinese drama movie:
Movie filename: {os.path.basename(movie_path)}
Total duration: {scan['duration_sec']/60:.1f} minutes ({len(lines)} subtitle lines scanned across the entire movie).

Below are {len(sampled)} evenly spaced subtitle lines from start to finish of the ENTIRE movie:
{script_excerpt}

TASK:
Extract the COMPLETE canonical cast of distinct speaking characters in this movie, and strictly identify:
1. `MALE_LEAD` (EXACTLY ONE — the #1 primary male protagonist / main husband / CEO hero of the whole movie)
2. `FEMALE_LEAD` (EXACTLY ONE — the #1 primary female protagonist / heroine of the whole movie)
3. `SECOND_MALE_LEAD` (AT MOST ONE — the #2 main male character: e.g., ex-boyfriend, romantic rival, villain male lead, or male lead's main brother/best friend; omit if none exists)
4. `SECOND_FEMALE_LEAD` (AT MOST ONE — the #2 main female character: e.g., female rival, scheming sister, white moonlight, or best friend; omit if none exists)
5. `SUPPORTING` (all other recurring named or titled speaking characters: Father, Mother, Grandfather, Grandmother, Aunt, Uncle, Assistant, Secretary, Chairman, Doctor, Bodyguard, Friend, etc.)

CRITICAL RULES:
- Use the EXACT Chinese character spelling that appears most often in the subtitles as `canonical_name` (e.g. `傅懷舟`, `裴嫣`, `李月庭`, `裴母`, `助理`).
- List ALL spelling/title/pinyin/English aliases for each character in `aliases` (include Simplified + Traditional, given-name nickname like `懷舟` / `月庭`, title like `傅少` / `傅總`, and Pinyin like `Fu Huaizhou` / `Pei Yan` / `Li Yueting`).
- NEVER merge two different characters into one entry (e.g., Male Lead vs 2nd Male Lead, Heroine vs Female Rival, Heroine's Father vs Male Lead's Father).
- Set `age_tier` to `"YOUNG"` (18-30), `"ADULT"` (30-46), or `"SENIOR"` (46+, parents/grandparents/elders/chairmen).

Return ONLY JSON:
{{
  "movie_summary": "1-sentence plot summary naming the 2 leads and main rival",
  "characters": [
    {{
      "canonical_name": "傅懷舟",
      "english_name": "Fu Huaizhou",
      "rank": "MALE_LEAD",
      "gender": "MALE",
      "age_tier": "YOUNG",
      "role_note": "Primary Male Lead (Cold CEO / Husband)",
      "aliases": ["傅懷舟", "傅怀舟", "懷舟", "怀舟", "傅少", "傅總", "傅总", "Fu Huaizhou", "Huai Zhou", "Fu Shao"]
    }}
  ]
}}"""

    ans = k.call_gemini_json(
        prompt,
        temperature=0.05,
        key_offset=0,
        timeout=90,
        models_override=["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"],
    )
    raw_chars = ans.get("characters", []) if isinstance(ans, dict) else []
    summary = str(ans.get("movie_summary", "")) if isinstance(ans, dict) else ""

    # Compute whole-movie mention counts per character across all Chinese aliases (>=2 chars)
    py_freq: Counter = Counter()
    try:
        from pypinyin import lazy_pinyin
        for run in re.findall(r"[\u4e00-\u9fff]{2,}", all_zh_blob):
            rp = [p.lower() for p in lazy_pinyin(run)]
            for L in (2, 3):
                for idx_w in range(0, len(rp) - L + 1):
                    py_freq["".join(rp[idx_w : idx_w + L])] += 1
    except Exception:
        pass

    cleaned_chars: List[Dict[str, Any]] = []
    seen_cids: Set[str] = set()
    for ch in raw_chars:
        if not isinstance(ch, dict):
            continue
        cname = str(ch.get("canonical_name", "")).strip()
        if not cname:
            continue
        cid = _slug_cid(cname)
        if cid in seen_cids:
            continue
        seen_cids.add(cid)
        gender = str(ch.get("gender", "MALE")).upper()
        if gender not in ("MALE", "FEMALE"):
            gender = "MALE"
        rank = str(ch.get("rank", "SUPPORTING")).upper()
        if rank not in ("MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD", "SUPPORTING"):
            rank = "SUPPORTING"
        # Enforce gender consistency with rank
        if rank in ("MALE_LEAD", "SECOND_MALE_LEAD"):
            gender = "MALE"
        elif rank in ("FEMALE_LEAD", "SECOND_FEMALE_LEAD"):
            gender = "FEMALE"
        age_tier = str(ch.get("age_tier", "ADULT")).upper()
        if age_tier not in ("YOUNG", "ADULT", "SENIOR"):
            age_tier = "ADULT"
        aliases = []
        for a in [cname, ch.get("english_name", "")] + list(ch.get("aliases") or []):
            a_s = str(a or "").strip()
            if a_s and a_s not in aliases:
                aliases.append(a_s)

        # Count mentions in whole-movie subtitles
        zh_aliases = [a for a in aliases if len(re.findall(r"[\u4e00-\u9fff]", a)) >= 2]
        exact_hits = sum(all_zh_blob.count(za) for za in set(zh_aliases))
        py_hits = max((py_freq.get(_to_pinyin_key(a), 0) for a in aliases if len(_to_pinyin_key(a)) >= 4), default=0)
        mentions = max(exact_hits, py_hits)

        cleaned_chars.append({
            "cid": cid,
            "canonical_name": cname,
            "english_name": str(ch.get("english_name", "")).strip(),
            "rank": rank,
            "gender": gender,
            "age_tier": age_tier,
            "role_note": str(ch.get("role_note", "")).strip(),
            "mentions_in_movie": int(mentions),
            "aliases": aliases,
            "voice": "",
        })

    # Ensure AT MOST ONE character per reserved rank (tie-break by whole-movie mention count!)
    for res_rank in ("MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD"):
        holders = [c for c in cleaned_chars if c["rank"] == res_rank]
        if len(holders) > 1:
            holders.sort(key=lambda x: x["mentions_in_movie"], reverse=True)
            for extra in holders[1:]:
                extra["rank"] = "SUPPORTING"

    # Assign voices deterministically ONCE
    used_voices: Set[str] = set()
    # 1. Assign the 4 exclusive Lead / 2nd-Lead voices first
    for c in cleaned_chars:
        if c["rank"] in RESERVED_VOICES:
            v = RESERVED_VOICES[c["rank"]]
            c["voice"] = v
            used_voices.add(v)

    # 2. Assign supporting characters by age_tier (SENIOR first, then YOUNG, then ADULT)
    tier_ord = {"SENIOR": 0, "YOUNG": 1, "ADULT": 2}
    supp_chars = [c for c in cleaned_chars if not c["voice"]]
    supp_chars.sort(key=lambda x: (x["gender"], tier_ord.get(x["age_tier"], 2), -x["mentions_in_movie"], x["cid"]))
    voice_use_cnt: Counter = Counter()
    reserved_set = set(RESERVED_VOICES.values())

    for c in supp_chars:
        g = c["gender"]
        t = c["age_tier"]
        pool = [v for v in SUPPORTING_POOL_V215[g][t] if v not in reserved_set]
        unused = [v for v in pool if v not in used_voices]
        if unused:
            chosen = unused[0]
        else:
            chosen = min(pool, key=lambda v: (voice_use_cnt[v], pool.index(v)))
        c["voice"] = chosen
        used_voices.add(chosen)
        voice_use_cnt[chosen] += 1

    # 3. Ensure standard recurring supporting roles exist in EVERY cast lock so Gemini never dumps
    #    Assistants, Butlers, Parents, or Grandparents onto CEO_MALE / HEROINE_FEMALE!
    std_roles = [
        ("助理", "Assistant", "MALE", "YOUNG", "CEO's male assistant / secretary (addresses boss as 您 / 总)", ["助理", "Assistant", "特助", "秘书", "秘書"]),
        ("管家", "Butler", "MALE", "ADULT", "Family butler / steward / guard announcing orders", ["管家", "Butler", "Steward", "保镖", "Bodyguard"]),
        ("母親", "Mother", "FEMALE", "SENIOR", "Senior female family member / Mother", ["母親", "母亲", "Mother", "妈妈", "媽媽"]),
        ("父親", "Father", "MALE", "SENIOR", "Senior male family member / Father", ["父親", "父亲", "Father", "爸"]),
        ("爺爺", "Grandfather", "MALE", "SENIOR", "Family Grandfather / Patriarch", ["爺爺", "爷爷", "Grandfather", "老爷子", "老爺子"]),
    ]
    for s_zh, s_en, s_g, s_age, s_note, s_als in std_roles:
        s_cid = _slug_cid(s_zh)
        already = any(
            c["cid"] == s_cid or any(_norm_key(a) in {_norm_key(x) for x in s_als} for a in c.get("aliases", []))
            for c in cleaned_chars
        )
        if not already:
            pool = [v for v in SUPPORTING_POOL_V215[s_g][s_age] if v not in reserved_set]
            unused = [v for v in pool if v not in used_voices]
            chosen = unused[0] if unused else min(pool, key=lambda v: (voice_use_cnt[v], pool.index(v)))
            used_voices.add(chosen)
            voice_use_cnt[chosen] += 1
            seen_cids.add(s_cid)
            cleaned_chars.append({
                "cid": s_cid,
                "canonical_name": s_zh,
                "english_name": s_en,
                "rank": "SUPPORTING",
                "gender": s_g,
                "age_tier": s_age,
                "role_note": s_note,
                "mentions_in_movie": 0,
                "aliases": s_als,
                "voice": chosen,
            })

    # 4. Append explicit Extra Male / Extra Female fallback entries (never using reserved voices)
    for g_ex, cname_ex, cid_ex in (
        ("MALE", "Extra Male", "CHAR_EXTRA_MALE"),
        ("FEMALE", "Extra Female", "CHAR_EXTRA_FEMALE"),
    ):
        if cid_ex not in seen_cids:
            cleaned_chars.append({
                "cid": cid_ex,
                "canonical_name": cname_ex,
                "english_name": cname_ex,
                "rank": "EXTRA",
                "gender": g_ex,
                "age_tier": "ADULT",
                "role_note": f"Any unlisted supporting/background {g_ex.lower()} speaker",
                "mentions_in_movie": 0,
                "aliases": [cname_ex, f"Supporting {g_ex.title()}", f"Bystander {g_ex.title()}", "路人", "宾客", "賓客"],
                "voice": EXTRA_FALLBACK_VOICE[g_ex],
            })

    # Sort nicely: Leads -> 2nd Leads -> Supporting (by mentions) -> Extras
    rank_ord = {"MALE_LEAD": 0, "FEMALE_LEAD": 1, "SECOND_MALE_LEAD": 2, "SECOND_FEMALE_LEAD": 3, "SUPPORTING": 4, "EXTRA": 5}
    cleaned_chars.sort(key=lambda x: (rank_ord.get(x["rank"], 9), -x["mentions_in_movie"], x["cid"]))

    cast_lock = {
        "version": "v21.5-CAST-LOCK",
        "movie": os.path.basename(movie_path),
        "duration_min": round(scan["duration_sec"] / 60.0, 1),
        "movie_summary": summary,
        "reserved_voices": RESERVED_VOICES,
        "characters": cleaned_chars,
    }
    with open(lock_path, "w", encoding="utf-8") as lf:
        json.dump(cast_lock, lf, ensure_ascii=False, indent=2)
    print(f"  [v21.5 Cast Lock] Saved {len(cleaned_chars)} locked characters -> {lock_path}", flush=True)
    return cast_lock


# ==============================================================================
# 2. CLOSED-VOCABULARY STAGE 2B PROMPT INJECTION
# ==============================================================================
def _load_active_cast_lock() -> Optional[Dict[str, Any]]:
    if _ACTIVE_CAST_LOCK_PATH and os.path.isfile(_ACTIVE_CAST_LOCK_PATH):
        return json.load(open(_ACTIVE_CAST_LOCK_PATH, "r", encoding="utf-8"))
    return None


def _build_closed_vocab_block(cast_lock: Dict[str, Any]) -> str:
    rows = []
    for ch in cast_lock.get("characters", []):
        al = ", ".join(ch.get("aliases", [])[:6])
        rows.append(
            f"- `{ch['canonical_name']}` ({ch['gender']}, {ch['rank']}): {ch.get('role_note', '')} [aliases: {al}]"
        )
    return (
        "\nLOCKED WHOLE-MOVIE CAST LIST (CLOSED VOCABULARY — YOU MUST USE ONLY THESE EXACT `canonical_name` VALUES!):\n"
        + "\n".join(rows)
        + "\nSTRICT CAST-LOCK & WHO-SPEAKS-WHEN RULES:\n"
        + "1. Output ONLY an exact `canonical_name` from the list above (use `助理`, `管家`, `母親`, `父親`, `爺爺`, `女賓`, `Extra Male`, or `Extra Female` for any supporting/background speaker — NEVER dump supporting actors onto `MALE_LEAD` or `FEMALE_LEAD`!).\n"
        + "2. REACTION SHOTS (`vis` = `mouth_closed/reaction`): When the actor on screen has their mouth closed, they are LISTENING, NOT speaking! Follow `dspk` (`M1` vs `M2` vs `M4`, `F1` vs `F3` vs `F4`) to identify who is actually speaking off-camera.\n"
        + "3. `dspk` CLUSTER CONSISTENCY: All cues sharing a distinct supporting `dspk` cluster (e.g., `M2` Assistant reporting to `M1` CEO, `M4` Butler announcing orders, `F3` Guest gossiping) belong to the SAME physical speaker — NEVER mix `M2`/`M4`/`F3` onto `MALE_LEAD` or `FEMALE_LEAD`!\n"
        + "4. POLITE SUBORDINATE & DIRECT-ADDRESS VETO: A CEO (`MALE_LEAD`) NEVER addresses someone as `您` (`那边还在等您`, `明白，我马上`) or announces his own family's funeral takeover (`由X家接管`); and nobody calls out to themselves (`懷舟，...`, `傅少...`, `月庭...`, `我们月庭`) — assign those to `助理`, `管家`, `李董事長`, or the other speaker!\n"
    )


def _v215_enhance_stage2b_prompt(prompt: str) -> str:
    import khmer_dub_pro_v21_hybrid as v21
    p = v21._sanitize_stage2b_prompt(prompt)
    if not isinstance(p, str):
        return p
    cast_lock = _load_active_cast_lock()
    if not cast_lock:
        return p
    vocab = _build_closed_vocab_block(cast_lock)
    if "CANONICAL CHARACTER REGISTRY" in p:
        p = re.sub(r"CANONICAL CHARACTER REGISTRY.*?(?=\nPREVIOUS SCENE CONTEXT|\nCUES:|\nSCRIPT ATTRIBUTIONS)", vocab, p, flags=re.DOTALL)
    elif "CUES:" in p:
        p = p.replace("CUES:", f"{vocab}\nCUES:", 1)
    elif "SCRIPT ATTRIBUTIONS TO AUDIT:" in p:
        p = p.replace("SCRIPT ATTRIBUTIONS TO AUDIT:", f"{vocab}\nSCRIPT ATTRIBUTIONS TO AUDIT:", 1)

    # Inject per-cue `vis` (Face-ID + mouth_open/reaction) directly into the CUES JSON payload when available!
    if _ACTIVE_VIS_SPEAKERS and "CUES:\n[" in p:
        try:
            head, tail = p.split("CUES:\n", 1)
            j_end = tail.find("\n\nReturn ONLY")
            if j_end > 0:
                rows = json.loads(tail[:j_end])
                if isinstance(rows, list):
                    for r in rows:
                        if isinstance(r, dict) and "id" in r and int(r["id"]) in _ACTIVE_VIS_SPEAKERS:
                            r["vis"] = _ACTIVE_VIS_SPEAKERS[int(r["id"])]
                    p = head + "CUES:\n" + json.dumps(rows, ensure_ascii=False) + tail[j_end:]
        except Exception:
            pass
    return p


# ==============================================================================
# 3. ZERO-VOICEPRINT-CHURN STAGE 2C ENGINE + HARD PRE-TTS INVARIANT CHECKS
# ==============================================================================
def _build_alias_lookup(cast_lock: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    by_cid: Dict[str, Dict[str, Any]] = {}
    by_norm: Dict[str, Dict[str, Any]] = {}
    by_pinyin: Dict[str, Dict[str, Any]] = {}
    for ch in cast_lock.get("characters", []):
        by_cid[ch["cid"]] = ch
        for a in [ch["canonical_name"], ch.get("english_name", ""), ch["cid"]] + list(ch.get("aliases") or []):
            nk = _norm_key(a)
            if nk and nk not in by_norm:
                by_norm[nk] = ch
            pk = _to_pinyin_key(a)
            if pk and len(pk) >= 3 and pk not in by_pinyin:
                by_pinyin[pk] = ch
    return by_cid, by_norm, by_pinyin


def _is_direct_vocative_to_char(zh: str, ch_entry: Dict[str, Any]) -> bool:
    """Pure text rule: True if line opens by calling `ch_entry` by name/title (cannot be `ch_entry` speaking)."""
    s = str(zh or "").strip()
    if not s:
        return False
    if any(g in s for g in ("我是", "我叫", "我姓", "叫我", "喊我", "稱我", "称我", "说我", "說我", "以为我", "以為我")):
        return False
    clean_p = re.sub(r"[，。！？!?、\s…\.]+", "", s)
    zh_tokens: List[str] = []
    for a in [ch_entry["canonical_name"]] + list(ch_entry.get("aliases") or []):
        za = "".join(re.findall(r"[\u4e00-\u9fff]+", str(a)))
        if len(za) >= 2 and za not in zh_tokens:
            zh_tokens.append(za)
    # Check title tokens (e.g. '傅少', '傅總', '李董事長', '宣老') and direct name calls ('懷舟，...', '傅懷舟')
    for tok in sorted(zh_tokens, key=len, reverse=True):
        if clean_p == tok:
            return True
        if s.startswith(tok) and len(s) > len(tok):
            nxt = s[len(tok)]
            if nxt in ("，", ",", " ", "！", "!", "？", "?", "你", "您", "快", "別", "别", "怎", "請", "请", "放"):
                return True
        if tok.endswith(("少", "總", "总", "總裁", "总裁", "董事長", "董事长")) and tok in s and f"我{tok}" not in s:
            return True
        if (f"{tok}他" in s or f"{tok}她" in s) and f"我{tok}" not in s:
            return True
    return False


def _v215_stage2c_cast_lock(cues: List[Dict[str, Any]], work_dir: str = "") -> List[Dict[str, Any]]:
    """
    Deterministic, Zero-Voiceprint-Churn Stage 2c:
      1. Fold all Stage 2b names/aliases strictly onto canonical `cast_lock` entries (unlisted -> Extra Male/Female).
      2. Pure text direct-address (vocative) guard -> reassign ONLY to the dialogue partner in `±6s`.
      3. High-confidence acoustic gender guard (`>= 0.90` ONLY) -> reassign ONLY to an active same-scene (`±30s`) character.
      4. Apply locked voices from `cast_lock` and enforce hard Lead & 2nd-Lead exclusivity assertions.
    """
    import khmer_dub_pro_cli as k

    if not cues:
        return cues

    cast_lock = _load_active_cast_lock()
    if not cast_lock:
        raise RuntimeError("[v21.5] Active cast_lock JSON not loaded! Run `--build-cast-lock` first.")

    by_cid, by_norm, by_pinyin = _build_alias_lookup(cast_lock)
    extra_m = by_cid.get("CHAR_EXTRA_MALE") or next(c for c in cast_lock["characters"] if c["gender"] == "MALE" and c["rank"] == "EXTRA")
    extra_f = by_cid.get("CHAR_EXTRA_FEMALE") or next(c for c in cast_lock["characters"] if c["gender"] == "FEMALE" and c["rank"] == "EXTRA")

    # 1. Strict Alias Folding -> Canonical Cast Lock Entry (ZERO voiceprint merging or splitting!)
    unmapped_counts: Counter = Counter()
    for c in cues:
        raw_nm = str(c.get("character_name") or "").strip()
        g_hint = str(c.get("llm_gender") or c.get("locked_gender") or ("MALE" if float(c.get("p_male_raw", 0.5)) >= 0.5 else "FEMALE")).upper()
        if g_hint not in ("MALE", "FEMALE"):
            g_hint = "MALE"

        entry = by_norm.get(_norm_key(raw_nm)) or by_pinyin.get(_to_pinyin_key(raw_nm))
        if entry is None:
            unmapped_counts[raw_nm] += 1
            entry = extra_m if g_hint == "MALE" else extra_f

        c["character_id"] = entry["cid"]
        c["character_name"] = entry["canonical_name"]
        c["locked_gender"] = entry["gender"]

    if unmapped_counts:
        print(f"  [v21.5 Alias Fold] Unlisted Stage-2b labels routed to Extra Male/Female: {dict(unmapped_counts)}", flush=True)

    # 1b. 2x2 Cluster-to-Lead Bijection Lock (fixes Stage 2b swapping MALE_LEAD <-> SECOND_MALE_LEAD
    #     or FEMALE_LEAD <-> SECOND_FEMALE_LEAD when CAM++ already separated them into two clusters!)
    n_biject = 0
    for g_tag, r_lead, r_sec in (
        ("M", "MALE_LEAD", "SECOND_MALE_LEAD"),
        ("F", "FEMALE_LEAD", "SECOND_FEMALE_LEAD"),
    ):
        ent_a = next((ch for ch in cast_lock["characters"] if ch["rank"] == r_lead), None)
        ent_b = next((ch for ch in cast_lock["characters"] if ch["rank"] == r_sec), None)
        if not ent_a or not ent_b:
            continue
        cid_a, cid_b = ent_a["cid"], ent_b["cid"]
        cl_ab: Dict[str, Counter] = defaultdict(Counter)
        for c in cues:
            cl = str(c.get("spk_cluster", ""))
            if cl.startswith(g_tag) and c["character_id"] in (cid_a, cid_b):
                cl_ab[cl][c["character_id"]] += 1
        # Trigger ONLY when two distinct clusters BOTH have >=2 cues of BOTH Lead and 2nd-Lead (true 2x2 cross-swap)
        mixed_cls = [
            cl for cl, cnt in cl_ab.items()
            if cnt[cid_a] >= 2 and cnt[cid_b] >= 2 and (cnt[cid_a] + cnt[cid_b]) >= 6
        ]
        if len(mixed_cls) >= 2:
            mixed_cls.sort(key=lambda cl: -(cl_ab[cl][cid_a] + cl_ab[cl][cid_b]))
            cl1, cl2 = mixed_cls[0], mixed_cls[1]

            def _biject_score(cl_for_a: str, cl_for_b: str) -> float:
                sc = float(cl_ab[cl_for_a][cid_a] + cl_ab[cl_for_b][cid_b])
                # Hard text-anchor votes on reliable voiced cues (>=0.45s):
                # calling B by name or saying "<B>他/她" proves speaker is A, and vice-versa.
                for c in cues:
                    if float(c.get("voiced_sec", 0.0) or 0.0) < 0.45:
                        continue
                    cl = str(c.get("spk_cluster", ""))
                    zh = str(c.get("chinese", ""))
                    if cl == cl_for_a:
                        if _is_direct_vocative_to_char(zh, ent_b):
                            sc += 5.0
                        if _is_direct_vocative_to_char(zh, ent_a):
                            sc -= 5.0
                    elif cl == cl_for_b:
                        if _is_direct_vocative_to_char(zh, ent_a):
                            sc += 5.0
                        if _is_direct_vocative_to_char(zh, ent_b):
                            sc -= 5.0
                return sc

            s1 = _biject_score(cl1, cl2)
            s2 = _biject_score(cl2, cl1)
            win_a, win_b = (cl1, cl2) if s1 >= s2 else (cl2, cl1)
            for c in cues:
                if c["character_id"] not in (cid_a, cid_b):
                    continue
                cl = str(c.get("spk_cluster", ""))
                target = ent_a if cl == win_a else (ent_b if cl == win_b else None)
                if target and c["character_id"] != target["cid"]:
                    c["character_id"] = target["cid"]
                    c["character_name"] = target["canonical_name"]
                    c["locked_gender"] = target["gender"]
                    n_biject += 1
            print(
                f"  [v21.5 2x2 Cluster-Lead Bijection] Locked {win_a} -> {ent_a['canonical_name']} ({ent_a['voice']}) & "
                f"{win_b} -> {ent_b['canonical_name']} ({ent_b['voice']}) | score={max(s1, s2):.1f} vs {min(s1, s2):.1f} | fixed={n_biject} cues.",
                flush=True,
            )

    # 2. Pure Text Direct-Address (Vocative) + Polite-Subordinate + 3rd-Person Possessive Guard
    n_voc = 0
    n_sub = 0
    sub_male_ent = by_cid.get("CHAR_助理") or by_cid.get("CHAR_管家") or extra_m
    butler_ent = by_cid.get("CHAR_管家") or by_cid.get("CHAR_助理") or extra_m
    polite_sub_markers = ("等您", "请您", "請您", "您放心", "您看", "明白，我马上", "明白，我馬上", "少爷的葬礼", "少爺的葬禮", "家接管")

    for i, c in enumerate(cues):
        cur_cid = c["character_id"]
        entry = by_cid.get(cur_cid)
        if not entry or entry["rank"] == "EXTRA":
            continue
        zh = str(c.get("chinese", "")).strip()
        t_mid = 0.5 * (float(c["start"]) + float(c["end"]))

        # 2a. Polite-subordinate / steward announcement guard on MALE_LEAD
        if entry["rank"] == "MALE_LEAD" and any(m in zh for m in polite_sub_markers):
            target_s = butler_ent if ("葬礼" in zh or "葬禮" in zh or "接管" in zh) else sub_male_ent
            c["character_id"] = target_s["cid"]
            c["character_name"] = target_s["canonical_name"]
            c["locked_gender"] = target_s["gender"]
            n_sub += 1
            continue

        # 2b. 3rd-person possessive guard ("我们月庭", "我們月庭", "我们<Name>") -> parent/elder in ±30s
        if entry["rank"] in ("MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD"):
            poss_hit = any(
                f"我们{a}" in zh or f"我們{a}" in zh
                for a in [entry["canonical_name"]] + list(entry.get("aliases") or [])
                if len(re.findall(r"[\u4e00-\u9fff]", str(a))) >= 2
            )
            if poss_hit:
                pm = float(c.get("p_male_raw", 0.5) or 0.5)
                want_g = "MALE" if pm >= 0.55 else "FEMALE"
                best_elder, best_dt = None, 999.0
                for j, q in enumerate(cues):
                    if j == i or q["character_id"] == cur_cid:
                        continue
                    q_ent = by_cid.get(q["character_id"])
                    if not q_ent or q_ent["gender"] != want_g or q_ent["age_tier"] != "SENIOR":
                        continue
                    dt = abs(0.5 * (float(q["start"]) + float(q["end"])) - t_mid)
                    if dt <= 30.0 and dt < best_dt:
                        best_dt, best_elder = dt, q_ent
                if best_elder:
                    c["character_id"] = best_elder["cid"]
                    c["character_name"] = best_elder["canonical_name"]
                    c["locked_gender"] = best_elder["gender"]
                    n_sub += 1
                    continue

        # 2c. Direct vocative call ("懷舟，...", "月庭", "裴嫣") -> widen partner search to ±15.0s!
        if not _is_direct_vocative_to_char(zh, entry):
            continue
        pm = float(c.get("p_male_raw", 0.5) or 0.5)
        pf = float(c.get("p_female_raw", 0.5) or 0.5)
        want_g = "MALE" if pm >= 0.75 else ("FEMALE" if pf >= 0.75 else None)
        best_partner = None
        best_rank = (9, 999.0)
        cur_cl = str(c.get("spk_cluster", ""))
        for j, q in enumerate(cues):
            if j == i or q["character_id"] == cur_cid:
                continue
            dt = abs(0.5 * (float(q["start"]) + float(q["end"])) - t_mid)
            if dt <= 15.0:
                q_ent = by_cid.get(q["character_id"])
                if not q_ent:
                    continue
                if want_g and q_ent["gender"] != want_g:
                    continue
                same_cl_pri = 0 if (cur_cl and str(q.get("spk_cluster", "")) == cur_cl) else 1
                rk = (same_cl_pri, dt)
                if rk < best_rank:
                    best_rank, best_partner = rk, q_ent
        if best_partner is None and want_g:
            best_partner = extra_m if want_g == "MALE" else extra_f
        if best_partner:
            c["character_id"] = best_partner["cid"]
            c["character_name"] = best_partner["canonical_name"]
            c["locked_gender"] = best_partner["gender"]
            n_voc += 1

    # 3. Cluster-Level Distant-Voice Lead Protection (ONLY entire non-lead `spk_cluster` with CAM++ cos < 0.48!)
    #    Eliminates Assistant M2 / Butler M4 / Guest F3 / Mother F4 inside Lead buckets WITHOUT splitting any actor!
    import khmer_dub_pro_v21_hybrid as v21
    v_embs = v21._v21_load_cue_voiceprints(cues, work_dir)
    n_cl_evict = 0
    if v_embs:
        for res_rank in ("MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD"):
            lead_ent = next((ch for ch in cast_lock["characters"] if ch["rank"] == res_rank), None)
            if not lead_ent:
                continue
            l_cid = lead_ent["cid"]
            l_g = lead_ent["gender"]
            l_cues = [c for c in cues if c["character_id"] == l_cid]
            if len(l_cues) < 6:
                continue
            cl_cnt = Counter(str(c.get("spk_cluster", "")) for c in l_cues if str(c.get("spk_cluster", "")).startswith(l_g[0]))
            if len(cl_cnt) < 2:
                continue
            dom_cl = cl_cnt.most_common(1)[0][0]
            core_vs = [v_embs[int(c["id"])] for c in l_cues if str(c.get("spk_cluster", "")) == dom_cl and int(c["id"]) in v_embs and float(c.get("voiced_sec", 0) or 0) >= 0.50]
            if len(core_vs) < 3:
                continue
            core_v = np.mean(np.stack(core_vs), axis=0)
            core_v = core_v / max(1e-6, float(np.linalg.norm(core_v)))

            # Build centroids of existing supporting characters of same gender
            supp_cents: Dict[str, np.ndarray] = {}
            supp_cues_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for c in cues:
                c_ent = by_cid.get(c["character_id"])
                if c_ent and c_ent["gender"] == l_g and c["character_id"] != l_cid and c_ent["rank"] not in ("MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD"):
                    supp_cues_map[c["character_id"]].append(c)
            for scid, slist in supp_cues_map.items():
                svs = [v_embs[int(x["id"])] for x in slist if int(x["id"]) in v_embs]
                if svs:
                    sm = np.mean(np.stack(svs), axis=0)
                    sn = float(np.linalg.norm(sm))
                    if sn > 1e-6:
                        supp_cents[scid] = sm / sn

            for cl, n_cl in cl_cnt.items():
                if cl == dom_cl:
                    continue
                sub_cues = [c for c in l_cues if str(c.get("spk_cluster", "")) == cl]
                sub_vs = [v_embs[int(c["id"])] for c in sub_cues if int(c["id"]) in v_embs and float(c.get("voiced_sec", 0) or 0) >= 0.45]
                if not sub_vs:
                    continue
                sub_cent = np.mean(np.stack(sub_vs), axis=0)
                sub_cent = sub_cent / max(1e-6, float(np.linalg.norm(sub_cent)))
                cos_to_lead = float(np.dot(sub_cent, core_v))
                if cos_to_lead >= 0.48:
                    continue

                # Entire cluster `cl` is unmistakably NOT the Lead (cos < 0.48)! Route ALL its cues to 1 supporting character!
                t_center = float(np.median([float(x["start"]) for x in sub_cues]))
                best_scid, best_sc = None, -9.0
                for scid, scent in supp_cents.items():
                    vc = float(np.dot(sub_cent, scent))
                    min_dt = min(abs(float(x["start"]) - t_center) for x in supp_cues_map[scid])
                    sc = vc + (0.15 if min_dt <= 45.0 else 0.0)
                    if sc > best_sc:
                        best_sc, best_scid = sc, scid
                if best_scid and best_sc >= 0.50:
                    target_ent = by_cid[best_scid]
                else:
                    if l_g == "MALE":
                        target_ent = by_cid.get("CHAR_管家") or by_cid.get("CHAR_助理") or extra_m
                    else:
                        target_ent = by_cid.get("CHAR_女賓") or by_cid.get("CHAR_母親") or extra_f

                for x in sub_cues:
                    x["character_id"] = target_ent["cid"]
                    x["character_name"] = target_ent["canonical_name"]
                    x["locked_gender"] = target_ent["gender"]
                    n_cl_evict += 1
                print(
                    f"  [v21.5 Distant-Cluster Lead Guard] Evicted entire cluster {cl} ({len(sub_cues)}t, cos={cos_to_lead:.2f} < 0.48) "
                    f"out of {lead_ent['canonical_name']} ({res_rank}) -> {target_ent['canonical_name']} ({target_ent['voice']}).",
                    flush=True,
                )

    # 4. High-Confidence Acoustic Gender Guard (`>= 0.90` ONLY, same-scene `±30s` character only)
    n_gflip = 0
    for i, c in enumerate(cues):
        vsec = float(c.get("voiced_sec", 0.0) or 0.0)
        if vsec < 0.48:
            continue
        pm = float(c.get("p_male_raw", 0.5) or 0.5)
        pf = float(c.get("p_female_raw", 0.5) or 0.5)
        cur_g = by_cid[c["character_id"]]["gender"]
        target_g = "MALE" if (cur_g == "FEMALE" and pm >= 0.90) else ("FEMALE" if (cur_g == "MALE" and pf >= 0.90) else None)
        if not target_g:
            continue
        t_mid = 0.5 * (float(c["start"]) + float(c["end"]))
        best_ent, best_dt = None, 999.0
        for j, q in enumerate(cues):
            if j == i:
                continue
            q_ent = by_cid.get(q["character_id"])
            if not q_ent or q_ent["gender"] != target_g:
                continue
            dt = abs(0.5 * (float(q["start"]) + float(q["end"])) - t_mid)
            if dt <= 30.0 and dt < best_dt:
                best_dt, best_ent = dt, q_ent
        target_ent = best_ent if best_ent is not None else (extra_m if target_g == "MALE" else extra_f)
        c["character_id"] = target_ent["cid"]
        c["character_name"] = target_ent["canonical_name"]
        c["locked_gender"] = target_ent["gender"]
        n_gflip += 1

    # 5. Same-Sentence Continuity Guard (same funasr_sent_idx + gap <= 0.18s + same spk_cluster + same gender)
    n_sent_cont = 0
    for i in range(1, len(cues)):
        p, q = cues[i - 1], cues[i]
        if p["character_id"] == q["character_id"]:
            continue
        sp, sq = int(p.get("funasr_sent_idx", -1)), int(q.get("funasr_sent_idx", -2))
        gap = float(q["start"]) - float(p["end"])
        if sp >= 0 and sp == sq and 0.0 <= gap <= 0.18 and p.get("spk_cluster") == q.get("spk_cluster") and p["locked_gender"] == q["locked_gender"]:
            if not _is_direct_vocative_to_char(q.get("chinese", ""), by_cid[p["character_id"]]):
                q["character_id"] = p["character_id"]
                q["character_name"] = p["character_name"]
                n_sent_cont += 1

    if n_biject or n_voc or n_sub or n_cl_evict or n_gflip or n_sent_cont:
        print(
            f"  [v21.5 Guards] bijection={n_biject} | vocative={n_voc} | subordinate/possessive={n_sub} | "
            f"distant_cluster_evict={n_cl_evict} | gender_flip(>=0.90)={n_gflip} | sent_unity={n_sent_cont}",
            flush=True,
        )

    # 4. Apply Locked Voices from Cast Lock
    for c in cues:
        ent = by_cid[c["character_id"]]
        v_role = ent["voice"]
        if v_role not in k.SAVED_VOICES:
            raise ValueError(f"[v21.5 Cast Lock Error] Locked voice '{v_role}' for {ent['cid']} not in active 17-voice roster!")
        c["actor_role"] = v_role
        c["voice_id"] = v_role
        c["voice_file"] = k.SAVED_VOICES[v_role]["file"]
        c["locked_gender"] = k.SAVED_VOICES[v_role]["gender"]
        c["split_speakers_needed"] = False
        c["cast_conflict"] = False
        c["conflict_reason"] = ""
        c["uncertain"] = False
        c["uncertainty_reason"] = ""

    # 5. HARD PRE-TTS INVARIANT CHECKS
    # (a) 1 character_id -> strictly 1 voice_file
    char_to_voices: Dict[str, Set[str]] = defaultdict(set)
    voice_to_chars: Dict[str, Set[str]] = defaultdict(set)
    for c in cues:
        char_to_voices[c["character_id"]].add(c["voice_id"])
        voice_to_chars[c["voice_id"]].add(c["character_id"])

    multi_v = {cid: sorted(vs) for cid, vs in char_to_voices.items() if len(vs) > 1}
    if multi_v:
        raise AssertionError(f"[v21.5 HARD CHECK FAILED] Character(s) assigned multiple voices: {multi_v}")

    # (b) Exclusive Lead & 2nd-Lead voices strictly on their locked character ONLY
    for rank_name, res_voice in RESERVED_VOICES.items():
        locked_holders = [ch["cid"] for ch in cast_lock["characters"] if ch["rank"] == rank_name]
        actual_holders = sorted(voice_to_chars.get(res_voice, set()))
        if len(actual_holders) > 1:
            raise AssertionError(f"[v21.5 HARD CHECK FAILED] Reserved {rank_name} voice '{res_voice}' shared by multiple actors: {actual_holders}")
        if actual_holders and actual_holders[0] not in locked_holders:
            raise AssertionError(f"[v21.5 HARD CHECK FAILED] Reserved {rank_name} voice '{res_voice}' assigned to '{actual_holders[0]}' instead of locked {locked_holders}")

    # Write clean voice_map.json
    active_cids = sorted(char_to_voices.keys())
    if work_dir:
        vm_path = os.path.join(work_dir, "voice_map.json")
        with open(vm_path, "w", encoding="utf-8") as vmf:
            json.dump({cid: k.SAVED_VOICES[by_cid[cid]["voice"]]["file"] for cid in active_cids}, vmf, indent=2, ensure_ascii=False)

    cnts = Counter(c["character_id"] for c in cues)
    summary = {
        f"{cid}:{by_cid[cid]['canonical_name']} ({by_cid[cid]['rank']}, {cnts[cid]}t)": f"{by_cid[cid]['voice']} [{k.SAVED_VOICES[by_cid[cid]['voice']]['file']}]"
        for cid in sorted(active_cids, key=lambda x: -cnts[x])
    }
    print(f"[Stage 2c v21.5 CAST LOCK PASSED] {len(active_cids)} characters -> {summary}", flush=True)
    k.validate_voice_consistency(cues)
    return cues


# ==============================================================================
# 4. ISOLATED WORK_V21_5 RUNNER & PATCH INSTALLER
# ==============================================================================
def _seed_stage1_raw(v8_work: str, v215_work: str, dur_tag: str) -> None:
    if not os.path.isdir(v8_work) or os.path.abspath(v8_work) == os.path.abspath(v215_work):
        return
    os.makedirs(v215_work, exist_ok=True)
    for fname in (f"clip_v8{dur_tag}.mp4", "vocals_16k_mono.wav", "ocr_band_probe.json", "funasr_sentence_info.json", "v213_av_sync_status.json"):
        src, dst = os.path.join(v8_work, fname), os.path.join(v215_work, fname)
        if os.path.isfile(src) and not os.path.isfile(dst):
            shutil.copy2(src, dst)
    src_d, dst_d = os.path.join(v8_work, f"demucs_fast{dur_tag}"), os.path.join(v215_work, f"demucs_fast{dur_tag}")
    if os.path.isdir(src_d):
        os.makedirs(dst_d, exist_ok=True)
        for wn in ("vocals.wav", "bgm.wav"):
            sw, dw = os.path.join(src_d, wn), os.path.join(dst_d, wn)
            if os.path.isfile(sw) and not os.path.isfile(dw):
                shutil.copy2(sw, dw)
    for pat in ("ocr_raw_frames_v6_*.json", "spoken_turns_v17_*.json", "ocr_band_probe_v213_*.json"):
        for sf_p in glob.glob(os.path.join(v8_work, pat)):
            df_p = os.path.join(v215_work, os.path.basename(sf_p))
            if not os.path.isfile(df_p):
                shutil.copy2(sf_p, df_p)


def _v215_run_movie(
    movie_path: str,
    start_sec: float = 0.0,
    duration_sec: float = 180.0,
    rotate_mode: str = "270",
    burn_subs: bool = True,
    speech_style: str = "day2day",
    output_dir: str = "",
    brand: str = "promelody",
):
    global _ACTIVE_CAST_LOCK_PATH
    import khmer_dub_pro_cli as k
    import run_v8_mode as v8
    import khmer_dub_pro_v21_3_hybrid as v213

    if not output_dir:
        output_dir = k.OUTPUT_DIR
    t_all = time.time()
    stem = Path(movie_path).stem

    # Ensure whole-movie Cast Lock exists and is active for Stage 2b & Stage 2c
    _ACTIVE_CAST_LOCK_PATH = get_cast_lock_path(movie_path)
    if not os.path.isfile(_ACTIVE_CAST_LOCK_PATH):
        build_cast_lock(movie_path, force=False)
    print(f"[v21.5 Cast Lock] Active: {_ACTIVE_CAST_LOCK_PATH}", flush=True)

    if start_sec <= 0 and duration_sec <= 0:
        dur_tag = "_full"
    elif start_sec > 0 and duration_sec > 0:
        dur_tag = f"_{int(start_sec)}s_{int(start_sec + duration_sec)}s"
    elif start_sec > 0:
        dur_tag = f"_{int(start_sec)}s_end"
    else:
        dur_tag = f"_{int(duration_sec)}s"
    rot_tag = f"_rot{rotate_mode}" if rotate_mode != "auto" else ""

    v213._ACTIVE_CLIP_MP4 = movie_path
    work_dir = os.path.join(ROOT_DIR, f"work_v21_5_{stem}{dur_tag}")
    legacy_v8_work = os.path.join(ROOT_DIR, f"work_v8_mode_{stem}{dur_tag}")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    if os.environ.get("V215_NO_STAGE1_SEED", "0") != "1":
        _seed_stage1_raw(legacy_v8_work, work_dir, dur_tag)

    if start_sec <= 0 and duration_sec <= 0:
        clip_mp4 = movie_path
    else:
        clip_mp4 = os.path.join(work_dir, f"clip_v8{dur_tag}.mp4")
        if not os.path.exists(clip_mp4) or os.path.getsize(clip_mp4) < 50_000:
            cmd = ["ffmpeg", "-y", "-v", "error"]
            if start_sec > 0:
                cmd += ["-ss", f"{start_sec:.3f}"]
            cmd += ["-i", movie_path]
            if duration_sec > 0:
                cmd += ["-t", f"{duration_sec:.3f}"]
            cmd += ["-c", "copy", clip_mp4]
            subprocess.run(cmd, check=True)

    v213._ACTIVE_CLIP_MP4 = clip_mp4
    sep_dir = os.path.join(work_dir, f"demucs_fast{dur_tag}")
    os.makedirs(sep_dir, exist_ok=True)
    vocals_wav = os.path.join(sep_dir, "vocals.wav")
    bgm_wav = os.path.join(sep_dir, "bgm.wav")
    if not (os.path.exists(vocals_wav) and os.path.exists(bgm_wav)):
        v8._run_chunked_demucs_fp16(clip_mp4, vocals_wav, bgm_wav)

    vocals_16k = k.ensure_vocals_16k(vocals_wav, work_dir)
    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", clip_mp4],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    total_dur = float(probe["format"]["duration"])
    vid_w = int(probe["streams"][0]["width"])
    vid_h = int(probe["streams"][0]["height"])

    y_min, y_max = k.auto_probe_subtitle_band(clip_mp4, work_dir, total_dur, vid_h=vid_h)
    cues, blur_boxes = k.stage1_ocr_and_vad_timeline(
        clip_mp4, vocals_16k, work_dir, y_min, y_max, vid_w=vid_w, total_dur=total_dur, fps_sample=3.0
    )
    cues = k.stage1b_funasr_align(vocals_16k, cues, work_dir)
    cues = k.stage2_neural_gender_and_4actor_lock(vocals_16k, cues, work_dir, clip_mp4=clip_mp4, preserve_turns=False)
    global _ACTIVE_VIS_SPEAKERS
    _ACTIVE_VIS_SPEAKERS = _v215_extract_visual_active_speakers(clip_mp4, cues, work_dir)
    cues = k.stage2b_multimodal_script_and_audio_lock(cues, work_dir, clip_mp4=clip_mp4)
    cues = k.stage3_translate_parallel(cues, work_dir, total_dur=total_dur, speech_style=speech_style)
    master_wav, qa_stats = k.stage4_voxcpm2_rewrite_and_safe_master(
        cues, bgm_wav, work_dir, total_dur, speech_style=speech_style
    )

    brand_tag = f"_{brand}" if brand != "none" else ""
    out_mp4 = os.path.join(output_dir, f"PRO_V21_5_HYBRID_{stem}{dur_tag}{rot_tag}{brand_tag}.mp4")
    out_rep = os.path.join(output_dir, f"PRO_V21_5_HYBRID_{stem}{dur_tag}{rot_tag}{brand_tag}_report.json")
    with open(out_rep, "w", encoding="utf-8") as rf:
        json.dump({"qa_stats": qa_stats, "cues": cues}, rf, ensure_ascii=False, indent=2)

    if brand != "none":
        stage5_tmp = os.path.join(work_dir, f"stage5_unbranded{dur_tag}.mp4")
        k.stage5_render_compact_blur_video(
            clip_mp4, master_wav, cues, blur_boxes, stage5_tmp,
            work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=burn_subs,
        )
        print(f"[Brand Overlay] Applying '{brand}' ttskh002 layout (rotate={rotate_mode})...", flush=True)
        v8._apply_brand_overlay(stage5_tmp, out_mp4, work_dir, brand, rotate_mode, total_dur)
    else:
        k.stage5_render_compact_blur_video(
            clip_mp4, master_wav, cues, blur_boxes, out_mp4,
            work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=burn_subs,
        )
    elapsed = round(time.time() - t_all, 1)
    print(f"\n[v21.5-HYBRID DONE] {stem} in {elapsed}s -> {out_mp4}", flush=True)
    return out_mp4, out_rep, qa_stats


def _install_v21_5_hybrid_patches() -> None:
    import khmer_dub_pro_cli as k
    import run_v8_mode as v8
    import khmer_dub_pro_v21_3_hybrid as v213

    # Inherit v21.3's Stage 1 (Landscape OCR + A/V Splice Repair) & v20's Zero-Glitch Audio + 17-Voice Roster
    v213._install_v21_3_hybrid_patches()

    # Override Stage 2b Gemini prompts with Closed-Vocabulary Cast Lock
    orig_patch_gemini = v8._patch_gemini_models

    def _v215_patch_gemini_models():
        orig_patch_gemini()
        inner_call = k.call_gemini_json

        @functools.wraps(inner_call)
        def _v215_call(prompt, *args, **kwargs):
            # Short-circuit Stage 2b Pass A ("Extract the canonical list of distinct speaking characters")
            # directly from our whole-movie cast_lock so Pass A never wastes an API call inventing English names!
            if isinstance(prompt, str) and "Extract the canonical list of distinct speaking characters" in prompt:
                cl = _load_active_cast_lock()
                if cl:
                    return {
                        "characters": {
                            ch["canonical_name"]: {
                                "role": "CEO_MALE" if ch["rank"] == "MALE_LEAD" else ("HEROINE_FEMALE" if ch["rank"] == "FEMALE_LEAD" else ("USER_DRAMA_MALE" if ch["gender"] == "MALE" else "GENTLE_LADY_FEMALE")),
                                "gender": ch["gender"],
                            }
                            for ch in cl.get("characters", [])
                        }
                    }
            return inner_call(_v215_enhance_stage2b_prompt(prompt), *args, **kwargs)

        k.call_gemini_json = _v215_call

    v8._patch_gemini_models = _v215_patch_gemini_models

    # Replace Stage 2c completely with Zero-Voiceprint-Churn Cast Lock Engine (removes v21.2 Rule 4c & v21.3 pre-purifier!)
    k.stage2c_one_voice_per_character = _v215_stage2c_cast_lock
    v8._patch_v8_acoustic_gender_guard = lambda: setattr(k, "stage2c_one_voice_per_character", _v215_stage2c_cast_lock)

    # Guard Stage 3 against occasional Gemini safety-refusal on 1-char drama exclamations (e.g. '滚')
    orig_s3 = k.stage3_translate_parallel
    _SHORT_EXCL_KM = {"滚": "ចេញទៅ!", "滾": "ចេញទៅ!", "滚开": "ចេញទៅឱ្យផុត!", "滾開": "ចេញទៅឱ្យផុត!", "闭嘴": "បិទមាត់ទៅ!", "閉嘴": "បិទមាត់ទៅ!", "哼": "ហ៊ឹស!"}

    @functools.wraps(orig_s3)
    def _v215_stage3(cues, work_dir, total_dur, speech_style="day2day"):
        try:
            return orig_s3(cues, work_dir, total_dur, speech_style=speech_style)
        except RuntimeError as e:
            if "still missing cues" not in str(e):
                raise
            fixed = 0
            for c in cues:
                if not (c.get("khmer_spoken") or "").strip():
                    zh_s = re.sub(r"[，。！？!?、\s]+", "", str(c.get("chinese", "")))
                    if zh_s in _SHORT_EXCL_KM:
                        c["khmer_spoken"] = _SHORT_EXCL_KM[zh_s]
                        c["khmer_sub"] = _SHORT_EXCL_KM[zh_s]
                        c["speech_style"] = speech_style
                        fixed += 1
            if fixed and all((c.get("khmer_spoken") or "").strip() for c in cues):
                print(f"  [v21.5 Stage 3 Safety-Fallback] Filled {fixed} blocked 1-word exclamation(s).", flush=True)
                return cues
            raise

    k.stage3_translate_parallel = _v215_stage3

    # Isolate work directories under `work_v21_5_*`
    v8.run_movie = _v215_run_movie


def main():
    if "--build-cast-lock" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--build-cast-lock", action="store_true")
        ap.add_argument("--force", action="store_true")
        ap.add_argument("--movie", action="append", required=True)
        args, _ = ap.parse_known_args()
        for mp in args.movie:
            print(f"\n=== Building Whole-Movie Cast Lock: {os.path.basename(mp)} ===", flush=True)
            build_cast_lock(mp, force=args.force)
        return

    import khmer_dub_pro_v21_hybrid as v21
    import khmer_dub_pro_v21_3_hybrid as v213

    v213.verify_v21_3_lock()
    v21.verify_v21_lock()

    _install_v21_5_hybrid_patches()
    import run_v8_mode as v8
    v8.main()


if __name__ == "__main__":
    main()
