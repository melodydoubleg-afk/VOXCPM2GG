# -*- coding: utf-8 -*-
"""
Khmer Dub Pro v21.2 Hybrid — v8.0-Mode Speaker Detection + v21.2 Forensic Cast/Age/Lead Engine + v20.11 Zero-Glitch Audio
==========================================================================================================================
Combines the best of both worlds WITHOUT modifying v19.0-LOCKED or v8.0-BRANDED-LOCKED:
  1. From Kroeung / ProMelody (`run_v8_mode.py`):
     - Clean `--no-avsd` speaker & timing detection (6x6 visual contact sheets in Stage 2b)
     - Channel branding (`--brand kroeung|promelody|none`), `--rotate 270`, Cinema Gold Khmer subs
  2. New in `v21.2` Forensic Speaker, Lead, Age & Cross-Part Consistency Engine:
     - Stage 2b prompt de-contamination (neutralizes hardcoded wedding names on unrelated movies)
     - Per-cue CAM++ voiceprint (`stage2_campp_embs_*.npz`) + DirectML InsightFace face/age fusion in Stage 2c
     - Eliminates coarse-role leaks (`CHAR_HEROINE_FEMALE`, `CHAR_CEO_MALE`, `CHAR_ELDER_MALE`, etc.),
       bilingual/pinyin/nickname splintering (`pypinyin` + CAM++ + ArcFace), self-vocative & subordinate-reply
       inversions, and false elder kinship hallucinations
     - Voiceprint-matched Acoustic Gender Guard (replaces blind `CHAR_*_ACOUSTIC` catch-all hijacks)
     - Exclusive Lead Voice Reservation (`HEROINE_FEMALE` & `CEO_MALE` strictly for #1 Female & #1 Male Lead)
     - Explicit Age-Tier Voice Routing (`YOUNG` / `ADULT` / `SENIOR` tags across all 17 voices; zero senior-on-young
       or young-on-senior mismatches)
     - Shared Cross-Part Cast Bible (`cast_bible_v21.json`) across `--split-parts` so every character keeps one voice
       across the entire full-length movie
  3. From `v20.11` (`khmer_dub_pro_v20.py`):
     - Zero-glitch audio engine (`tts_steps=10`, `max_cache_len=1024`, `_v20_trim_tts_silence`,
       `_v20_fast_in_memory_master`, 30ms padded `window=standard` RubberBand, no `aecho`, `trim_tts_hallucination_tails_v20`)
     - Fixed Day-to-Day Khmer register (`ខ្ញុំ` vs `អញ`, `ញ៉ាំ` vs `ស៊ី`)
     - Clean 1-pass NVENC fallback on `--start > 0` clips + resilient `--split-parts` lossless concat.
"""
import functools
import glob
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


# ==============================================================================
# v21.2 EXPLICIT 17-VOICE AGE & ROLE METADATA
# ==============================================================================
V21_EXCLUSIVE_LEADS = {
    "FEMALE": "HEROINE_FEMALE",
    "MALE": "CEO_MALE",
}

V21_VOICE_AGE_TIERS = {
    # Female (8)
    "HEROINE_FEMALE": "LEAD",       # Exclusive #1 Female Lead
    "PACK_S5_GRACEFUL": "YOUNG",    # Young Female 22-30
    "LIVELY_FEMALE": "YOUNG",       # Young Female 20-28
    "PRO_DRAMA_FEMALE": "ADULT",    # 2nd Female Lead / Adult 26-40
    "GENTLE_LADY_FEMALE": "ADULT",  # Gentle Adult Woman 30-48
    "PACK_F5_ACTION": "ADULT",      # Confident Adult Woman 28-42
    "PACK_F2_GENTLE": "SENIOR",     # Mature Woman 42-55 (Mother / Aunt)
    "PACK_F1_SENIOR": "SENIOR",     # Senior Woman 50-70 (Grandmother / Matriarch / Senior Nanny)
    # Male (9)
    "CEO_MALE": "LEAD",             # Exclusive #1 Male Lead
    "PACK_M8_YOUTHFUL": "YOUNG",    # Youthful Male 18-26 (Younger Brother / Student / Guard)
    "HERO_MALE": "YOUNG",           # Young Male 24-30 (Assistant / Young Co-Lead / Doctor)
    "PACK_M5_ACTION": "ADULT",      # Confident Action Male 28-38 (Crown Prince / Rival / Bodyguard)
    "PACK_M7_ANTIHERO": "ADULT",    # Brooding Male 28-40 (2nd Male Lead / Rival)
    "PACK_M1_CINEMATIC": "ADULT",   # Deep Authoritative Adult Male 34-50 (Official / Senior Doctor / Father-alt)
    "PACK_M4_WHISPER": "ADULT",     # Mysterious / MC / Supporting Adult Male 30-48
    "USER_DRAMA_MALE": "SENIOR",    # Mature/Elder Male 45-62 (Father / Uncle / Chairman)
    "ELDER_MALE": "SENIOR",         # Senior/Elder Male 52-78 (Grandfather / Patriarch / Emperor)
}

# Strict non-degrading candidate order per character age tier (NEVER includes HEROINE_FEMALE or CEO_MALE!)
# Guarantee: SENIOR never includes YOUNG voices; YOUNG never includes SENIOR voices!
V21_SUPPORTING_ORDER = {
    "FEMALE": {
        "SENIOR": ["PACK_F1_SENIOR", "PACK_F2_GENTLE", "GENTLE_LADY_FEMALE", "PRO_DRAMA_FEMALE", "PACK_F5_ACTION"],
        "YOUNG":  ["PACK_S5_GRACEFUL", "LIVELY_FEMALE", "PRO_DRAMA_FEMALE", "PACK_F5_ACTION", "GENTLE_LADY_FEMALE"],
        "ADULT":  ["PRO_DRAMA_FEMALE", "GENTLE_LADY_FEMALE", "PACK_F5_ACTION", "PACK_S5_GRACEFUL", "PACK_F2_GENTLE", "LIVELY_FEMALE"],
    },
    "MALE": {
        "SENIOR": ["ELDER_MALE", "USER_DRAMA_MALE", "PACK_M1_CINEMATIC", "PACK_M4_WHISPER", "PACK_M7_ANTIHERO"],
        "YOUNG":  ["PACK_M8_YOUTHFUL", "HERO_MALE", "PACK_M5_ACTION", "PACK_M7_ANTIHERO", "PACK_M1_CINEMATIC", "PACK_M4_WHISPER"],
        "ADULT":  ["PACK_M7_ANTIHERO", "PACK_M5_ACTION", "PACK_M1_CINEMATIC", "HERO_MALE", "PACK_M4_WHISPER", "USER_DRAMA_MALE", "PACK_M8_YOUTHFUL"],
    },
}

_COARSE_ROLE_PLACEHOLDERS = set(V21_VOICE_AGE_TIERS.keys()) | {
    "DRAMA_FEMALE", "MATURE_MOTHER_FEMALE", "SWEET_YOUNG_FEMALE",
    "YOUNG_HERO_MALE", "BESTFRIEND_MALE", "USER_NOBLE_MALE", "VILLAIN_MALE",
    "CHAR_MALE_ACOUSTIC", "CHAR_FEMALE_ACOUSTIC", "MALE_SPEAKER", "FEMALE_SPEAKER",
}

_GENERIC_LEAD_PLACEHOLDERS = {
    "heroine", "female lead", "male lead", "protagonist", "lead", "narrator",
    "女主", "女主角", "男主", "男主角", "旁白",
}

_GENERIC_TITLE_PLACEHOLDERS = {
    "prince", "王爷", "殿下", "总裁", "doctor", "医生", "大夫",
}

_SENIOR_KEYWORDS = (
    "father", "mother", "mom", "dad", "grandma", "grandmother", "grandpa", "grandfather",
    "emperor", "empress dowager", "matriarch", "patriarch", "aunt", "uncle", "elder",
    "master", "old ", "senior", "matchmaker", "dean", "chairman", "father-in-law", "mother-in-law",
    "housekeeper", "nanny",
    "爸", "父", "爹", "妈", "母", "娘", "奶奶", "外婆", "婆婆", "太后", "老夫人", "老太太",
    "爷爷", "外公", "老爷", "老太爷", "皇上", "陛下", "太上皇", "姑", "姨", "婶", "舅", "叔", "伯",
    "长老", "老祖", "媒婆", "喜娘", "院长", "董事长", "王妈", "李妈", "张妈", "刘妈", "嬷嬷",
)

_YOUNG_KEYWORDS = (
    "maid", "丫鬟", "girl", "boy", "young", "younger brother", "younger sister",
    "sister", "brother", "student", "child", "kid",
    "assistant", "nurse", "waiter", "server", "guard", "bodyguard", "bride", "princess", "fiancee",
    "妹", "弟", "小姐", "少爷", "少年", "少女", "助理", "侍卫", "护士", "服务员", "店员",
)

# Distinct social/kinship categories that must NEVER be merged into the primary romantic lead or across generations
_DISTINCT_ROLE_TAGS = {
    "father": ("father", "dad", "爸", "父", "爹"),
    "grandfather": ("grandfather", "grandpa", "爷爷", "外公", "老爷子", "老太爷"),
    "mother": ("mother", "mom", "妈", "母"),
    "grandmother": ("grandmother", "grandma", "matriarch", "empress dowager", "奶奶", "外婆", "婆婆", "太后", "老夫人", "老太太"),
    "aunt": ("aunt", "姑", "姨", "婶", "舅妈"),
    "uncle": ("uncle", "叔", "伯", "舅"),
    "emperor": ("emperor", "皇上", "陛下"),
    "maid": ("maid", "servant", "housekeeper", "nanny", "丫鬟", "佣", "奴婢", "嬷嬷", "王妈"),
    "assistant": ("assistant", "secretary", "助理", "秘书", "特助"),
    "guard": ("guard", "bodyguard", "侍卫", "保镖", "护卫"),
    "matchmaker": ("matchmaker", "媒婆", "喜娘"),
    "mc": ("master of ceremonies", "ceremonies", "officiant", "司仪"),
    "nurse": ("nurse", "护士"),
    "waiter": ("waiter", "server", "store assistant", "服务员", "店员"),
    "guest": ("male guest", "female guest", "guest", "bystander", "colleague", "office", "staff", "宾客", "路人", "同事", "员工"),
    "younger_brother": ("younger brother", "maleleadbrother", "brother", "弟弟"),
    "antagonist": ("antagonist", "villain", "rival", "ex-fiancee", "fiancee", "反派", "情敌"),
}


def _v21_role_category(name: str) -> Optional[str]:
    low = re.sub(r"[\s_\-]+", " ", str(name or "").lower()).strip()
    # Check specific multi-word / elder categories before substrings
    for cat in ("grandmother", "grandfather", "younger_brother", "antagonist", "matchmaker", "mc", "emperor", "father", "mother", "aunt", "uncle", "maid", "assistant", "guard", "nurse", "waiter", "guest"):
        for kw in _DISTINCT_ROLE_TAGS[cat]:
            if kw in low:
                if cat == "father" and ("grandfather" in low or "老爷子" in low):
                    continue
                if cat == "mother" and ("grandmother" in low or "老夫人" in low):
                    continue
                return cat
    return None


def _v21_is_coarse_placeholder(name: str) -> bool:
    s = str(name or "").strip()
    if not s:
        return True
    up = re.sub(r"[\s\-]+", "_", s.upper())
    if up in _COARSE_ROLE_PLACEHOLDERS or up.replace("CHAR_", "") in _COARSE_ROLE_PLACEHOLDERS:
        return True
    low = re.sub(r"[\s_\-]+", " ", s.lower()).strip()
    return low in _GENERIC_LEAD_PLACEHOLDERS or low in _GENERIC_TITLE_PLACEHOLDERS


def _v21_to_pinyin_tokens(text: str) -> List[str]:
    s = re.sub(r"\(.*?\)|（.*?）", " ", str(text or ""))
    # Strip common titles before romanizing
    for t_rm in ("doctor", "dr.", "dr", "ceo", "president", "prince", "crown", "miss", "mr.", "mr", "mrs", "ms", "lady", "lord", "master", "医生", "大夫", "总裁", "总", "小姐", "先生", "王爷", "殿下", "少爷", "夫人", "太太"):
        s = re.sub(rf"(?i)\b{re.escape(t_rm)}\b", " ", s) if t_rm.isascii() else s.replace(t_rm, " ")
    s = s.strip()
    tokens: List[str] = []
    try:
        from pypinyin import lazy_pinyin
        # Split into Chinese runs and ASCII word runs
        for part in re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z]+", s):
            if "\u4e00" <= part[0] <= "\u9fff":
                tokens.extend([p.lower() for p in lazy_pinyin(part) if p.strip()])
            else:
                tokens.append(part.lower())
    except Exception:
        tokens = [w.lower() for w in re.findall(r"[a-zA-Z]+|[\u4e00-\u9fff]", s)]
    return [t for t in tokens if t]


def _v21_distinct_in_script_names(
    name_a: str,
    name_b: str,
    all_zh_blob: str,
    both_lead_tagged: bool = False,
    voice_cos: Optional[float] = None,
) -> bool:
    """
    Returns True if BOTH names represent distinct named characters that BOTH explicitly appear
    in the movie's Chinese dialogue with non-overlapping given names (e.g. '江晚' vs '江莹莹', '司意绵' vs '宁悠').
    Prevents merging sisters/brothers who share a surname or scene reaction shots!
    """
    if not all_zh_blob or _v21_is_coarse_placeholder(name_a) or _v21_is_coarse_placeholder(name_b):
        return False
    if _v21_role_category(name_a) or _v21_role_category(name_b):
        return False
    if _v21_names_are_aliases(name_a, name_b):
        return False
    ta = _v21_to_pinyin_tokens(name_a)
    tb = _v21_to_pinyin_tokens(name_b)
    if not ta or not tb:
        return False

    # Extract given-name syllables (strip 1st surname syllable when >=2 non-reduplicated syllables)
    ja, jb = "".join(ta), "".join(tb)
    ga_toks = ta if (len(ta) == 1 or (len(ta) == 2 and ta[0] == ta[1])) else ta[1:]
    gb_toks = tb if (len(tb) == 1 or (len(tb) == 2 and tb[0] == tb[1])) else tb[1:]
    ga = "".join(ga_toks)
    gb = "".join(gb_toks)
    if ga == gb or ga in gb or gb in ga or (ga_toks[-1] == gb_toks[-1]):
        return False

    zh_a = "".join(re.findall(r"[\u4e00-\u9fff]+", name_a))
    zh_b = "".join(re.findall(r"[\u4e00-\u9fff]+", name_b))

    # Build sliding-window pinyin index over all Chinese runs in the script (cached per blob length)
    blob_key = len(all_zh_blob)
    if getattr(_v21_distinct_in_script_names, "_cache_key", None) != blob_key:
        try:
            from pypinyin import lazy_pinyin
            py_freq: Dict[str, int] = Counter()
            for run in re.findall(r"[\u4e00-\u9fff]{2,}", all_zh_blob):
                r_py = [p.lower() for p in lazy_pinyin(run)]
                n_r = len(r_py)
                for L in (2, 3):
                    for idx_w in range(0, n_r - L + 1):
                        py_freq["".join(r_py[idx_w : idx_w + L])] += 1
            _v21_distinct_in_script_names._cache_key = blob_key
            _v21_distinct_in_script_names._py_freq = py_freq
        except Exception:
            _v21_distinct_in_script_names._cache_key = blob_key
            _v21_distinct_in_script_names._py_freq = {}
    py_freq = getattr(_v21_distinct_in_script_names, "_py_freq", {})

    def _in_script(zh_s: str, full_py: str, given_py: str, given_toks: List[str]) -> bool:
        if len(zh_s) >= 2:
            return all_zh_blob.count(zh_s) >= 1
        if py_freq.get(full_py, 0) >= 1:
            return True
        if len(given_toks) >= 2 and py_freq.get(given_py, 0) >= 1:
            return True
        return False

    in_a = _in_script(zh_a, ja, ga, ga_toks)
    in_b = _in_script(zh_b, jb, gb, gb_toks)

    # Same surname + zero shared given-name syllables = siblings/cousins (e.g. 'Jiang Wan' vs 'Jiang Yingying', 'Si Yimian' vs 'Si Ningyou')
    # UNLESS both are Stage-2b primary lead fragments with high CAM++ voice identity (e.g. hallucinated 'Si Wan' or '贺郁川' for the lead)!
    if len(ta) >= 2 and len(tb) >= 2 and ta[0] == tb[0] and ga != gb and not (ga in gb or gb in ga):
        base_a = jb[: len(jb) // 2] if (len(jb) >= 4 and len(jb) % 2 == 0 and jb[: len(jb) // 2] == jb[len(jb) // 2 :]) else ""
        base_b = ja[: len(ja) // 2] if (len(ja) >= 4 and len(ja) % 2 == 0 and ja[: len(ja) // 2] == ja[len(ja) // 2 :]) else ""
        if not (base_a and ja.endswith(base_a)) and not (base_b and jb.endswith(base_b)):
            if not (both_lead_tagged and (voice_cos is not None and voice_cos >= 0.72)):
                return True

    return bool(in_a and in_b)


def _v21_names_are_aliases(name_a: str, name_b: str) -> bool:
    """General bilingual / pinyin / given-name / reduplicated-nickname / numbered-role alias detector."""
    ra = re.sub(r"\s+", " ", str(name_a or "").strip())
    rb = re.sub(r"\s+", " ", str(name_b or "").strip())
    if not ra or not rb:
        return False
    if ra.lower() == rb.lower():
        return True

    cat_a = _v21_role_category(ra)
    cat_b = _v21_role_category(rb)
    if cat_a and cat_b:
        if cat_a != cat_b:
            return False
        # Do NOT treat distinct English words 'maid' vs 'servant' vs 'housekeeper' as automatic name aliases
        if cat_a == "maid":
            la, lb = re.sub(r"\d+", "", ra.lower()).strip(), re.sub(r"\d+", "", rb.lower()).strip()
            maid_syn = ({"maid", "丫鬟"}, {"servant", "佣人", "下人"}, {"housekeeper", "nanny", "王妈", "嬷嬷"})
            for grp in maid_syn:
                if (la in grp) != (lb in grp) and (any(la in g for g in maid_syn) and any(lb in g for g in maid_syn)):
                    return False
        nums_a = re.findall(r"\d+", ra)
        nums_b = re.findall(r"\d+", rb)
        if cat_a == "guest" and nums_a and nums_b and nums_a != nums_b:
            return False
        return True
    if cat_a or cat_b:
        return False

    ta = _v21_to_pinyin_tokens(ra)
    tb = _v21_to_pinyin_tokens(rb)
    if not ta or not tb:
        return False
    ja = "".join(ta)
    jb = "".join(tb)
    if ja == jb:
        return True
    # Given-name / reduplicated nickname match (e.g. 'Si Yimian' <-> 'Mianmian', '司意绵' <-> '绵绵', 'Song Tinghuan' <-> '欢欢')
    if len(ja) >= 4 and len(jb) >= 4:
        if ja.endswith(jb) or jb.endswith(ja):
            return True
        if len(jb) % 2 == 0 and jb[: len(jb) // 2] == jb[len(jb) // 2 :] and len(jb) // 2 >= 2 and ja.endswith(jb[: len(jb) // 2]):
            return True
        if len(ja) % 2 == 0 and ja[: len(ja) // 2] == ja[len(ja) // 2 :] and len(ja) // 2 >= 2 and jb.endswith(ja[: len(ja) // 2]):
            return True
    if len(ta) >= 2 and len(tb) >= 2:
        # Reduplicated last syllable nickname: ["si","yi","mian"] <-> ["mian","mian"]
        if len(tb) == 2 and tb[0] == tb[1] and tb[0] == ta[-1]:
            return True
        if len(ta) == 2 and ta[0] == ta[1] and ta[0] == tb[-1]:
            return True
        # Shared 2-syllable given name: ["he","nan","xian"] <-> ["nan","xian"]
        if ta[-2:] == tb[-2:] and len("".join(ta[-2:])) >= 4:
            return True
        # Title + Surname match: "Doctor He" / "鹤医生" / "贺总" -> single surname syllable matching 1st syllable of full name
    # Title + surname check (e.g. "Doctor He" / "Dr. He" / "鹤医生" / "贺总" <-> "He Sizhen" / "贺南弦")
    has_title_a = any(k in ra.lower() for k in ("doctor", "dr", "ceo", "prince", "miss", "mr")) or any(k in ra for k in ("医生", "总", "小姐", "先生", "王爷"))
    has_title_b = any(k in rb.lower() for k in ("doctor", "dr", "ceo", "prince", "miss", "mr")) or any(k in rb for k in ("医生", "总", "小姐", "先生", "王爷"))
    if has_title_a and not has_title_b and len(ta) == 1 and len(tb) >= 2 and ta[0] == tb[0]:
        return True
    if has_title_b and not has_title_a and len(tb) == 1 and len(ta) >= 2 and tb[0] == ta[0]:
        return True
    return False


def _v21_load_cue_voiceprints(cues: List[Dict[str, Any]], work_dir: str) -> Dict[int, np.ndarray]:
    """Maps cached Stage 2 CAM++ 192-dim embeddings (`stage2_campp_embs_*.npz`) onto post-merge cues by temporal overlap."""
    v_embs: Dict[int, np.ndarray] = {}
    if not work_dir or not os.path.isdir(work_dir):
        return v_embs
    turn_files = sorted(glob.glob(os.path.join(work_dir, "spoken_turns_*.json")))
    emb_files = sorted(glob.glob(os.path.join(work_dir, "stage2_campp_embs_*.npz")))
    if not emb_files:
        return v_embs
    try:
        ez = np.load(emb_files[-1])
        raw_emb_map = {int(idx): vec for idx, vec in zip(ez["idxs"], ez["embs"])}
        if turn_files:
            raw_turns = json.load(open(turn_files[-1], "r", encoding="utf-8")).get("cues", [])
            if len(raw_turns) == len(cues):
                for i, c in enumerate(cues):
                    if i in raw_emb_map:
                        v = np.asarray(raw_emb_map[i], dtype=np.float32)
                        nrm = float(np.linalg.norm(v))
                        if nrm > 1e-6:
                            v_embs[int(c["id"])] = v / nrm
                return v_embs
            r_starts = np.array([float(rt["start"]) for rt in raw_turns], dtype=np.float32)
            r_ends = np.array([float(rt["end"]) for rt in raw_turns], dtype=np.float32)
            for c in cues:
                cid = int(c["id"])
                cs, ce = float(c["start"]), float(c["end"])
                ovs = np.minimum(ce, r_ends) - np.maximum(cs, r_starts)
                hits = np.where(ovs > 0.08)[0]
                vecs = [(float(ovs[h]), raw_emb_map[int(h)]) for h in hits if int(h) in raw_emb_map]
                if vecs:
                    w_sum = sum(w * np.asarray(v, dtype=np.float32) for w, v in vecs)
                    nrm = float(np.linalg.norm(w_sum))
                    if nrm > 1e-6:
                        v_embs[cid] = (w_sum / nrm).astype(np.float32)
        elif len(raw_emb_map) <= len(cues):
            for i, c in enumerate(cues):
                if i in raw_emb_map:
                    v = np.asarray(raw_emb_map[i], dtype=np.float32)
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-6:
                        v_embs[int(c["id"])] = v / nrm
    except Exception as e:
        print(f"  [v21.2 CAM++ Loader] Warning: {e}", flush=True)
    return v_embs


def _v21_load_or_sample_faces(cues: List[Dict[str, Any]], work_dir: str) -> Tuple[Dict[int, np.ndarray], Dict[int, float], Dict[int, str]]:
    """
    Loads or fast-samples InsightFace ArcFace embeddings + visual ages on representative anchor cues
    using DirectML GPU (`DmlExecutionProvider`, cached in `work_dir/v21_face_anchors_<N>.npz`).
    """
    f_embs: Dict[int, np.ndarray] = {}
    f_ages: Dict[int, float] = {}
    f_gens: Dict[int, str] = {}
    if not work_dir or not os.path.isdir(work_dir):
        return f_embs, f_ages, f_gens

    cache_npz = os.path.join(work_dir, f"v21_face_anchors_{len(cues)}.npz")
    if os.path.isfile(cache_npz):
        try:
            d = np.load(cache_npz, allow_pickle=True)
            for cid_i, vec, age, gen in zip(d["f_ids"], d["f_vecs"], d["f_ages"], d["f_gens"]):
                f_embs[int(cid_i)] = np.asarray(vec, dtype=np.float32)
                f_ages[int(cid_i)] = float(age)
                f_gens[int(cid_i)] = str(gen)
            return f_embs, f_ages, f_gens
        except Exception:
            pass

    clip_cands = sorted(glob.glob(os.path.join(work_dir, "clip_v8*.mp4")))
    if not clip_cands:
        return f_embs, f_ages, f_gens
    clip_mp4 = clip_cands[-1]

    # Sample up to 14 longest/cleanest cues per raw character_name so 30-min clips take only ~2-4s on DirectML!
    by_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in cues:
        by_raw[str(c.get("character_name", ""))].append(c)
    sample_cues: List[Dict[str, Any]] = []
    for _, clist in by_raw.items():
        ranked = sorted(clist, key=lambda x: float(x.get("voiced_sec", x["end"] - x["start"])), reverse=True)[:14]
        sample_cues.extend(ranked)
    sample_cues.sort(key=lambda x: float(x["start"]))

    # Run DirectML InsightFace inside an isolated short-lived subprocess so 100% of DirectX12 GPU VRAM
    # is released back to Windows WDDM before Stage 4 PyTorch VoxCPM2 CUDAGraph allocates 8 GB VRAM!
    try:
        import subprocess
        req_json = os.path.join(work_dir, f"_v21_face_req_{len(cues)}.json")
        with open(req_json, "w", encoding="utf-8") as rf:
            json.dump(
                {"clip_mp4": clip_mp4, "cache_npz": cache_npz, "items": [(int(c["id"]), 0.5 * (float(c["start"]) + float(c["end"]))) for c in sample_cues]},
                rf,
            )
        worker_code = (
            "import cv2, json, sys, numpy as np\n"
            "from insightface.app import FaceAnalysis\n"
            "cfg = json.load(open(sys.argv[1], encoding='utf-8'))\n"
            "app = FaceAnalysis(name='buffalo_l', providers=['DmlExecutionProvider', 'CPUExecutionProvider'])\n"
            "app.prepare(ctx_id=0, det_size=(320, 320))\n"
            "cap = cv2.VideoCapture(cfg['clip_mp4'])\n"
            "f_ids, f_vecs, f_ages, f_gens = [], [], [], []\n"
            "for cid, mid in cfg['items']:\n"
            "    cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000.0)\n"
            "    ok, frm = cap.read()\n"
            "    if not ok or frm is None: continue\n"
            "    fh, fw = frm.shape[:2]\n"
            "    crop = frm[:int(fh * 0.80), :]\n"
            "    if fw > 540: crop = cv2.resize(crop, (540, int(crop.shape[0] * (540.0 / fw))), interpolation=cv2.INTER_AREA)\n"
            "    ch_h = crop.shape[0]\n"
            "    faces = [fc for fc in app.get(crop) if float(getattr(fc, 'det_score', 0.0)) >= 0.62 and (fc.bbox[3] - fc.bbox[1]) >= ch_h * 0.11]\n"
            "    if not faces: continue\n"
            "    faces.sort(key=lambda fc: (fc.bbox[2]-fc.bbox[0])*(fc.bbox[3]-fc.bbox[1]), reverse=True)\n"
            "    a0 = (faces[0].bbox[2]-faces[0].bbox[0])*(faces[0].bbox[3]-faces[0].bbox[1])\n"
            "    a1 = (faces[1].bbox[2]-faces[1].bbox[0])*(faces[1].bbox[3]-faces[1].bbox[1]) if len(faces) > 1 else 0.0\n"
            "    if len(faces) == 1 or a0 >= 1.65 * a1:\n"
            "        emb = np.asarray(faces[0].embedding, dtype=np.float32)\n"
            "        nrm = float(np.linalg.norm(emb))\n"
            "        if nrm > 1e-6:\n"
            "            f_ids.append(int(cid)); f_vecs.append((emb / nrm).astype(np.float32))\n"
            "            f_ages.append(float(getattr(faces[0], 'age', 28.0)))\n"
            "            f_gens.append('MALE' if int(getattr(faces[0], 'gender', 0)) == 1 else 'FEMALE')\n"
            "cap.release()\n"
            "np.savez(cfg['cache_npz'], f_ids=np.array(f_ids, dtype=np.int32), "
            "f_vecs=np.stack(f_vecs) if f_vecs else np.zeros((0, 512), dtype=np.float32), "
            "f_ages=np.array(f_ages, dtype=np.float32), f_gens=np.array(f_gens))\n"
        )
        subprocess.run([sys.executable, "-c", worker_code, req_json], check=True)
        try:
            os.remove(req_json)
        except Exception:
            pass
        if os.path.isfile(cache_npz):
            d = np.load(cache_npz, allow_pickle=True)
            for cid_i, vec, age, gen in zip(d["f_ids"], d["f_vecs"], d["f_ages"], d["f_gens"]):
                f_embs[int(cid_i)] = np.asarray(vec, dtype=np.float32)
                f_ages[int(cid_i)] = float(age)
                f_gens[int(cid_i)] = str(gen)
    except Exception as e:
        print(f"  [v21.2 Face Sampler] Warning: {e}", flush=True)
    return f_embs, f_ages, f_gens


def _v21_infer_age_tier(char_name: str, char_id: str, face_ages: List[float]) -> str:
    txt = f"{char_name} {char_id}".lower()
    for kw in _SENIOR_KEYWORDS:
        if kw in txt and "crown prince" not in txt and "young" not in txt and "little" not in txt:
            return "SENIOR"
    for kw in _YOUNG_KEYWORDS:
        if kw in txt:
            return "YOUNG"
    if len(face_ages) >= 3:
        med = float(np.median(face_ages))
        if med >= 46.0:
            return "SENIOR"
        if med <= 25.0:
            return "YOUNG"
    return "ADULT"


def _v21_stage2c_one_voice_per_character(cues: List[Dict[str, Any]], work_dir: str = "", cast_bible_path: str = "") -> List[Dict[str, Any]]:
    """
    v21.2 End-to-End Biometric + Script Speaker Unification, Exclusive Lead Reservation,
    Age-Tier Voice Routing, Voiceprint-Matched Acoustic Guard, and Cross-Part Cast Bible.
    """
    import khmer_dub_pro_cli as k

    if not cues:
        return cues

    if not cast_bible_path:
        cast_bible_path = os.environ.get("V21_CAST_BIBLE_PATH", "")

    lock_data = k.load_confirmations_lockfile(work_dir) if work_dir else {}
    char_voices_ov = lock_data.get("character_voices") or {}
    char_genders_ov = lock_data.get("character_genders") or {}

    v_embs = _v21_load_cue_voiceprints(cues, work_dir)
    f_embs, f_ages, f_gens = _v21_load_or_sample_faces(cues, work_dir)
    all_zh_blob = "\n".join(str(c.get("chinese", "")) for c in cues)

    # Record Stage 2b's coarse role hint (`HEROINE_FEMALE`, `CEO_MALE`, etc.) BEFORE modifying actor_role
    for c in cues:
        c["_s2b_role"] = str(c.get("actor_role", "")).upper()
        raw_nm = str(c.get("character_name", "")).strip() or str(c.get("character_id", "")).replace("CHAR_", "")
        c["character_name"] = raw_nm
        if not c.get("character_id"):
            # Keep distinct housekeeper/aunt modifiers before normalizing
            nm_norm = k._norm_char_name(raw_nm)
            c["character_id"] = f"CHAR_{nm_norm.upper().replace(' ', '_')}"

    # --------------------------------------------------------------------------
    # 1. DETERMINE INITIAL ACOUSTIC + LLM MAJORITY GENDER PER RAW CHARACTER
    #    (Fixes tie-break bug where male guards defaulted to FEMALE!)
    # --------------------------------------------------------------------------
    def _compute_char_genders(cue_list: List[Dict[str, Any]]) -> Dict[str, str]:
        votes: Dict[str, Dict[str, float]] = {}
        llm_votes: Dict[str, Dict[str, int]] = {}
        for c in cue_list:
            cid = c["character_id"]
            v = votes.setdefault(cid, {"MALE": 0.0, "FEMALE": 0.0})
            lv = llm_votes.setdefault(cid, {"MALE": 0, "FEMALE": 0})
            lg = str(c.get("llm_gender", "")).upper()
            if lg in ("MALE", "FEMALE"):
                v[lg] += 1.5
                lv[lg] += 1
            pm = float(c.get("p_male_raw", c.get("p_male", 0.5)) or 0.5)
            pf = float(c.get("p_female_raw", c.get("p_female", 0.5)) or 0.5)
            vsec = float(c.get("voiced_sec", 0.35) or 0.35)
            if vsec >= 0.25 and pf >= 0.72:
                v["FEMALE"] += 2.6 * min(1.5, vsec)
            elif vsec >= 0.25 and pm >= 0.72:
                v["MALE"] += 2.6 * min(1.5, vsec)
            else:
                g0 = str(c.get("locked_gender", "")).upper()
                if g0 in ("MALE", "FEMALE"):
                    v[g0] += 0.4
        out_g: Dict[str, str] = {}
        for cid, v in votes.items():
            if cid in char_genders_ov and char_genders_ov[cid] in ("MALE", "FEMALE"):
                out_g[cid] = char_genders_ov[cid]
            elif abs(v["FEMALE"] - v["MALE"]) > 0.25:
                out_g[cid] = "FEMALE" if v["FEMALE"] > v["MALE"] else "MALE"
            else:
                lv = llm_votes[cid]
                out_g[cid] = "MALE" if lv["MALE"] > lv["FEMALE"] else "FEMALE"
        return out_g

    # Pre-split mixed-gender role buckets ONCE at entry (e.g. Master of Ceremonies containing female Matchmaker shouts + male MC shouts!)
    by_init_cid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in cues:
        by_init_cid[c["character_id"]].append(c)
    for cid0, clist0 in list(by_init_cid.items()):
        hi_m = [x for x in clist0 if float(x.get("voiced_sec", 0.0) or 0.0) >= 0.45 and float(x.get("p_male_raw", 0.5) or 0.5) >= 0.82]
        hi_f = [x for x in clist0 if float(x.get("voiced_sec", 0.0) or 0.0) >= 0.45 and float(x.get("p_female_raw", 0.5) or 0.5) >= 0.82]
        if len(hi_m) >= 2 and len(hi_f) >= 2:
            nm0 = str(clist0[0].get("character_name", "")).lower()
            keep_g = "MALE" if ("ceremon" in nm0 or "father" in nm0 or "guard" in nm0 or len(hi_m) >= len(hi_f)) else "FEMALE"
            if any(w in nm0 for w in ("mother", "aunt", "maid", "servant", "matchmaker", "sister")):
                keep_g = "FEMALE"
            for x in clist0:
                pm_x = float(x.get("p_male_raw", 0.5) or 0.5)
                pf_x = float(x.get("p_female_raw", 0.5) or 0.5)
                if keep_g == "MALE" and pf_x >= 0.78:
                    if "ceremon" in nm0 and "CHAR_MATCHMAKER" in by_init_cid:
                        x["character_id"] = "CHAR_MATCHMAKER"
                        x["character_name"] = "Matchmaker"
                    else:
                        x["character_id"] = "CHAR_SUPPORTING_FEMALE"
                        x["character_name"] = "Supporting Female"
                    x["llm_gender"] = "FEMALE"
                    x["locked_gender"] = "FEMALE"
                elif keep_g == "FEMALE" and pm_x >= 0.78:
                    x["character_id"] = "CHAR_SUPPORTING_MALE"
                    x["character_name"] = "Supporting Male"
                    x["llm_gender"] = "MALE"
                    x["locked_gender"] = "MALE"

    char_maj = _compute_char_genders(cues)

    def _build_centroids(cue_list: List[Dict[str, Any]], c_maj: Dict[str, str]):
        v_c: Dict[str, np.ndarray] = {}
        f_c: Dict[str, np.ndarray] = {}
        a_c: Dict[str, List[float]] = defaultdict(list)
        by_c: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in cue_list:
            by_c[c["character_id"]].append(c)
        for cid, clist in by_c.items():
            vs = [v_embs[int(c["id"])] for c in clist if int(c["id"]) in v_embs and float(c.get("voiced_sec", 0.5) or 0.5) >= 0.48]
            if not vs:
                vs = [v_embs[int(c["id"])] for c in clist if int(c["id"]) in v_embs]
            if vs:
                m = np.mean(np.stack(vs), axis=0)
                nrm = float(np.linalg.norm(m))
                if nrm > 1e-6:
                    v_c[cid] = m / nrm
            g_exp = c_maj.get(cid, "FEMALE")
            fs = [f_embs[int(c["id"])] for c in clist if int(c["id"]) in f_embs and f_gens.get(int(c["id"])) == g_exp]
            ages = [f_ages[int(c["id"])] for c in clist if int(c["id"]) in f_ages and f_gens.get(int(c["id"])) == g_exp]
            if fs:
                mf = np.mean(np.stack(fs), axis=0)
                fn = float(np.linalg.norm(mf))
                if fn > 1e-6:
                    f_c[cid] = mf / fn
            a_c[cid] = ages
        return by_c, v_c, f_c, a_c

    by_cid, char_v_cent, char_f_cent, char_f_ages = _build_centroids(cues, char_maj)

    # Identify preliminary primary lead per gender (highest non-elder, non-subordinate turns with lead role votes)
    def _find_prelim_lead(gender: str) -> Optional[str]:
        cands = []
        for cid, clist in by_cid.items():
            if char_maj.get(cid) != gender:
                continue
            nm = clist[0].get("character_name", "")
            if _v21_is_coarse_placeholder(nm):
                continue
            cat = _v21_role_category(nm)
            if cat in ("father", "grandfather", "mother", "grandmother", "aunt", "uncle", "emperor", "maid", "assistant", "guard", "matchmaker", "mc", "nurse", "waiter", "guest"):
                continue
            lead_v = sum(1 for c in clist if c.get("_s2b_role") in ("HEROINE_FEMALE", "CEO_MALE"))
            cands.append((lead_v * 2 + len(clist), len(clist), cid))
        if not cands:
            for cid, clist in by_cid.items():
                if char_maj.get(cid) == gender:
                    cands.append((len(clist), len(clist), cid))
        return max(cands)[2] if cands else None

    prelim_lead_f = _find_prelim_lead("FEMALE")
    prelim_lead_m = _find_prelim_lead("MALE")

    # --------------------------------------------------------------------------
    # 2. FIX FALSE ELDER KINSHIP HALLUCINATIONS, SELF-VOCATIVES & SUBORDINATE REPLIES
    # --------------------------------------------------------------------------
    # 2a. Hallucinated "Grandfather" bucket repair (e.g. younger brother calling lead '我哥' + lead's own scene turns)
    n_kin_repairs = 0
    for cid in list(by_cid.keys()):
        clist = by_cid[cid]
        nm = str(clist[0].get("character_name", ""))
        cat = _v21_role_category(nm)
        if cat == "grandfather":
            zh_joined = " ".join(str(c.get("chinese", "")) for c in clist)
            calls_older_bro = ("我哥" in zh_joined or "亲弟弟" in zh_joined or "哥，" in zh_joined)
            no_grandpa_in_script = ("爷爷" not in all_zh_blob and "外公" not in all_zh_blob and "老爷子" not in all_zh_blob)
            med_age = float(np.median(char_f_ages[cid])) if len(char_f_ages[cid]) >= 3 else 50.0
            if calls_older_bro and (no_grandpa_in_script or med_age < 38.0):
                # Split into contiguous scene blocks (gap > 4.0s): any block matching prelim_lead_m's voiceprint (>=0.74)
                # that talks ABOUT the brother in 3rd person goes back to prelim_lead_m; remaining blocks become Younger Brother!
                lead_v = char_v_cent.get(prelim_lead_m) if prelim_lead_m else None
                blocks: List[List[Dict[str, Any]]] = []
                for c in clist:
                    if blocks and (float(c["start"]) - float(blocks[-1][-1]["end"])) > 4.0:
                        blocks.append([])
                    elif not blocks:
                        blocks.append([])
                    blocks[-1].append(c)
                for blk in blocks:
                    blk_vs = [v_embs[int(x["id"])] for x in blk if int(x["id"]) in v_embs]
                    blk_zh = " ".join(str(x.get("chinese", "")) for x in blk)
                    blk_cos_lead = -1.0
                    if blk_vs and lead_v is not None:
                        bv = np.mean(np.stack(blk_vs), axis=0)
                        bn = float(np.linalg.norm(bv))
                        if bn > 1e-6:
                            blk_cos_lead = float(np.dot(bv / bn, lead_v))
                    if prelim_lead_m and blk_cos_lead >= 0.74 and "我哥" not in blk_zh and "亲弟弟" not in blk_zh:
                        lead_nm = by_cid[prelim_lead_m][0]["character_name"]
                        for x in blk:
                            x["character_id"] = prelim_lead_m
                            x["character_name"] = lead_nm
                            n_kin_repairs += 1
                    else:
                        for x in blk:
                            x["character_id"] = "CHAR_YOUNGER_BROTHER"
                            x["character_name"] = "Younger Brother"
                            n_kin_repairs += 1

        # 2b. Generic "Aunt" bucket containing Heroine's own scene blocks (self-vocative '小姨...' or high voice+face match to Heroine)
        elif cat == "aunt" and prelim_lead_f and prelim_lead_f in char_v_cent:
            lead_vf = char_v_cent[prelim_lead_f]
            lead_ff = char_f_cent.get(prelim_lead_f)
            lead_nm_f = by_cid[prelim_lead_f][0]["character_name"]
            blocks_f: List[List[Dict[str, Any]]] = []
            for c in clist:
                if blocks_f and (float(c["start"]) - float(blocks_f[-1][-1]["end"])) > 4.0:
                    blocks_f.append([])
                elif not blocks_f:
                    blocks_f.append([])
                blocks_f[-1].append(c)
            for blk in blocks_f:
                blk_zh = " ".join(str(x.get("chinese", "")) for x in blk)
                calls_aunt_2p = any(
                    str(x.get("chinese", "")).strip().startswith(("小姨", "姑姑", "阿姨", "舅妈", "姨妈"))
                    for x in blk
                )
                # Check if preceding cue explicitly addressed a housekeeper ('王妈') or fiancée ('戚雪')
                first_id = int(blk[0]["id"])
                first_idx = next((i for i, q in enumerate(cues) if int(q["id"]) == first_id), 0)
                prev_zh = str(cues[first_idx - 1].get("chinese", "")) if first_idx > 0 else ""
                next_after_zh = ""
                last_id = int(blk[-1]["id"])
                last_idx = next((i for i, q in enumerate(cues) if int(q["id"]) == last_id), len(cues) - 1)
                if last_idx + 1 < len(cues):
                    next_after_zh = str(cues[last_idx + 1].get("chinese", ""))

                blk_vs = [v_embs[int(x["id"])] for x in blk if int(x["id"]) in v_embs]
                vc_lead = -1.0
                if blk_vs:
                    bv = np.mean(np.stack(blk_vs), axis=0)
                    bn = float(np.linalg.norm(bv))
                    if bn > 1e-6:
                        vc_lead = float(np.dot(bv / bn, lead_vf))
                blk_fs = [f_embs[int(x["id"])] for x in blk if int(x["id"]) in f_embs]
                fc_lead = -1.0
                if blk_fs and lead_ff is not None:
                    bf = np.mean(np.stack(blk_fs), axis=0)
                    bfn = float(np.linalg.norm(bf))
                    if bfn > 1e-6:
                        fc_lead = float(np.dot(bf / bfn, lead_ff))

                is_true_elder_speech = any(w in blk_zh for w in ("小姨夫", "大娘", "孩子都是过来人", "你这小胳膊小腿"))
                if not is_true_elder_speech and (calls_aunt_2p or (vc_lead >= 0.74 and (fc_lead >= 0.70 or fc_lead < 0))):
                    for x in blk:
                        x["character_id"] = prelim_lead_f
                        x["character_name"] = lead_nm_f
                        n_kin_repairs += 1
                elif ("王妈" in prev_zh or "王妈" in next_after_zh or "大娘劝你" in blk_zh):
                    for x in blk:
                        x["character_id"] = "CHAR_HOUSEKEEPER_WANG"
                        x["character_name"] = "Housekeeper Wang Ma"
                        n_kin_repairs += 1
                elif ("我凭什么还要嫁给他" in blk_zh or ("你哥都已经" in blk_zh and "宝贝" in blk_zh)):
                    for x in blk:
                        x["character_id"] = "CHAR_EX_FIANCEE"
                        x["character_name"] = "Young Fiancee"
                        n_kin_repairs += 1
                else:
                    # Per-cue check inside mixed Aunt phone blocks (e.g. Aunt speaks #246-250, then Heroine replies #259!)
                    aunt_vc = char_v_cent.get(cid)
                    for x in blk:
                        xv = v_embs.get(int(x["id"]))
                        xf = f_embs.get(int(x["id"]))
                        xzh = str(x.get("chinese", ""))
                        if any(w in xzh for w in ("小姨夫", "大娘", "孩子都是过来人", "你这小胳膊小腿")):
                            continue
                        vc_l = float(np.dot(xv, lead_vf)) if xv is not None else -1.0
                        fc_l = float(np.dot(xf, lead_ff)) if (xf is not None and lead_ff is not None) else -1.0
                        if vc_l >= 0.76 and fc_l >= 0.74:
                            x["character_id"] = prelim_lead_f
                            x["character_name"] = lead_nm_f
                            n_kin_repairs += 1

    # 2c. Per-turn Subordinate Self-Address Guard ('属下在，王爷请吩咐' assigned to Prince/CEO) & Kinship Self-Vocative
    for i, c in enumerate(cues):
        if c.get("confirmed_by_user"):
            continue
        zh = str(c.get("chinese", "")).strip()
        cid = c["character_id"]
        nm = str(c.get("character_name", ""))
        is_subordinate_line = zh.startswith(("属下", "奴婢", "奴才", "卑职")) and any(t in zh for t in ("王爷", "殿下", "皇上", "总裁", "少爷", "小姐", "王妃"))
        is_lord_or_lead = (cid in (prelim_lead_m, prelim_lead_f)) or _v21_is_coarse_placeholder(nm) or ("prince" in nm.lower() or "王爷" in nm)
        if is_subordinate_line and is_lord_or_lead:
            g_cur = char_maj.get(cid, c.get("locked_gender", "MALE"))
            # Match to nearest subordinate/assistant/guard of same gender
            best_sub = None
            best_sc = -9.0
            ce_v = v_embs.get(int(c["id"]))
            for scid, slist in by_cid.items():
                if scid == cid or char_maj.get(scid) != g_cur:
                    continue
                scat = _v21_role_category(slist[0].get("character_name", ""))
                if scat in ("assistant", "guard", "maid"):
                    vc = float(np.dot(ce_v, char_v_cent[scid])) if (ce_v is not None and scid in char_v_cent) else 0.5
                    min_dt = min(abs(float(x["start"]) - float(c["start"])) for x in slist)
                    sc = vc + (0.25 if min_dt <= 120.0 else 0.0)
                    if sc > best_sc:
                        best_sc, best_sub = sc, scid
            if best_sub:
                c["character_id"] = best_sub
                c["character_name"] = by_cid[best_sub][0]["character_name"]
                n_kin_repairs += 1

    if n_kin_repairs:
        print(f"  [v21.2 Kinship & Address Repair] Repaired {n_kin_repairs} misattributed kinship/subordinate turn(s).", flush=True)

    # Rebuild centroids after kinship/address turn repairs
    char_maj = _compute_char_genders(cues)
    by_cid, char_v_cent, char_f_cent, char_f_ages = _build_centroids(cues, char_maj)

    # --------------------------------------------------------------------------
    # 3. ROUTE COARSE-ROLE PLACEHOLDERS (`CHAR_HEROINE_FEMALE`, `CHAR_CEO_MALE`,
    #    `CHAR_ELDER_MALE`, `CHAR_GENTLE_LADY_FEMALE`, `Heroine`, `Male Lead`, `Narrator`)
    #    ONTO REAL NAMED CHARACTERS BY VOICEPRINT + DIALOGUE CANNOT-LINK
    # --------------------------------------------------------------------------
    real_named_cids = [
        cid for cid, clist in by_cid.items()
        if not _v21_is_coarse_placeholder(clist[0].get("character_name", ""))
    ]
    placeholder_cids = [
        cid for cid in by_cid.keys()
        if cid not in real_named_cids
    ]

    n_ph_routed = 0
    if placeholder_cids and real_named_cids:
        for pcid in placeholder_cids:
            plist = by_cid[pcid]
            p_nm = str(plist[0].get("character_name", ""))
            g_p = char_maj.get(pcid, "FEMALE")
            same_g_reals = [rc for rc in real_named_cids if char_maj.get(rc) == g_p]
            if not same_g_reals:
                continue

            # Split placeholder turns into contiguous scene blocks (gap > 4.5s) and route each block
            # so a mixed bucket like `CHAR_ELDER_MALE` or `CHAR_GENTLE_LADY_FEMALE` routes accurately per scene!
            p_blocks: List[List[Dict[str, Any]]] = []
            for c in plist:
                if p_blocks and (float(c["start"]) - float(p_blocks[-1][-1]["end"])) > 4.5:
                    p_blocks.append([])
                elif not p_blocks:
                    p_blocks.append([])
                p_blocks[-1].append(c)

            is_explicit_lead_ph = (
                p_nm.upper() in ("HEROINE_FEMALE", "CEO_MALE")
                or p_nm.lower().strip() in ("heroine", "female lead", "male lead", "protagonist", "narrator", "王爷", "prince")
            )
            lead_target = _find_prelim_lead(g_p)

            for blk in p_blocks:
                t0_b, t1_b = float(blk[0]["start"]), float(blk[-1]["end"])
                blk_zh = " ".join(str(x.get("chinese", "")) for x in blk)
                # Find any real character actively conversing AGAINST this block within +-3.0s with contrasting voiceprint
                blk_vs = [v_embs[int(x["id"])] for x in blk if int(x["id"]) in v_embs]
                bv = None
                if blk_vs:
                    _m = np.mean(np.stack(blk_vs), axis=0)
                    _n = float(np.linalg.norm(_m))
                    if _n > 1e-6:
                        bv = _m / _n

                # Subordinate speech check (e.g. palace nanny saying '王妃/王爷' to the heroine!)
                speaks_to_royalty = any(w in blk_zh for w in ("只要王妃", "顺着王爷", "王妃听话", "少夫人", "老奴", "奴婢"))

                best_rc = None
                best_sc = -9.0
                for rc in same_g_reals:
                    rc_nm = by_cid[rc][0].get("character_name", "")
                    rc_cat = _v21_role_category(rc_nm)
                    if speaks_to_royalty and rc == lead_target:
                        continue
                    vc = float(np.dot(bv, char_v_cent[rc])) if (bv is not None and rc in char_v_cent) else None
                    # Check direct dialogue opposition against rc right around this block
                    opp_turns = [
                        q for q in cues
                        if q["character_id"] == rc and (t0_b - 2.5) <= float(q["start"]) <= (t1_b + 2.5)
                    ]
                    if opp_turns and (vc is not None and vc < 0.68):
                        continue
                    sc = (vc if vc is not None else 0.50)
                    if is_explicit_lead_ph and rc == lead_target and not speaks_to_royalty:
                        sc += 0.22
                    if speaks_to_royalty and rc_cat == "maid":
                        sc += 0.25
                    if sc > best_sc:
                        best_sc, best_rc = sc, rc

                if best_rc and (best_sc >= 0.56 or (is_explicit_lead_ph and best_rc == lead_target)):
                    target_nm = by_cid[best_rc][0]["character_name"]
                    for x in blk:
                        x["character_id"] = best_rc
                        x["character_name"] = target_nm
                        n_ph_routed += 1
                else:
                    # Never leave raw pipeline role IDs (`CHAR_ELDER_MALE`, `CHAR_GENTLE_LADY_FEMALE`, `CHAR_CEO_MALE`, `CHAR_HEROINE_FEMALE`)
                    # unrouted! Fall back to nearest scene-local (+-35s) active character of the same gender, or lead_target.
                    p_up = p_nm.strip().upper().replace(" ", "_")
                    if p_up in _COARSE_ROLE_PLACEHOLDERS:
                        near_cands = []
                        for rc in same_g_reals:
                            rc_nm = by_cid[rc][0].get("character_name", "")
                            if speaks_to_royalty and rc == lead_target:
                                continue
                            min_dt = min(abs(float(q["start"]) - t0_b) for q in by_cid[rc])
                            vc = float(np.dot(bv, char_v_cent[rc])) if (bv is not None and rc in char_v_cent) else 0.45
                            near_cands.append(((0.25 if min_dt <= 35.0 else 0.0) + vc, rc))
                        if near_cands:
                            fb_rc = max(near_cands)[1]
                            target_nm = by_cid[fb_rc][0]["character_name"]
                            for x in blk:
                                x["character_id"] = fb_rc
                                x["character_name"] = target_nm
                                n_ph_routed += 1

    if n_ph_routed:
        print(f"  [v21.2 Placeholder Unify] Routed {n_ph_routed} coarse-role/placeholder cue(s) onto canonical characters.", flush=True)

    # Rebuild centroids after placeholder routing
    char_maj = _compute_char_genders(cues)
    by_cid, char_v_cent, char_f_cent, char_f_ages = _build_centroids(cues, char_maj)

    # --------------------------------------------------------------------------
    # 4. BILINGUAL / PINYIN / PROMPT-CONTAMINATED / SAME-LEAD ALIAS UNIFICATION
    #    (With Strict Distinct-Role & Dialogue-Opposition Cannot-Link Guard!)
    # --------------------------------------------------------------------------
    # Detect A-B-A contrasting-voice dialogue opposition pairs (require >=2 clean occurrences so 1 noisy gasp never blocks real aliases!)
    aba_pair_counts: Counter = Counter()
    for i in range(1, len(cues) - 1):
        ca, cb, cc = cues[i - 1], cues[i], cues[i + 1]
        ida, idb, idc = ca["character_id"], cb["character_id"], cc["character_id"]
        if ida == idc and ida != idb:
            if float(ca.get("voiced_sec", 0.0) or 0.0) >= 0.50 and float(cb.get("voiced_sec", 0.0) or 0.0) >= 0.50:
                if (float(cb["start"]) - float(ca["end"]) <= 2.2) and (float(cc["start"]) - float(cb["end"]) <= 2.2):
                    va = v_embs.get(int(ca["id"]))
                    vb = v_embs.get(int(cb["id"]))
                    if va is not None and vb is not None and float(np.dot(va, vb)) < 0.45:
                        aba_pair_counts[(min(ida, idb), max(ida, idb))] += 1
    aba_cannot_link: Set[Tuple[str, str]] = set()
    for (pa_id, pb_id), cnt_aba in aba_pair_counts.items():
        if cnt_aba >= 2:
            aba_cannot_link.add((pa_id, pb_id))
            aba_cannot_link.add((pb_id, pa_id))

    # Rank characters by turns descending so canonical target is the primary character
    sorted_cids = sorted(by_cid.keys(), key=lambda k_id: len(by_cid[k_id]), reverse=True)
    parent = {cid: cid for cid in sorted_cids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Check if "江晚" / "Jiang Wan" is prompt-contaminated on this clip (0 occurrences of '江晚' in Chinese subtitles!)
    jiang_wan_in_script = ("江晚" in all_zh_blob or "小晚" in all_zh_blob or "江莹莹" in all_zh_blob)

    merge_log: Dict[str, str] = {}
    for i in range(len(sorted_cids)):
        for j in range(i + 1, len(sorted_cids)):
            ca, cb = _find(sorted_cids[i]), _find(sorted_cids[j])
            if ca == cb:
                continue
            if char_maj.get(ca) != char_maj.get(cb):
                continue
            if (ca, cb) in aba_cannot_link:
                continue

            list_a, list_b = by_cid[ca], by_cid[cb]
            nma = str(list_a[0].get("character_name", ca))
            nmb = str(list_b[0].get("character_name", cb))
            cat_a = _v21_role_category(nma)
            cat_b = _v21_role_category(nmb)

            # Never merge incompatible social/kinship roles (e.g. Maid vs Heroine, Father vs Grandfather, Mother vs Grandmother)
            if cat_a != cat_b and (cat_a is not None or cat_b is not None):
                continue
            vc = float(np.dot(char_v_cent[ca], char_v_cent[cb])) if (ca in char_v_cent and cb in char_v_cent) else None
            fc = float(np.dot(char_f_cent[ca], char_f_cent[cb])) if (ca in char_f_cent and cb in char_f_cent) else None
            lead_ratio_a = sum(1 for x in list_a if x.get("_s2b_role") in ("HEROINE_FEMALE", "CEO_MALE")) / max(1, len(list_a))
            lead_ratio_b = sum(1 for x in list_b if x.get("_s2b_role") in ("HEROINE_FEMALE", "CEO_MALE")) / max(1, len(list_b))

            # Never merge two distinct in-script named characters or siblings (e.g. '江晚' vs '江莹莹', '司意绵' vs '宁悠')!
            if _v21_distinct_in_script_names(
                nma, nmb, all_zh_blob,
                both_lead_tagged=(lead_ratio_a >= 0.55 and lead_ratio_b >= 0.55),
                voice_cos=vc,
            ):
                continue

            should_merge = False
            reason = ""

            # Rule 4a: Bilingual / Pinyin / Given-Name / Nickname / Role-Category Alias
            if _v21_names_are_aliases(nma, nmb):
                if (vc is None or vc >= 0.54) and (fc is None or fc >= 0.48):
                    should_merge = True
                    reason = f"alias({nmb}->{nma}, vc={vc if vc is not None else -1:.2f})"

            # Rule 4b: Prompt-contaminated "Jiang Wan" when '江晚' never appears in script
            if not should_merge and not jiang_wan_in_script:
                if ("jiang wan" in nma.lower() or "jiang wan" in nmb.lower() or "江绵绵" in (nma + nmb) or "jiang mian" in (nma + nmb).lower() or "si wan" in (nma + nmb).lower()):
                    if lead_ratio_a >= 0.50 and lead_ratio_b >= 0.50 and (vc is None or vc >= 0.62):
                        should_merge = True
                        reason = f"decontaminate_lead({nmb}->{nma}, vc={vc if vc is not None else -1:.2f})"

            # Rule 4c: Same-Gender Lead Fragmentation (both fragments tagged HEROINE_FEMALE/CEO_MALE by Stage 2b + strong CAM++ match!)
            if not should_merge and cat_a is None and cat_b is None:
                if lead_ratio_a >= 0.55 and lead_ratio_b >= 0.55 and (vc is not None and vc >= 0.66) and (fc is None or fc >= 0.54):
                    should_merge = True
                    reason = f"lead_bio_unify({nmb}->{nma}, vc={vc:.2f}, fc={fc if fc is not None else -1:.2f})"
                # High-confidence dual biometric match (both voice >= 0.78 AND face >= 0.72)
                elif vc is not None and fc is not None and vc >= 0.78 and fc >= 0.72:
                    should_merge = True
                    reason = f"dual_biometric({nmb}->{nma}, vc={vc:.2f}, fc={fc:.2f})"

            if should_merge:
                # Prefer real in-script name over prompt-contaminated "Jiang Wan" as canonical root!
                keep, drop = ca, cb
                if not jiang_wan_in_script and "jiang wan" in nma.lower() and "jiang wan" not in nmb.lower():
                    keep, drop = cb, ca
                parent[drop] = keep
                merge_log[f"{drop}({by_cid[drop][0]['character_name']})"] = f"{keep}({by_cid[keep][0]['character_name']}) [{reason}]"

    if merge_log:
        for c in cues:
            if not c.get("confirmed_by_user"):
                r_cid = _find(c["character_id"])
                if r_cid != c["character_id"]:
                    c["character_id"] = r_cid
                    c["character_name"] = by_cid[r_cid][0]["character_name"]
                    c["unified_split_alias"] = True
        print(f"  [v21.2 Bio+Alias Unify] Consolidated {len(merge_log)} split alias(es): {merge_log}", flush=True)

    # Rebuild centroids after entity unification
    char_maj = _compute_char_genders(cues)
    by_cid, char_v_cent, char_f_cent, char_f_ages = _build_centroids(cues, char_maj)

    # --------------------------------------------------------------------------
    # 5. SAME-SENTENCE CLAUSE UNITY + VOICEPRINT-MATCHED ACOUSTIC GENDER GUARD
    #    (Zero blind CHAR_*_ACOUSTIC single-word mid-sentence glitches!)
    # --------------------------------------------------------------------------
    term_punct = ("。", "！", "？", "!", "?")
    n_sent_fix = 0
    for i in range(1, len(cues)):
        prv, cur = cues[i - 1], cues[i]
        if prv["character_id"] == cur["character_id"] or cur.get("confirmed_by_user"):
            continue
        gap = float(cur["start"]) - float(prv["end"])
        if not (0.0 <= gap <= 0.42):
            continue
        if char_maj.get(prv["character_id"]) != char_maj.get(cur["character_id"]):
            continue
        si_p, si_c = int(prv.get("funasr_sent_idx", -1)), int(cur.get("funasr_sent_idx", -2))
        same_sent = (si_p >= 0 and si_p == si_c)
        unpunct = bool(prv.get("chinese", "").strip()) and not str(prv["chinese"]).strip().endswith(term_punct)
        vp, vc_e = v_embs.get(int(prv["id"])), v_embs.get(int(cur["id"]))
        pair_cos = float(np.dot(vp, vc_e)) if (vp is not None and vc_e is not None) else 0.0
        if (same_sent and pair_cos >= 0.56) or (unpunct and pair_cos >= 0.68):
            anchor = prv if len(by_cid[prv["character_id"]]) >= len(by_cid[cur["character_id"]]) else cur
            other = cur if anchor is prv else prv
            other["character_id"] = anchor["character_id"]
            other["character_name"] = anchor["character_name"]
            n_sent_fix += 1

    # Voiceprint-Matched Acoustic Gender Guard
    n_ac_m, n_ac_f = 0, 0
    for i, c in enumerate(cues):
        if c.get("confirmed_by_user"):
            continue
        cid = c["character_id"]
        cg = char_maj.get(cid, "FEMALE")
        vsec = float(c.get("voiced_sec", 0.0) or 0.0)
        pm = float(c.get("p_male_raw", c.get("p_male", 0.5)) or 0.5)
        pf = float(c.get("p_female_raw", c.get("p_female", 0.5)) or 0.5)
        if vsec < 0.46:
            continue
        ce_v = v_embs.get(int(c["id"]))
        own_cos = float(np.dot(ce_v, char_v_cent[cid])) if (ce_v is not None and cid in char_v_cent) else 0.0

        target_g = None
        if cg == "FEMALE" and pm >= 0.84 and (pm >= 0.85 or own_cos < 0.62):
            target_g = "MALE"
        elif cg == "MALE" and pf >= 0.84 and (pf >= 0.85 or own_cos < 0.62):
            target_g = "FEMALE"
        if not target_g:
            continue

        # Match this cue's CAM++ voiceprint to an EXISTING character of `target_g` (preferring scene-local +-75s!)
        best_cid, best_sc = None, -9.0
        t_cur = float(c["start"])
        for t_cid, t_list in by_cid.items():
            if char_maj.get(t_cid) != target_g:
                continue
            vc = float(np.dot(ce_v, char_v_cent[t_cid])) if (ce_v is not None and t_cid in char_v_cent) else 0.45
            min_dt = min(abs(float(x["start"]) - t_cur) for x in t_list)
            sc = vc + (0.14 if min_dt <= 75.0 else 0.0)
            if sc > best_sc:
                best_sc, best_cid = sc, t_cid

        if best_cid and best_sc >= 0.48:
            c["character_id"] = best_cid
            c["character_name"] = by_cid[best_cid][0]["character_name"]
        else:
            fb_cid = f"CHAR_SUPPORTING_{target_g}"
            c["character_id"] = fb_cid
            c["character_name"] = f"Supporting {target_g.title()}"
            char_maj[fb_cid] = target_g
        # Explicitly update llm_gender & locked_gender so subsequent _compute_char_genders keeps target_g!
        c["llm_gender"] = target_g
        c["locked_gender"] = target_g
        if target_g == "MALE":
            n_ac_m += 1
        else:
            n_ac_f += 1

    if n_sent_fix or n_ac_m or n_ac_f:
        print(f"  [v21.2 Continuity & Acoustic Guard] sent_unity={n_sent_fix} | voiceprint_matched_flips(M={n_ac_m}, F={n_ac_f})", flush=True)

    # Final refresh of character stats before voice casting
    char_maj = _compute_char_genders(cues)
    by_cid, char_v_cent, char_f_cent, char_f_ages = _build_centroids(cues, char_maj)

    # Recompute split_speakers_needed honestly (should be near-zero now that opposite-gender merges were routed!)
    for c in cues:
        c["split_speakers_needed"] = False
        c["cast_conflict"] = False
        c["conflict_reason"] = ""
        c["uncertain"] = False
        c["uncertainty_reason"] = ""

    n_split_rem = 0
    for cid, clist in by_cid.items():
        mg = char_maj[cid]
        for c in clist:
            vsec = float(c.get("voiced_sec", 0.0) or 0.0)
            pm = float(c.get("p_male_raw", 0.5) or 0.5)
            pf = float(c.get("p_female_raw", 0.5) or 0.5)
            if vsec >= 0.50 and ((mg == "FEMALE" and pm >= 0.85) or (mg == "MALE" and pf >= 0.85)):
                c["split_speakers_needed"] = True
                c["uncertain"] = True
                c["uncertainty_reason"] = f"Residual acoustic gender conflict in {cid}"
                n_split_rem += 1

    # --------------------------------------------------------------------------
    # 6. EXCLUSIVE LEAD LOCK + AGE-TIER CASTING + CROSS-PART SHARED CAST BIBLE
    # --------------------------------------------------------------------------
    bible: Dict[str, Any] = {"leads": {}, "characters": []}
    if cast_bible_path and os.path.isfile(cast_bible_path):
        try:
            bible = json.load(open(cast_bible_path, "r", encoding="utf-8"))
        except Exception:
            bible = {"leads": {}, "characters": []}

    stats: Dict[str, Dict[str, Any]] = {}
    for cid, clist in by_cid.items():
        nm = str(clist[0].get("character_name", cid))
        dur = sum(float(x.get("duration", float(x["end"]) - float(x["start"]))) for x in clist)
        lead_v = sum(1 for x in clist if x.get("_s2b_role") in ("HEROINE_FEMALE", "CEO_MALE"))
        age_tier = _v21_infer_age_tier(nm, cid, char_f_ages.get(cid, []))
        stats[cid] = {
            "n": len(clist),
            "dur": dur,
            "lead_votes": lead_v,
            "first": float(clist[0]["start"]),
            "name": nm,
            "gender": char_maj[cid],
            "age_tier": age_tier,
            "cat": _v21_role_category(nm),
        }

    # Build +-45s Scene Co-Occurrence Graph
    scene_neighbors: Dict[str, Set[str]] = {cid: set() for cid in stats}
    for i_c, ca in enumerate(cues):
        cid_a = ca["character_id"]
        t_a = float(ca["end"])
        for j_c in range(i_c + 1, len(cues)):
            cb = cues[j_c]
            if float(cb["start"]) - t_a > 45.0:
                break
            cid_b = cb["character_id"]
            if cid_a != cid_b:
                scene_neighbors[cid_a].add(cid_b)
                scene_neighbors[cid_b].add(cid_a)

    casting: Dict[str, str] = {}

    for gender in ("FEMALE", "MALE"):
        excl_lead_voice = V21_EXCLUSIVE_LEADS[gender]
        chars = [cid for cid, st in stats.items() if st["gender"] == gender]
        if not chars:
            continue

        # 6a. Apply explicit user lockfile overrides first
        for cid in chars:
            if cid in char_voices_ov and char_voices_ov[cid] in k.SAVED_VOICES:
                if k.SAVED_VOICES[char_voices_ov[cid]]["gender"] == gender:
                    casting[cid] = char_voices_ov[cid]

        # 6b. Select #1 Primary Lead for this gender (matching Shared Cast Bible lead first if present!)
        lead_cid = None
        bible_lead = (bible.get("leads") or {}).get(gender)
        if bible_lead:
            b_vc = np.asarray(bible_lead["v_cent"], dtype=np.float32) if bible_lead.get("v_cent") else None
            b_nm = bible_lead.get("name", "")
            # Priority 1: Direct / Pinyin name alias match to the Cast Bible lead!
            alias_matches = [
                cid for cid in chars
                if (cid == bible_lead.get("cid") or _v21_names_are_aliases(stats[cid]["name"], b_nm))
                and stats[cid]["cat"] not in ("father", "grandfather", "mother", "grandmother", "aunt", "uncle", "maid", "guard", "matchmaker", "mc")
            ]
            if alias_matches:
                lead_cid = max(alias_matches, key=lambda c_k: stats[c_k]["n"])
            elif b_vc is not None:
                # Priority 2: Strong CAM++ voiceprint match (>= 0.72) when renamed across parts (e.g. disguised identity),
                # NEVER matching a character with an incompatible in-script distinct name if they lack strong voice match!
                best_l, best_vc = None, -1.0
                for cid in chars:
                    if stats[cid]["cat"] in ("father", "grandfather", "mother", "grandmother", "aunt", "uncle", "maid", "guard", "matchmaker", "mc"):
                        continue
                    if cid in char_v_cent:
                        vc_l = float(np.dot(b_vc, char_v_cent[cid]))
                        if vc_l >= 0.74 and vc_l > best_vc:
                            best_vc, best_l = vc_l, cid
                if best_l:
                    lead_cid = best_l

        if lead_cid is None:
            # Pick character with the MOST spoken turns among non-elder/non-subordinate/non-antagonist characters,
            # giving priority to Stage 2b-confirmed leads (`lead_votes >= 3` or majority lead role) so a 5-min clip
            # where a supporting brother speaks 20 lines never steals `CEO_MALE` from a 10-line `CEO_*` lead!
            eligible_leads = [
                cid for cid in chars
                if stats[cid]["cat"] not in ("father", "grandfather", "mother", "grandmother", "aunt", "uncle", "emperor", "maid", "assistant", "guard", "matchmaker", "mc", "nurse", "waiter", "guest", "younger_brother", "antagonist")
                and stats[cid]["age_tier"] != "SENIOR"
            ]
            if not eligible_leads:
                eligible_leads = chars
            lead_cid = max(
                eligible_leads,
                key=lambda cid: (
                    1 if (stats[cid]["lead_votes"] >= max(3, int(0.5 * stats[cid]["n"]))) else 0,
                    stats[cid]["n"] + 2 * stats[cid]["lead_votes"],
                    stats[cid]["dur"],
                ),
            )

        # Lock Exclusive Lead Voice strictly to `lead_cid` ONLY!
        if lead_cid and excl_lead_voice in k.SAVED_VOICES and lead_cid not in casting:
            if bible_lead and lead_cid != bible_lead.get("cid") and not _v21_names_are_aliases(stats[lead_cid]["name"], bible_lead.get("name", "")):
                b_vc = np.asarray(bible_lead["v_cent"], dtype=np.float32) if bible_lead.get("v_cent") else None
                vc_chk = float(np.dot(b_vc, char_v_cent[lead_cid])) if (b_vc is not None and lead_cid in char_v_cent) else 0.0
                if vc_chk >= 0.74:
                    casting[lead_cid] = excl_lead_voice
                else:
                    lead_cid = None  # Real lead absent in this part -> reserve HEROINE_FEMALE/CEO_MALE unused!
            else:
                casting[lead_cid] = excl_lead_voice

        # 6c. Match recurring supporting characters from Shared Cast Bible (`cast_bible_v21.json`)
        used_supporting: Set[str] = {v for v in casting.values() if k.SAVED_VOICES.get(v, {}).get("gender") == gender}
        bible_chars = [bc for bc in (bible.get("characters") or []) if bc.get("gender") == gender and bc.get("voice") != excl_lead_voice]
        bible_cid_remap: Dict[str, Tuple[str, str]] = {}
        if bible_lead and lead_cid and casting.get(lead_cid) == excl_lead_voice and lead_cid != bible_lead.get("cid"):
            bible_cid_remap[lead_cid] = (bible_lead["cid"], bible_lead["name"])

        for cid in sorted(chars, key=lambda x: -stats[x]["n"]):
            if cid in casting or cid.startswith("CHAR_SUPPORTING_"):
                continue
            tier = stats[cid]["age_tier"]
            allowed_for_tier = set(V21_SUPPORTING_ORDER[gender][tier])
            best_bc, best_bsc = None, -9.0
            for bc in bible_chars:
                v_cand = bc.get("voice", "")
                if v_cand not in k.SAVED_VOICES or v_cand not in allowed_for_tier or v_cand == excl_lead_voice:
                    continue
                if _v21_distinct_in_script_names(stats[cid]["name"], bc.get("name", ""), all_zh_blob):
                    continue
                is_name_match = (cid == bc.get("cid") or _v21_names_are_aliases(stats[cid]["name"], bc.get("name", "")))
                vc_b = float(np.dot(np.asarray(bc["v_cent"], dtype=np.float32), char_v_cent[cid])) if (bc.get("v_cent") and cid in char_v_cent) else None
                if is_name_match and (vc_b is None or vc_b >= 0.50):
                    sc = 1.0 + (vc_b or 0.5)
                elif vc_b is not None and vc_b >= 0.78 and stats[cid]["cat"] == _v21_role_category(bc.get("name", "")):
                    sc = vc_b
                else:
                    continue
                if sc > best_bsc:
                    best_bsc, best_bc = sc, bc
            if best_bc and best_bc["voice"] not in used_supporting:
                casting[cid] = best_bc["voice"]
                used_supporting.add(best_bc["voice"])
                if cid != best_bc["cid"]:
                    bible_cid_remap[cid] = (best_bc["cid"], best_bc["name"])

        # 6d. Assign remaining supporting characters by Age Tier + Scene-Graph Coloring
        #     (Priority: SENIOR & YOUNG characters pick their dedicated age-tier voices first so ADULT doesn't starve them!)
        tier_priority = {"SENIOR": 0, "YOUNG": 1, "ADULT": 2}
        rem_chars = [cid for cid in chars if cid not in casting]
        rem_chars.sort(key=lambda cid: (tier_priority.get(stats[cid]["age_tier"], 2), -stats[cid]["n"], -stats[cid]["dur"], stats[cid]["first"]))

        usage_dur: Dict[str, float] = {v: 0.0 for v in k.SAVED_VOICES if k.SAVED_VOICES[v]["gender"] == gender and v != excl_lead_voice}
        for cid_done, v_done in casting.items():
            if v_done in usage_dur:
                usage_dur[v_done] += stats[cid_done]["dur"]

        for cid in rem_chars:
            tier = stats[cid]["age_tier"]
            tier_candidates = [v for v in V21_SUPPORTING_ORDER[gender][tier] if v in k.SAVED_VOICES and v != excl_lead_voice]
            unused_tier = [v for v in tier_candidates if v not in used_supporting]
            neighbor_voices = {casting[nb] for nb in scene_neighbors.get(cid, set()) if nb in casting}

            if unused_tier:
                chosen = unused_tier[0]
            else:
                # Voice-pool shortage (>7 supporting characters of same gender): share ONLY within age-compatible tier_candidates
                # using scene-graph coloring (never clashing with a +-45s neighbor and NEVER touching HEROINE_FEMALE / CEO_MALE!)
                chosen = min(
                    tier_candidates,
                    key=lambda v: (
                        1 if v in neighbor_voices else 0,
                        0 if V21_VOICE_AGE_TIERS.get(v) == tier else 1,
                        usage_dur.get(v, 0.0),
                    ),
                )
            casting[cid] = chosen
            used_supporting.add(chosen)
            usage_dur[chosen] = usage_dur.get(chosen, 0.0) + stats[cid]["dur"]

        # Canonicalize local part `character_id` onto Shared Cast Bible `cid` so multi-part reports stay unified!
        if bible_cid_remap:
            for c in cues:
                old_c = c["character_id"]
                if old_c in bible_cid_remap:
                    new_c, new_nm = bible_cid_remap[old_c]
                    c["character_id"] = new_c
                    c["character_name"] = new_nm
                    casting[new_c] = casting[old_c]
                    stats[new_c] = {**stats[old_c], "name": new_nm}
        if lead_cid and casting.get(lead_cid) == excl_lead_voice:
            if gender not in bible.setdefault("leads", {}):
                bible["leads"][gender] = {
                    "cid": lead_cid,
                    "name": stats[lead_cid]["name"],
                    "voice": excl_lead_voice,
                    "v_cent": char_v_cent[lead_cid].tolist() if lead_cid in char_v_cent else None,
                    "f_cent": char_f_cent[lead_cid].tolist() if lead_cid in char_f_cent else None,
                }
        existing_b_cids = {bc.get("cid") for bc in bible.setdefault("characters", [])}
        for cid in chars:
            if cid not in existing_b_cids and stats[cid]["n"] >= 3 and casting.get(cid) != excl_lead_voice:
                bible["characters"].append({
                    "cid": cid,
                    "name": stats[cid]["name"],
                    "gender": gender,
                    "age_tier": stats[cid]["age_tier"],
                    "voice": casting[cid],
                    "v_cent": char_v_cent[cid].tolist() if cid in char_v_cent else None,
                })

    if cast_bible_path:
        try:
            os.makedirs(os.path.dirname(cast_bible_path), exist_ok=True)
            with open(cast_bible_path, "w", encoding="utf-8") as bf:
                json.dump(bible, bf, ensure_ascii=False, indent=2)
        except Exception as be:
            print(f"  [v21.2 Cast Bible] Warning saving bible: {be}", flush=True)

    # Write clean voice_map.json and apply final voice metadata to every cue
    if work_dir:
        vm_path = os.path.join(work_dir, "voice_map.json")
        try:
            with open(vm_path, "w", encoding="utf-8") as vmf:
                json.dump({cid: k.SAVED_VOICES[r]["file"] for cid, r in sorted(casting.items())}, vmf, indent=2, ensure_ascii=False)
        except Exception:
            pass

    summary_map = {}
    for cid, r in sorted(casting.items(), key=lambda kv: (-stats[kv[0]]["n"], kv[0])):
        st = stats[cid]
        summary_map[f"{cid}:{st['name']} ({st['gender'][0]}/{st['age_tier']}, {st['n']}t)"] = f"{r} [{k.SAVED_VOICES[r]['file']}]"

    for c in cues:
        cid = c["character_id"]
        r = casting[cid]
        c["actor_role"] = r
        c["voice_id"] = r
        c["voice_file"] = k.SAVED_VOICES[r]["file"]
        c["locked_gender"] = k.SAVED_VOICES[r]["gender"]
        c.pop("_s2b_role", None)

    print(f"[Stage 2c v21.2] End-to-End Biometric+Age+Lead Lock: {len(casting)} characters -> {summary_map}", flush=True)
    k.validate_voice_consistency(cues)
    return cues


def _sanitize_stage2b_prompt(prompt: str) -> str:
    """Neutralizes hardcoded wedding example names in Stage 2b prompts when unrelated movies are being processed."""
    if not isinstance(prompt, str):
        return prompt
    is_s2b = (
        "Multimodal Chinese Drama Audio-Visual Speaker Diarization" in prompt
        or "Extract the canonical list of distinct speaking characters" in prompt
        or "Audit and unify speaker attributions across this" in prompt
    )
    if not is_s2b:
        return prompt
    # Check if '江晚' actually exists in the script payload section of the prompt
    script_tail = prompt.split("CUES:")[-1] if "CUES:" in prompt else (prompt.split("SCRIPT LINES:")[-1] if "SCRIPT LINES:" in prompt else "")
    if "江晚" in script_tail or "白景言" in script_tail:
        return prompt
    cleaned = (
        prompt
        .replace("我是江晚", "我是女主")
        .replace("江莹莹的姐姐", "林家的女儿")
        .replace("Jiang Wan", "LeadHeroine")
        .replace("江晚", "女主")
        .replace("Bai Jingyan", "LeadMale")
        .replace("Aunt Bai", "ElderAunt")
        .replace("Jiang Father", "HeroineFather")
    )
    return cleaned


def _install_v21_hybrid_patches(tts_steps: int = 10, max_cache_len: int = 1024, keep_reverb: bool = False) -> None:
    import khmer_dub_pro_cli as k
    import khmer_dub_pro_v20 as v20
    import run_v8_mode as v8
    import voxcpm2_turbo

    # 1. Install v20 zero-glitch FFmpeg audio hooks (30ms padded RubberBand window=standard + strip aecho ring)
    v20._install_v20_subprocess_hooks(keep_reverb=keep_reverb)

    # 2. Install v20 clean TTS edge trimming + clean mastering + fixed Day2Day colloquializer
    k.trim_tts_silence = v20._v20_trim_tts_silence
    k.fast_in_memory_master = v20._v20_fast_in_memory_master
    k.colloquialize_khmer_spoken = v20._v20_colloquialize_khmer_spoken
    k.MAX_SILENCE_BORROW = 0.22
    k.LEAD_MAX = 0.14

    # 3. Upgrade VoxCPM2TurboEngine to tts_steps=10 and max_cache_len=1024 (eliminates 8-step audio glitches!)
    orig_turbo_init = voxcpm2_turbo.VoxCPM2TurboEngine.__init__
    orig_turbo_gen = voxcpm2_turbo.VoxCPM2TurboEngine.generate_batch_mixed

    @functools.wraps(orig_turbo_init)
    def _v21_turbo_init(self, *args, **kwargs):
        if kwargs.get("max_cache_len", 640) < max_cache_len:
            kwargs["max_cache_len"] = max_cache_len
        if tts_steps > 0:
            kwargs["inference_timesteps"] = tts_steps
        return orig_turbo_init(self, *args, **kwargs)

    @functools.wraps(orig_turbo_gen)
    def _v21_turbo_gen(self, *args, **kwargs):
        if tts_steps > 0 and "inference_timesteps" in kwargs:
            kwargs["inference_timesteps"] = tts_steps
        return orig_turbo_gen(self, *args, **kwargs)

    voxcpm2_turbo.VoxCPM2TurboEngine.__init__ = _v21_turbo_init
    voxcpm2_turbo.VoxCPM2TurboEngine.generate_batch_mixed = _v21_turbo_gen

    # 4. Run v20 fixed Day2Day Khmer rewrite (ខ្ញុំ/ញ៉ាំ register) + targeted Stage 3 Rescue right after Stage 3
    orig_stage3 = k.stage3_translate_parallel

    @functools.wraps(orig_stage3)
    def _v21_stage3(cues, work_dir, total_dur, speech_style="day2day"):
        import json as _json
        import time as _time
        try:
            out_cues = orig_stage3(cues, work_dir, total_dur, speech_style=speech_style)
        except RuntimeError as e:
            if "ZERO-FALLBACK TRANSLATION GATE BLOCKED" not in str(e):
                raise
            missing = [c for c in cues if not (c.get("khmer_spoken") or "").strip()]
            if not missing or len(missing) > 25:
                raise
            print(f"  [v21 Stage 3 Rescue] Recovering {len(missing)} missed cue(s) via targeted Gemini call...", flush=True)
            id_to_idx = {int(c["id"]): idx for idx, c in enumerate(cues)}
            req_rows = []
            for mc in missing:
                idx = id_to_idx.get(int(mc["id"]), 0)
                prev_zh = cues[idx - 1]["chinese"] if idx > 0 else ""
                next_zh = cues[idx + 1]["chinese"] if idx + 1 < len(cues) else ""
                req_rows.append({
                    "id": int(mc["id"]),
                    "speaker": mc.get("character_name", mc.get("actor_role", "")),
                    "gender": mc.get("locked_gender", "FEMALE"),
                    "prev_zh": prev_zh,
                    "chinese": mc["chinese"],
                    "next_zh": next_zh,
                })
            rescue_prompt = (
                "Translate each short Chinese drama subtitle line into natural everyday spoken Cambodian Khmer "
                "(100% pure Khmer script \\u1780-\\u17FF, no English/Chinese/Thai, no '...' only). "
                "Use prev_zh/next_zh for context (e.g. '你是' -> 'អ្នកជាអ្នកណា?' or 'លោកជា...').\n"
                f"CUES:\n{_json.dumps(req_rows, ensure_ascii=False)}\n"
                'Return ONLY a JSON array: [{"id": 19, "khmer_spoken": "...", "khmer_sub": "..."}]'
            )
            recovered = {}
            for attempt in range(3):
                try:
                    parsed = k.call_gemini_json(
                        rescue_prompt,
                        temperature=0.2,
                        key_offset=7 + attempt * 3,
                        max_retries=6,
                        timeout=30,
                        thinking_budget=0,
                        models_override=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"],
                    )
                    if isinstance(parsed, dict):
                        for v in parsed.values():
                            if isinstance(v, list):
                                parsed = v
                                break
                    for item in (parsed or []):
                        if isinstance(item, dict) and "id" in item:
                            cid_r = int(item["id"])
                            raw_sp = str(item.get("khmer_spoken", "")).strip()
                            raw_sb = str(item.get("khmer_sub", raw_sp)).strip() or raw_sp
                            if any("\u1780" <= ch <= "\u17ff" for ch in raw_sp):
                                recovered[cid_r] = (raw_sp, raw_sb)
                    if all(int(mc["id"]) in recovered for mc in missing):
                        break
                except Exception as re_err:
                    print(f"  [v21 Stage 3 Rescue] Attempt {attempt + 1} warning: {re_err}", flush=True)
                    _time.sleep(2.5)
            for mc in missing:
                cid_m = int(mc["id"])
                if cid_m in recovered:
                    raw_sp, raw_sb = recovered[cid_m]
                    sp = k.colloquialize_khmer_spoken(raw_sp, speech_style=speech_style, gender=mc["locked_gender"]) or raw_sp
                    sb = k.colloquialize_khmer_spoken(raw_sb, speech_style=speech_style, gender=mc["locked_gender"]) or raw_sb
                    mc["khmer_spoken"] = sp
                    mc["khmer_sub"] = sb or sp
                    mc["speech_style"] = speech_style
            still_bad = [c["id"] for c in cues if not (c.get("khmer_spoken") or "").strip()]
            if still_bad:
                raise RuntimeError(f"v21 Stage 3 Rescue still missing cues: {still_bad}") from e
            print(f"  [v21 Stage 3 Rescue] Recovered all {len(missing)} cue(s) cleanly!", flush=True)
            out_cues = cues
        if speech_style == "day2day":
            try:
                updates = v20.rewrite_cues_day2day_khmer(out_cues, work_dir=work_dir)
                if updates:
                    for c in out_cues:
                        cid = int(c["id"])
                        if cid in updates and updates[cid]:
                            c["khmer_spoken"] = updates[cid]
                            c["khmer_sub"] = updates[cid]
                    print(f"  [v21 Hybrid Day2Day] Naturalized {len(updates)}/{len(out_cues)} cues with fixed register.", flush=True)
            except Exception as e:
                print(f"  [v21 Hybrid Day2Day] Non-fatal skip: {e}", flush=True)
        return out_cues

    k.stage3_translate_parallel = _v21_stage3

    # 5. Run v20.9 short-cue hallucination/babble tail cleaner after Stage 4 TTS
    orig_stage4 = k.stage4_voxcpm2_rewrite_and_safe_master

    @functools.wraps(orig_stage4)
    def _v21_stage4(cues, bgm_wav, work_dir, total_dur, speech_style="day2day"):
        master_wav, qa_stats = orig_stage4(cues, bgm_wav, work_dir, total_dur, speech_style=speech_style)
        trimmed = v20.trim_tts_hallucination_tails_v20(cues)
        if trimmed > 0:
            master_wav, qa_stats = orig_stage4(cues, bgm_wav, work_dir, total_dur, speech_style=speech_style)
            qa_stats["v21_tails_trimmed"] = trimmed
        return master_wav, qa_stats

    k.stage4_voxcpm2_rewrite_and_safe_master = _v21_stage4

    # 6. Replace v8's 5-classic-voice loader with the exact 17-voice (8F / 9M) sanitized v20 studio roster
    def _apply_v21_17_voices():
        v20._register_selected_pack_voices()
        v20._sanitize_all_voice_refs(tts_steps=tts_steps)

        allowed_f = list(v20.CUSTOM_CAST_POOL["FEMALE"])
        allowed_m = list(v20.CUSTOM_CAST_POOL["MALE"])
        allowed = set(allowed_f + allowed_m)

        filtered = {r: v for r, v in k.SAVED_VOICES.items() if r in allowed and r not in v20.REMOVED_STUDIO_VOICES}
        k.SAVED_VOICES = filtered
        k.MALE_ROLES = {r for r, v in filtered.items() if v["gender"] == "MALE"}
        k.FEMALE_ROLES = {r for r, v in filtered.items() if v["gender"] == "FEMALE"}
        k.ALL_PROMPTS_BY_FILE = {v["file"]: v for v in filtered.values()}
        k.CAST_POOL = {
            "FEMALE": [r for r in allowed_f if r in filtered],
            "MALE": [r for r in allowed_m if r in filtered],
        }
        print(
            f"[v21.2 Hybrid] Clean Audio (steps={tts_steps}, cache={max_cache_len}, no-aecho, RubberBand-std) "
            f"| 17-Voice Age-Aware Roster: F={len(k.CAST_POOL['FEMALE'])}, M={len(k.CAST_POOL['MALE'])}",
            flush=True,
        )

    v8._apply_classic_5_voices = _apply_v21_17_voices

    # 7. Install v21.2 Stage 2b prompt sanitizer & Stage 2c Biometric+Age+Lead+CastBible engine
    orig_patch_gemini = v8._patch_gemini_models

    def _v21_patch_gemini_models():
        orig_patch_gemini()
        inner_call = k.call_gemini_json

        @functools.wraps(inner_call)
        def _sanitized_call(prompt, *args, **kwargs):
            return inner_call(_sanitize_stage2b_prompt(prompt), *args, **kwargs)

        k.call_gemini_json = _sanitized_call

    def _v21_install_stage2c_engine():
        k.stage2c_one_voice_per_character = _v21_stage2c_one_voice_per_character

    v8._patch_gemini_models = _v21_patch_gemini_models
    v8._patch_v8_acoustic_gender_guard = _v21_install_stage2c_engine
    k.stage2c_one_voice_per_character = _v21_stage2c_one_voice_per_character

    # 8. Clean 1-pass NVENC in Stage 5 when --start > 0 to avoid chunk-boundary frame mismatch
    if "--start" in sys.argv:
        try:
            st_idx = sys.argv.index("--start")
            if st_idx + 1 < len(sys.argv) and float(sys.argv[st_idx + 1]) > 0.0:
                orig_probe = k._probe_stage5_video
                k._probe_stage5_video = lambda p: {**orig_probe(p), "is_cfr": False}
        except Exception:
            pass


def _run_split_parts_and_concat(movie_path: str, part_sec: float, base_args: list, out_dir: str, brand: str, rotate: str) -> None:
    """Crash-safe 30-min (1800s) segmented rendering sharing a persistent Cross-Part Cast Bible + lossless FFmpeg concat."""
    import gc
    import subprocess
    import torch

    dur_out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", movie_path],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    total_dur = float(dur_out)
    stem = os.path.splitext(os.path.basename(movie_path))[0]
    short_tag = hashlib.md5(stem.encode("utf-8")).hexdigest()[:6]
    parts_dir = os.path.join(out_dir, f"parts_{short_tag}")
    os.makedirs(parts_dir, exist_ok=True)
    cast_bible_path = os.path.join(parts_dir, "cast_bible_v21.json")

    starts = []
    cur = 0.0
    while cur < total_dur - 1.0:
        starts.append(cur)
        cur += part_sec

    print(f"\n[v21.2 Hybrid Full-Movie] '{stem}' ({total_dur/60:.1f} min) -> {len(starts)} parts of {int(part_sec)}s (Shared Cast Bible: {cast_bible_path})", flush=True)
    part_mp4s = []
    child_env = os.environ.copy()
    child_env["V21_CAST_BIBLE_PATH"] = cast_bible_path

    for idx_p, st in enumerate(starts, 1):
        rem = min(part_sec, total_dur - st)
        if rem < 2.0:
            continue
        dur_int = int(round(rem))
        dur_tag = f"_{int(st)}s_{int(st) + dur_int}s" if st > 0 else f"_{dur_int}s"
        brand_tag = f"_{brand}" if brand and brand != "none" else ""
        expected_mp4 = os.path.join(parts_dir, f"PRO_V8_0_SCRIPT_AVSD_{stem}{dur_tag}_rot{rotate}{brand_tag}.mp4")
        if not os.path.isfile(expected_mp4) and st > 0:
            alt_cands = sorted(glob.glob(os.path.join(parts_dir, f"*_{int(st)}s_*s_rot{rotate}{brand_tag}.mp4")))
            if alt_cands:
                expected_mp4 = alt_cands[-1]
        if os.path.isfile(expected_mp4) and os.path.getsize(expected_mp4) > 5 * 1024 * 1024:
            print(f"  [Part {idx_p}/{len(starts)}] Reusing existing completed part: {os.path.basename(expected_mp4)}", flush=True)
            part_mp4s.append(expected_mp4)
            continue

        print(f"\n=== [v21.2 Hybrid {stem} | Part {idx_p}/{len(starts)}] start={int(st)}s dur={dur_int}s ===", flush=True)
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--movie", movie_path,
            "--start", str(int(st)),
            "--duration", str(dur_int),
            "--output-dir", parts_dir,
        ] + base_args
        rc = 1
        for part_try in range(1, 4):
            rc = subprocess.run(cmd, env=child_env).returncode
            if rc == 0:
                break
            if part_try < 3:
                import time as _time
                print(f"  [Part {idx_p}/{len(starts)} Retry {part_try}/2] Exited with code {rc} (likely Gemini RPM cooldown); sleeping 65s before resuming from cache...", flush=True)
                _time.sleep(65)
        if rc != 0:
            raise RuntimeError(f"Part {idx_p}/{len(starts)} of '{stem}' failed with exit code {rc} after 3 attempts")
        if os.path.isfile(expected_mp4):
            part_mp4s.append(expected_mp4)
        else:
            pat = f"*_{int(st)}s_*s_rot{rotate}{brand_tag}.mp4" if st > 0 else f"*{dur_tag}*.mp4"
            cands = sorted(glob.glob(os.path.join(parts_dir, pat)))
            if cands:
                part_mp4s.append(cands[-1])
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(part_mp4s) >= 2:
        concat_txt = os.path.join(parts_dir, "concat_list.txt")
        with open(concat_txt, "w", encoding="utf-8") as cf:
            for p in part_mp4s:
                safe_p = p.replace("'", "'\\''")
                cf.write(f"file '{safe_p}'\n")
        brand_tag = f"_{brand}" if brand and brand != "none" else ""
        full_mp4 = os.path.join(out_dir, f"PRO_V21_HYBRID_{stem}_FULL_rot{rotate}{brand_tag}.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", "-movflags", "+faststart", full_mp4],
            check=True,
        )
        sz_mb = os.path.getsize(full_mp4) / (1024 * 1024)
        print(f"\n[v21.2 Hybrid FULL DONE] {full_mp4} ({sz_mb:.1f} MB, {len(part_mp4s)} parts merged losslessly!)", flush=True)


V21_LOCK_DIR = os.path.join(ROOT_DIR, "locked_pipeline_v21_hybrid")
V21_LOCK_MANIFEST = os.path.join(V21_LOCK_DIR, "LOCK_MANIFEST_V21.json")
V21_SNAPSHOT_DIR = os.path.join(V21_LOCK_DIR, "snapshot")


def _sha256_full(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def verify_v21_lock(quiet: bool = False) -> bool:
    if not os.path.exists(V21_LOCK_MANIFEST):
        if not quiet:
            print(f"[v21.2-HYBRID LOCK] Manifest missing: {V21_LOCK_MANIFEST}", flush=True)
        return False
    lock = json.load(open(V21_LOCK_MANIFEST, "r", encoding="utf-8"))
    mismatches = []
    for rel, exp in lock.get("code_files", {}).items():
        p = os.path.join(ROOT_DIR, rel)
        got = _sha256_full(p) if os.path.exists(p) else "MISSING"
        if got != exp:
            mismatches.append((rel, got[:12], exp[:12]))
    for fname, info in lock.get("voice_files", {}).items():
        p = os.path.join(ROOT_DIR, info["path"])
        exp = info["sha256"]
        got = _sha256_full(p) if os.path.exists(p) else "MISSING"
        if got != exp:
            mismatches.append((fname, got[:12], exp[:12]))
    if mismatches:
        print(
            f"[v21.2-HYBRID LOCK WARNING] {len(mismatches)} modified file(s) "
            f"(run `khmer_dub_pro_v21_hybrid.py --restore-locked` to revert): {mismatches}",
            flush=True,
        )
        return False
    if not quiet:
        print(
            f"[Pipeline Lock {lock.get('version', 'v21.2-HYBRID-LOCKED')}] VERIFIED OK "
            f"({len(lock.get('code_files', {}))} modules/assets + {len(lock.get('voice_files', {}))} active voices match SHA-256 lock).",
            flush=True,
        )
    return True


def restore_v21_lock() -> None:
    import shutil
    if not os.path.exists(V21_LOCK_MANIFEST):
        raise FileNotFoundError(f"Lock manifest not found: {V21_LOCK_MANIFEST}")
    lock = json.load(open(V21_LOCK_MANIFEST, "r", encoding="utf-8"))
    restored = 0
    for rel in lock.get("code_files", {}):
        src = os.path.join(V21_SNAPSHOT_DIR, rel)
        dst = os.path.join(ROOT_DIR, rel)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    for fname, info in lock.get("voice_files", {}).items():
        src = os.path.join(V21_SNAPSHOT_DIR, "voices", fname)
        dst = os.path.join(ROOT_DIR, info["path"])
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    print(f"[v21.2-HYBRID LOCK] Restored {restored} locked files from {V21_SNAPSHOT_DIR}.", flush=True)
    verify_v21_lock()


def create_v21_lock() -> None:
    import datetime
    import shutil
    import khmer_dub_pro_cli as k
    import khmer_dub_pro_v20 as v20

    v20._register_selected_pack_voices()
    v20._sanitize_all_voice_refs(tts_steps=10)
    allowed = set(list(v20.CUSTOM_CAST_POOL["FEMALE"]) + list(v20.CUSTOM_CAST_POOL["MALE"]))
    filtered = {r: v for r, v in k.SAVED_VOICES.items() if r in allowed and r not in v20.REMOVED_STUDIO_VOICES}

    rel_files = [
        "khmer_dub_pro_v21_hybrid.py",
        "khmer_dub_pro_v20.py",
        "run_v8_mode.py",
        "khmer_dub_pro_cli.py",
        "avsd_movie_diarizer.py",
        "precision_turn_builder.py",
        "cast_manager.py",
        "video_orientation.py",
        "ocr_strip_worker.py",
        "funasr_worker.py",
        "voxcpm2_turbo.py",
        "visual_face_worker.py",
        os.path.join("references", "four_voices_manifest.json"),
        os.path.join("references", "selected_voices_pack", "selected_voices_manifest.json"),
    ]
    for brand_sub in ("promelody", "kroeung", "aetherwalk"):
        for png in sorted(glob.glob(os.path.join(ROOT_DIR, "branding_assets", brand_sub, "*.png"))):
            rel_files.append(os.path.relpath(png, ROOT_DIR))

    if os.path.exists(V21_LOCK_DIR):
        shutil.rmtree(V21_LOCK_DIR)
    os.makedirs(V21_SNAPSHOT_DIR, exist_ok=True)

    code_hashes = {}
    for rel in rel_files:
        src = os.path.join(ROOT_DIR, rel)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing required v21.2 file to lock: {src}")
        dst = os.path.join(V21_SNAPSHOT_DIR, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        code_hashes[rel] = _sha256_full(src)

    voice_hashes = {}
    voices_snap = os.path.join(V21_SNAPSHOT_DIR, "voices")
    os.makedirs(voices_snap, exist_ok=True)
    for role, info in sorted(filtered.items()):
        p = os.path.join(ROOT_DIR, info["path"])
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing required voice file for {role}: {p}")
        fname = f"{role}__{os.path.basename(p)}"
        shutil.copy2(p, os.path.join(voices_snap, fname))
        voice_hashes[fname] = {
            "role": role,
            "gender": info["gender"],
            "path": os.path.relpath(p, ROOT_DIR),
            "sha256": _sha256_full(p),
        }

    manifest = {
        "version": "v21.2-HYBRID-LOCKED",
        "locked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "code_files": code_hashes,
        "voice_files": voice_hashes,
    }
    with open(V21_LOCK_MANIFEST, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)
    print(f"[v21.2-HYBRID LOCK CREATED] {V21_LOCK_MANIFEST}", flush=True)
    verify_v21_lock()


def main():
    if "--restore-locked" in sys.argv:
        restore_v21_lock()
        return
    if "--verify-lock" in sys.argv:
        sys.exit(0 if verify_v21_lock() else 1)
    if "--create-lock" in sys.argv:
        create_v21_lock()
        return

    verify_v21_lock()

    # Optional --split-parts <sec> (e.g. 1800) runs crash-safe 30-min parts in fresh subprocesses + lossless concat
    if "--split-parts" in sys.argv:
        argv = list(sys.argv[1:])
        sp_idx = argv.index("--split-parts")
        part_sec = float(argv[sp_idx + 1])
        del argv[sp_idx : sp_idx + 2]

        movies = []
        base_args = []
        out_dir = os.path.join(ROOT_DIR, "output_v21_full")
        brand = "promelody"
        rotate = "270"
        i = 0
        while i < len(argv):
            a = argv[i]
            if a == "--movie" and i + 1 < len(argv):
                movies.append(argv[i + 1])
                i += 2
            elif a == "--output-dir" and i + 1 < len(argv):
                out_dir = argv[i + 1]
                i += 2
            elif a in ("--start", "--duration") and i + 1 < len(argv):
                i += 2
            else:
                if a == "--brand" and i + 1 < len(argv):
                    brand = argv[i + 1]
                elif a == "--rotate" and i + 1 < len(argv):
                    rotate = argv[i + 1]
                base_args.append(a)
                i += 1
        os.makedirs(out_dir, exist_ok=True)
        for mp in movies:
            _run_split_parts_and_concat(mp, part_sec, base_args, out_dir, brand, rotate)
        return

    _install_v21_hybrid_patches(tts_steps=10, max_cache_len=1024, keep_reverb=False)
    import run_v8_mode as v8
    v8.main()


if __name__ == "__main__":
    main()
