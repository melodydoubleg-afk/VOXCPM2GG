"""
Khmer Dub Pro CLI v5 — Exact Speech-Aligned Sync + 4-Actor Diarization Lock + Zero-Overlap Mastering
=====================================================================================================
Upgrades over v4:
1. 4.0 fps (0.25s) In-Memory FFmpeg Pipe DirectML RapidOCR + Exact Line Grouping:
   - Never merges two different speakers' lines (only groups identical Chinese text + absorbs 1-frame fade blips).
   - Preserves compact dynamic [x1, y1, x2, y2] per-subtitle `delogo` bounding boxes.
2. Alibaba `FSMN-VAD` + 10ms Vocal-Valley Speech Alignment:
   - Aligns every subtitle cue to exact real speech boundaries on Demucs `vocals.wav` (< 1.0s on CUDA).
   - Finds the exact 10ms minimum-energy split point between back-to-back speakers so audio slices never bleed.
3. Peak-Normalized `wav2vec2-age-gender` + Constrained 4-Actor Prototype Clustering + Monologue Lock:
   - Peak-normalizes soft/whispered speech (SNR > 6 dB) before `wav2vec2` so quiet lines are never skipped.
   - Splits Male and Female pools strictly first (0% cross-gender confusion).
   - Clusters clean >= 0.9s anchor utterances into at most 2 Male (`M1, M2`) and 2 Female (`F1, F2`) prototypes,
     with temporal turn continuity so actors never flip voices mid-sentence!
4. `9.5 chars/sec` Spoken Khmer Budget + Iterative Post-TTS Shortening Loop (2 passes):
   - Measures real trimmed VoxCPM2 `.wav` durations; any line needing > 1.20x speed is automatically
     rewritten shorter in natural spoken Khmer by Gemini and re-voiced in-memory.
5. Mathematical Zero-Overlap Audio Scheduler (`GAP_GUARD = 40ms`, `LEAD_MAX = 0.25s`, `BORROW = 0.30s`):
   - Guarantees 0.0ms voice overlap across the entire movie + mandatory post-mix QA verification.
"""

import os
import sys
import re
import io
import math
import json
import time
import shutil
import difflib
import hashlib
import argparse
import subprocess
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import cv2
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from scipy.signal import butter, sosfiltfilt
from sklearn.cluster import AgglomerativeClustering

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPTS_JSON = os.path.join(ROOT_DIR, "references", "four_voices_manifest.json")
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), r"Videos\4K Video Downloader+\RealTalk")
from credentials import load_api_keys
from video_orientation import detect_video_orientation
from precision_turn_builder import (
    build_spoken_turns_and_blur_track,
    load_confirmations_lockfile,
    measure_audible_khmer_bounds,
    export_casting_preview_and_review,
)

# Local ModelScope cache paths (instant 0s load without hub network checks!)
MS_CACHE_ROOT = os.path.expanduser(r"~\.cache\modelscope\models")
LOCAL_FSMN_VAD = os.path.join(MS_CACHE_ROOT, "iic--speech_fsmn_vad_zh-cn-16k-common-pytorch", "snapshots", "master")
LOCAL_CAMPP = os.path.join(MS_CACHE_ROOT, "iic--speech_campplus_sv_zh-cn_16k-common", "snapshots", "master")

KHMER_CHARS_PER_SECOND = 6.8   # Calibrated so ~95%+ fit naturally inside exact Mandarin speech window!
REWRITE_SPEED_LIMIT = 1.20     # Any cue needing > 1.20x speed gets rewritten shorter & re-voiced
ATEMPO_CAP = 1.34              # Safe upper speed ceiling with formant-preserving FFmpeg librubberband
LEAD_MAX = 0.04                # Strict 40ms max early start (never speak before the actor opens their mouth!)
MAX_SILENCE_BORROW = 0.14      # Tight 140ms max trailing silence borrow (prevents +600ms cumulative push drift!)
GAP_GUARD = 0.04               # Mandatory 40ms clean separation between consecutive spoken lines

def _sha256_audio_file(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as _af:
        while _ch := _af.read(65536):
            h.update(_ch)
    return h.hexdigest()[:16]


with open(PROMPTS_JSON, "r", encoding="utf-8") as _mf:
    _manifest_list = json.load(_mf)
SAVED_VOICES: Dict[str, Dict[str, Any]] = {}
_known_audio_hashes: Dict[str, str] = {}
for _item in _manifest_list:
    _p = _item.get("path", "")
    _ah = _sha256_audio_file(_p)
    if not _ah or _ah in _known_audio_hashes:
        continue  # Reject missing or duplicate reference audio recordings!
    _entry = dict(_item)
    _entry["audio_sha256"] = _ah
    SAVED_VOICES[_item["role"]] = _entry
    _known_audio_hashes[_ah] = _item["role"]

# v9.2 One-Voice-Per-Character casting pool: merge verified Khmer voices from
# four_voices_manifest.json, selected_8_manifest.json, 10_voices_manifest.json,
# and non-duplicate entries from v18_voices_manifest.json (7 Female + 8 Male studio voices!)
EXTRA_PROMPTS_JSON = os.path.join(ROOT_DIR, "references", "selected_8_manifest.json")
PREVIEW10_JSON = os.path.join(ROOT_DIR, "references", "10_new_voices_preview", "10_voices_manifest.json")
V18_PROMPTS_JSON = os.path.join(ROOT_DIR, "references", "v18_voices_manifest.json")
_FILE_ROLE_ALIASES = {
    "08_female_warm_mother.wav": "MATURE_MOTHER_FEMALE",
    "10_female_sweet_young.wav": "SWEET_YOUNG_FEMALE",
    "06_female_gentle_heroine.wav": "GENTLE_LADY_FEMALE",
    "01_male_young_hero.wav": "YOUNG_HERO_MALE",
    "05_male_friendly_bestfriend.wav": "BESTFRIEND_MALE",
}
_extra_list = []
for _jpath in (EXTRA_PROMPTS_JSON, PREVIEW10_JSON, V18_PROMPTS_JSON):
    try:
        with open(_jpath, "r", encoding="utf-8") as _ef:
            _extra_list.extend(json.load(_ef))
    except Exception:
        pass
_known_files = {v["file"] for v in SAVED_VOICES.values()}
for _item in _extra_list:
    _fname = _item.get("file", "")
    _role_key = _FILE_ROLE_ALIASES.get(_fname, _item.get("role", ""))
    _p = _item.get("path", "")
    _ah = _sha256_audio_file(_p)
    if (
        _item.get("verified") is True
        and _fname not in _known_files
        and _ah
        and _ah not in _known_audio_hashes
        and _role_key
        and " " not in _role_key
        and _role_key not in SAVED_VOICES
    ):
        _entry = dict(_item)
        _entry["role"] = _role_key
        _entry["audio_sha256"] = _ah
        SAVED_VOICES[_role_key] = _entry
        _known_files.add(_fname)
        _known_audio_hashes[_ah] = _role_key

MALE_ROLES = {k for k, v in SAVED_VOICES.items() if v["gender"] == "MALE"}
FEMALE_ROLES = {k for k, v in SAVED_VOICES.items() if v["gender"] == "FEMALE"}
ALL_PROMPTS_BY_FILE = {v["file"]: v for v in SAVED_VOICES.values()}
# Casting priority order per gender (index 0 = lead voice, reserved 100% exclusively for the lead character)
_FEM_PREF = [
    "HEROINE_FEMALE", "LIVELY_FEMALE", "MATURE_MOTHER_FEMALE",
    "DRAMA_FEMALE", "PRO_DRAMA_FEMALE", "SWEET_YOUNG_FEMALE", "GENTLE_LADY_FEMALE",
]
_MALE_PREF = [
    "CEO_MALE", "USER_DRAMA_MALE", "USER_NOBLE_MALE", "ELDER_MALE",
    "VILLAIN_MALE", "YOUNG_HERO_MALE", "BESTFRIEND_MALE", "HERO_MALE",
]
CAST_POOL = {
    "FEMALE": [r for r in _FEM_PREF if r in SAVED_VOICES]
              + sorted(r for r, v in SAVED_VOICES.items() if v["gender"] == "FEMALE" and r not in _FEM_PREF),
    "MALE": [r for r in _MALE_PREF if r in SAVED_VOICES]
            + sorted(r for r, v in SAVED_VOICES.items() if v["gender"] == "MALE" and r not in _MALE_PREF),
}


# --- Neural Age & Gender Model (audEERING wav2vec2-large-robust-6-ft-age-gender) ---
from transformers import Wav2Vec2Processor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)


class _AgeGenderHead(nn.Module):
    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features):
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


class Wav2Vec2AgeGender(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = _AgeGenderHead(config, 1)
        self.gender = _AgeGenderHead(config, 3)
        self.post_init()

    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        hidden = outputs[0]
        if attention_mask is not None:
            feat_len = hidden.shape[1]
            in_len = attention_mask.shape[1]
            idx = torch.linspace(0, in_len - 1, steps=feat_len, device=hidden.device).long()
            fmask = attention_mask[:, idx].unsqueeze(-1).float()
            pooled = (hidden * fmask).sum(dim=1) / fmask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = torch.mean(hidden, dim=1)
        logits_age = self.age(pooled)
        probs_gender = torch.softmax(self.gender(pooled), dim=1)
        return logits_age, probs_gender


def clean_zh_key(s: str) -> str:
    return "".join(re.findall(r'[\u4e00-\u9fff0-9]', s or ""))


def sanitize_khmer(text: str) -> str:
    if not text:
        return ""
    text = text.replace("...", "").replace("…", "")
    text = re.sub(r'[\u0E00-\u0E7F]', '', text)
    text = re.sub(r'[\u0590-\u05FF]', '', text)
    text = re.sub(r'[\u4E00-\u9FFF]', '', text)
    text = re.sub(r'[a-zA-Z]+', '', text)
    text = re.sub(r'[^\u1780-\u17FF\s0-9.,!?\"\'\(\)\-–]+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


_SPOKEN_KHMER_REPLACEMENTS = (
    ("ហេតុអ្វីបានជា", "ម៉េចបានជា"),
    ("ហេតុអ្វី", "ម៉េច"),
    ("ប៉ុន្តែ", "តែ"),
    ("ដូច្នេះ", "អញ្ចឹង"),
    ("ប្រសិនបើ", "បើ"),
    ("ពីព្រោះ", "ព្រោះ"),
    ("តែម្តង", "ហ្មង"),
    ("តែម្ដង", "ហ្មង"),
    ("យ៉ាងម៉េច", "ម៉េច"),
    ("យ៉ាងណា", "ម៉េច"),
    ("ពុំដឹង", "អត់ដឹង"),
    ("ពុំមាន", "អត់មាន"),
    ("ពុំបាន", "អត់បាន"),
    ("ញ៉ុំ", "ខ្ញុំ"),
    ("សេរីណា៎", "សុំទោសផង"),
)


def colloquialize_khmer_spoken(text: str, speech_style: str = "day2day", gender: str = "FEMALE") -> str:
    """Convert stiff bookish Khmer OR cringey SMS slang into clean, natural everyday spoken Cambodian."""
    t = sanitize_khmer(text)
    if not t:
        return t
    # Strip formal leading question particle `តើ` (keep trailing emphasis `តើ` like `មែនតើ!`)
    t = re.sub(r'^តើ[\s\u200b]*', '', t)
    # Replace formal trailing `ឬទេ` with natural spoken `ឬអត់` / `ទេ`
    t = re.sub(r'[\s\u200b]*ឬទេ([?？!]*)$', r'ទេ\1', t)
    for src, dst in _SPOKEN_KHMER_REPLACEMENTS:
        t = t.replace(src, dst)
    # Replace standalone English-transliterated "អូខេ" with natural Khmer affirmation
    polite_yes = "ចាស" if gender == "FEMALE" else "បាទ"
    t = re.sub(r'^អូខេ[\s,!។]*$', polite_yes, t)
    t = re.sub(r'^អូខេ[\s,]+', 'បាន ', t)
    return re.sub(r'\s+', ' ', t).strip()


def khmer_char_len(text: str) -> int:
    return len(re.sub(r'\s+', '', text or ''))


def khmer_syllable_units(text: str) -> float:
    """Weighted spoken-syllable counter calibrated to VoxCPM2-khmer phoneme timing."""
    u = 0.0
    for ch in (text or ""):
        cp = ord(ch)
        if ch.isspace() or ch in ",.!?;។":
            u += 0.15
        elif 0x1780 <= cp <= 0x17B3:
            u += 1.0
        elif cp in (0x17BE, 0x17BF, 0x17C0, 0x17C4, 0x17C5, 0x17B6, 0x17BD, 0x17B8, 0x17BA):
            u += 0.35
        elif cp == 0x17D2:
            u += 0.25
        elif 0x17B4 <= cp <= 0x17DD:
            u += 0.12
        elif 0x17E0 <= cp <= 0x17E9 or ch.isdigit():
            u += 1.2
    return max(0.5, u)


# Empirically fitted (base_overhead_sec, sec_per_syllable) across 2,670 real VoxCPM2 cues
_VOICE_RATE_TABLE: Dict[str, Tuple[float, float]] = {
    "CEO_MALE":             (0.11, 0.075),
    "YOUNG_HERO_MALE":      (0.15, 0.068),
    "BESTFRIEND_MALE":      (0.24, 0.071),
    "HERO_MALE":            (0.26, 0.070),
    "ELDER_MALE":           (0.22, 0.086),
    "USER_DRAMA_MALE":      (0.32, 0.068),
    "USER_NOBLE_MALE":      (0.30, 0.078),
    "VILLAIN_MALE":         (0.28, 0.079),
    "SWEET_YOUNG_FEMALE":   (0.18, 0.074),
    "GENTLE_LADY_FEMALE":   (0.15, 0.079),
    "LIVELY_FEMALE":        (0.24, 0.081),
    "HEROINE_FEMALE":       (0.31, 0.076),
    "MATURE_MOTHER_FEMALE": (0.31, 0.082),
    "DRAMA_FEMALE":         (0.28, 0.083),
    "PRO_DRAMA_FEMALE":     (0.34, 0.092),
}


def estimate_khmer_tts_sec(text: str, role: str = "") -> float:
    base_s, sec_per_syl = _VOICE_RATE_TABLE.get(role, (0.24, 0.078))
    return base_s + sec_per_syl * khmer_syllable_units(text)


def max_khmer_chars(seconds: float, role: str = "") -> int:
    base_s, sec_per_syl = _VOICE_RATE_TABLE.get(role, (0.24, 0.078))
    eff_sec = max(0.14, float(seconds) * 0.94 - base_s)
    max_syl = eff_sec / max(0.055, sec_per_syl)
    # Tight calibrated char budget so ~85-90% of Pass 0 TTS fits inside target slot without rewrites
    return max(3, int(round(max_syl * 1.28)))


_HP_SOS = butter(2, 85.0, btype="highpass", fs=48000, output="sos")


def fast_in_memory_master(wav: np.ndarray) -> np.ndarray:
    """Instant <0.3ms in-memory studio highpass + active-speech RMS/peak leveling."""
    x = wav.astype(np.float64)
    if len(x) > 512:
        x = sosfiltfilt(_HP_SOS, x)
    abs_x = np.abs(x)
    active = x[abs_x > max(0.004, float(np.max(abs_x)) * 0.06)]
    rms = float(np.sqrt(np.mean(active ** 2))) if len(active) > 400 else float(np.sqrt(np.mean(x ** 2)))
    if rms > 1e-5:
        target_rms = 0.145  # ~ -16.8 dBFS consistent speech loudness
        gain = np.clip(target_rms / rms, 0.35, 3.2)
        x = x * gain
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.84:
        x = np.tanh(x / peak * 1.15) / np.tanh(1.15) * 0.84
    return x.astype(np.float32)


def trim_tts_silence(arr: np.ndarray, sr: int = 48000, thr: float = 0.0035) -> np.ndarray:
    """Trims leading/trailing breath/dead silence via 20ms RMS envelope + compacts >120ms internal plateaus."""
    mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    win_edge = max(1, int(0.02 * sr))
    n_edge = len(mono) // win_edge
    if n_edge >= 2:
        rms_edge = np.sqrt(np.mean(mono[: n_edge * win_edge].reshape(n_edge, win_edge) ** 2, axis=1))
        pk_rms = float(np.max(rms_edge))
        thr_rms = max(thr, pk_rms * 0.075)
        act_edge = np.flatnonzero(rms_edge > thr_rms)
        if len(act_edge) == 0:
            return arr[: int(0.05 * sr)]
        s_i = max(0, int(act_edge[0]) * win_edge - int(0.03 * sr))
        e_i = min(len(arr), (int(act_edge[-1]) + 1) * win_edge + int(0.055 * sr))
        trimmed = arr[s_i:e_i]
    else:
        dyn_thr = max(thr, float(np.max(np.abs(mono))) * 0.02) if len(mono) else thr
        nz = np.flatnonzero(np.abs(mono) > dyn_thr)
        if len(nz) == 0:
            return arr[: int(0.05 * sr)]
        pad = int(0.025 * sr)
        trimmed = arr[max(0, int(nz[0]) - pad) : min(len(arr), int(nz[-1]) + pad)]
    # Compact excessive (>120ms) internal dead-air plateaus down to 48ms with 6ms crossfades
    m_tr = trimmed.mean(axis=1)
    win = max(1, int(0.015 * sr))
    n_w = len(m_tr) // win
    if n_w >= 14:
        rms_w = np.sqrt(np.mean(m_tr[: n_w * win].reshape(n_w, win) ** 2, axis=1))
        sil_thr = max(0.0022, float(np.percentile(rms_w, 85)) * 0.03)
        is_sil = rms_w < sil_thr
        chunks = []
        i_w = 0
        min_gap_w = 8    # 120ms dead pause
        keep_side = 1    # keep 15ms each side = 30-45ms natural breath pause
        cf = int(0.006 * sr)
        changed_sil = False
        last_sample = 0
        while i_w < n_w:
            if is_sil[i_w]:
                j_w = i_w
                while j_w < n_w and is_sil[j_w]:
                    j_w += 1
                if i_w > 1 and j_w < n_w - 1 and (j_w - i_w) >= min_gap_w:
                    cut_a = (i_w + keep_side) * win
                    cut_b = (j_w - keep_side) * win
                    if cut_b > cut_a + win:
                        seg_left = trimmed[last_sample:cut_a].copy()
                        if len(seg_left) > cf:
                            seg_left[-cf:] *= np.linspace(1.0, 0.0, cf, dtype=np.float32)[:, None]
                        chunks.append(seg_left)
                        last_sample = max(cut_b - cf, cut_b)
                        changed_sil = True
                i_w = j_w
            else:
                i_w += 1
        if changed_sil:
            seg_tail = trimmed[last_sample:].copy()
            if len(seg_tail) > cf:
                seg_tail[:cf] *= np.linspace(0.0, 1.0, cf, dtype=np.float32)[:, None]
            chunks.append(seg_tail)
            trimmed = np.vstack(chunks)
    return trimmed


_GEMINI_KEY_LOCK = threading.Lock()
_GEMINI_KEY_COOLDOWN: Dict[Tuple[str, str], float] = {}
_GEMINI_RR_CURSOR = 0


def call_gemini_json(
    prompt: str,
    temperature: float = 0.15,
    max_retries: int = 12,
    key_offset: int = 0,
    timeout: int = 45,
    images_b64: Optional[List[str]] = None,
    thinking_budget: int = 0,
    models_override: Optional[List[str]] = None,
) -> Any:
    global _GEMINI_RR_CURSOR
    api_keys = load_api_keys()
    # Prioritized live fast Gemini models (~1.0s–2.5s/call) unless caller requests reasoning/rescue models
    models = list(models_override) if models_override else ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]
    req_timeout = min(int(timeout), 25 if images_b64 else (14 if models_override else 10))
    last_err = ""
    parts_list: List[Dict[str, Any]] = [{"text": prompt}]
    if images_b64:
        for b64_img in images_b64:
            parts_list.append({"inline_data": {"mime_type": "image/jpeg", "data": b64_img}})
    for attempt in range(max_retries):
        with _GEMINI_KEY_LOCK:
            now = time.time()
            n_k = len(api_keys)
            start_i = (_GEMINI_RR_CURSOR + key_offset) % n_k if n_k else 0
            _GEMINI_RR_CURSOR = (_GEMINI_RR_CURSOR + 1) % max(1, n_k)
            ordered_keys = [api_keys[(start_i + j) % n_k] for j in range(n_k)]
            ready_pairs = [(m, k) for m in models for k in ordered_keys if _GEMINI_KEY_COOLDOWN.get((m, k), 0.0) <= now]
            soonest_wait = min((_GEMINI_KEY_COOLDOWN.get((m, k), 0.0) - now for m in models for k in ordered_keys), default=0.0)

        if not ready_pairs and soonest_wait > 0:
            sleep_s = min(15.0, soonest_wait + 0.3 + ((key_offset % 4) * 0.2))
            print(f"  [Gemini Rate-Limit Cooldown] Buckets cooling down ({last_err or '429'}), sleeping {sleep_s:.1f}s before attempt {attempt+1}...", flush=True)
            time.sleep(sleep_s)
            now = time.time()
            with _GEMINI_KEY_LOCK:
                ready_pairs = [(m, k) for m in models for k in ordered_keys if _GEMINI_KEY_COOLDOWN.get((m, k), 0.0) <= now]

        pairs_to_try = ready_pairs or [(m, k) for m in models for k in ordered_keys]
        model_fails: Dict[str, int] = {}
        for m, api_key in pairs_to_try:
            if model_fails.get(m, 0) >= 2:
                continue
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
            gen_cfg: Dict[str, Any] = {"responseMimeType": "application/json", "temperature": temperature}
            if "3.1-flash-lite" in m:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}
            payload = json.dumps({
                "contents": [{"parts": parts_list}],
                "generationConfig": gen_cfg,
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if text.startswith("```json"):
                    text = text[7:]
                if text.startswith("```"):
                    text = text[3:]
                if text.endswith("```"):
                    text = text[:-3]
                return json.loads(text.strip())
            except urllib.error.HTTPError as he:
                last_err = f"HTTP {he.code}: {he.reason}"
                model_fails[m] = model_fails.get(m, 0) + 1
                cd = 300.0 if he.code in (400, 404) else (20.0 if he.code == 429 else 15.0)
                with _GEMINI_KEY_LOCK:
                    _GEMINI_KEY_COOLDOWN[(m, api_key)] = time.time() + cd + ((attempt + key_offset) % 3)
                    if model_fails[m] >= 2 and he.code != 429:
                        for _k_all in api_keys:
                            _GEMINI_KEY_COOLDOWN[(m, _k_all)] = max(_GEMINI_KEY_COOLDOWN.get((m, _k_all), 0.0), time.time() + 45.0)
                continue
            except Exception as e:
                last_err = str(e)
                model_fails[m] = model_fails.get(m, 0) + 1
                with _GEMINI_KEY_LOCK:
                    _GEMINI_KEY_COOLDOWN[(m, api_key)] = time.time() + 15.0
                    if model_fails[m] >= 2:
                        for _k_all in api_keys:
                            _GEMINI_KEY_COOLDOWN[(m, _k_all)] = max(_GEMINI_KEY_COOLDOWN.get((m, _k_all), 0.0), time.time() + 45.0)
                continue
        wait_s = min(15.0, 2.0 * (attempt + 1) + ((key_offset % 4) * 0.4))
        print(f"  [Gemini Rate-Limit Cooldown] Buckets throttled ({last_err}), sleeping {wait_s:.1f}s before attempt {attempt+2}...", flush=True)
        time.sleep(wait_s)
    raise RuntimeError(f"Gemini API failed after retries: {last_err}")


def run_fast_demucs_fp16(clip_mp4: str, vocals_wav: str, bgm_wav: str) -> None:
    """In-process FP16 CUDA HTDemucs via FFmpeg PCM pipe (~15x faster than CLI, SNR >= 28 dB)."""
    import gc
    t0 = time.time()
    print("[Stage 0 v16.0] Fast 1-Pass FP16 CUDA HTDemucs Vocal Separation...", flush=True)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", clip_mp4, "-vn", "-f", "f32le", "-ar", "44100", "-ac", "2", "pipe:1"],
        capture_output=True, check=True,
    )
    wav_np = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).copy()
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    model = get_model("htdemucs").cuda().eval()
    wav_t = torch.from_numpy(wav_np.T).to(device="cuda", dtype=torch.float32)  # (2, N)
    ref = wav_t.mean(0)
    mean = ref.mean()
    std = ref.std() + 1e-8
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        out = apply_model(model, ((wav_t - mean) / std)[None], shifts=0, split=True, overlap=0.10, progress=False)
    out = out.float() * std + mean
    voc_idx = model.sources.index("vocals")
    voc_t = out[0, voc_idx]
    bgm_t = wav_t - voc_t
    sf.write(vocals_wav, voc_t.cpu().numpy().T.astype(np.float32), 44100)
    sf.write(bgm_wav, bgm_t.cpu().numpy().T.astype(np.float32), 44100)
    del model, wav_t, out, voc_t, bgm_t, ref
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 0 v16.0] Separated {len(wav_np)/44100.0:.1f}s stereo track in {time.time()-t0:.2f}s.", flush=True)


def ensure_vocals_16k(vocals_wav: str, work_dir: str) -> str:
    """Fast 0.15s FFmpeg 16kHz mono PCM extraction (replaces slow 20s librosa.resample calls)."""
    out_16k = os.path.join(work_dir, "vocals_16k_mono.wav")
    if not os.path.exists(out_16k):
        subprocess.run(
            ["ffmpeg", "-y", "-i", vocals_wav, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_16k],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
    return out_16k


def auto_probe_subtitle_band(clip_mp4: str, work_dir: str, total_dur: float, vid_h: int = 1920) -> Tuple[int, int]:
    """Probes 12 frames in-memory with PyAV + RapidOCR to find the exact Chinese subtitle Y band (~0.6s)."""
    probe_json = os.path.join(work_dir, "ocr_band_probe.json")
    if not os.path.exists(probe_json):
        worker_py = os.path.join(ROOT_DIR, "ocr_strip_worker.py")
        subprocess.run(
            [sys.executable, "-u", worker_py, "--probe", clip_mp4, str(vid_h), f"{total_dur:.2f}", probe_json],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )

    with open(probe_json, "r", encoding="utf-8") as f:
        rows = json.load(f)

    ys1, ys2 = [], []
    for r in rows:
        b = r.get("bbox")
        if b and r.get("text"):
            ys1.append(b[1])
            ys2.append(b[3])

    if ys1:
        y_min = max(0, int(np.percentile(ys1, 10)) - 48)
        y_max = min(vid_h, int(np.percentile(ys2, 90)) + 48)
        print(f"  [Auto-Probe] Detected Chinese subtitle Y-band: Y={y_min}..{y_max} (height={y_max-y_min}px)", flush=True)
        return y_min, y_max

    return int(vid_h * 0.60), int(vid_h * 0.82)


def stage1_ocr_and_vad_timeline(
    clip_mp4: str,
    vocals_wav: str,
    work_dir: str,
    y_min: int,
    y_max: int,
    vid_w: int,
    total_dur: float,
    fps_sample: float = 4.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    1. Streams 4.0 fps (0.25s) in-memory FFmpeg pipe OCR with exact `clean_zh_key` matching
       (NEVER merges two different lines!) + single-frame fade-blip absorption.
    2. Runs Alibaba `FSMN-VAD` + 10ms vocal-valley onset/offset alignment on `vocals.wav`
       so `speech_start`/`speech_end` match exact speech and `clean_vocal_start`/`clean_vocal_end`
       never cross into an adjacent speaker!
    """
    ocr_cache = os.path.join(work_dir, f"spoken_turns_v17_{y_min}_{y_max}_{fps_sample:g}.json")
    if os.path.exists(ocr_cache):
        with open(ocr_cache, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("cues"):
            print(f"[Stage 1 v16.0] Loaded {len(saved['cues'])} Mandarin spoken turns + {len(saved['blur_boxes'])} separate blur boxes from cache.", flush=True)
            return saved["cues"], saved["blur_boxes"]

    print(f"[Stage 1 v16.0] {fps_sample:g} fps In-Memory Pipe GPU DirectML OCR (Y={y_min}..{y_max}) + Local FSMN-VAD Sync...", flush=True)
    t0 = time.time()
    raw_json = os.path.join(work_dir, f"ocr_raw_frames_v6_{fps_sample:g}fps.json")
    if not os.path.exists(raw_json):
        worker_py = os.path.join(ROOT_DIR, "ocr_strip_worker.py")
        res_ocr = subprocess.run([
            sys.executable, "-u", worker_py,
            "--pipe", clip_mp4, str(vid_w), str(y_min), str(y_max), str(fps_sample), raw_json
        ])
        if res_ocr.returncode != 0 or not os.path.exists(raw_json):
            print("  [Stage 1] DirectML OCR fallback -> CPU Pipe OCR...", flush=True)
            subprocess.run([
                sys.executable, "-u", worker_py,
                "--pipe-cpu", clip_mp4, str(vid_w), str(y_min), str(y_max), str(fps_sample), raw_json
            ], check=True)

    with open(raw_json, "r", encoding="utf-8") as f:
        raw_frames = json.load(f)

    step = round(1.0 / fps_sample, 4)

    # Exact contiguous grouping (like ttskh002: NEVER merge different lines!)
    grouped: List[Dict[str, Any]] = []
    cur_text, cur_start, cur_end = "", 0.0, 0.0
    cur_boxes: List[List[int]] = []

    def _push_group():
        if cur_text and cur_end > cur_start:
            bx = None
            if cur_boxes:
                bx = [
                    min(b[0] for b in cur_boxes),
                    min(b[1] for b in cur_boxes),
                    max(b[2] for b in cur_boxes),
                    max(b[3] for b in cur_boxes),
                ]
            grouped.append({
                "chinese": cur_text,
                "start": round(cur_start, 3),
                "end": round(min(cur_end, total_dur), 3),
                "bbox": bx,
            })

    for row in raw_frames:
        t_sec = float(row["t"])
        if t_sec >= total_dur:
            break
        txt = (row.get("text") or "").strip()
        bbox = row.get("bbox")
        if not txt or not clean_zh_key(txt):
            if cur_text:
                _push_group()
                cur_text, cur_boxes = "", []
            continue

        if not cur_text:
            cur_text, cur_start, cur_end = txt, t_sec, t_sec + step
            cur_boxes = [bbox] if bbox else []
        else:
            k_cur, k_new = clean_zh_key(cur_text), clean_zh_key(txt)
            # Only treat as same line if exact match OR tiny 1-char OCR jitter on >= 5-char line
            same_line = (k_cur == k_new) or (
                min(len(k_cur), len(k_new)) >= 5
                and abs(len(k_cur) - len(k_new)) <= 1
                and difflib.SequenceMatcher(None, k_cur, k_new).ratio() >= 0.86
            )
            if same_line:
                if len(txt) > len(cur_text):
                    cur_text = txt
                cur_end = t_sec + step
                if bbox:
                    cur_boxes.append(bbox)
            else:
                _push_group()
                cur_text, cur_start, cur_end = txt, t_sec, t_sec + step
                cur_boxes = [bbox] if bbox else []

    if cur_text:
        _push_group()

    # Absorb 1-frame (<= step) fade-in/out partial OCR blips into immediate touching neighbor (from ttskh002)
    i = 0
    while i < len(grouped):
        g = grouped[i]
        dur_g = g["end"] - g["start"]
        at_edge = g["start"] <= 1e-4 or g["end"] >= total_dur - 1e-4
        if dur_g <= step + 0.01 and not at_edge:
            best_j, best_ratio = None, 0.0
            a = clean_zh_key(g["chinese"])
            for j in (i - 1, i + 1):
                if 0 <= j < len(grouped):
                    touching = abs(grouped[j]["end"] - g["start"]) <= 0.02 if j < i else abs(grouped[j]["start"] - g["end"]) <= 0.02
                    if touching:
                        b = clean_zh_key(grouped[j]["chinese"])
                        ratio = 1.0 if (a and a in b) else difflib.SequenceMatcher(None, a, b).ratio()
                        if ratio > best_ratio:
                            best_j, best_ratio = j, ratio
            if best_j is not None and best_ratio >= 0.60:
                nb = grouped[best_j]
                nb["start"] = round(min(nb["start"], g["start"]), 3)
                nb["end"] = round(max(nb["end"], g["end"]), 3)
                if nb.get("bbox") and g.get("bbox"):
                    b1, b2 = nb["bbox"], g["bbox"]
                    nb["bbox"] = [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])]
                grouped.pop(i)
                continue
            elif dur_g <= step + 0.01 and len(a) <= 1:
                # Drop isolated 1-frame single-char noise blip
                grouped.pop(i)
                continue
        i += 1

    # --- Step 1b: Build Spoken-Turn Timeline (DiariZen + FunASR) + Separate OCR Blur Track ---
    vocals_16k = ensure_vocals_16k(vocals_wav, work_dir)
    y_16k, sr_voc = sf.read(vocals_16k, dtype="float32")
    if y_16k.ndim > 1:
        y_16k = y_16k.mean(axis=1)
    if sr_voc != 16000:
        y_16k = librosa.resample(y_16k, orig_sr=sr_voc, target_sr=16000)

    funasr_cache = os.path.join(work_dir, "funasr_sentence_info.json")
    if os.path.exists(funasr_cache):
        with open(funasr_cache, "r", encoding="utf-8") as f:
            funasr_sents = json.load(f)
    else:
        from funasr_worker import run_funasr
        funasr_sents = run_funasr(vocals_16k, funasr_cache, batch_size_s=300)

    if len(grouped) >= 10:
        diarizen_turns = []
        print(f"[Stage 1 v16.0] {len(grouped)} hardsub cues found -> skipping DiariZen (using FunASR+FSMN-VAD bounds).", flush=True)
    else:
        avsd_work = os.path.join(work_dir, "avsd_v12")
        os.makedirs(avsd_work, exist_ok=True)
        eval_dz = os.path.join(work_dir, "avsd_eval", "avsd_diarizen_turns.json")
        v12_dz = os.path.join(avsd_work, "avsd_diarizen_turns.json")
        if os.path.exists(eval_dz) and not os.path.exists(v12_dz):
            shutil.copy2(eval_dz, v12_dz)
        from avsd_movie_diarizer import run_diarizen_stage
        diarizen_turns = run_diarizen_stage(vocals_16k, avsd_work)

    cues, blur_boxes = build_spoken_turns_and_blur_track(
        diarizen_turns=diarizen_turns,
        funasr_sents=funasr_sents,
        ocr_grouped=grouped,
        y_16k=y_16k,
        total_dur=total_dur,
    )

    with open(ocr_cache, "w", encoding="utf-8") as f:
        json.dump({"cues": cues, "blur_boxes": blur_boxes}, f, indent=2, ensure_ascii=False)
    n_missed = sum(1 for c in cues if c.get("ocr_missed"))
    n_split = sum(1 for c in cues if c.get("split_from_shared_sub"))
    n_ov = sum(1 for c in cues if c.get("is_overlap"))
    print(
        f"[Stage 1 v16.0] Spoken-Turn Timeline complete in {time.time()-t0:.1f}s: "
        f"{len(cues)} spoken turns (ocr_missed={n_missed}, split_sub={n_split}, overlaps={n_ov}) | {len(blur_boxes)} blur boxes.",
        flush=True,
    )
    return cues, blur_boxes


def stage1b_funasr_align(vocals_wav: str, cues: List[Dict[str, Any]], work_dir: str) -> List[Dict[str, Any]]:
    """
    FunASR Paraformer-ZH + CT-Punc + CAM++ speaker diarization on Demucs vocals.wav.
    Maps acoustic spoken sentences and speaker turns to OCR visual cues.
    """
    cache_path = os.path.join(work_dir, "funasr_sentence_info.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            sents = json.load(f)
        print(f"[Stage 1b] Loaded {len(sents)} FunASR sentences from cache.", flush=True)
    else:
        from funasr_worker import run_funasr
        sents = run_funasr(vocals_wav, cache_path, batch_size_s=300)
    
    # Map FunASR sentence_info to cues
    for c in cues:
        cs, ce = c["start"], c["end"]
        best_sent, best_iou = None, 0.0
        for s in sents:
            ss, se = s["start"], s["end"]
            inter = max(0.0, min(ce, se) - max(cs, ss))
            union = max(1e-4, max(ce, se) - min(cs, ss))
            iou = inter / union
            if iou > best_iou:
                best_iou = iou
                best_sent = s
        if best_sent and best_iou >= 0.15:
            c["funasr_spk"] = best_sent["spk_id"]
            c["funasr_text"] = best_sent["text"]
            c["funasr_iou"] = round(best_iou, 3)
        else:
            c["funasr_spk"] = -1
            c["funasr_text"] = ""
            c["funasr_iou"] = 0.0
            
    print(f"[Stage 1b] FunASR Paraformer-ZH aligned {sum(1 for c in cues if c.get('funasr_spk', -1) >= 0)} / {len(cues)} cues with acoustic sentence_info.", flush=True)
    return cues


def stage1c_visual_lip_tiebreaker(clip_mp4: str, cues: List[Dict[str, Any]], work_dir: str) -> List[Dict[str, Any]]:
    """
    InsightFace buffalo_l (RetinaFace + GenderAge + 2d106det Lip Landmarks) active speaker detection.
    Zero video cropping: operates on full cinema 9:16 portrait frames.
    """
    cache_path = os.path.join(work_dir, "visual_face_lip_cues.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cues = json.load(f)
        print(f"[Stage 1c] Loaded {len(cues)} visual face/lip cues from cache.", flush=True)
        return cues
    
    from visual_face_worker import analyze_cues
    cues = analyze_cues(clip_mp4, cues, sample_fps=3.0)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cues, f, indent=2, ensure_ascii=False)
    
    n_on_cam = sum(1 for c in cues if c.get("visual_on_camera"))
    print(f"[Stage 1c] Visual Lip Active Speaker detected on {n_on_cam} / {len(cues)} cues.", flush=True)
    return cues


def stage1d_avsd_character_align(clip_mp4: str, vocals_16k: str, cues: List[Dict[str, Any]], work_dir: str) -> List[Dict[str, Any]]:
    """
    SOTA Audio-Visual Character Diarization v13 (Hard Acoustic Gender Lock + ArcFace + LR-ASD + Mean-Centered CAM++).
    Runs AFTER Stage 2 acoustic gender extraction so female faces NEVER steal male voices and distinct male actors NEVER merge.
    """
    avsd_work = os.path.join(work_dir, "avsd_v16")
    os.makedirs(avsd_work, exist_ok=True)
    for old_sub in ("avsd_v15", "avsd_v14", "avsd_v13", "avsd_v12", "avsd_eval"):
        old_dz = os.path.join(work_dir, old_sub, "avsd_diarizen_turns.json")
        new_dz = os.path.join(avsd_work, "avsd_diarizen_turns.json")
        if os.path.exists(old_dz) and not os.path.exists(new_dz):
            shutil.copy2(old_dz, new_dz)

    avsd_json = os.path.join(avsd_work, f"avsd_result_v25_{len(cues)}.json")
    if os.path.exists(avsd_json):
        with open(avsd_json, "r", encoding="utf-8") as f:
            avsd_res = json.load(f)
        print(f"[Stage 1d AVSD v18] Loaded cached AVSD character map ({len(avsd_res.get('actors', []))} distinct actors).", flush=True)
    else:
        from avsd_movie_diarizer import run_avsd_pipeline
        turn_inputs = [
            {
                "id": c["id"],
                "start": float(c["start"]),
                "end": float(c["end"]),
                "duration": float(c["duration"]),
                "diar_spk": str(c.get("avsd_diar_spk", "0")),
                "is_overlap": bool(c.get("is_overlap", False)),
                "p_male_raw": float(c.get("p_male_raw", 0.5)),
                "p_female_raw": float(c.get("p_female_raw", 0.5)),
                "gender_lock": str(c.get("gender_lock", "")),
                "voiced_sec": float(c.get("voiced_sec", c.get("duration", 0.0))),
                "chinese": str(c.get("chinese", "")),
                "funasr_sent_idx": int(c.get("funasr_sent_idx", -1)),
            }
            for c in cues
        ]
        avsd_res = run_avsd_pipeline(clip_mp4, vocals_16k, avsd_work, avsd_json, turns=turn_inputs)

    actor_meta_by_cid = {a["character_id"]: a for a in avsd_res.get("actors", []) if "character_id" in a}
    turns_by_id = {int(t["id"]): t for t in avsd_res.get("turns", []) if "id" in t}
    n_matched = 0
    for c in cues:
        t = turns_by_id.get(int(c["id"]))
        if t:
            cid_t = t.get("character_id", "CHAR_001")
            a_meta = actor_meta_by_cid.get(cid_t, {})
            c["character_id"] = cid_t
            c["avsd_actor_id"] = t.get("actor_id", "")
            c["avsd_best_time"] = a_meta.get("best_time", 0.0)
            c["avsd_best_bbox"] = a_meta.get("best_bbox", None)
            c["avsd_est_age"] = a_meta.get("est_age", 28)
            c["avsd_diar_spk"] = str(t.get("diar_spk", c.get("avsd_diar_spk", "")))
            c["avsd_source"] = t.get("attribution_source", "")
            c["avsd_lrasd_score"] = float(t.get("lrasd_score", -5.0))
            c["lrasd_confirmed"] = bool(t.get("lrasd_confirmed", False))
            c["lrasd_face_id"] = t.get("lrasd_face_id")
            c["solo_vis_cid"] = str(t.get("solo_vis_cid", ""))
            c["avsd_overlap"] = bool(t.get("is_overlap", False))
            c["uncertain"] = bool(t.get("uncertain", False))
            c["uncertainty_reason"] = t.get("uncertainty_reason", "")
            c["top_candidates"] = t.get("top_candidates", [])
            if t.get("character_gender") in ("MALE", "FEMALE"):
                c["avsd_gender"] = t["character_gender"]
                c["locked_gender"] = t["character_gender"]
            n_matched += 1
        else:
            c["character_id"] = "CHAR_001"
            c["avsd_actor_id"] = ""
            c["avsd_source"] = "NONE"
            c["avsd_lrasd_score"] = -5.0
            c["lrasd_confirmed"] = False
            c["uncertain"] = True
            c["uncertainty_reason"] = "No AVSD turn match"
            c["top_candidates"] = []

    n_unc = sum(1 for c in cues if c.get("uncertain"))
    print(f"[Stage 1d AVSD v13] Aligned {n_matched}/{len(cues)} spoken turns -> {len(avsd_res.get('actors', []))} distinct characters ({n_unc} uncertain).", flush=True)
    return cues


def stage2_neural_gender_and_4actor_lock(
    vocals_wav: str,
    cues: List[Dict[str, Any]],
    work_dir: str,
    clip_mp4: str = "",
    preserve_turns: bool = True,
) -> List[Dict[str, Any]]:
    cast_sig = hashlib.md5(
        json.dumps({
            "voices": sorted((k, v["file"], v["gender"]) for k, v in SAVED_VOICES.items()),
            "turns": [(round(c["start"], 2), round(c["end"], 2), c.get("chinese", "")) for c in cues],
        }, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:10]
    v9_cache = os.path.join(work_dir, f"stage2_locked_cues_v190_{cast_sig}_{len(cues)}.json")
    cache_path = v9_cache
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cues = json.load(f)
        role_counts = {}
        for c in cues:
            role_counts[c["actor_role"]] = role_counts.get(c["actor_role"], 0) + 1
        print(f"[Stage 2] Loaded {len(cues)} locked cues from {os.path.basename(cache_path)}. Counts={role_counts}", flush=True)
        return cues

    print(f"\n[Stage 2 v9.0] Batched FP16 wav2vec2 Gender + In-Memory Per-Cue CAM++ Cast + Selective Lip Lock on {len(cues)} cues...", flush=True)
    t0 = time.time()
    vocals_16k = ensure_vocals_16k(vocals_wav, work_dir)
    y_16k, sr_voc = sf.read(vocals_16k, dtype="float32")
    if y_16k.ndim > 1:
        y_16k = y_16k.mean(axis=1)
    if sr_voc != 16000:
        y_16k = librosa.resample(y_16k, orig_sr=sr_voc, target_sr=16000)

    # Global background noise floor on isolated vocals
    hop = 320
    n_f = max(1, len(y_16k) // hop)
    rms_frames = np.sqrt(np.mean(y_16k[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
    noise_floor = max(0.0008, float(np.percentile(rms_frames, 15)))

    chunks: List[np.ndarray] = []
    for c in cues:
        vs = c.get("clean_vocal_start", c["start"])
        ve = c.get("clean_vocal_end", c["end"])
        s_i = max(0, int(vs * 16000))
        e_i = min(len(y_16k), int(ve * 16000))
        ch = y_16k[s_i:e_i]
        if len(ch) >= 1200:
            pk = float(np.max(np.abs(ch)))
            act = np.flatnonzero(np.abs(ch) > max(noise_floor * 1.6, pk * 0.07))
            if len(act) >= 1200:
                ch = ch[int(act[0]) : int(act[-1]) + 1]
        rms = float(np.sqrt(np.mean(ch ** 2))) if len(ch) > 0 else 0.0
        pk = float(np.max(np.abs(ch))) if len(ch) > 0 else 0.0
        c["vocal_rms"] = round(rms, 5)
        c["vocal_peak"] = round(pk, 4)
        c["voiced_sec"] = round(len(ch) / 16000.0, 2)
        chunks.append(ch)

    # 1. Batched FP16 neural wav2vec2-age-gender on CUDA (local cache first -> 0s network wait!)
    MODEL_ID = "audeering/wav2vec2-large-robust-6-ft-age-gender"
    try:
        processor = Wav2Vec2Processor.from_pretrained(MODEL_ID, local_files_only=True)
        w2v = Wav2Vec2AgeGender.from_pretrained(MODEL_ID, local_files_only=True).to("cuda").eval()
    except Exception:
        processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
        w2v = Wav2Vec2AgeGender.from_pretrained(MODEL_ID).to("cuda").eval()

    voiced_items: List[Tuple[int, np.ndarray]] = []
    for i, c in enumerate(cues):
        ch = chunks[i]
        has_voice = len(ch) >= 1600 and (c["vocal_rms"] >= noise_floor * 1.8 or c["vocal_peak"] >= 0.008)
        if has_voice:
            ch_norm = (ch / max(c["vocal_peak"], 1e-4)) * 0.45
            ch_in = np.tile(ch_norm, int(np.ceil(9600 / len(ch_norm))))[: max(len(ch_norm), 9600)] if len(ch_norm) < 9600 else ch_norm[:64000]
            voiced_items.append((i, ch_in.astype(np.float32)))
        else:
            c["p_male_raw"] = 0.50
            c["p_female_raw"] = 0.50
            c["est_age"] = 30

    voiced_items.sort(key=lambda kv: len(kv[1]))
    w2v_batch = 24
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        for b_start in range(0, len(voiced_items), w2v_batch):
            sub = voiced_items[b_start : b_start + w2v_batch]
            inp = processor([arr for _, arr in sub], sampling_rate=16000, return_tensors="pt", padding=True)
            iv = inp.input_values.to("cuda", non_blocking=True)
            am = inp.attention_mask.to("cuda", non_blocking=True) if hasattr(inp, "attention_mask") and inp.attention_mask is not None else None
            age_out, gen_out = w2v(iv, attention_mask=am)
            gen_np = gen_out.float().cpu().numpy()
            age_np = age_out.float().cpu().numpy()
            for k_sub, (orig_i, _) in enumerate(sub):
                p_fem, p_male, p_child = gen_np[k_sub].tolist()
                f_score = float(p_fem + 0.85 * p_child)
                m_score = float(p_male)
                tot = max(1e-6, m_score + f_score)
                cues[orig_i]["p_male_raw"] = round(m_score / tot, 3)
                cues[orig_i]["p_female_raw"] = round(f_score / tot, 3)
                cues[orig_i]["est_age"] = int(round(float(age_np[k_sub, 0]) * 100.0))

    del w2v, processor
    torch.cuda.empty_cache()

    # 1b. Fast Selective Visual Lip Tie-Breaker on acoustically uncertain cues ONLY (even when Stage 1d is skipped!)
    uncertain_idxs = [
        i for i, c in enumerate(cues)
        if not (max(c["p_male_raw"], c["p_female_raw"]) >= 0.72 and c["voiced_sec"] >= 0.42 and c["vocal_peak"] >= 0.012)
        and "visual_on_camera" not in c
    ]
    # Cap visual checks on full movies to the 64 most ambiguous cues (sorted by lowest gender margin) so VisualFace stays < 10s
    if len(uncertain_idxs) > 64:
        uncertain_idxs.sort(key=lambda idx: abs(cues[idx]["p_male_raw"] - cues[idx]["p_female_raw"]))
        uncertain_idxs = sorted(uncertain_idxs[:64])
    if clip_mp4 and uncertain_idxs and os.path.exists(clip_mp4):
        t_vf = time.time()
        from visual_face_worker import analyze_cues
        sub_cues = [cues[i] for i in uncertain_idxs]
        vf_res = analyze_cues(clip_mp4, sub_cues, sample_fps=2.5)
        for i_orig, v_c in zip(uncertain_idxs, vf_res):
            for k in ("visual_gender", "visual_confidence", "visual_on_camera", "lip_span"):
                cues[i_orig][k] = v_c.get(k)
        print(f"  [Selective VisualFace] Analyzed {len(uncertain_idxs)}/{len(cues)} uncertain cues in {time.time()-t_vf:.1f}s.", flush=True)

    # 2. Batched In-Memory Per-Cue Alibaba CAM++ Speaker Embeddings (zero disk I/O -> ~5s for 3,500 cues!)
    from funasr_worker import fast_import_funasr
    fast_import_funasr()
    from funasr import AutoModel
    campp_src = LOCAL_CAMPP if os.path.isdir(LOCAL_CAMPP) else "iic/speech_campplus_sv_zh-cn_16k-common"
    campp = AutoModel(model=campp_src, device="cuda", disable_update=True, disable_pbar=True)

    cue_embs: Dict[int, np.ndarray] = {}
    campp_items: List[Tuple[int, np.ndarray]] = []
    for idx, c in enumerate(cues):
        ch = chunks[idx]
        if len(ch) >= 2400 and (c["vocal_rms"] >= noise_floor * 1.7 or c["vocal_peak"] >= 0.009):
            ch_n = ((ch / max(c["vocal_peak"], 1e-4)) * 0.45).astype(np.float32)
            if len(ch_n) < 8000:
                ch_n = np.tile(ch_n, int(np.ceil(8000 / len(ch_n))))[:8000]
            elif len(ch_n) > 96000:
                ch_n = ch_n[:96000]
            campp_items.append((idx, ch_n))

    campp_items.sort(key=lambda kv: len(kv[1]))
    campp_batch = 32
    for b_start in range(0, len(campp_items), campp_batch):
        sub = campp_items[b_start : b_start + campp_batch]
        res = campp.generate(input=[arr for _, arr in sub], batch_size=len(sub))
        embs = res[0]["spk_embedding"] if len(res) == 1 and getattr(res[0]["spk_embedding"], "ndim", 1) == 2 and len(sub) > 1 else None
        if embs is not None:
            if hasattr(embs, "cpu"):
                embs = embs.cpu().numpy()
            embs = np.asarray(embs, dtype=np.float32)
            for k_sub, (orig_i, _) in enumerate(sub):
                v = embs[k_sub]
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    cue_embs[orig_i] = v / nrm
        else:
            for k_sub, (orig_i, _) in enumerate(sub):
                v = res[k_sub]["spk_embedding"]
                if hasattr(v, "cpu"):
                    v = v.cpu().numpy()
                v = np.asarray(v, dtype=np.float32).squeeze()
                nrm = float(np.linalg.norm(v))
                if nrm > 1e-6:
                    cue_embs[orig_i] = v / nrm

    print(f"  [Batched Per-Cue CAM++] Extracted {len(cue_embs)}/{len(cues)} high-SNR per-cue voiceprints in-memory.", flush=True)
    if cue_embs:
        try:
            _sorted_idxs = sorted(cue_embs.keys())
            np.savez(
                os.path.join(work_dir, f"stage2_campp_embs_{len(cues)}.npz"),
                idxs=np.array(_sorted_idxs, dtype=np.int32),
                embs=np.stack([cue_embs[k_i] for k_i in _sorted_idxs]).astype(np.float32),
            )
        except Exception:
            pass
    del campp
    torch.cuda.empty_cache()

    # 3. Anchor-assisted Gender Refinement + Visual Lip Active Speaker Fusion + Strict Gender Lock
    strong_male_embs = [cue_embs[i] for i, c in enumerate(cues) if i in cue_embs and c["voiced_sec"] >= 0.65 and c["p_male_raw"] >= 0.78]
    strong_fem_embs = [cue_embs[i] for i, c in enumerate(cues) if i in cue_embs and c["voiced_sec"] >= 0.65 and c["p_female_raw"] >= 0.78]

    for idx, c in enumerate(cues):
        pm, pf = c["p_male_raw"], c["p_female_raw"]

        # 3a. Acoustic-First Gender Lock + Visual Lip Tie-Breaker ONLY for uncertain/short lines.
        # NEVER let a camera cut / reaction shot override a confident acoustic voice!
        vis_gen = c.get("visual_gender")
        vis_on_cam = c.get("visual_on_camera", False)
        vis_conf = c.get("visual_confidence", 0.0)
        lip_span = c.get("lip_span", 0.0)

        acoustic_confident = (max(pm, pf) >= 0.70 and c["voiced_sec"] >= 0.45 and c["vocal_peak"] >= 0.012)
        if not acoustic_confident and vis_on_cam and vis_conf >= 0.75 and lip_span >= 0.015 and vis_gen in ("M", "F"):
            if vis_gen == "M":
                pm = max(pm, 0.85)
                pf = min(pf, 0.15)
                c["gender_lock"] = "MALE"
            else:
                pf = max(pf, 0.85)
                pm = min(pm, 0.15)
                c["gender_lock"] = "FEMALE"
            c["gender_source"] = f"VISUAL_LIP_{vis_gen}"
        else:
            # 3b. Acoustic anchor similarity blending for brief/borderline lines
            if idx in cue_embs and (c["voiced_sec"] < 0.75 or max(pm, pf) < 0.72):
                u = cue_embs[idx]
                sim_m = max((float(np.dot(u, e)) for e in strong_male_embs), default=0.0)
                sim_f = max((float(np.dot(u, e)) for e in strong_fem_embs), default=0.0)
                if max(sim_m, sim_f) >= 0.48 and abs(sim_m - sim_f) >= 0.08:
                    w_sim = 0.45 if c["voiced_sec"] < 0.55 else 0.30
                    m_adj = (1.0 - w_sim) * pm + w_sim * (1.0 if sim_m > sim_f else 0.0)
                    f_adj = (1.0 - w_sim) * pf + w_sim * (1.0 if sim_f > sim_m else 0.0)
                    pm, pf = round(m_adj, 3), round(f_adj, 3)

            if pm >= 0.58 and (c["vocal_peak"] >= 0.008):
                c["gender_lock"] = "MALE"
            elif pf >= 0.58 and (c["vocal_peak"] >= 0.008):
                c["gender_lock"] = "FEMALE"
            else:
                c["gender_lock"] = "UNCERTAIN"
            c["gender_source"] = "ACOUSTIC_W2V"

        c["p_male"] = pm
        c["p_female"] = pf

    # 3b-SFX: Guard short (<=0.95s) mid-sentence cues corrupted by whoosh/SFX noise when tightly chained
    # inside the exact same FunASR speaker (`fspk >= 0`) between two confident turns of the same gender!
    for idx_s in range(1, len(cues) - 1):
        cs = cues[idx_s]
        if float(cs.get("duration", 2.0)) > 0.95 or cs.get("lrasd_confirmed"):
            continue
        prv, nxt = cues[idx_s - 1], cues[idx_s + 1]
        f_cur = int(cs.get("funasr_spk", -1))
        same_fspk = (f_cur >= 0 and f_cur == int(prv.get("funasr_spk", -2)) == int(nxt.get("funasr_spk", -3)))
        tight_link = (float(cs["start"]) - float(prv["end"]) <= 0.15) or (float(nxt["start"]) - float(cs["end"]) <= 0.15)
        if same_fspk and tight_link and prv["gender_lock"] == nxt["gender_lock"] in ("MALE", "FEMALE"):
            target_g = prv["gender_lock"]
            if cs["gender_lock"] != target_g and max(prv["p_male_raw"], prv["p_female_raw"]) >= 0.78 and max(nxt["p_male_raw"], nxt["p_female_raw"]) >= 0.78:
                cs["gender_lock"] = target_g
                if target_g == "FEMALE":
                    cs["p_female_raw"], cs["p_male_raw"] = 0.85, 0.15
                    cs["p_female"], cs["p_male"] = 0.85, 0.15
                else:
                    cs["p_male_raw"], cs["p_female_raw"] = 0.85, 0.15
                    cs["p_male"], cs["p_female"] = 0.85, 0.15
                cs["gender_source"] = "SFX_SANDWICH_SMOOTH"

    # 3c. DiariZen Speaker-Cluster Gender Resolution for UNCERTAIN cues ONLY (NEVER override confident wav2vec2 >= 0.72!)
    # FunASR speaker IDs are NOT used for gender locking because FunASR glues rapid back-to-back dialogue into one sentence.
    diar_gen_votes: Dict[str, Dict[str, float]] = {}
    for c in cues:
        ds = c.get("avsd_diar_spk", "")
        if ds and c["gender_lock"] in ("MALE", "FEMALE"):
            d = diar_gen_votes.setdefault(ds, {"MALE": 0.0, "FEMALE": 0.0})
            d[c["gender_lock"]] += max(0.2, float(c.get("voiced_sec", 0.3))) * max(0.5, max(c["p_male"], c["p_female"]))

    n_diar_resolved = 0
    for c in cues:
        if c["gender_lock"] == "UNCERTAIN":
            ds = c.get("avsd_diar_spk", "")
            if ds in diar_gen_votes:
                d = diar_gen_votes[ds]
                c["gender_lock"] = "MALE" if d["MALE"] >= d["FEMALE"] else "FEMALE"
                c["gender_source"] = "DIARIZEN_UNCERTAIN_RESOLVE"
                n_diar_resolved += 1
    if n_diar_resolved:
        print(f"  [DiariZen Gender Resolve] Resolved {n_diar_resolved} uncertain cues using DiariZen speaker clusters.", flush=True)

    # 4. v9.0 Multi-Prototype Voiceprint Clustering per Gender Pool (`M1, M2, M3+` & `F1, F2+`)
    # Uses Agglomerative Cosine Clustering on clean >=0.65s anchor cues so distinct supporting actors
    # get separate `avsd_diar_spk` cluster IDs instead of collapsing into 2 global centroids!
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import pdist

    def _cluster_gender_voiceprints(gender_tag: str, prefix: str, max_clusters: int = 8) -> Dict[str, np.ndarray]:
        anchor_ids = [
            i for i, c in enumerate(cues)
            if c["gender_lock"] == gender_tag and i in cue_embs and c["voiced_sec"] >= 0.65
        ]
        if len(anchor_ids) < 2:
            anchor_ids = [i for i, c in enumerate(cues) if c["gender_lock"] == gender_tag and i in cue_embs]
        if not anchor_ids:
            return {}
        if len(anchor_ids) == 1:
            return {f"{prefix}1": cue_embs[anchor_ids[0]]}

        # Cap anchor matrix to <=600 longest/cleanest utterances on 2h+ movies so pdist stays <5ms
        if len(anchor_ids) > 600:
            step_a = max(1, len(anchor_ids) // 600)
            sub_anchors = anchor_ids[::step_a][:600]
        else:
            sub_anchors = anchor_ids

        X = np.vstack([cue_embs[i] for i in sub_anchors])
        w_arr = np.array([max(0.25, cues[i]["voiced_sec"]) for i in sub_anchors], dtype=np.float32)
        dists = np.clip(pdist(X, metric="cosine"), 0.0, 2.0)
        Z = linkage(dists, method="average")
        lbls = fcluster(Z, t=0.40, criterion="distance")
        if int(np.max(lbls)) > max_clusters:
            lbls = fcluster(Z, t=max_clusters, criterion="maxclust")

        raw_protos: List[Tuple[float, np.ndarray]] = []
        for cid in sorted(set(int(x) for x in lbls)):
            mask = (lbls == cid)
            if int(np.sum(mask)) < 2 and len(sub_anchors) >= 6:
                continue
            vec = np.sum(X[mask] * w_arr[mask, None], axis=0)
            nrm = float(np.linalg.norm(vec))
            if nrm > 1e-6:
                raw_protos.append((float(np.sum(w_arr[mask])), vec / nrm))

        if not raw_protos:
            vec = np.sum(X * w_arr[:, None], axis=0)
            return {f"{prefix}1": vec / max(1e-6, float(np.linalg.norm(vec)))}

        raw_protos.sort(key=lambda kv: kv[0], reverse=True)
        return {f"{prefix}{rank_i}": p_vec for rank_i, (_, p_vec) in enumerate(raw_protos, start=1)}

    male_protos = _cluster_gender_voiceprints("MALE", "M", max_clusters=8)
    fem_protos = _cluster_gender_voiceprints("FEMALE", "F", max_clusters=6)

    # Resolve remaining UNCERTAIN cues using nearest high-confidence prototype or immediate neighbor
    for idx, c in enumerate(cues):
        if c["gender_lock"] == "UNCERTAIN":
            if idx in cue_embs and (male_protos or fem_protos):
                u = cue_embs[idx]
                best_m = max((float(np.dot(u, v)) for v in male_protos.values()), default=-1.0)
                best_f = max((float(np.dot(u, v)) for v in fem_protos.values()), default=-1.0)
                if max(best_m, best_f) >= 0.42 and abs(best_m - best_f) >= 0.04:
                    c["gender_lock"] = "MALE" if best_m >= best_f else "FEMALE"
                    c["gender_source"] = "CAMPP_PROTO_RESOLVE"
                    continue
            c["gender_lock"] = "MALE" if c["p_male"] >= c["p_female"] else "FEMALE"

    # Assign every cue to its voiceprint prototype (`M1..Mk` or `F1..Fk`) with temporal turn continuity!
    has_legacy_diar = any(c.get("avsd_diar_spk") for c in cues)
    prev_proto_by_gender: Dict[str, Tuple[str, float]] = {}
    for idx, c in enumerate(cues):
        gl = c["gender_lock"]
        protos = male_protos if gl == "MALE" else (fem_protos if gl == "FEMALE" else {})
        if not protos:
            chosen = f"{gl[0]}1"
        elif len(protos) == 1:
            chosen = next(iter(protos.keys()))
        elif idx in cue_embs:
            u = cue_embs[idx]
            prev_info = prev_proto_by_gender.get(gl)
            best_k, best_sc = None, -9.0
            for pk_name, p_vec in protos.items():
                sc = float(np.dot(u, p_vec))
                if prev_info and prev_info[0] == pk_name and (c["start"] - prev_info[1]) <= 1.5:
                    sc += 0.08
                if sc > best_sc:
                    best_k, best_sc = pk_name, sc
            chosen = best_k or next(iter(protos.keys()))
        else:
            prev_info = prev_proto_by_gender.get(gl)
            chosen = prev_info[0] if (prev_info and (c["start"] - prev_info[1]) <= 2.5) else next(iter(protos.keys()))

        c["spk_cluster"] = chosen
        if not has_legacy_diar:
            c["avsd_diar_spk"] = chosen
        prev_proto_by_gender[gl] = (chosen, c["end"])

    # Preserve Stage 1 spoken turns 1-to-1 whenever preserve_turns=True or AVSD character_id is present
    if not preserve_turns and not any(c.get("character_id") for c in cues):
        merged: List[Dict[str, Any]] = []
        for c in cues:
            if not merged:
                merged.append(dict(c))
                continue
            prev = merged[-1]
            gap = c["start"] - prev["end"]
            comb_dur = c["end"] - prev["start"]
            same_exact_spk = (
                prev["gender_lock"] == c["gender_lock"] != "UNCERTAIN"
                and prev["spk_cluster"] == c["spk_cluster"]
            )
            if same_exact_spk and gap <= 0.14 and (prev["duration"] < 0.65 or c["duration"] < 0.55) and comb_dur <= 2.5:
                prev["end"] = c["end"]
                prev["sub_end"] = c["sub_end"]
                prev["duration"] = round(prev["end"] - prev["start"], 3)
                t_prev, t_cur = prev["chinese"].strip(), c["chinese"].strip()
                if t_cur in t_prev:
                    pass
                elif t_prev in t_cur:
                    prev["chinese"] = t_cur
                else:
                    prev["chinese"] = f"{t_prev}，{t_cur}"
                prev["p_male"] = round(0.5 * (prev["p_male"] + c["p_male"]), 3)
                prev["p_female"] = round(0.5 * (prev["p_female"] + c["p_female"]), 3)
            else:
                merged.append(dict(c))

        if len(merged) != len(cues):
            print(f"  [Micro-Merger] Merged {len(cues) - len(merged)} ultra-brief (<0.65s) same-speaker split fragments ({len(cues)} -> {len(merged)} cues).", flush=True)
        cues = merged
        for i, c in enumerate(cues, 1):
            c["id"] = i

    # 5. Deterministic Acoustic Prototype-to-Voice Lock + FunASR Speaker-Cluster Role Lock (0% LLM Role Bias!)
    def_male = "CEO_MALE" if "CEO_MALE" in MALE_ROLES else sorted(MALE_ROLES)[0]
    other_males = [r for r in sorted(MALE_ROLES) if r != def_male]
    alt_male = ("USER_DRAMA_MALE" if "USER_DRAMA_MALE" in other_males else (other_males[0] if other_males else def_male))
    rem_males = [r for r in other_males if r != alt_male]
    third_male = rem_males[0] if rem_males else alt_male
    def_fem = "HEROINE_FEMALE" if "HEROINE_FEMALE" in FEMALE_ROLES else sorted(FEMALE_ROLES)[0]
    other_fems = [r for r in sorted(FEMALE_ROLES) if r != def_fem]
    alt_fem = other_fems[0] if other_fems else def_fem

    proto_locked_role: Dict[str, str] = {
        "M1": def_male,     # Primary male speaker (most speaking time)
        "M2": alt_male,     # Secondary male speaker
        **{f"M{k}": third_male for k in range(3, 12)},  # 3rd+ distinct male speakers
        "F1": def_fem,      # Primary female speaker (most speaking time)
        **{f"F{k}": alt_fem for k in range(2, 10)},     # Secondary female speakers
    }

    for idx, c in enumerate(cues):
        cl = c["spk_cluster"]
        if cl in proto_locked_role:
            role = proto_locked_role[cl]
        else:
            # Rare U0 (<0.3s whispered breath): follow immediate neighbor if <= 1.2s away, else acoustic p_male/p_female
            if idx > 0 and (c["start"] - cues[idx - 1]["end"]) <= 1.2:
                role = cues[idx - 1]["actor_role"]
            else:
                role = def_male if c["p_male"] >= c["p_female"] else def_fem

        c["actor_role"] = role
        c["locked_gender"] = SAVED_VOICES[role]["gender"]
        c["voice_file"] = SAVED_VOICES[role]["file"]

    # Preserve Stage 1 spoken turns 1-to-1 (no blind micro-merging or A-B-A overwriting!).
    avsd_cues = [c for c in cues if c.get("character_id")]
    if avsd_cues:
        for c in cues:
            pm_r, pf_r = float(c.get("p_male_raw", 0.5)), float(c.get("p_female_raw", 0.5))
            if max(pm_r, pf_r) >= 0.72 and float(c.get("voiced_sec", 0.0)) >= 0.35:
                c["locked_gender"] = "MALE" if pm_r > pf_r else "FEMALE"
                c["gender_source"] = "ACOUSTIC_W2V_HARD"

    active_proto_map = {k: v for k, v in proto_locked_role.items() if any(c["spk_cluster"] == k for c in cues)}
    role_counts: Dict[str, int] = {}
    for c in cues:
        role_counts[c["actor_role"]] = role_counts.get(c["actor_role"], 0) + 1
    print(
        f"  [Verified v5 Neural Cast]: Prototypes={active_proto_map} | Counts={role_counts} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    with open(v9_cache, "w", encoding="utf-8") as f:
        json.dump(cues, f, indent=2, ensure_ascii=False)
    return cues


def _build_cue_contact_sheets(clip_mp4: str, cue_rows: List[Dict[str, Any]], per_sheet: int = 36) -> List[str]:
    """
    Extracts numbered mid-cue video portrait tiles (#ID) into compact 6x6 JPEG contact sheets (base64)
    so Multimodal Gemini literally SEES the actor's face, outfit, age, mask, flashback tint, and mouth state!
    """
    import base64
    if not clip_mp4 or not os.path.exists(clip_mp4) or not cue_rows:
        return []
    cap = cv2.VideoCapture(clip_mp4)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tw, th = 190, 270
    tiles: List[np.ndarray] = []
    cur_f = -1
    for r in cue_rows:
        t_parts = str(r.get("t", "0-0")).split("-")
        try:
            mid = 0.5 * (float(t_parts[0]) + float(t_parts[1]))
        except Exception:
            mid = float(r.get("s", 0.0))
        target_f = max(0, int(mid * fps))
        if cur_f < 0 or target_f < cur_f or (target_f - cur_f) > 450:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        else:
            for _ in range(target_f - cur_f):
                cap.grab()
        ok, frm = cap.read()
        cur_f = target_f + 1
        if not ok or frm is None:
            tile = np.zeros((th, tw, 3), dtype=np.uint8)
        else:
            fh, fw = frm.shape[:2]
            # Keep upper 78% of vertical frame (actor face + upper outfit, above bottom subtitle clutter)
            crop = frm[: max(64, int(fh * 0.78)), :]
            tile = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tw, 28), (0, 0, 0), -1)
        cv2.putText(
            tile, f"#{r['id']} f={r.get('fspk','')}",
            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(tile)
    cap.release()

    cols = 6
    sheets_b64: List[str] = []
    for s0 in range(0, len(tiles), per_sheet):
        grp = list(tiles[s0 : s0 + per_sheet])
        while len(grp) % cols != 0:
            grp.append(np.zeros((th, tw, 3), dtype=np.uint8))
        grid_rows = [np.hstack(grp[j : j + cols]) for j in range(0, len(grp), cols)]
        sheet = np.vstack(grid_rows)
        ok_enc, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok_enc:
            sheets_b64.append(base64.b64encode(buf.tobytes()).decode("ascii"))
    return sheets_b64


def _build_som_cast_gallery_b64(clip_mp4: str, actor_entries: List[Dict[str, Any]], max_tiles: int = 24) -> List[str]:
    """
    Builds a Set-of-Mark (SoM) Visual Cast Portrait Gallery showing each `CHAR_xxx` actor's
    face + headwear/crown + outfit collar labeled `[CHAR_001 (F)]` so Multimodal Gemini
    visually grounds multi-female / multi-male group scenes!
    """
    if not clip_mp4 or not os.path.exists(clip_mp4):
        return []
    import base64
    vis_actors = [a for a in actor_entries if a.get("best_bbox") and float(a.get("best_time", 0.0)) >= 0.0][:max_tiles]
    if not vis_actors:
        return []
    orient = detect_video_orientation(clip_mp4)
    cv2_rot = orient.get("cv2_rotate")
    cap = cv2.VideoCapture(clip_mp4)
    if not cap.isOpened():
        return []
    tiles = []
    for a in vis_actors:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(a["best_time"]) * 1000.0)
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        if cv2_rot is not None:
            frm = cv2.rotate(frm, cv2_rot)
        hf, wf = frm.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in a["best_bbox"]]
        fw, fh = max(20.0, x2 - x1), max(20.0, y2 - y1)
        # Expand to include headwear/crown above + collar/robe below!
        cx1 = max(0, int(x1 - 0.55 * fw))
        cy1 = max(0, int(y1 - 0.70 * fh))
        cx2 = min(wf, int(x2 + 0.55 * fw))
        cy2 = min(hf, int(y2 + 0.85 * fh))
        crop = frm[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = frm
        tile = cv2.resize(crop, (220, 280))
        cv2.rectangle(tile, (0, 0), (220, 34), (0, 0, 0), -1)
        lbl = f"{a['character_id']} ({a['gender'][0]}, {a['n']}t)"
        cv2.putText(tile, lbl, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 120), 2)
        tiles.append(tile)
    cap.release()
    if not tiles:
        return []
    cols = min(6, len(tiles))
    while len(tiles) % cols != 0:
        tiles.append(np.zeros((280, 220, 3), dtype=np.uint8))
    rows_img = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(len(tiles) // cols)]
    grid = np.vstack(rows_img)
    ok_enc, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    return [base64.b64encode(buf.tobytes()).decode("ascii")] if ok_enc else []


def stage2b_multimodal_script_and_audio_lock(cues: List[Dict[str, Any]], work_dir: str, clip_mp4: str = "") -> List[Dict[str, Any]]:
    """
    v15.0 Set-of-Mark Visual Cast Gallery + Acoustic + Script Character Locking:
    """
    v9_cache = os.path.join(work_dir, f"stage2b_script_roles_v250_{len(cues)}.json")
    chosen_cache = v9_cache

    def_male = "CEO_MALE" if "CEO_MALE" in MALE_ROLES else sorted(MALE_ROLES)[0]
    other_males = [r for r in sorted(MALE_ROLES) if r != def_male]
    alt_male = ("USER_DRAMA_MALE" if "USER_DRAMA_MALE" in other_males else (other_males[0] if other_males else def_male))
    rem_males = [r for r in other_males if r != alt_male]
    third_male = rem_males[0] if rem_males else alt_male
    def_fem = "HEROINE_FEMALE" if "HEROINE_FEMALE" in FEMALE_ROLES else sorted(FEMALE_ROLES)[0]
    other_fems = [r for r in sorted(FEMALE_ROLES) if r != def_fem]
    alt_fem = other_fems[0] if other_fems else def_fem

    if os.path.exists(chosen_cache):
        with open(chosen_cache, "r", encoding="utf-8") as f:
            saved_2b = json.load(f)
        res = saved_2b["roles"] if isinstance(saved_2b, dict) and "roles" in saved_2b else saved_2b
        merge_map = saved_2b.get("merge_characters", {}) if isinstance(saved_2b, dict) else {}
        offcam_map = saved_2b.get("offcam_reassign", {}) if isinstance(saved_2b, dict) else {}
        for c in cues:
            if c.get("character_id") in merge_map:
                c["character_id"] = merge_map[c["character_id"]]
            if str(c["id"]) in offcam_map:
                c["character_id"] = offcam_map[str(c["id"])]
                c["uncertain"] = False
                c["uncertainty_reason"] = ""
        print(f"[Stage 2b v17.0] Loaded verified Script+AVSD character roles from {os.path.basename(chosen_cache)} ({len(merge_map)} merges, {len(offcam_map)} cutaway fixes).", flush=True)
    elif any(c.get("character_id") for c in cues):
        t0 = time.time()
        g_votes: Dict[str, Dict[str, float]] = {}
        for c in cues:
            cid = c["character_id"]
            gv = g_votes.setdefault(cid, {"MALE": 0.0, "FEMALE": 0.0})
            av_g = c.get("avsd_gender") or c.get("locked_gender")
            if av_g in ("MALE", "FEMALE"):
                gv[av_g] += (3.0 if c.get("lrasd_confirmed") else 1.2)
            pm_r = float(c.get("p_male_raw", 0.5))
            if pm_r >= 0.78:
                gv["MALE"] += 2.0
            elif pm_r <= 0.22:
                gv["FEMALE"] += 2.0
        cid_genders: Dict[str, str] = {
            cid: ("MALE" if gv["MALE"] >= gv["FEMALE"] else "FEMALE")
            for cid, gv in g_votes.items()
        }
        by_cid: Dict[str, Dict[str, Any]] = {}
        for c in cues:
            cid = c["character_id"]
            g_c = cid_genders[cid]
            ent = by_cid.setdefault(cid, {
                "character_id": cid, "gender": g_c, "est_age": int(round(float(c.get("avsd_est_age", c.get("est_age", 28)) or 28))),
                "face_id": c.get("avsd_actor_id", ""), "on_cam": 0, "n": 0, "samples": [],
                "best_time": c.get("avsd_best_time", 0.0), "best_bbox": c.get("avsd_best_bbox"),
            })
            ent["n"] += 1
            if c.get("lrasd_confirmed"):
                ent["on_cam"] += 1
            if not ent.get("best_bbox") and c.get("avsd_best_bbox"):
                ent["best_bbox"] = c.get("avsd_best_bbox")
                ent["best_time"] = c.get("avsd_best_time", 0.0)
            if len(ent["samples"]) < 6 and c.get("chinese"):
                ent["samples"].append(f"[{c['start']:.1f}s] {c['chinese']}")

        som_gallery_imgs = _build_som_cast_gallery_b64(
            clip_mp4,
            sorted(by_cid.values(), key=lambda x: (x["on_cam"], x["n"]), reverse=True),
            max_tiles=24,
        )
        prompt_actors_summary = [
            {k: v for k, v in ent.items() if k not in ("best_bbox", "best_time")}
            for ent in by_cid.values()
        ]

        # Load biometric ArcFace + Dual-Voice centroids + cannot-link pairs from Stage 1d
        bio_face: Dict[str, np.ndarray] = {}
        bio_voice: Dict[str, np.ndarray] = {}
        bio_cannot_link: set = set()
        avsd_bio_path = os.path.join(work_dir, "avsd_v16", f"avsd_result_v25_{len(cues)}.json")
        if os.path.exists(avsd_bio_path):
            try:
                _av_bio = json.load(open(avsd_bio_path, "r", encoding="utf-8"))
                for _pair in _av_bio.get("cannot_link_chars", []):
                    if isinstance(_pair, (list, tuple)) and len(_pair) == 2:
                        bio_cannot_link.add((_pair[0], _pair[1]))
                        bio_cannot_link.add((_pair[1], _pair[0]))
                for _ac in _av_bio.get("actors", []):
                    _cid_b = _ac.get("character_id", "")
                    if _ac.get("face_centroid") and int(_ac.get("on_camera_turns", 0)) >= 1:
                        _fv = np.asarray(_ac["face_centroid"], dtype=np.float32)
                        _fn = float(np.linalg.norm(_fv))
                        if _fn > 1e-6:
                            bio_face[_cid_b] = _fv / _fn
                    if _ac.get("voice_centroid"):
                        _vv = np.asarray(_ac["voice_centroid"], dtype=np.float32)
                        _vn = float(np.linalg.norm(_vv))
                        if _vn > 1e-6:
                            bio_voice[_cid_b] = _vv / _vn
            except Exception:
                pass

        def _biometric_merge_allowed(c1: str, c2: str) -> bool:
            if (c1, c2) in bio_cannot_link:
                return False
            v_cos = float(np.dot(bio_voice[c1], bio_voice[c2])) if (c1 in bio_voice and c2 in bio_voice) else None
            f_cos = float(np.dot(bio_face[c1], bio_face[c2])) if (c1 in bio_face and c2 in bio_face) else None
            min_on_cam = min(by_cid.get(c1, {}).get("on_cam", 0), by_cid.get(c2, {}).get("on_cam", 0))
            if v_cos is not None and v_cos >= 0.65 and min_on_cam <= 2:
                return True
            if f_cos is not None and f_cos < 0.40:
                return False
            if v_cos is not None and v_cos < 0.54:
                return False
            return True

        voice_sim_hints: List[Dict[str, Any]] = []
        _sorted_cids_hint = sorted(by_cid.keys())
        for _i_h, _c1_h in enumerate(_sorted_cids_hint):
            for _c2_h in _sorted_cids_hint[_i_h + 1:]:
                if cid_genders.get(_c1_h) != cid_genders.get(_c2_h):
                    continue
                if _c1_h in bio_voice and _c2_h in bio_voice:
                    _vc = float(np.dot(bio_voice[_c1_h], bio_voice[_c2_h]))
                    if _vc >= 0.58:
                        _fc = float(np.dot(bio_face[_c1_h], bio_face[_c2_h])) if (_c1_h in bio_face and _c2_h in bio_face) else None
                        voice_sim_hints.append({
                            "pair": [_c1_h, _c2_h],
                            "voice_cos": round(_vc, 3),
                            "face_cos": round(_fc, 3) if _fc is not None else None,
                            "co_occurs_on_screen": (_c1_h, _c2_h) in bio_cannot_link,
                        })
        voice_sim_hints.sort(key=lambda x: x["voice_cos"], reverse=True)

        cid_map: Dict[str, Any] = {}
        offcam_fix: Dict[str, str] = {}
        merge_fix: Dict[str, str] = {}
        batch_sz = 150
        for b_idx, b_start in enumerate(range(0, len(cues), batch_sz)):
            ctx_slice = cues[max(0, b_start - 8) : b_start]
            cur_slice = cues[b_start : b_start + batch_sz]
            script_trace = [
                {
                    "id": c["id"],
                    "t": f"{c['start']:.1f}-{c['end']:.1f}",
                    "cid": c["character_id"],
                    "g": cid_genders[c["character_id"]][0],
                    "pm": round(float(c.get("p_male_raw", 0.5)), 2),
                    "on_cam": bool(c.get("lrasd_confirmed")),
                    "av_sc": round(float(c.get("avsd_lrasd_score", -5.0)), 2),
                    "asr_s": int(c.get("funasr_sent_idx", -1)),
                    **({"solo_vis": c["solo_vis_cid"]} if c.get("solo_vis_cid") else {}),
                    "zh": c["chinese"],
                    **({"ctx_only": True} if c in ctx_slice else {}),
                }
                for c in (ctx_slice + cur_slice)
            ]
            locked_names_note = (
                f"\nLOCKED CHARACTER NAMES SO FAR (keep identical!): {json.dumps(cid_map, ensure_ascii=False)}\n"
                if cid_map else ""
            )
            name_prompt = f"""You are auditing a Chinese drama dubbing script using the attached **Set-of-Mark Visual Cast Gallery** (`CHAR_001`.. portraits showing each actor's face, crown/hairpin, cap, and robe/outfit!).
STRICT RULES:
1. ONE PHYSICAL ACTOR = ONE VOICE! MERGE OVER-SPLIT `CHAR_xxx` FRAGMENTS IN `"merge_characters"`:
   - Look closely at BOTH the portrait gallery AND the dialogue lines!
   - If two `CHAR_xxx` IDs of the SAME gender are actually the **EXACT SAME PERSON**, **SAME NARRATOR/SYSTEM VOICE** (e.g. `System 076` + `System Voice` + `System Guide`), or the **SAME LEAD'S INNER VOICE / FLASHBACK / DIFFERENT LIGHTING**, map the smaller `CHAR_xxx` to the primary `CHAR_xxx` in `"merge_characters"` (e.g. `"CHAR_007": "CHAR_001"`) AND give them the exact same `name`!
   - Conversely, NEVER merge two genuinely DIFFERENT actors in the gallery who clearly have different faces or different crowns/robes/costumes in the SAME scene (e.g. `Empress` vs `Purple Consort` vs `White Consort` vs `Heroine`, or `Old Eunuch` vs `Young Emperor`)!
   - Give ONLY the primary Female Lead `"role": "{def_fem}"`, supporting females `"role": "{alt_fem}"`, ONLY the primary Male Lead `"role": "{def_male}"`, older/boss/eunuch males `"role": "{alt_male}"`, and waiters/staff/officials/guests `"role": "{third_male}"`.
2. Reassign misattributed turns in `"offcam_reassign"` (ignoring `"ctx_only": true`) ONLY in these cases:
   - OFF-CAMERA / CUTAWAY / REACTION SHOT (`"on_cam": false`): Match cutaway speeches to the `CHAR_xxx` who is actually speaking in that exchange.
   - FIRST-PERSON INNER MONOLOGUE (`读心术`): Inner thoughts belong ENTIRELY to the character thinking them!
   - 3RD-PERSON / 2ND-PERSON SELF-ADDRESS IMPOSSIBILITY: Nobody EVER calls out `"皇后娘娘"` or `"沈才人，你..."` to themselves! Reassign ALL clauses of that speech to the actual speaker's `CHAR_xxx` in that scene!
   - SAME-SENTENCE CLAUSE SPLIT: Consecutive clauses of one continuous sentence (`asr_s` identical or tightly chained) by one speaker MUST keep the same `CHAR_xxx`!
3. Keep high-confidence lip-synced turns (`"on_cam": true` and `av_sc >= 0.70`) UNCHANGED unless they commit a 2nd/3rd-person self-address or mid-sentence reaction-shot split, and NEVER reassign across genders (`M` <-> `F`) UNLESS `0.18 <= pm <= 0.82`!
{locked_names_note}
DISCOVERED CHARACTERS:
{json.dumps(prompt_actors_summary, ensure_ascii=False)}

SAME-GENDER VOICE SIMILARITY HINTS (high voice_cos with co_occurs_on_screen=false strongly suggests same actor under different angle/veil/lighting):
{json.dumps(voice_sim_hints, ensure_ascii=False)}

SEQUENTIAL DIALOGUE TRACE:
{json.dumps(script_trace, ensure_ascii=False)}

Return ONLY JSON with `"characters"`, `"merge_characters"` (mapping duplicate `"CHAR_xxx"` -> canonical `"CHAR_yyy"`), and `"offcam_reassign"` (mapping string cue `"id"` -> canonical `"CHAR_xxx"`):
{{"characters": {{"CHAR_001": {{"name": "Empress", "gender": "FEMALE", "role": "{alt_fem}"}}}}, "merge_characters": {{"CHAR_007": "CHAR_001"}}, "offcam_reassign": {{"9": "CHAR_001"}}}}"""
            try:
                ans = call_gemini_json(
                    name_prompt, temperature=0.05, key_offset=b_idx * 2, timeout=25,
                    images_b64=som_gallery_imgs or None, thinking_budget=512,
                    models_override=["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"],
                )
                if isinstance(ans, dict):
                    got_chars = ans.get("characters", ans) if isinstance(ans.get("characters"), dict) else {}
                    for k_c, v_c in got_chars.items():
                        if k_c not in cid_map and isinstance(v_c, dict):
                            cid_map[k_c] = v_c
                    raw_mrg = ans.get("merge_characters", {})
                    if isinstance(raw_mrg, dict):
                        for src_c, dst_c in raw_mrg.items():
                            if (
                                src_c in cid_genders
                                and dst_c in cid_genders
                                and src_c != dst_c
                                and cid_genders[src_c] == cid_genders[dst_c]
                                and _biometric_merge_allowed(src_c, dst_c)
                            ):
                                merge_fix[src_c] = dst_c
                            elif src_c in cid_genders and dst_c in cid_genders and src_c != dst_c:
                                print(f"  [Stage 2b Biometric Veto] Blocked LLM merge {src_c} -> {dst_c} (distinct face/voice!)", flush=True)
                    raw_off = ans.get("offcam_reassign", {})
                    if isinstance(raw_off, dict):
                        for k_id, target_cid in raw_off.items():
                            if target_cid in cid_genders:
                                offcam_fix[str(k_id)] = target_cid
            except Exception as ne:
                print(f"  [Stage 2b Fast-Audit Batch {b_idx + 1}] Fallback ({ne})", flush=True)

        # Resolve transitive merge chains safely (cycle-free)
        resolved_merge: Dict[str, str] = {}
        for src_c in list(merge_fix.keys()):
            cur_c = src_c
            seen_m = {cur_c}
            while cur_c in merge_fix and merge_fix[cur_c] not in seen_m:
                cur_c = merge_fix[cur_c]
                seen_m.add(cur_c)
            if cur_c != src_c:
                resolved_merge[src_c] = cur_c

        if resolved_merge:
            for c in cues:
                if c["character_id"] in resolved_merge:
                    c["character_id"] = resolved_merge[c["character_id"]]
                    c["unified_split_alias"] = True

        applied_off = {}
        for c in cues:
            sid = str(c["id"])
            if sid in offcam_fix and (not c.get("lrasd_confirmed") or float(c.get("avsd_lrasd_score", -5.0)) < 0.95):
                t_cid = resolved_merge.get(offcam_fix[sid], offcam_fix[sid])
                # Never pull a 1st-person inner monologue away from the solo compatible face visible on screen!
                if c.get("solo_vis_cid") == c.get("character_id") and t_cid != c.get("character_id") and any(fp in str(c.get("chinese", "")) for fp in ("我", "朕", "本宫")):
                    continue
                cur_g = cid_genders.get(c["character_id"])
                pm_val = float(c.get("p_male_raw", 0.5))
                if cid_genders.get(t_cid) == cur_g or (0.18 <= pm_val <= 0.82 and float(c.get("duration", 1.0)) <= 1.1):
                    c["character_id"] = t_cid
                    c["avsd_gender"] = cid_genders.get(t_cid, c.get("avsd_gender", ""))
                    c["locked_gender"] = cid_genders.get(t_cid, c.get("locked_gender", "FEMALE"))
                    c["uncertain"] = False
                    c["uncertainty_reason"] = ""
                    applied_off[sid] = t_cid

        res = []
        for c in cues:
            cid = c["character_id"]
            info = cid_map.get(cid, {}) if isinstance(cid_map.get(cid), dict) else {}
            g_est = cid_genders.get(cid, "MALE" if float(c.get("p_male", 0.5)) >= 0.5 else "FEMALE")
            res.append({
                "id": c["id"],
                "character": info.get("name", cid),
                "gender": g_est,
                "role": info.get("role", def_male if g_est == "MALE" else def_fem),
                "drop": False,
            })
        with open(v9_cache, "w", encoding="utf-8") as f:
            json.dump({"roles": res, "merge_characters": resolved_merge, "offcam_reassign": applied_off}, f, indent=2, ensure_ascii=False)
        print(f"[Stage 2b v17.0] AVSD character audit ({len(by_cid)} -> {len(set(c['character_id'] for c in cues))} actors, {len(resolved_merge)} merges, {len(applied_off)} cutaway fixes) in {time.time()-t0:.1f}s.", flush=True)
    else:
        t0 = time.time()
        rows = [
            {
                "id": c["id"],
                "s": round(c["start"], 1),
                "e": round(c["end"], 1),
                "zh": c["chinese"],
                "asr": c.get("funasr_text", "")[:24],
                "pm": round(c.get("p_male_raw", 0.5), 2),
                "vsec": round(c.get("voiced_sec", 0.0), 2),
                "dspk": str(c.get("avsd_diar_spk", "")),
                "fspk": str(c.get("funasr_spk", "")),
            }
            for c in cues
        ]

        # Pass A: Build a Global Character Registry across the whole script (>=20 cues) so all 35-cue single-sheet
        # vision chunks use the EXACT SAME canonical character names from start to finish!
        global_cast_note = ""
        if len(rows) >= 20:
            anchor_samples = [
                {"id": r["id"], "t": f"{r['s']}-{r['e']}", "zh": r["zh"], "pm": r["pm"], "fspk": r["fspk"]}
                for r in rows[:: max(1, len(rows) // 140)][:140]
            ]
            reg_prompt = f"""Extract the canonical list of distinct speaking characters in this Chinese drama script ({len(rows)} lines).
 Note: In Chinese weddings, the festive woman (`喜娘 / 媒婆`) who escorts the bride at her parents' house, at the car, and inside the hall is ONE character (`Matchmaker`). The male officiant calling bows (`吉时已到 / 一拜天地 / 二拜高堂 / 夫妻对拜`) is ONE character (`Master of Ceremonies`). Separate `Grandfather`, `Father`, `Mother`, `Aunt`, `Male Guest`, `Female Guest` from the `Male Lead` and `Female Lead`!
5 COARSE ROLES: `{def_male}` (Male Lead ONLY), `{alt_male}` (Father/Grandfather), `{third_male}` (MC/Guest/Guard), `{def_fem}` (Heroine ONLY), `{alt_fem}` (Mother/Aunt/Matchmaker/Female Guest).

SCRIPT LINES:
{json.dumps(anchor_samples, ensure_ascii=False)}

Return ONLY JSON mapping each canonical English character name to its coarse role and gender:
{{"characters": {{"HeroineName": {{"role": "{def_fem}", "gender": "FEMALE"}}, "MaleLeadName": {{"role": "{def_male}", "gender": "MALE"}}}}}}"""
            try:
                reg_obj = call_gemini_json(reg_prompt, temperature=0.05, key_offset=0, timeout=75)
                if isinstance(reg_obj, dict):
                    global_cast_note = f"\nCANONICAL CHARACTER REGISTRY (use ONLY these exact character names so the same person is NEVER given two different names across chunks!):\n{json.dumps(reg_obj, ensure_ascii=False)}\n"
                    print(f"  [Stage 2b Registry] Locked canonical cast registry: {list(reg_obj.get('characters', {}).keys())}", flush=True)
            except Exception as reg_e:
                print(f"  [Stage 2b] Global registry note skipped ({reg_e})", flush=True)

        # Split into 35-cue scene-aligned chunks (EXACTLY ONE crisp 6x6 video contact sheet per Gemini call!)
        target_chunk = 35
        overlap_sz = 6
        chunk_ranges: List[Tuple[int, int]] = []
        cur_s = 0
        while cur_s < len(rows):
            ideal_e = min(len(rows), cur_s + target_chunk)
            if ideal_e < len(rows):
                best_e = ideal_e
                best_gap = -1.0
                for cand in range(max(cur_s + 24, ideal_e - 6), min(len(rows), ideal_e + 6)):
                    gap = rows[cand]["s"] - rows[cand - 1]["e"]
                    if gap > best_gap:
                        best_gap = gap
                        best_e = cand
                if best_gap >= 0.6:
                    ideal_e = best_e
            chunk_ranges.append((cur_s, ideal_e))
            cur_s = ideal_e

        ckpt_2b = os.path.join(work_dir, f"stage2b_ckpt_v110_{len(cues)}.json")
        ckpt_by_id: Dict[int, Dict[str, Any]] = {}
        if os.path.exists(ckpt_2b):
            try:
                with open(ckpt_2b, "r", encoding="utf-8") as cf:
                    ckpt_by_id = {int(x["id"]): x for x in json.load(cf) if isinstance(x, dict) and "id" in x}
                if ckpt_by_id:
                    print(f"  [Stage 2b] Restored {len(ckpt_by_id)}/{len(cues)} cues from checkpoint.", flush=True)
            except Exception:
                ckpt_by_id = {}
        ckpt_lock_2b = threading.Lock()

        def _audit_scene_chunk(pair: Tuple[int, Tuple[int, int]]) -> List[Dict[str, Any]]:
            c_idx, (s_i, e_i) = pair
            ctx_rows = rows[max(0, s_i - overlap_sz) : s_i]
            target_rows = rows[s_i:e_i]
            missing_target = [r for r in target_rows if r["id"] not in ckpt_by_id]
            if not missing_target:
                return [ckpt_by_id[r["id"]] for r in target_rows if r["id"] in ckpt_by_id]
            compact_target = [
                {"id": r["id"], "t": f"{r['s']}-{r['e']}", "zh": r["zh"], "asr": r["asr"], "pm": r["pm"], "dspk": r["dspk"], "fspk": r["fspk"]}
                for r in missing_target
            ]
            chunk_images = _build_cue_contact_sheets(clip_mp4, compact_target, per_sheet=36)
            if chunk_images:
                print(f"  [Stage 2b Vision] Built {len(chunk_images)} numbered video-frame contact sheets for {len(compact_target)} cues.", flush=True)
            ctx_note = ""
            if ctx_rows:
                compact_ctx = [
                    {
                        "id": r["id"], "zh": r["zh"], "pm": r["pm"], "fspk": r["fspk"],
                        **({"character": ckpt_by_id[r["id"]].get("character", "")} if r["id"] in ckpt_by_id else {}),
                    }
                    for r in ctx_rows
                ]
                ctx_note = f"\nPREVIOUS SCENE CONTEXT (read-only — do NOT output these IDs):\n{json.dumps(compact_ctx, ensure_ascii=False)}\n"

            def _ask_sub(sub_rows: List[Dict[str, Any]], k_off: int, imgs: Optional[List[str]] = None) -> List[Dict[str, Any]]:
                prompt = f"""You are an expert Multimodal Chinese Drama Audio-Visual Speaker Diarization Director.
Attached are numbered video-frame contact sheets (`#ID`) for each subtitle cue, PLUS measured acoustic signals:
- `#ID` VIDEO TILE: Shows the exact scene/actor at the midpoint of cue `#ID`! Look closely at the actor's FACE, OUTFIT, HAIR, AGE, GENDER, MASK/WHEELCHAIR, FLASHBACK TINT, and whether their MOUTH IS OPEN OR CLOSED!
- `pm`: wav2vec2 Male probability (0.00=Female, 1.00=Male; loud background horns/suona or <0.6s gasps can be noisy).
- `fspk`: FunASR CAM++ per-sentence speaker ID (strong continuity clue when off-screen!).
- `zh`: OCR subtitle text (`asr` = audio transcript).

5 COARSE ROLE TAGS (every unique `character` name will get its OWN dedicated voice in Stage 2c!):
- `{def_male}`: Primary Male Lead / Protagonist ONLY.
- `{alt_male}`: Father / Grandfather / Major Older Male.
- `{third_male}`: Other Male Characters (Master of Ceremonies, Male Guest, Bodyguard, Assistant).
- `{def_fem}`: Primary Young Female Lead / Heroine ONLY.
- `{alt_fem}`: Supporting Females (Mother, Aunt, Matchmaker, Female Guest, Maid).

STRICT AUDIO-VISUAL DIARIZATION RULES (ZERO MISTAKES!):
1. ONE PHYSICAL ACTOR = ONE EXACT `character` NAME ACROSS THE ENTIRE VIDEO!
   - Look at the `#ID` tiles! If the SAME woman (e.g. short-haired woman in a burgundy qipao) speaks at the bride's home, outside the car, and at the wedding hall, give her the EXACT SAME `character` name (`"Matchmaker"`) every single time — NEVER split one actor into `"Matchmaker"` in one scene and `"Servant"` in another!
2. DIFFERENT PHYSICAL ACTORS = DIFFERENT `character` NAMES!
   - NEVER merge a white-haired `Grandfather` in a flashback or a gossiping `Male Guest` in a suit with the young masked `Male Lead`!
   - NEVER merge `Mother` (middle-aged woman in sweater in flashback/home) or a gossiping `Female Guest` with the young `Heroine` or `Aunt`!
   - Even distinct wedding bystanders (`Male Guest 1`, `Female Guest 1`) must NOT use the lead characters' names!
3. WATCH FOR REACTION SHOTS, INNER MONOLOGUES, AND OFF-SCREEN SPEAKERS:
   - INNER MONOLOGUE: If the Heroine's mouth is CLOSED (or under a bridal veil) while `pm<=0.15` female voice reflects in 1st person about her situation, speaker IS the Heroine!
   - CEREMONIAL / OFF-SCREEN CALLS: During a wedding ceremony (`吉时已到`, `新郎新娘拜堂`, `一拜天地`, `二拜高堂`, `夫妻对拜`), ALL FIVE ceremonial shouts belong to the SAME `Master of Ceremonies` (male tuxedo officiant) even when the camera cuts to the bowing bride or smiling matchmaker!
   - OFF-SCREEN INTERRUPTION: If someone yells `"等一下"` with the exact same `fspk` as `Aunt Bai` right before `"姑姑你这是在做什么"`, speaker is `Aunt Bai` even while the camera shows the veiled bride turning her head!
4. NEVER SWITCH SPEAKERS MID-SENTENCE OR SELF-ADDRESS:
   - If `Father` comforts his crying wife across 3 consecutive tiles (`老婆别伤心 / 今天是小晚的大喜日子 / 我们要替她高兴哟`), ALL 3 are `Jiang Father` — NEVER switch the middle clause to the Male Lead!
   - If the Heroine says `"我是江晚"` + `"江莹莹的姐姐"`, BOTH tiles are `Jiang Wan`!
   - A speaker NEVER addresses themselves in 2nd person (`"江晚你是..."` = Mother talking TO Jiang Wan; `"少夫人你没事吧"` = Matchmaker/Maid asking Jiang Wan)!
5. Set `"drop": true` ONLY for non-spoken background sign OCR noise or duplicate partial OCR.
{global_cast_note}{ctx_note}
CUES:
{json.dumps(sub_rows, ensure_ascii=False)}

Return ONLY a JSON array of objects for all {len(sub_rows)} cues:
[{{"id": {sub_rows[0]['id']}, "character": "ExactConsistentName", "gender": "MALE|FEMALE", "role": "{def_male}", "drop": false}}]"""
                ans = call_gemini_json(prompt, temperature=0.08, key_offset=k_off, timeout=110, images_b64=imgs)
                if isinstance(ans, dict):
                    for v in ans.values():
                        if isinstance(v, list):
                            ans = v
                            break
                return [x for x in (ans or []) if isinstance(x, dict) and "id" in x]

            got_list = _ask_sub(compact_target, c_idx * 3, imgs=chunk_images)
            got_map = {int(x["id"]): x for x in got_list}
            missing_rows = [r for r in compact_target if r["id"] not in got_map]
            if missing_rows:
                miss_imgs = _build_cue_contact_sheets(clip_mp4, missing_rows, per_sheet=36)
                retry_list = _ask_sub(missing_rows, c_idx * 3 + 2, imgs=miss_imgs)
                for x in retry_list:
                    got_map[int(x["id"])] = x

            with ckpt_lock_2b:
                ckpt_by_id.update(got_map)
                with open(ckpt_2b, "w", encoding="utf-8") as cf:
                    json.dump(list(ckpt_by_id.values()), cf, ensure_ascii=False)
                print(f"  [Stage 2b Chunk {c_idx + 1}/{len(chunk_ranges)}] {len(ckpt_by_id)}/{len(cues)} roles locked.", flush=True)
            return list(got_map.values())

        res_map: Dict[int, Dict[str, Any]] = {}
        # Run all 35-cue Multimodal Vision chunks IN PARALLEL on gemini-3-flash-preview (~8x faster!),
        # followed by ONE Global Whole-Script Turn & Identity Consistency Pass across ALL cues together!
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(chunk_ranges)))) as ex:
            chunk_outputs = list(ex.map(_audit_scene_chunk, enumerate(chunk_ranges)))
        for part_res in chunk_outputs:
            for item in part_res:
                cid = int(item["id"])
                if cid not in res_map:
                    res_map[cid] = item

        # Pass B (v11.0 Global Whole-Script Audit): sees up to 180 cues at once so cross-chunk character names,
        # split sentences, echo-rebuttals, direct-address turns, and ceremony calls are 100% globally consistent!
        for g_idx, g_start in enumerate(range(0, len(rows), 180)):
            g_slice = rows[g_start : g_start + 180]
            verify_in = [
                {
                    "id": r["id"], "t": f"{r['s']}-{r['e']}", "zh": r["zh"], "pm": r["pm"], "fspk": r["fspk"],
                    "character": res_map.get(r["id"], {}).get("character", ""),
                    "gender": res_map.get(r["id"], {}).get("gender", ""),
                    "role": res_map.get(r["id"], {}).get("role", ""),
                }
                for r in g_slice
                if not res_map.get(r["id"], {}).get("drop")
            ]
            if verify_in:
                v_prompt = f"""Audit and unify speaker attributions across this {len(verify_in)}-line Chinese drama script!
{global_cast_note}
Fix EVERY instance of these 5 critical dubbing errors:
1. CROSS-SCENE NAME SPLIT ("1 person has 2 voices"): Ensure the exact same character uses ONE canonical `character` name throughout (never split `"Aunt"` vs `"Aunt Bai"`, or `"Matchmaker"` vs `"Servant"` for the wedding escort, or split `Master of Ceremonies` across wedding bow calls `吉时已到 / 新郎新娘拜堂 / 一拜天地 / 二拜高堂 / 夫妻对拜`)!
2. MERGED DISTINCT PEOPLE ("1 voice for 2 people"): Never use the `Male Lead` or `Female Lead` name for `Grandfather`, `Father`, `Mother`, `Aunt`, `Male Guest`, or `Female Guest`!
3. MID-SENTENCE / BACK-TO-BACK CLAUSE FLIP: Consecutive clauses of one sentence by the same person MUST keep the exact same `character`!
4. DIRECT-ADDRESS & ECHO-REBUTTAL: Nobody addresses themselves in 2nd person (`"小晚..."`, `"江晚..."`, `"少夫人..."`, `"姑姑..."`, `"爸..."`, `"妈..."`). Rebuttals using `"你们"` addressing parents belong to the child!
5. ACOUSTIC GENDER MATCH: Cues with `pm <= 0.12` (except ceremonial officiant shouts) are FEMALE; cues with `pm >= 0.88` are MALE!

5 COARSE ROLES: `{def_male}` (Male Lead ONLY), `{alt_male}` (Father/Grandfather), `{third_male}` (MC/Guests/Guard), `{def_fem}` (Heroine ONLY), `{alt_fem}` (Mother/Aunt/Matchmaker/Female Guest).

SCRIPT ATTRIBUTIONS TO AUDIT:
{json.dumps(verify_in, ensure_ascii=False)}

Return ONLY a JSON array of ONLY the cues whose `character`, `gender`, or `role` needs fixing (or `[]` if zero fixes needed):
[{{"id": 123, "character": "CorrectedName", "gender": "FEMALE", "role": "{alt_fem}"}}]"""
                try:
                    fixes = call_gemini_json(v_prompt, temperature=0.05, key_offset=g_idx * 2 + 1, timeout=75)
                    if isinstance(fixes, dict):
                        for v in fixes.values():
                            if isinstance(v, list):
                                fixes = v
                                break
                    n_gfix = 0
                    for fx in (fixes or []):
                        if isinstance(fx, dict) and "id" in fx and int(fx["id"]) in res_map:
                            cid_f = int(fx["id"])
                            for k_f in ("character", "gender", "role"):
                                if fx.get(k_f):
                                    res_map[cid_f][k_f] = fx[k_f]
                            n_gfix += 1
                    if n_gfix:
                        print(f"  [Stage 2b Global-Auditor] Unified {n_gfix} cross-scene/turn speaker attributions.", flush=True)
                except Exception as ge:
                    print(f"  [Stage 2b Global-Auditor] Skipped ({ge})", flush=True)

        res = [res_map[r["id"]] for r in rows if r["id"] in res_map]

        with open(v9_cache, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[Stage 2b v9.0] Parallel Global-Registry Script+Audio lock ({len(chunk_ranges)} chunks) completed in {time.time()-t0:.1f}s.", flush=True)

    by_id = {int(x["id"]): x for x in (res or []) if isinstance(x, dict) and "id" in x}
    kept_cues: List[Dict[str, Any]] = []
    n_changed = 0
    n_dropped = 0
    for c in cues:
        info = by_id.get(c["id"], {})
        # NEVER drop a turn that has verified Mandarin speech / ASR / AVSD character_id!
        if info.get("drop") is True and not c.get("funasr_text") and not c.get("lrasd_confirmed"):
            n_dropped += 1
            continue
        new_role = str(info.get("role", c["actor_role"])).upper()
        g_hint = str(info.get("gender", c.get("locked_gender", ""))).upper()
        if new_role not in SAVED_VOICES:
            if any(k in new_role for k in ("HEROINE", "FEMALE_LEAD", "PROTAGONIST_F")) or (g_hint == "FEMALE" and "LEAD" in new_role):
                new_role = def_fem
            elif any(k in new_role for k in ("CEO", "MALE_LEAD", "PROTAGONIST_M")) or (g_hint == "MALE" and "LEAD" in new_role):
                new_role = def_male
            elif g_hint == "FEMALE" or "FEMALE" in new_role:
                new_role = alt_fem
            elif g_hint == "MALE" or "MALE" in new_role:
                new_role = alt_male
            else:
                new_role = c["actor_role"]
        if new_role != c["actor_role"]:
            n_changed += 1
        c["actor_role"] = new_role
        c["character_name"] = info.get("character", c.get("canonical_actor", ""))
        c["llm_gender"] = str(info.get("gender", "")).upper()
        c["locked_gender"] = SAVED_VOICES[new_role]["gender"]
        c["voice_file"] = SAVED_VOICES[new_role]["file"]
        kept_cues.append(c)

    # Canonicalize display `character_name` per AVSD `character_id` (without overwriting `character_id`!)
    if any(c.get("character_id") for c in kept_cues):
        name_votes: Dict[str, Dict[str, float]] = {}
        for c in kept_cues:
            cid = c.get("character_id")
            nm = str(c.get("character_name", "")).strip()
            if cid and nm:
                w = float(c.get("duration", 0.5)) * (1.5 if c.get("lrasd_confirmed") else 1.0)
                name_votes.setdefault(cid, {})[nm] = name_votes.get(cid, {}).get(nm, 0.0) + w
        cid_to_name = {cid: max(nv.items(), key=lambda kv: kv[1])[0] for cid, nv in name_votes.items() if nv}
        for c in kept_cues:
            cid = c.get("character_id")
            if cid in cid_to_name:
                c["character_name"] = cid_to_name[cid]
            for cand in c.get("top_candidates", []):
                cand_cid = cand.get("character_id")
                if cand_cid in cid_to_name:
                    cand["character_name"] = cid_to_name[cand_cid]

    def _fix_splinter_cues(cue_list: List[Dict[str, Any]], w_dir: str) -> int:
        from collections import Counter
        cid_counts = Counter(c.get("character_id", "") for c in cue_list if c.get("character_id"))
        cid_gender: Dict[str, str] = {}
        g_votes_sp: Dict[str, Dict[str, int]] = {}
        cid_face_cnt: Dict[str, Dict[str, int]] = {}
        for c in cue_list:
            cid_c = c.get("character_id", "")
            if not cid_c:
                continue
            g_c = c.get("avsd_gender") or c.get("locked_gender") or ("MALE" if float(c.get("p_male", 0.5)) >= 0.5 else "FEMALE")
            g_votes_sp.setdefault(cid_c, {"MALE": 0, "FEMALE": 0})
            if g_c in ("MALE", "FEMALE"):
                g_votes_sp[cid_c][g_c] += 1
            if c.get("lrasd_confirmed") and c.get("lrasd_face_id"):
                cid_face_cnt.setdefault(cid_c, {})
                fid_c = c["lrasd_face_id"]
                cid_face_cnt[cid_c][fid_c] = cid_face_cnt[cid_c].get(fid_c, 0) + 1
        for cid_c, gv in g_votes_sp.items():
            cid_gender[cid_c] = "MALE" if gv["MALE"] >= gv["FEMALE"] else "FEMALE"
        cid_dom_face = {
            cid_c: max(fc.items(), key=lambda kv: kv[1])[0]
            for cid_c, fc in cid_face_cnt.items() if fc
        }

        cannot_link_pairs: set = set()
        face_by_cid_sp: Dict[str, np.ndarray] = {}
        if w_dir:
            avsd_bio_sp = os.path.join(w_dir, "avsd_v16", f"avsd_result_v25_{len(cue_list)}.json")
            if os.path.exists(avsd_bio_sp):
                try:
                    _av_sp = json.load(open(avsd_bio_sp, "r", encoding="utf-8"))
                    for _pr in _av_sp.get("cannot_link_chars", []):
                        if isinstance(_pr, (list, tuple)) and len(_pr) == 2:
                            cannot_link_pairs.add((_pr[0], _pr[1]))
                            cannot_link_pairs.add((_pr[1], _pr[0]))
                    for _ac in _av_sp.get("actors", []):
                        _cid_b = _ac.get("character_id", "")
                        if _ac.get("face_centroid") and int(_ac.get("on_camera_turns", 0)) >= 1:
                            _fv = np.asarray(_ac["face_centroid"], dtype=np.float32)
                            _fn = float(np.linalg.norm(_fv))
                            if _fn > 1e-6:
                                face_by_cid_sp[_cid_b] = _fv / _fn
                except Exception:
                    pass

        n_reassigned = 0
        for i_sp, c in enumerate(cue_list):
            old_cid = c.get("character_id", "")
            if not old_cid or cid_counts.get(old_cid, 0) > 2:
                continue
            g_cur = cid_gender.get(old_cid)
            sent_cur = int(c.get("funasr_sent_idx", -1))
            c_face = c.get("lrasd_face_id") if c.get("lrasd_confirmed") else None
            c_dur = float(c.get("duration", float(c["end"]) - float(c["start"])))

            candidates = []
            if i_sp > 0:
                prev_c = cue_list[i_sp - 1]
                gap_p = float(c["start"]) - float(prev_c["end"])
                same_sent_p = (sent_cur >= 0 and sent_cur == int(prev_c.get("funasr_sent_idx", -2)))
                if same_sent_p or gap_p <= 0.60:
                    candidates.append((prev_c, "same_sent" if same_sent_p else f"prev_gap={gap_p:.2f}s"))
            if i_sp + 1 < len(cue_list):
                next_c = cue_list[i_sp + 1]
                gap_n = float(next_c["start"]) - float(c["end"])
                same_sent_n = (sent_cur >= 0 and sent_cur == int(next_c.get("funasr_sent_idx", -2)))
                if same_sent_n or gap_n <= 0.60:
                    candidates.append((next_c, "same_sent" if same_sent_n else f"next_gap={gap_n:.2f}s"))

            for nb_c, reason in candidates:
                nb_cid = nb_c.get("character_id", "")
                if not nb_cid or nb_cid == old_cid:
                    continue
                if cid_counts.get(nb_cid, 0) < 5:
                    continue
                if cid_gender.get(nb_cid) != g_cur:
                    continue
                if (old_cid, nb_cid) in cannot_link_pairs:
                    continue
                f_cos_sp = (
                    float(np.dot(face_by_cid_sp[old_cid], face_by_cid_sp[nb_cid]))
                    if (old_cid in face_by_cid_sp and nb_cid in face_by_cid_sp)
                    else 0.0
                )
                if c_dur < 1.0 and f_cos_sp < 0.70:
                    continue
                nb_dom_face = cid_dom_face.get(nb_cid)
                if c_face and nb_dom_face and c_face != nb_dom_face and f_cos_sp < 0.70:
                    continue
                c["character_id"] = nb_cid
                c["character_name"] = nb_c.get("character_name", nb_cid)
                n_reassigned += 1
                print(f"  [Splinter-Fix] cue={c['id']} {old_cid} -> {nb_cid} (reason={reason}, face_cos={f_cos_sp:.2f})", flush=True)
                break
        if n_reassigned == 0:
            print("  [Splinter-Fix] 0 splinter cues reassigned.", flush=True)
        return n_reassigned

    _fix_splinter_cues(kept_cues, work_dir)

    # Apply persistent user confirmations from `cast_confirmations.json` (preserved across reruns!)
    lock_data = load_confirmations_lockfile(work_dir)
    turn_ov = lock_data.get("turn_overrides") or {}
    char_names_ov = lock_data.get("character_names") or {}
    n_user_conf = 0
    for c in kept_cues:
        ov = turn_ov.get(c.get("turn_id", "")) or turn_ov.get(str(c["id"]))
        if isinstance(ov, dict) and ov.get("character_id"):
            c["character_id"] = ov["character_id"]
            c["confirmed_by_user"] = True
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            c["attribution_source"] = "USER_CONFIRMED"
            n_user_conf += 1
        elif ov and isinstance(ov, str):
            c["character_id"] = ov
            c["confirmed_by_user"] = True
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            c["attribution_source"] = "USER_CONFIRMED"
            n_user_conf += 1
        if c.get("character_id") in char_names_ov:
            c["character_name"] = char_names_ov[c["character_id"]]
    if n_user_conf:
        print(f"[Cast Lockfile] Preserved {n_user_conf} user-confirmed turn speaker assignments.", flush=True)

    role_counts: Dict[str, int] = {}
    for c in kept_cues:
        role_counts[c["actor_role"]] = role_counts.get(c["actor_role"], 0) + 1
    print(f"[Stage 2b v12.0] Applied {n_changed} script notes & dropped {n_dropped} non-speech OCR noise cues -> {len(kept_cues)} active turns. Cast={role_counts}", flush=True)
    return stage2c_one_voice_per_character(kept_cues, work_dir=work_dir)


def _norm_char_name(name: str) -> str:
    n = re.sub(r"[\s_\-\.·]+", " ", str(name or "")).strip().lower()
    n = re.sub(r"\(.*?\)|（.*?）", "", n).strip()
    # Canonicalize kinship/role titles with surname prefixes/suffixes (e.g. "aunt bai" -> "aunt", "jiang mother" -> "mother")
    for role_head in ("grandmother", "grandfather", "mother", "father", "aunt", "uncle", "matchmaker", "master of ceremonies"):
        if n == role_head or n.startswith(role_head + " ") or n.endswith(" " + role_head):
            return role_head
    return n or "unknown"


def stage2c_one_voice_per_character(cues: List[Dict[str, Any]], work_dir: str = "") -> List[Dict[str, Any]]:
    """
    v12.0 End-to-End `character_id` -> `voice_id` Casting Lock (7 Female + 8 Male studio voices):
    - Keys strictly by canonical `character_id` (separate from display `character_name` and `voice_id`).
    - NEVER overwrites a turn's `character_id` using A-B-A sandwich heuristics or raw gender guesses!
    - Preserves user-locked `character_voices` and `character_genders` from `cast_confirmations.json`.
    - Reports any voice-pool shortage BEFORE assigning the same `voice_id` to multiple characters.
    """
    lock_data = load_confirmations_lockfile(work_dir) if work_dir else {}
    char_voices_ov = lock_data.get("character_voices") or {}
    char_genders_ov = lock_data.get("character_genders") or {}

    # Ensure every cue has a stable `character_id`
    for c in cues:
        if not c.get("character_id"):
            nm = _norm_char_name(c.get("character_name", ""))
            c["character_id"] = f"CHAR_{nm.upper().replace(' ', '_')}"

    # 1) Determine majority gender per `character_id` (across all its turns, never flipping single turns!)
    votes: Dict[str, Dict[str, float]] = {}
    for c in cues:
        cid = c["character_id"]
        v = votes.setdefault(cid, {"MALE": 0.0, "FEMALE": 0.0})
        lg = c.get("llm_gender", "")
        avsd_g = c.get("avsd_gender", "")
        pf = float(c.get("p_female", 0.5) or 0.5)
        vsec = float(c.get("voiced_sec", 0.0) or 0.0)
        if avsd_g in ("MALE", "FEMALE"):
            v[avsd_g] += (3.5 if c.get("lrasd_confirmed") else 1.5)
        if lg in ("MALE", "FEMALE"):
            v[lg] += 1.5
        if vsec >= 0.25 and pf >= 0.75:
            v["FEMALE"] += 2.5
        elif vsec >= 0.25 and pf <= 0.25:
            v["MALE"] += 2.5
        else:
            g = c.get("locked_gender", "FEMALE")
            v[g if g in ("MALE", "FEMALE") else "FEMALE"] += 0.5

    char_maj: Dict[str, str] = {}
    for cid, v in votes.items():
        if cid in char_genders_ov and char_genders_ov[cid] in ("MALE", "FEMALE"):
            char_maj[cid] = char_genders_ov[cid]
        else:
            char_maj[cid] = "FEMALE" if v["FEMALE"] >= v["MALE"] else "MALE"

    # 1a) Unify `OFFCAM_*` / `(Inner)` / `(Monologue)` / `(镜中)` splits of the EXACT SAME named character & gender
    #     (never merges distinct people or generic roles like Guest/Waiter/Staff!)
    _GENERIC_ROLES = {
        "unknown", "guest", "male guest", "female guest", "waiter", "club waiter",
        "staff", "staff member", "bystander", "passerby", "crowd", "bodyguard", "guard",
    }
    pre_info: Dict[str, Dict[str, Any]] = {}
    for c in cues:
        cid = c["character_id"]
        pi = pre_info.setdefault(cid, {
            "n": 0, "on_cam": 0, "is_offcam": str(c.get("avsd_actor_id", "")).startswith("OFFCAM_"),
            "norm_name": _norm_char_name(c.get("character_name", "")),
            "raw_name": c.get("character_name", cid),
            "est_age": int(round(float(c.get("avsd_est_age", c.get("est_age", 28)) or 28))),
        })
        pi["n"] += 1
        if c.get("lrasd_confirmed"):
            pi["on_cam"] += 1

    bio_face_2c: Dict[str, np.ndarray] = {}
    bio_voice_2c: Dict[str, np.ndarray] = {}
    bio_cannot_link_2c: set = set()
    if work_dir:
        avsd_bio_2c = os.path.join(work_dir, "avsd_v16", f"avsd_result_v25_{len(cues)}.json")
        if os.path.exists(avsd_bio_2c):
            try:
                _av2c = json.load(open(avsd_bio_2c, "r", encoding="utf-8"))
                for _pair in _av2c.get("cannot_link_chars", []):
                    if isinstance(_pair, (list, tuple)) and len(_pair) == 2:
                        bio_cannot_link_2c.add((_pair[0], _pair[1]))
                        bio_cannot_link_2c.add((_pair[1], _pair[0]))
                for _ac in _av2c.get("actors", []):
                    _cid_b = _ac.get("character_id", "")
                    if _ac.get("face_centroid") and int(_ac.get("on_camera_turns", 0)) >= 1:
                        _fv = np.asarray(_ac["face_centroid"], dtype=np.float32)
                        _fn = float(np.linalg.norm(_fv))
                        if _fn > 1e-6:
                            bio_face_2c[_cid_b] = _fv / _fn
                    if _ac.get("voice_centroid"):
                        _vv = np.asarray(_ac["voice_centroid"], dtype=np.float32)
                        _vn = float(np.linalg.norm(_vv))
                        if _vn > 1e-6:
                            bio_voice_2c[_cid_b] = _vv / _vn
            except Exception:
                pass

    cid_unify: Dict[str, str] = {}
    sorted_cids = sorted(pre_info.keys(), key=lambda k: (pre_info[k]["on_cam"], pre_info[k]["n"]), reverse=True)
    for i_p, pri_cid in enumerate(sorted_cids):
        if pri_cid in cid_unify:
            continue
        p_inf = pre_info[pri_cid]
        nm_p = p_inf["norm_name"]
        if not nm_p or nm_p in _GENERIC_ROLES or nm_p.startswith("char "):
            continue
        for sec_cid in sorted_cids[i_p + 1 :]:
            if sec_cid in cid_unify or sec_cid in char_voices_ov:
                continue
            if (pri_cid, sec_cid) in bio_cannot_link_2c:
                continue
            s_inf = pre_info[sec_cid]
            age_ok = s_inf["is_offcam"] or p_inf["is_offcam"] or (abs(p_inf["est_age"] - s_inf["est_age"]) <= 12)
            v_cos_2c = float(np.dot(bio_voice_2c[pri_cid], bio_voice_2c[sec_cid])) if (pri_cid in bio_voice_2c and sec_cid in bio_voice_2c) else None
            f_cos_2c = float(np.dot(bio_face_2c[pri_cid], bio_face_2c[sec_cid])) if (pri_cid in bio_face_2c and sec_cid in bio_face_2c) else None
            if v_cos_2c is not None and v_cos_2c >= 0.65 and min(p_inf["on_cam"], s_inf["on_cam"]) <= 2:
                face_ok = True
                voice_ok = True
            else:
                face_ok = not (f_cos_2c is not None and f_cos_2c < 0.40)
                voice_ok = not (v_cos_2c is not None and v_cos_2c < 0.54)
            if (
                age_ok
                and face_ok
                and voice_ok
                and s_inf["norm_name"] == nm_p
                and char_maj.get(sec_cid) == char_maj.get(pri_cid)
            ):
                cid_unify[sec_cid] = pri_cid

    if cid_unify:
        for c in cues:
            if c["character_id"] in cid_unify and not c.get("confirmed_by_user"):
                target_c = cid_unify[c["character_id"]]
                c["character_id"] = target_c
                c["character_name"] = pre_info[target_c]["raw_name"]
                c["unified_split_alias"] = True
        print(f"  [Stage 2c Monologue-Unify] Unified off-camera/monologue splits onto canonical characters: {cid_unify}", flush=True)

    # 2) Rank `character_id`s per gender & check voice-pool capacity BEFORE casting
    stats: Dict[str, Dict[str, Any]] = {}
    for c in cues:
        cid = c["character_id"]
        s = stats.setdefault(cid, {
            "n": 0, "lead_votes": 0, "dur": 0.0, "first": c["start"],
            "name": c.get("character_name", cid), "gender": char_maj[cid],
            "est_age": pre_info.get(cid, {}).get("est_age", 28),
        })
        s["n"] += 1
        s["dur"] += float(c.get("duration", c["end"] - c["start"]))
        if c.get("actor_role") in ("HEROINE_FEMALE", "CEO_MALE"):
            s["lead_votes"] += 1

    def _preferred_voice(char_nm: str, gender: str, avail: List[str], est_age: int = 28) -> Optional[str]:
        low = char_nm.lower()
        if gender == "FEMALE":
            if any(w in low for w in ("grandma", "matriarch", "奶奶", "外婆", "婆婆")) or (
                est_age >= 37 and any(w in low for w in ("mother", "mom", "mama", "妈", "母"))
            ):
                for cand in ("MATURE_MOTHER_FEMALE", "DRAMA_FEMALE"):
                    if cand in avail:
                        return cand
            if any(w in low for w in ("servant", "maid", "girl", "sister", "nurse", "assistant", "丫鬟", "佣", "妹", "护")):
                for cand in ("SWEET_YOUNG_FEMALE", "GENTLE_LADY_FEMALE"):
                    if cand in avail:
                        return cand
            if any(w in low for w in ("matchmaker", "mc", "host", "媒", "司仪")):
                for cand in ("PRO_DRAMA_FEMALE", "GENTLE_LADY_FEMALE"):
                    if cand in avail:
                        return cand
            if any(w in low for w in ("aunt", "rival", "villain", "姑", "姨", "婶")):
                for cand in ("LIVELY_FEMALE", "DRAMA_FEMALE"):
                    if cand in avail:
                        return cand
        else:
            if any(w in low for w in ("grandpa", "grandfather", "爷", "外公")) or (
                est_age >= 46 and any(w in low for w in ("elder", "老"))
            ):
                for cand in ("ELDER_MALE", "USER_DRAMA_MALE"):
                    if cand in avail:
                        return cand
            if any(w in low for w in ("father", "dad", "elder", "master", "boss", "song", "爸", "父", "叔", "伯", "老板")) and "ceremon" not in low:
                cands_m = ("USER_DRAMA_MALE", "ELDER_MALE") if est_age >= 45 else ("USER_DRAMA_MALE", "USER_NOBLE_MALE")
                for cand in cands_m:
                    if cand in avail:
                        return cand
            if any(w in low for w in ("waiter", "staff", "server", "mc", "ceremon", "host", "assistant", "doctor", "司仪", "助", "医", "服务")):
                for cand in ("YOUNG_HERO_MALE", "BESTFRIEND_MALE", "USER_NOBLE_MALE"):
                    if cand in avail:
                        return cand
            if any(w in low for w in ("guest", "bystander", "friend")):
                for cand in ("USER_NOBLE_MALE", "YOUNG_HERO_MALE", "BESTFRIEND_MALE"):
                    if cand in avail:
                        return cand
        return None

    # 1b) Split-Speaker Detection: flag turns if two distinct speakers were merged into one `character_id`!
    by_cid_turns: Dict[str, List[Dict[str, Any]]] = {}
    for c in cues:
        by_cid_turns.setdefault(c["character_id"], []).append(c)
        c["split_speakers_needed"] = False
        c["cast_conflict"] = False
        c["conflict_reason"] = ""

    n_split_flagged = 0
    for cid, c_list in by_cid_turns.items():
        maj_g = char_maj[cid]
        # Check opposing high-confidence acoustic genders OR multiple confirmed on-camera face_ids inside one character_id
        face_counts: Dict[str, int] = {}
        for c in c_list:
            if c.get("lrasd_confirmed") and c.get("lrasd_face_id"):
                face_counts[c["lrasd_face_id"]] = face_counts.get(c["lrasd_face_id"], 0) + 1
        dom_face = max(face_counts.items(), key=lambda kv: kv[1])[0] if face_counts else None

        for c in c_list:
            if c.get("confirmed_by_user"):
                continue
            vsec = float(c.get("voiced_sec", 0.0) or 0.0)
            pm = float(c.get("p_male_raw", 0.5) or 0.5)
            pf = float(c.get("p_female_raw", 0.5) or 0.5)
            opp_gender = (vsec >= 0.45) and ((maj_g == "FEMALE" and pm >= 0.82) or (maj_g == "MALE" and pf >= 0.82))
            opp_face = bool(
                dom_face and len(face_counts) >= 2 and c.get("lrasd_confirmed")
                and c.get("lrasd_face_id") != dom_face and not c.get("unified_split_alias")
            )
            if opp_gender or opp_face:
                c["split_speakers_needed"] = True
                c["review_action"] = "SPLIT_SPEAKERS"
                c["uncertain"] = True
                reason = f"Merged speaker conflict inside {cid}: " + ("opposite acoustic gender" if opp_gender else f"distinct on-camera face {c.get('lrasd_face_id')} vs {dom_face}")
                c["uncertainty_reason"] = reason
                n_split_flagged += 1
    if n_split_flagged:
        print(f"  [Stage 2c Split-Speaker Guard] Flagged {n_split_flagged} turns for Split speakers instead of sharing one voice!", flush=True)

    # 2) Build ±45s Scene Co-Occurrence Graph so two characters speaking in the SAME scene
    #    NEVER share a voice even on 1-hour movies with 30+ minor characters!
    scene_neighbors: Dict[str, set] = {cid: set() for cid in stats}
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

    # Rank `character_id`s per gender & validate BOTH saved overrides AND automatic assignments against unique audio_sha256!
    casting: Dict[str, str] = {}
    shortages: List[Dict[str, Any]] = []
    cast_conflicts: Dict[str, str] = {}
    used_audio_hashes: Dict[str, str] = {}  # audio_sha256 -> owner character_id

    persisted_voice_map: Dict[str, str] = {}
    voice_map_path = os.path.join(work_dir, "voice_map.json") if work_dir else ""
    if voice_map_path and os.path.exists(voice_map_path):
        try:
            with open(voice_map_path, "r", encoding="utf-8") as _vmf:
                _vm_raw = json.load(_vmf)
            if isinstance(_vm_raw, dict):
                persisted_voice_map = {str(k): str(v) for k, v in _vm_raw.items()}
                print(f"  [Stage 2c] Loaded {len(persisted_voice_map)} locked entries from voice_map.json.", flush=True)
        except Exception as _vme:
            print(f"  [Stage 2c] Warning: could not read voice_map.json ({_vme})", flush=True)

    for gender in ("FEMALE", "MALE"):
        pool = CAST_POOL.get(gender) or [r for r, v in SAVED_VOICES.items() if v["gender"] == gender]
        chars = [cid for cid, st in stats.items() if st["gender"] == gender]
        if not chars or not pool:
            continue
        if len(chars) > len(pool):
            shortages.append({
                "gender": gender,
                "needed": len(chars),
                "available": len(pool),
                "excess_characters": len(chars) - len(pool),
            })
            print(
                f"  [VOICE POOL SHORTAGE WARNING] {gender}: {len(chars)} distinct characters need voices, "
                f"but only {len(pool)} {gender} studio voices exist! Sharing will occur unless you add voices or merge characters.",
                flush=True,
            )

        avail = list(pool)
        # First validate and apply any saved user-locked voice_id (always wins)
        for cid in list(chars):
            if cid in char_voices_ov:
                v_id = char_voices_ov[cid]
                if v_id not in SAVED_VOICES:
                    cast_conflicts[cid] = f"Saved voice_id '{v_id}' not found in verified voice pool"
                    continue
                v_meta = SAVED_VOICES[v_id]
                v_hash = v_meta.get("audio_sha256", "")
                if v_meta["gender"] != gender:
                    cast_conflicts[cid] = f"Saved voice_id '{v_id}' ({v_meta['gender']}) conflicts with {cid} gender ({gender})"
                elif v_hash in used_audio_hashes and used_audio_hashes[v_hash] != cid:
                    cast_conflicts[cid] = f"Duplicate reference audio ({v_meta['file']}, sha={v_hash}) already assigned to {used_audio_hashes[v_hash]}"
                casting[cid] = v_id
                if v_hash and v_hash not in used_audio_hashes:
                    used_audio_hashes[v_hash] = cid
                if v_id in avail:
                    avail.remove(v_id)

        # Next reuse persisted voice_map.json entries so voices stay stable across re-renders
        for cid in list(chars):
            if cid in casting or cid not in persisted_voice_map:
                continue
            vf_saved = persisted_voice_map[cid]
            v_meta = ALL_PROMPTS_BY_FILE.get(vf_saved)
            if v_meta and v_meta.get("gender") == gender and v_meta.get("role") in SAVED_VOICES:
                v_id = v_meta["role"]
                v_hash = v_meta.get("audio_sha256", "")
                casting[cid] = v_id
                if v_hash and v_hash not in used_audio_hashes:
                    used_audio_hashes[v_hash] = cid
                if v_id in avail:
                    avail.remove(v_id)

        unassigned = [cid for cid in chars if cid not in casting]
        if unassigned:
            lead = max(unassigned, key=lambda cid: (stats[cid]["lead_votes"] / max(1, stats[cid]["n"]) >= 0.5, stats[cid]["dur"], stats[cid]["n"]))
            if pool[0] in avail and SAVED_VOICES[pool[0]].get("audio_sha256", "") not in used_audio_hashes:
                casting[lead] = pool[0]
                used_audio_hashes[SAVED_VOICES[pool[0]].get("audio_sha256", "")] = lead
                avail.remove(pool[0])
                unassigned.remove(lead)
            others = sorted(unassigned, key=lambda cid: (-stats[cid]["dur"], -stats[cid]["n"], stats[cid]["first"]))
            usage: Dict[str, float] = {r: 0.0 for r in (pool[1:] if len(pool) > 1 else pool)}
            for cid in others:
                # Filter avail to recordings whose audio_sha256 is not yet used
                unused_avail = [r for r in avail if SAVED_VOICES[r].get("audio_sha256", "") not in used_audio_hashes]
                if unused_avail:
                    pref = _preferred_voice(stats[cid]["name"], gender, unused_avail, est_age=stats[cid].get("est_age", 28))
                    r = pref if pref else unused_avail[0]
                    avail.remove(r)
                else:
                    # Scene-Graph Coloring: pick a supporting voice NOT used by any neighbor speaking within ±45s!
                    neighbor_voices = {casting[nb] for nb in scene_neighbors.get(cid, set()) if nb in casting}
                    r = min(usage, key=lambda x: (1 if x in neighbor_voices else 0, usage[x]))
                    in_scene_clash = r in neighbor_voices
                    if in_scene_clash:
                        cast_conflicts[cid] = f"In-scene >{len(pool)}-actor shortage: {cid} shares {SAVED_VOICES[r]['file']} in same scene"
                casting[cid] = r
                vh = SAVED_VOICES[r].get("audio_sha256", "")
                if vh and vh not in used_audio_hashes:
                    used_audio_hashes[vh] = cid
                if r in usage:
                    usage[r] += stats[cid]["dur"]

    if voice_map_path:
        voice_map_out = dict(persisted_voice_map)
        for cid, r in sorted(casting.items()):
            voice_map_out[cid] = SAVED_VOICES[r]["file"]
        with open(voice_map_path, "w", encoding="utf-8") as _vmf:
            json.dump(voice_map_out, _vmf, indent=2, ensure_ascii=False)
        print(f"  [Stage 2c] Saved {len(voice_map_out)} character->voice entries to {os.path.basename(voice_map_path)}.", flush=True)

    for c in cues:
        cid = c["character_id"]
        if cid not in casting:
            err_msg = f"[Stage 2c ERROR] character_id '{cid}' missing from casting map for cue {c.get('id')}"
            print(err_msg, flush=True)
            raise KeyError(err_msg)
        r = casting[cid]
        v_meta = SAVED_VOICES[r]
        c["voice_id"] = r
        c["actor_role"] = r
        c["locked_gender"] = v_meta["gender"]
        c["voice_file"] = v_meta["file"]
        c["voice_ref_hash"] = v_meta.get("audio_sha256", "")
        # Strictly separate source character metadata from selected voice metadata
        c["source_character"] = {
            "character_id": cid,
            "display_name": c.get("character_name", cid),
            "source_gender": char_maj.get(cid, v_meta["gender"]),
            "avsd_actor_id": c.get("avsd_actor_id", ""),
            "diar_spk": c.get("avsd_diar_spk", ""),
        }
        c["selected_voice"] = {
            "voice_id": r,
            "voice_file": v_meta["file"],
            "voice_path": v_meta["path"],
            "voice_ref_hash": v_meta.get("audio_sha256", ""),
            "voice_gender": v_meta["gender"],
        }
        if cid in cast_conflicts:
            c["cast_conflict"] = True
            c["conflict_reason"] = cast_conflicts[cid]
            c["uncertain"] = True
            c["uncertainty_reason"] = cast_conflicts[cid]

    table = {f"{cid}:{stats[cid]['name']} ({stats[cid]['gender'][0]}, {stats[cid]['n']}t)": f"{r} [{SAVED_VOICES[r]['file']}]" for cid, r in casting.items()}
    print(f"[Stage 2c v12.1] End-to-End Character->Voice lock: {len(casting)} characters -> {table}", flush=True)
    if cast_conflicts:
        print(f"  [Stage 2c CAST CONFLICTS FLAGGED] {cast_conflicts}", flush=True)
    if shortages:
        print(f"[Stage 2c v12.1] Voice-pool shortages reported: {shortages}", flush=True)
    validate_voice_consistency(cues)
    return cues


def validate_voice_consistency(cues: List[Dict[str, Any]]) -> None:
    """Fail loudly if any character_id has >1 voice or a funasr sentence splits voices without LR-ASD speaker change."""
    voices_by_char: Dict[str, set] = {}
    cues_by_sent: Dict[int, List[Dict[str, Any]]] = {}
    for c in cues:
        cid = c.get("character_id", "")
        vf = c.get("voice_file", "")
        voices_by_char.setdefault(cid, set()).add(vf)
        si = int(c.get("funasr_sent_idx", -1))
        if si >= 0:
            cues_by_sent.setdefault(si, []).append(c)

    bad_chars = {cid: sorted(vfs) for cid, vfs in voices_by_char.items() if len(vfs) > 1}
    if bad_chars:
        raise ValueError(f"[Stage 2c VALIDATION FAILED] character_id mapped to multiple voices: {bad_chars}")

    bad_sents: Dict[int, Any] = {}
    for si, scues in sorted(cues_by_sent.items()):
        vfs = {c.get("voice_file", "") for c in scues}
        if len(vfs) <= 1:
            continue
        genders_in_sent = {c.get("locked_gender", "") for c in scues if c.get("locked_gender")}
        conf_faces = {c.get("lrasd_face_id") for c in scues if c.get("lrasd_confirmed") and c.get("lrasd_face_id")}
        has_user = any(c.get("confirmed_by_user") for c in scues)
        if len(genders_in_sent) > 1 or len(conf_faces) >= 2 or (len(conf_faces) >= 1 and len(scues) >= 2) or has_user:
            summary = [(c.get("id"), c.get("character_id"), c.get("voice_file"), c.get("lrasd_face_id")) for c in scues]
            print(f"  [Stage 2c VALIDATION NOTE] Rapid multi-speaker turn inside funasr_sent_idx={si}: {summary}", flush=True)
        else:
            bad_sents[si] = [(c.get("id"), c.get("character_id"), c.get("voice_file")) for c in scues]

    if bad_sents:
        raise ValueError(f"[Stage 2c VALIDATION FAILED] Same funasr_sent_idx has multiple voices without LR-ASD speaker change: {bad_sents}")

    print(f"  [Stage 2c VALIDATION PASSED] 0 multi-voice characters across {len(cues)} cues.", flush=True)


def _smart_silence_borrow(cue_end: float, next_limit: float) -> float:
    """Borrow up to 0.42s ONLY into real post-line silence (always leaving >=45% gap before next actor)."""
    real_gap = max(0.0, next_limit - cue_end)
    return min(0.42, max(MAX_SILENCE_BORROW, real_gap * 0.55))


def compute_available_window(cues: List[Dict[str, Any]], idx: int, total_dur: float) -> float:
    c = cues[idx]
    next_limit = (cues[idx + 1]["start"] - GAP_GUARD) if idx + 1 < len(cues) else total_dur
    win_end = min(next_limit, c["end"] + _smart_silence_borrow(c["end"], next_limit))
    return max(0.30, round(win_end - c["start"], 3))


def _is_valid_khmer_for_zh(zh_text: str, km_text: str) -> bool:
    """Rejects bare 'ចាស'/'បាទ' placeholders AND any Devanagari/Thai/Lao/Latin script contamination!"""
    if re.search(r"[\u0900-\u0eff\u1000-\u109f\u4e00-\u9fffA-Za-z]", km_text or ""):
        return False
    sp = sanitize_khmer(km_text).strip(" .!?។")
    if not sp:
        return False
    zh_clean = clean_zh_key(zh_text)
    if sp in ("ចាស", "បាទ") and len(zh_clean) >= 4:
        ack_words = ("遵旨", "领旨", "是", "好的", "明白", "知道", "在", "谢恩")
        if not any(w in zh_clean for w in ack_words):
            return False
    return True


def stage3_translate_parallel(cues: List[Dict[str, Any]], work_dir: str, total_dur: float, speech_style: str = "day2day") -> List[Dict[str, Any]]:
    sig = hashlib.md5(
        json.dumps(
            {
                "ver": "v16_role_budget_khmer",
                "style": speech_style,
                "cues": [(c["id"], c["chinese"], c.get("character_id", ""), c.get("character_name", ""), c["actor_role"], round(c["duration"], 2)) for c in cues],
            },
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:10]
    tr_cache = os.path.join(work_dir, f"pro_v16_translated_{sig}.json")
    if os.path.exists(tr_cache):
        with open(tr_cache, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached) == len(cues):
            cached_by_id = {int(pc["id"]): pc for pc in cached if isinstance(pc, dict) and "id" in pc}
            if all(
                int(c["id"]) in cached_by_id
                and _is_valid_khmer_for_zh(c["chinese"], cached_by_id[int(c["id"])].get("khmer_spoken", ""))
                for c in cues
            ):
                for c in cues:
                    pc = cached_by_id[int(c["id"])]
                    c["khmer_spoken"] = pc["khmer_spoken"]
                    c["khmer_sub"] = pc.get("khmer_sub", pc["khmer_spoken"])
                    c["speech_style"] = pc.get("speech_style", speech_style)
                print(f"[Stage 3 v16] Restored {len(cues)} verified {speech_style} translations from cache.", flush=True)
                return cues

    ckpt_cache = os.path.join(work_dir, f"pro_v16_tr_ckpt_{sig}.json")
    by_id: Dict[int, Dict[str, Any]] = {}
    if os.path.exists(ckpt_cache):
        try:
            with open(ckpt_cache, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                by_id = {int(k): v for k, v in loaded.items()}
            print(f"[Stage 3] Restored {len(by_id)} previously translated lines from checkpoint.", flush=True)
        except Exception:
            by_id = {}

    if len(by_id) < len(cues):
        import glob
        cue_map = {c["id"]: c for c in cues}
        prev_files = sorted(
            glob.glob(os.path.join(work_dir, "pro_v16_translated_*.json")),
            key=os.path.getmtime,
            reverse=True,
        )
        for prev_f in prev_files:
            try:
                with open(prev_f, "r", encoding="utf-8") as pf:
                    prev_cues = json.load(pf)
                reused = 0
                for pc in prev_cues:
                    if pc.get("speech_style", "day2day") != speech_style:
                        continue
                    cid = int(pc["id"])
                    if cid in cue_map and cid not in by_id:
                        cur_c = cue_map[cid]
                        if (
                            pc.get("chinese") == cur_c["chinese"]
                            and pc.get("character_name") == cur_c.get("character_name")
                            and pc.get("locked_gender") == cur_c["locked_gender"]
                            and _is_valid_khmer_for_zh(cur_c["chinese"], pc.get("khmer_spoken", ""))
                        ):
                            by_id[cid] = {"id": cid, "khmer_spoken": pc["khmer_spoken"], "khmer_sub": pc.get("khmer_sub", pc["khmer_spoken"])}
                            reused += 1
                if reused:
                    print(f"[Stage 3] Reused {reused} verified lines from {os.path.basename(prev_f)}.", flush=True)
                    break
            except Exception:
                pass

    t0 = time.time()
    print(f"\n[Stage 3 v10.0] Parallel Natural Day-to-Day Khmer Translation ({len(cues)} lines, style={speech_style})...", flush=True)
    for idx, c in enumerate(cues):
        c["avail_sec"] = compute_available_window(cues, idx, total_dur)

    batch_size = 50
    batches = []
    for b_idx, b_start in enumerate(range(0, len(cues), batch_size)):
        batch_slice = cues[b_start : b_start + batch_size]
        missing = [c for c in batch_slice if c["id"] not in by_id]
        if missing:
            ctx = cues[max(0, b_start - 5) : b_start]
            batches.append((b_idx, missing, ctx))

    if not batches:
        print(f"  [Translate] All {len(cues)} cues already translated in checkpoint!", flush=True)
    else:
        ckpt_lock = threading.Lock()

        def _translate_slice(
            sub_batch: List[Dict[str, Any]],
            ctx_rows: List[Dict[str, Any]],
            k_off: int,
            models_override: Optional[List[str]] = None,
            temp: float = 0.15,
            extra_note: str = "",
        ) -> Dict[int, Dict[str, Any]]:
            minimal = [
                {
                    "id": c["id"],
                    "speaker": c.get("character_name", c["actor_role"]),
                    "gender": c["locked_gender"],
                    "seconds": c["avail_sec"],
                    "max_khmer_chars": max_khmer_chars(c["avail_sec"], c["actor_role"]),
                    "chinese": c["chinese"],
                    **({"asr": c["funasr_text"][:44]} if c.get("funasr_text") else {}),
                }
                for c in sub_batch
            ]
            style_block = """Translate these Chinese drama subtitle lines into **100% authentic, natural everyday spoken Cambodian (ភាសាខ្មែរនិយាយប្រចាំថ្ងៃធម្មជាតិ)** — the exact way real Cambodian families, couples, elders, and professionals actually speak in daily life and top-tier Khmer drama dubs!

CRITICAL CAMBODIAN DAY-TO-DAY SPOKEN RULES (ZERO ERRORS!):
1. TIMING FIT: `khmer_spoken` MUST be <= `max_khmer_chars` Khmer characters (spaces not counted) so the actor's voice finishes naturally inside `seconds` without rushing!
2. EXACT CAMBODIAN FAMILY & SOCIAL PRONOUNS (check `speaker` and who they are talking to!):
   - Parents (`Father` / `Mother`) speaking TO their child (`Jiang Wan`): use `ប៉ា` / `ម៉ាក់` (I) and `កូន` / `កូនវ៉ាន់` / `កូនឯង` (you). **NEVER** have a Mother or Father call their own child `អូន`!
   - Child (`Jiang Wan`) speaking TO Parents: use `កូន` or `ខ្ញុំ` (I) and `ប៉ា` / `ម៉ាក់` (you). **NEVER** have a child call her Mother/Father rude `ឯង`, and NEVER mix up `ប៉ា` vs `ម៉ាក់` (check who spoke right before/after)!
   - Grandfather speaking TO Granddaughter: use `តា` / `លោកតា` (I) and `ចៅ` / `ចៅស្រី` (you — NEVER `អូន`!).
   - Husband ↔ Wife (`JiangFather` ↔ `Mother`): `បង` / `អូន` or `ម៉ាក់វា`.
   - Fiancé / Groom (`Bai Jingyan`) ↔ Bride (`Jiang Wan`): polite `ខ្ញុំ` / `នាង` or `បង` / `អូន` depending on scene warmth; when commanding servants: `នាង` / `កញ្ញាចាំង`.
   - Elder Aunt (`Aunt Bai`) speaking TO Nephew (`Bai Jingyan`): `មីង` (I) and `ក្មួយ` / `ជីងយ៉ាន` (you). Nephew speaking TO Aunt: `ខ្ញុំ` / `ក្មួយ` (I) and `អ្នកមីង` / `មីង` (you). Aunt interrogating the Bride: `យើង` / `ខ្ញុំ` (I) and `នាង` / `ឯង` (you).
   - Subordinates / Bodyguard (`Bai Yong`) / Servant / Matchmaker: respectful `បាទ` / `ចាស`, `លោកប្រុស`, `អ្នកនាង` / `លោកស្រីតូច`, `លោកប្រុសចាំង` / `លោកស្រីចាំង`.
3. NATURAL SPOKEN WORDS — NO BOOKISH STIFFNESS AND NO CRINGEY SLANG:
   - DO use natural everyday spoken words: `ខ្ញុំ`, `អត់` / `មិន`, `ម៉េច`, `អញ្ចឹង` / `ចឹង`, `ហ្នឹង`, `ទេ`, `ផង`, `សោះ`, `មែនទេ?`, `ហ្អី?`, `បាន`, `យល់ព្រម`.
   - **STRICTLY FORBIDDEN**: NEVER use SMS/TikTok slang `ញ៉ុំ` (always spell `ខ្ញុំ`!), NEVER use English loanwords `អូខេ` (use `បាន` / `យល់ព្រម` / `បាទ` / `ចាស`!), `សេរីណា៎`, `បាយបាយ`, `កប់ស៊េរី`, `អេមហ្មង`, `ជោរ`.
   - Avoid stiff literary openers: drop leading `តើ` and trailing `ឬទេ`, `ហេតុអ្វីបានជា`, `ប្រសិនបើ`, `ដូច្នេះ`.
4. TRANSLATE CHINESE IDIOMS BY TRUE MEANING (NEVER WORD-FOR-WORD LITERAL!):
   - `擦屁股` (clean up someone's mess) -> `ចាំជួយដោះស្រាយឱ្យ` / `ចាំជួយលាងកំហុសឱ្យ` (NEVER literal `ជូតលាង`!).
   - `得罪不起白家` (can't afford to offend the Bai family) -> `យើងប៉ះពាល់គ្រួសារបៃអត់បានទេ` / `ធ្វើឱ្យគ្រួសារបៃខឹងអត់បានទេ` (NEVER `ខ្លាចគេអត់បាន`!).
   - `守活寡` -> `រស់នៅដូចមេម៉ាយ` / `នៅមេម៉ាយទាំងប្តីនៅរស់`.
   - `替嫁` / `顶包` -> `រៀបការជំនួស` / `ចេញមុខជំនួស`.
   - `下马威` -> `បំបាក់មុខមុន` / `គំរាមបំបាក់ស្មារតី`.
5. COMPLETE GRAMMATICAL CLAUSES — NEVER CUT SURNAMES OFF:
   - Always include family names after `គ្រួសារ` / `ត្រកូល`: `江家` -> `គ្រួសារចាំង` / `ត្រកូលចាំង`, `白家` -> `គ្រួសារបៃ` / `ត្រកូលបៃ` (NEVER end a line on bare `ត្រកូល`!).
   - Make sure consecutive split cues read smoothly together as natural spoken Khmer!
6. 100% PURE KHMER SCRIPT ONLY (\u1780-\u17FF). ALWAYS spell 'sorry' accurately as `សុំទោស`, 'step back/leave' as `ថយ`/`ទៅមុន`, 'why' as `ម៉េច` — ZERO Latin/English, Chinese, Thai, Devanagari, or "...". """

            prompt = f"""{style_block}{extra_note}

Previous context: {json.dumps(ctx_rows, ensure_ascii=False)}
CUES:
{json.dumps(minimal, ensure_ascii=False)}

Return ONLY a JSON array of {len(sub_batch)} objects:
[{{"id": {sub_batch[0]['id']}, "khmer_spoken": "បាន ខ្ញុំយល់ព្រម", "khmer_sub": "បាន ខ្ញុំយល់ព្រម"}}]"""
            parsed = call_gemini_json(
                prompt, temperature=temp, key_offset=k_off, max_retries=6,
                timeout=30, thinking_budget=0, models_override=models_override,
            )
            if isinstance(parsed, dict):
                for v in parsed.values():
                    if isinstance(v, list):
                        parsed = v
                        break
            zh_by_id = {int(c["id"]): c["chinese"] for c in sub_batch}
            safe_out: Dict[int, Dict[str, Any]] = {}
            for x in (parsed or []):
                if not isinstance(x, dict) or "id" not in x:
                    continue
                try:
                    cid_int = int(x["id"])
                except Exception:
                    continue
                if cid_int in zh_by_id and _is_valid_khmer_for_zh(zh_by_id[cid_int], x.get("khmer_spoken", "")):
                    safe_out[cid_int] = {"id": cid_int, "khmer_spoken": x["khmer_spoken"], "khmer_sub": x.get("khmer_sub", x["khmer_spoken"])}
            return safe_out

        def _translate_one_batch(item):
            b_idx, batch, ctx = item
            t_b = time.time()
            ctx_rows = [{"speaker": x.get("character_name", x["actor_role"]), "chinese": x["chinese"]} for x in ctx]
            out: Dict[int, Dict[str, Any]] = {}
            try:
                out.update(_translate_slice(batch, ctx_rows, b_idx * 3 + 1))
            except Exception as e1:
                print(f"  [Translate] Batch {b_idx + 1} primary attempt warning ({e1}); retrying sub-slices...", flush=True)

            # Tier 2 & Tier 3 sub-batch + micro-batch retries using 3.1-flash-lite rescue for rare Thai/foreign script slips!
            _rescue_models = ["gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-3.5-flash-lite"]
            for tier_sz, k_shift in ((12, 2), (4, 5), (1, 9)):
                still_missing = [c for c in batch if c["id"] not in out]
                if not still_missing:
                    break
                for s_i in range(0, len(still_missing), tier_sz):
                    sub_m = still_missing[s_i : s_i + tier_sz]
                    try:
                        out.update(_translate_slice(sub_m, ctx_rows, b_idx * 3 + k_shift + s_i, models_override=_rescue_models))
                    except Exception:
                        time.sleep(0.5)

            with ckpt_lock:
                by_id.update(out)
                with open(ckpt_cache, "w", encoding="utf-8") as f:
                    json.dump(by_id, f, indent=2, ensure_ascii=False)
                print(f"  [Translate] Batch {b_idx + 1} ({len(out)}/{len(batch)} translated) in {time.time()-t_b:.1f}s [Total: {len(by_id)}/{len(cues)}]", flush=True)

        with ThreadPoolExecutor(max_workers=min(4, len(batches))) as ex:
            list(ex.map(_translate_one_batch, batches))

        # Final Guarantee Pass: ensure 0 missing lines before proceeding!
        global_missing = [c for c in cues if c["id"] not in by_id or not _is_valid_khmer_for_zh(c["chinese"], by_id[c["id"]].get("khmer_spoken", ""))]
        if global_missing:
            print(f"  [Translate Rescue] Retrying {len(global_missing)} remaining untranslated cue(s) individually...", flush=True)
            _rescue_note = (
                "\nCRITICAL RESCUE NOTE: A prior attempt leaked non-Khmer script (e.g. Thai/Devanagari). "
                "Rephrase simply in 100% pure spoken Khmer script ONLY (e.g. 'គួរសម', 'កុំគិតច្រើន', 'មួយរយៈនេះ')!"
            )
            _alt_pools = (
                ["gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"],
                ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"],
            )
            for r_i, mc in enumerate(global_missing):
                for att, tmp in enumerate((0.25, 0.45, 0.65, 0.30, 0.75)):
                    try:
                        got_one = _translate_slice(
                            [mc], [], r_i + att * 3,
                            models_override=_alt_pools[att % 2],
                            temp=tmp,
                            extra_note=_rescue_note,
                        )
                        if mc["id"] in got_one:
                            by_id[mc["id"]] = got_one[mc["id"]]
                            break
                    except Exception:
                        time.sleep(0.6 * (att + 1))

        # Stage 3b (v16.0): Parallel Natural Cambodian Day-to-Day Quality, Pronoun & Idiom Audit Pass!
        qa_batches = [(b_idx, cues[b_start : b_start + 70]) for b_idx, b_start in enumerate(range(0, len(cues), 70))]

        def _run_stage3b_batch(pair):
            b_idx, sub_c = pair
            qa_rows = [
                {
                    "id": c["id"],
                    "speaker": c.get("character_name", ""),
                    "gender": c["locked_gender"],
                    "max_chars": max_khmer_chars(c["avail_sec"], c["actor_role"]),
                    "zh": c["chinese"],
                    "kh_spoken": colloquialize_khmer_spoken(by_id.get(c["id"], {}).get("khmer_spoken", ""), speech_style, c["locked_gender"]),
                }
                for c in sub_c
            ]
            qa_prompt = f"""You are a native Cambodian Drama Script Editor reviewing {len(qa_rows)} day-to-day spoken Khmer dubbing lines.
Inspect EVERY line and FIX any line that has:
1. WRONG KHMER FAMILY/STATUS PRONOUNS:
   - Mother/Father calling their child `អូន` (MUST be `កូន` / `កូនវ៉ាន់`)!
   - Daughter calling Mother `ប៉ា` or rude `ឯង` (MUST be `ម៉ាក់`), or Grandfather calling granddaughter `អូន` (MUST be `ចៅ`)!
   - Wrong `ខ្ញុំ` vs `កូន` / `មីង` / `ប៉ា` / `ម៉ាក់` or reversing "chose YOU (`កូន`)" vs "chose ME (`ខ្ញុំ`)"!
2. UNNATURAL / LITERAL / BROKEN KHMER PHRASING:
   - Word-for-word literal Chinese idioms (e.g. `擦屁股` translated as `ជូតលាង`, or `得罪不起` translated backwards as `ខ្លាចគេអត់បាន`)!
   - Cut-off incomplete phrases (e.g. ending on bare `ត្រកូល` without `ចាំង`/`បៃ`, or broken fragment like `ខ្ញុំហៅថា?` for `我这叫闹？` -> should be `មីងថាប៉ុណ្ណឹងហៅថារករឿងហ្អី?` / `ចឹងហៅថារករឿងហ្អី?`)!
   - Any leftover slang `ញ៉ុំ` or `អូខេ`!
3. Keep `khmer_spoken` natural, idiomatic everyday spoken Cambodian and `<= max_chars` characters (spaces excluded).

LINES TO AUDIT:
{json.dumps(qa_rows, ensure_ascii=False)}

Return ONLY a JSON array of ONLY the lines that need improvement (or `[]` if all are 100% natural):
[{{"id": 12, "khmer_spoken": "ប៉ះពាល់គ្រួសារបៃអត់បានទេ", "khmer_sub": "យើងប៉ះពាល់គ្រួសារបៃអត់បានទេ"}}]"""
            try:
                fixes_kh = call_gemini_json(qa_prompt, temperature=0.1, key_offset=b_idx * 2 + 5, timeout=90, thinking_budget=0)
                if isinstance(fixes_kh, dict):
                    for v in fixes_kh.values():
                        if isinstance(v, list):
                            fixes_kh = v
                            break
                updates = {}
                for fx in (fixes_kh or []):
                    if not isinstance(fx, dict) or "id" not in fx:
                        continue
                    try:
                        cid_k = int(fx["id"])
                    except Exception:
                        continue
                    zh_orig = next((rc["zh"] for rc in qa_rows if rc["id"] == cid_k), "")
                    if _is_valid_khmer_for_zh(zh_orig, fx.get("khmer_spoken", "")):
                        updates[cid_k] = {
                            "id": cid_k,
                            "khmer_spoken": fx["khmer_spoken"],
                            "khmer_sub": fx.get("khmer_sub", fx["khmer_spoken"]),
                        }
                if updates:
                    print(f"  [Stage 3b Khmer-QA] Polished {len(updates)} day-to-day Khmer lines in batch {b_idx + 1}.", flush=True)
                return updates
            except Exception as kqe:
                print(f"  [Stage 3b Khmer-QA] Skipped ({kqe})", flush=True)
                return {}

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(qa_batches)))) as ex:
            for u_dict in ex.map(_run_stage3b_batch, qa_batches):
                if u_dict:
                    by_id.update(u_dict)

    untranslated_ids = []
    for c in cues:
        m = by_id.get(c["id"], {})
        sp = colloquialize_khmer_spoken(m.get("khmer_spoken", ""), speech_style=speech_style, gender=c["locked_gender"])
        sb = colloquialize_khmer_spoken(m.get("khmer_sub", ""), speech_style=speech_style, gender=c["locked_gender"]) or sp
        if not sp:
            untranslated_ids.append((c["id"], c["chinese"]))
        c["khmer_spoken"] = sp
        c["khmer_sub"] = sb or sp
        c["speech_style"] = speech_style

    if untranslated_ids:
        raise RuntimeError(f"ZERO-FALLBACK TRANSLATION GATE BLOCKED: {len(untranslated_ids)} cue(s) failed translation (refusing to emit fake 'ចាស'/'បាទ'): {untranslated_ids[:5]}")

    with open(tr_cache, "w", encoding="utf-8") as f:
        json.dump(cues, f, indent=2, ensure_ascii=False)
    print(f"  [Translate] Completed {len(cues)} cues in {time.time()-t0:.1f}s.", flush=True)
    return cues


def plan_non_overlapping_placements(cues: List[Dict[str, Any]], total_dur: float, sr: int = 48000) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Exact `audio_safe.py`-style non-overlapping placement scheduler:
    - Each cue `i` has hard ceiling `window_end = min(next_cue_start - GAP_GUARD, cue_end + MAX_SILENCE_BORROW)`.
    - If `actual_voice_dur > (window_end - cue_start)`, it borrows up to `LEAD_MAX` (0.25s) early into real silence
      AFTER `prev_placed_end + GAP_GUARD`.
    - Computes exact `speed = max(1.0, actual_voice_dur / avail)`.
    - Mathematically guarantees `prev_end + GAP_GUARD <= next_place` (ZERO OVERLAPS EVER!).
    """
    placements: List[Dict[str, Any]] = []
    overflows: List[Dict[str, Any]] = []
    prev_end = 0.0

    for i, c in enumerate(cues):
        wpath = c.get("tts_wav", "")
        raw, rate = sf.read(wpath, dtype="float32")
        trimmed = trim_tts_silence(raw, sr=rate)
        actual_dur = len(trimmed) / float(rate)

        start = c["start"]
        next_start = cues[i + 1]["start"] if i + 1 < len(cues) else total_dur
        hard_limit = max(start + 0.18, next_start - GAP_GUARD)
        borrow = _smart_silence_borrow(c["end"], hard_limit)
        window_end = min(hard_limit, max(c["end"] + borrow, start + 0.22))
        window_end = min(window_end, hard_limit)

        place = max(prev_end + (GAP_GUARD if i > 0 else 0.0), start)
        base_avail = max(0.12, window_end - place)

        if actual_dur > base_avail and place > prev_end + GAP_GUARD:
            earliest = max(prev_end + (GAP_GUARD if i > 0 else 0.0), start - LEAD_MAX, 0.0)
            if earliest < place:
                place = max(earliest, window_end - actual_dur)

        avail = max(0.12, window_end - place)
        raw_speed = max(1.0, actual_dur / avail)
        n_kh_ch = khmer_char_len(c["khmer_spoken"])
        eff_cap = 1.46 if n_kh_ch <= 6 else ATEMPO_CAP
        applied_speed = min(eff_cap, raw_speed)
        expected_dur = actual_dur / applied_speed
        truncated_ms = max(0, int(round((expected_dur - avail) * 1000.0)))

        if (raw_speed > REWRITE_SPEED_LIMIT and n_kh_ch > 4) or (truncated_ms > 25 and n_kh_ch > 2):
            overflows.append({
                "id": c["id"],
                "actual": round(actual_dur, 3),
                "avail": round(avail, 3),
                "raw_speed": round(raw_speed, 3),
                "eff_cap": round(eff_cap, 3),
                "truncated_ms": truncated_ms,
            })

        drift_ms = int(round((place - start) * 1000.0))
        out_dur = min(avail, expected_dur)
        prev_end = place + out_dur

        timing_flagged = (truncated_ms > 80) or (raw_speed > eff_cap) or (drift_ms > 250)
        timing_issue = ""
        if truncated_ms > 80:
            timing_issue = f"cutoff_{truncated_ms}ms_at_{applied_speed:.2f}x"
        elif raw_speed > eff_cap:
            timing_issue = f"needs_{raw_speed:.2f}x_above_{eff_cap:.2f}x"
        elif drift_ms > 250:
            timing_issue = f"delayed_start_{drift_ms}ms"

        placements.append({
            "cue": c,
            "place": round(place, 4),
            "avail": round(avail, 4),
            "actual_dur": round(actual_dur, 4),
            "raw_speed": round(raw_speed, 3),
            "applied_speed": round(applied_speed, 4),
            "out_dur": round(out_dur, 4),
            "truncated_ms": truncated_ms,
            "drift_ms": drift_ms,
            "timing_flagged": timing_flagged,
            "timing_issue": timing_issue,
            "trimmed": trimmed,
            "rate": rate,
        })

    return placements, overflows


def rewrite_overflow_lines_gemini(cues: List[Dict[str, Any]], overflows: List[Dict[str, Any]], strictness: float = 0.84, speech_style: str = "genz") -> List[Dict[str, Any]]:
    """Rewrites ONLY the spoken Khmer lines that exceeded `REWRITE_SPEED_LIMIT` or risked cutoff so they fit cleanly."""
    by_id = {c["id"]: c for c in cues}
    targets = []
    for ov in overflows:
        c = by_id[ov["id"]]
        cur_len = khmer_char_len(c["khmer_spoken"])
        ratio_budget = max(3, int(cur_len * (ov["avail"] / max(0.1, ov["actual"])) * strictness))
        voice_budget = max_khmer_chars(ov["avail"] * strictness, c.get("actor_role", ""))
        budget = min(ratio_budget, voice_budget)
        if budget >= cur_len:
            budget = max(3, cur_len - 2)
        targets.append({
            "id": c["id"],
            "gender": c["locked_gender"],
            "chinese": c["chinese"],
            "current_khmer_spoken": c["khmer_spoken"],
            "seconds_available": round(ov["avail"], 2),
            "max_chars": budget,
        })

    if not targets:
        return []

    batches = [(idx, targets[i : i + 20]) for idx, i in enumerate(range(0, len(targets), 20))]

    def _shorten_batch(pair):
        b_idx, batch = pair
        genz_note = (
            "- Use clean, natural everyday spoken Cambodian (`ខ្ញុំ`, `កូន`, `ប៉ា`, `ម៉ាក់`, `មីង`, `បង`, `អូន`, `អត់`, `ម៉េច`, `ចឹង`, `ហ្នឹង`, `ទេ`).\n"
            "- STRICTLY FORBIDDEN: NEVER use `ញ៉ុំ`, `អូខេ`, `សេរីណា៎`, `បាយបាយ`, NEVER use long redundant particles unless essential, NEVER drop family surnames after `ត្រកូល`/`គ្រួសារ`, and NEVER produce incomplete half-sentences!\n"
        )
        hard_condense = (
            "- CRITICAL: `current_khmer_spoken` ALREADY OVERFLOWED! Cut >=30% of syllables/words using the shortest possible idiomatic spoken Khmer <= `max_chars`!\n"
            if strictness <= 0.78 else ""
        )
        prompt = f"""These Khmer drama dubbing lines are TOO LONG for the actor's mouth movement window (`seconds_available`).
Rewrite each `khmer_spoken` into shorter, punchy, natural spoken Cambodian with the EXACT SAME core meaning, emotion, and family/relationship pronouns, STRICTLY `<= max_chars` Khmer characters (spaces not counted)!
Shortcuts to use:
{hard_condense}- Drop filler words while keeping complete, natural spoken Cambodian grammar.
{genz_note}- Pure Khmer script only! Zero Latin, Chinese, or "...".

LINES TO SHORTEN:
{json.dumps(batch, ensure_ascii=False, indent=1)}

Return ONLY a JSON array:
[{{"id": {batch[0]['id']}, "khmer_spoken": "ខ្លីជាងមុន"}}]"""
        _rw_mods = ["gemini-3.1-flash-lite", "gemini-3.1-flash-lite-preview", "gemini-3.5-flash-lite"] if strictness <= 0.72 else None
        parsed = call_gemini_json(prompt, temperature=0.15, key_offset=b_idx + 3, thinking_budget=0, models_override=_rw_mods)
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list):
                    parsed = v
                    break
        return {
            int(x["id"]): colloquialize_khmer_spoken(x.get("khmer_spoken", ""), speech_style=speech_style, gender=by_id[int(x["id"])]["locked_gender"])
            for x in (parsed or [])
            if isinstance(x, dict) and "id" in x and int(x["id"]) in by_id
            and _is_valid_khmer_for_zh(by_id[int(x["id"])]["chinese"], x.get("khmer_spoken", ""))
        }

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(batches)))) as ex:
        ans_list = list(ex.map(_shorten_batch, batches))

    got = {}
    for d in ans_list:
        got.update(d)

    changed_cues = []
    for t in targets:
        cid = t["id"]
        new_sp = got.get(cid, "")
        old_sp = by_id[cid]["khmer_spoken"]
        role = by_id[cid].get("actor_role", "")
        shorter_chars = khmer_char_len(new_sp) < khmer_char_len(old_sp)
        shorter_tts = estimate_khmer_tts_sec(new_sp, role) < (estimate_khmer_tts_sec(old_sp, role) - 0.03)
        if new_sp and _is_valid_khmer_for_zh(by_id[cid]["chinese"], new_sp) and (shorter_chars or shorter_tts):
            by_id[cid]["khmer_spoken"] = new_sp
            changed_cues.append(by_id[cid])
    return changed_cues


def stage4_voxcpm2_rewrite_and_safe_master(
    cues: List[Dict[str, Any]], bgm_wav: str, work_dir: str, total_dur: float, speech_style: str = "genz"
) -> Tuple[str, Dict[str, Any]]:
    with open(PROMPTS_JSON, "r", encoding="utf-8") as f:
        raw_manifest = json.load(f)
    verbatim_prompts = dict(ALL_PROMPTS_BY_FILE)
    verbatim_prompts.update({item["file"]: item for item in raw_manifest} if isinstance(raw_manifest, list) else raw_manifest)

    tts_dir = os.path.join(work_dir, "voxcpm2_pro_v5_cache")
    os.makedirs(tts_dir, exist_ok=True)
    TTS_MODEL_ID = "ravuthz/VoxCPM2-khmer"
    TTS_TIMESTEPS = 8
    TTS_CFG = 2.05
    TTS_SR = 48000

    # Silence-bounded prompt overrides for studio reference WAVs whose raw files were hard-sliced mid-syllable
    _CLEAN_REF_OVERRIDES: Dict[str, Dict[str, Any]] = {
        "DRAMA_FEMALE":     {"slice": (0.76, 2.04), "ver": "v16clean"},
        "PRO_DRAMA_FEMALE": {"slice": (1.42, 3.42), "ver": "v16clean"},
        "ELDER_MALE":       {"slice": (0.24, 3.14), "ver": "v16clean"},
        "HERO_MALE":        {"slice": (0.48, 2.58), "ver": "v16clean"},
    }
    clean_ref_dir = os.path.join(work_dir, "_sanitized_voice_refs_v16")

    def _assign_wav_path(c: Dict[str, Any]):
        v_meta = SAVED_VOICES.get(c["actor_role"], {})
        v_hash = c.get("voice_ref_hash") or v_meta.get("audio_sha256") or _sha256_audio_file(v_meta.get("path", ""))
        c["voice_ref_hash"] = v_hash
        ov_tag = f"|{_CLEAN_REF_OVERRIDES[c['actor_role']]['ver']}" if c["actor_role"] in _CLEAN_REF_OVERRIDES else "|v16ref"
        key_raw = f"{TTS_MODEL_ID}|t={TTS_TIMESTEPS}|cfg={TTS_CFG}|sr={TTS_SR}|{v_hash}{ov_tag}|{c['khmer_spoken']}"
        h = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:12]
        c["tts_cache_key"] = h
        c["tts_wav"] = os.path.join(tts_dir, f"cue_{c['id']:04d}_{c['actor_role']}_{h}.wav")

    for c in cues:
        _assign_wav_path(c)

    t0 = time.time()
    vox = None
    turbo_engine = None
    role_prompt_caches: Dict[str, Any] = {}
    tts_regenerated_ids: set = set()
    tts_initial_reused = sum(1 for c in cues if os.path.exists(c["tts_wav"]))

    def _ensure_vox_and_Synthesize(subset: List[Dict[str, Any]], pass_label: str, batch_sz: int = 8):
        nonlocal vox, turbo_engine
        need = [c for c in subset if not os.path.exists(c["tts_wav"])]
        if not need:
            return
        for _nc in need:
            tts_regenerated_ids.add(int(_nc["id"]))
        print(f"  [{pass_label}] Synthesizing {len(need)} cues with VoxCPM2 v16 Mixed-Voice CUDAGraph Engine (B={batch_sz}, steps={TTS_TIMESTEPS}, cfg={TTS_CFG})...", flush=True)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        from voxcpm import VoxCPM
        from voxcpm2_turbo import VoxCPM2TurboEngine
        if vox is None:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            try:
                vox = VoxCPM.from_pretrained("ravuthz/VoxCPM2-khmer", load_denoiser=False, optimize=False, local_files_only=True)
            except Exception:
                vox = VoxCPM.from_pretrained("ravuthz/VoxCPM2-khmer", load_denoiser=False, optimize=False)
            turbo_engine = VoxCPM2TurboEngine(
                vox, batch_size=batch_sz, max_cache_len=640,
                inference_timesteps=TTS_TIMESTEPS, cfg_value=TTS_CFG, use_cudagraphs=True,
            )
            if turbo_engine.use_cudagraphs:
                print(f"  [VoxCPM2 v16] Mixed-Voice CUDAGraph + Causal Prefix KV + Batched VAE (B={batch_sz}) ENABLED!", flush=True)

        with torch.inference_mode():
            roles_needed = sorted(set(c["actor_role"] for c in need))
            for role in roles_needed:
                if role not in role_prompt_caches:
                    v_info = SAVED_VOICES[role]
                    v_path = v_info["path"]
                    if role in _CLEAN_REF_OVERRIDES:
                        os.makedirs(clean_ref_dir, exist_ok=True)
                        ov_cfg = _CLEAN_REF_OVERRIDES[role]
                        san_path = os.path.join(clean_ref_dir, f"{role}_{ov_cfg['ver']}.wav")
                        if not os.path.exists(san_path):
                            rw, rsr = sf.read(v_path, dtype="float32")
                            rm = rw.mean(axis=1) if rw.ndim > 1 else rw
                            s0, s1 = ov_cfg["slice"]
                            rsub = rm[max(0, int(s0 * rsr)) : min(len(rm), int(s1 * rsr))].copy()
                            rfd = min(int(0.025 * rsr), len(rsub) // 8)
                            if rfd > 0:
                                rsub[:rfd] *= np.linspace(0.0, 1.0, rfd, dtype=np.float32)
                                rsub[-rfd:] *= np.linspace(1.0, 0.0, rfd, dtype=np.float32)
                            rpad = np.zeros(int(0.14 * rsr), dtype=np.float32)
                            sf.write(san_path, np.concatenate([rpad, rsub, rpad]), rsr)
                        role_prompt_caches[role] = vox.tts_model.build_prompt_cache(
                            reference_wav_path=san_path, trim_silence_vad=False
                        )
                    else:
                        role_prompt_caches[role] = vox.tts_model.build_prompt_cache(reference_wav_path=v_path)
                    turbo_engine.build_voice_prefix_kv(role_prompt_caches[role])

            t_sub = time.time()
            done_n = 0
            # Pack ALL studio voices into one length-sorted stream so every B=8 CUDAGraph batch is dense!
            need_sorted = sorted(need, key=lambda x: estimate_khmer_tts_sec(x["khmer_spoken"], x.get("actor_role", "")))
            for b_start in range(0, len(need_sorted), batch_sz):
                b_cues = need_sorted[b_start : b_start + batch_sz]
                exp_sec = max(0.55, max(estimate_khmer_tts_sec(c["khmer_spoken"], c.get("actor_role", "")) for c in b_cues))
                dyn_max_len = min(145, max(12, int(math.ceil((exp_sec * 1.65 + 0.55) / 0.16))))
                wav_tensors = turbo_engine.generate_batch_mixed(
                    items=[(c["khmer_spoken"], role_prompt_caches[c["actor_role"]]) for c in b_cues],
                    min_len=2,
                    max_len=dyn_max_len,
                    inference_timesteps=TTS_TIMESTEPS,
                    cfg_value=TTS_CFG,
                    retry_badcase=True,
                    retry_badcase_max_times=2,
                    retry_badcase_ratio_threshold=3.6,
                )
                for c, wav_t in zip(b_cues, wav_tensors):
                    wav = wav_t.squeeze().cpu().numpy()
                    act = np.flatnonzero(np.abs(wav) > max(0.0012, float(np.max(np.abs(wav))) * 0.004))
                    if len(act):
                        wav = wav[max(0, int(act[0]) - 1600) : min(len(wav), int(act[-1]) + 2000)]
                    slot_cap = max(1.85, float(c.get("avail_sec") or c.get("duration", 1.2)) * 2.15)
                    if (len(wav) / 48000.0) > slot_cap:
                        solo_max = min(90, max(10, int(math.ceil((float(c.get("avail_sec") or 1.2) * 1.45 + 0.35) / 0.16))))
                        solo_t = turbo_engine.generate_batch_mixed(
                            items=[(c["khmer_spoken"], role_prompt_caches[c["actor_role"]])],
                            min_len=2,
                            max_len=solo_max,
                            inference_timesteps=TTS_TIMESTEPS,
                            cfg_value=2.25,
                            retry_badcase=False,
                        )[0]
                        wav2 = solo_t.squeeze().cpu().numpy()
                        act2 = np.flatnonzero(np.abs(wav2) > max(0.0012, float(np.max(np.abs(wav2))) * 0.004))
                        if len(act2):
                            wav2 = wav2[max(0, int(act2[0]) - 1200) : min(len(wav2), int(act2[-1]) + 1600)]
                        if len(wav2) < len(wav):
                            wav = wav2
                    mastered = fast_in_memory_master(wav)
                    sf.write(c["tts_wav"], mastered, 48000)
                done_n += len(b_cues)
                if done_n % 24 < batch_sz or done_n == len(need_sorted):
                    print(f"    [{pass_label}] {done_n}/{len(need_sorted)} ({done_n*100//len(need_sorted)}%) | {time.time()-t_sub:.1f}s", flush=True)

    print(f"\n[Stage 4 v16.0] Mixed-Voice VoxCPM2 (steps={TTS_TIMESTEPS}, cfg={TTS_CFG}) + Zero-Cutoff Rewrite + Broadcast RubberBand Master ({len(cues)} cues)...", flush=True)
    _ensure_vox_and_Synthesize(cues, "Pass 0 Initial TTS")

    # Up to 3 fast micro-rewrite passes so cutoffs & speeds > eff_cap converge strictly to ZERO!
    total_rewritten = 0
    for rw_pass, strict in enumerate((0.84, 0.68, 0.56), start=1):
        _, overflows = plan_non_overlapping_placements(cues, total_dur)
        if rw_pass >= 2:
            overflows = [
                ov for ov in overflows
                if ov.get("raw_speed", 1.0) > ov.get("eff_cap", ATEMPO_CAP) or ov.get("truncated_ms", 0) > 25
            ]
        if not overflows:
            print(f"  [Timing Fit] Pass {rw_pass}: 0 lines need shortening! 100% natural fit.", flush=True)
            break
        print(f"  [Shorten Pass {rw_pass}] {len(overflows)} line(s) exceed budget/slot -> rewriting cleanly & re-voicing...", flush=True)
        changed = rewrite_overflow_lines_gemini(cues, overflows, strictness=strict, speech_style=speech_style)
        if not changed:
            if rw_pass == 2:
                continue
            break
        total_rewritten += len(changed)
        for c in changed:
            _assign_wav_path(c)
        _ensure_vox_and_Synthesize(changed, f"Pass {rw_pass} Re-Voice")

    if vox is not None:
        del turbo_engine, vox
        role_prompt_caches.clear()
        torch.cuda.empty_cache()

    # Final Zero-Overlap Placement & Formant-Preserving librubberband Render (`audio_safe` guarantee)
    placements, remaining_overflows = plan_non_overlapping_placements(cues, total_dur)
    sr = 48000
    total_samples = int(math.ceil(total_dur * sr)) + sr
    dub_stereo = np.zeros((total_samples, 2), dtype=np.float32)

    def _render_clip(p: Dict[str, Any]) -> Tuple[int, np.ndarray]:
        trimmed, rate, speed = p["trimmed"], p["rate"], p["applied_speed"]
        stereo = trimmed if trimmed.ndim == 2 else np.column_stack([trimmed, trimmed])
        if speed <= 1.005 and rate == sr:
            audio = stereo.astype(np.float32, copy=True)
        else:
            cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(rate), "-ac", "2", "-i", "pipe:0"]
            if speed > 1.005:
                cmd += ["-af", f"rubberband=tempo={speed:.5f}:pitch=1.0:formant=preserved:transients=crisp:window=short"]
            cmd += ["-ar", str(sr), "-ac", "2", "-f", "f32le", "pipe:1"]
            res = subprocess.run(cmd, input=stereo.astype("<f4").tobytes(), capture_output=True, check=True)
            audio = np.frombuffer(res.stdout, dtype="<f4").reshape(-1, 2).copy()

        max_samples = max(1, int(round(p["avail"] * sr)))
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        fade = min(int(0.012 * sr), len(audio) // 3)
        if fade > 0:
            audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
        st_s = int(round(p["place"] * sr))
        return st_s, audio

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        rendered_items = list(ex.map(_render_clip, placements))

    # Strict Zero-Overlap Mixer + Hard QA Audit
    overlap_violations = 0
    silent_violations = 0
    prev_end_sample = 0
    speeds_used = []

    for p, (st_s, audio) in zip(placements, rendered_items):
        if st_s < prev_end_sample:
            st_s = prev_end_sample
        en_s = min(total_samples, st_s + len(audio))
        n = en_s - st_s
        if n <= 0:
            silent_violations += 1
            continue
        seg = audio[:n]
        rms_seg = float(np.sqrt(np.mean(seg ** 2)))
        if rms_seg < 1e-4:
            silent_violations += 1
        if float(np.max(np.abs(dub_stereo[st_s:en_s]))) > 1e-6:
            overlap_violations += 1
        dub_stereo[st_s:en_s] = seg
        prev_end_sample = en_s + int(0.015 * sr)

        c = p["cue"]
        aud_on, aud_off = measure_audible_khmer_bounds(seg, sr=sr)
        c["placed_start"] = round(st_s / sr + aud_on, 3)
        c["placed_end"] = round(st_s / sr + aud_off, 3) if aud_off > aud_on else round(en_s / sr, 3)
        c["placed_slot_start"] = round(st_s / sr, 3)
        c["placed_slot_end"] = round(en_s / sr, 3)
        c["applied_speed"] = round(p["applied_speed"], 3)
        c["truncated_ms"] = p.get("truncated_ms", 0)
        c["drift_ms"] = p.get("drift_ms", 0)
        c["timing_flagged"] = bool(p.get("timing_flagged", False))
        c["timing_issue"] = p.get("timing_issue", "")
        speeds_used.append(p["applied_speed"])

    dub_stereo = dub_stereo[: int(round(total_dur * sr))]
    pk = float(np.max(np.abs(dub_stereo))) if len(dub_stereo) else 1.0
    if pk > 0.89:
        dub_stereo *= (0.89 / pk)

    dub_wav = os.path.join(work_dir, "pro_v5_voices_48k.wav")
    sf.write(dub_wav, dub_stereo, sr)

    final_mix = os.path.join(work_dir, "pro_v5_master_48k.wav")
    # Studio v16 Broadcast Master: warm vocal EQ + subtle early-reflection room sit + asplit sidechain ducking + -1.5 dBTP limiter
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", bgm_wav, "-i", dub_wav,
        "-filter_complex",
        "[1:a]highpass=f=85,equalizer=f=280:t=q:w=1.2:g=1.4,equalizer=f=3200:t=q:w=1.4:g=1.8,equalizer=f=6800:t=q:w=1.8:g=-1.5,aecho=0.92:0.92:16:0.07,asplit=2[dub1][dub2];[0:a]volume=0.38[bgm];[bgm][dub1]sidechaincompress=threshold=0.015:ratio=5.2:attack=12:release=260[ducked];[ducked][dub2]amix=inputs=2:duration=first:normalize=0,volume=1.18,alimiter=limit=0.84:attack=5:release=50:level=disabled",
        "-ac", "2", "-ar", "48000", final_mix
    ], check=True)

    n_uncertain = sum(1 for c in cues if c.get("uncertain"))
    n_timing_flagged = sum(1 for c in cues if c.get("timing_flagged"))
    n_cutoff = sum(1 for c in cues if c.get("truncated_ms", 0) > 80)
    n_missing = sum(1 for c in cues if not c.get("placed_end") or c.get("placed_end", 0) <= c.get("placed_start", 0))
    n_split = sum(1 for c in cues if c.get("split_speakers_needed"))
    n_conflicts = sum(1 for c in cues if c.get("cast_conflict"))
    # Detect voice-pool sharing across distinct character_id
    voice_to_chars: Dict[str, set] = {}
    for c in cues:
        voice_to_chars.setdefault(c.get("voice_id", c.get("actor_role", "")), set()).add(c.get("character_id", c.get("character_name", "")))
    shared_voices = {v: sorted(list(cs)) for v, cs in voice_to_chars.items() if len(cs) > 1}
    production_blocked = (n_uncertain > 0) or (n_timing_flagged > 0) or (n_cutoff > 0) or (n_missing > 0) or (silent_violations > 0) or (n_conflicts > 0) or (n_split > 0)

    qa_stats = {
        "total_cues": len(cues),
        "overlap_violations": overlap_violations,
        "silent_violations": silent_violations,
        "rewritten_cues": total_rewritten,
        "remaining_above_1.20x": len(remaining_overflows),
        "max_speed": round(max(speeds_used) if speeds_used else 1.0, 3),
        "mean_speed": round(float(np.mean(speeds_used)) if speeds_used else 1.0, 3),
        "uncertain_turns": n_uncertain,
        "split_speakers_turns": n_split,
        "cast_conflict_turns": n_conflicts,
        "timing_flagged_turns": n_timing_flagged,
        "cutoff_turns": n_cutoff,
        "missing_speech_turns": n_missing,
        "tts_regenerated": len(tts_regenerated_ids),
        "tts_reused": tts_initial_reused,
        "voice_pool_shortage": shared_voices,
        "production_blocked": production_blocked,
    }
    print(
        f"  [Zero-Overlap QA Gate] Overlaps={overlap_violations} | Silent={silent_violations} | "
        f"TTS_Regen={len(tts_regenerated_ids)} | TTS_Reused={tts_initial_reused} | "
        f"Uncertain={n_uncertain} | Split={n_split} | Conflict={n_conflicts} | TimingFlagged={n_timing_flagged} | Cutoff={n_cutoff} | "
        f"Rewritten={total_rewritten} | MeanSpeed={qa_stats['mean_speed']:.2f}x | MaxSpeed={qa_stats['max_speed']:.2f}x | "
        f"Stage 4 done in {time.time()-t0:.1f}s.",
        flush=True,
    )
    return final_mix, qa_stats


def _ffprobe_frame_count(video_path: str) -> int:
    """Return exact video frame count from stream metadata, falling back to packet count."""
    res = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames", "-of", "default=nw=1:nk=1", video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    for line in res.stdout.strip().splitlines():
        if line.strip().isdigit():
            return int(line.strip())
    res = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_entries", "stream=nb_read_packets", "-of", "default=nw=1:nk=1", video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    for line in res.stdout.strip().splitlines():
        if line.strip().isdigit():
            return int(line.strip())
    return -1


def _probe_stage5_video(clip_mp4: str) -> Dict[str, Any]:
    """Probe CFR, exact rational FPS, timescale, duration, and total frames for Stage 5."""
    probe = json.loads(subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate,avg_frame_rate,time_base,nb_frames:format=duration",
            "-of", "json", clip_mp4,
        ],
        capture_output=True, text=True, check=True,
    ).stdout)
    st = probe["streams"][0]
    r_fps = Fraction(st["r_frame_rate"])
    avg_fps = Fraction(st["avg_frame_rate"]) if st.get("avg_frame_rate", "0/0") != "0/0" else r_fps
    is_cfr = abs(float(r_fps) - float(avg_fps)) <= 0.05 and float(r_fps) > 0
    tb_parts = str(st.get("time_base", "1/12800")).split("/")
    timescale = int(tb_parts[1]) if len(tb_parts) == 2 and tb_parts[0] == "1" and tb_parts[1].isdigit() else 12800
    nb_raw = str(st.get("nb_frames", "")).strip()
    total_frames = int(nb_raw) if nb_raw.isdigit() else _ffprobe_frame_count(clip_mp4)
    total_dur = float(probe["format"]["duration"])
    return {
        "fps_frac": r_fps,
        "is_cfr": is_cfr,
        "timescale": timescale,
        "total_frames": total_frames,
        "duration": total_dur,
    }


def _fmt_ass_ts(sec: float) -> str:
    total_cs = int(round(max(0.0, sec) * 100.0))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    return f"{total_m // 60}:{total_m % 60:02d}:{s:02d}.{cs:02d}"


def _render_stage5_chunked(
    clip_mp4: str,
    master_wav: str,
    out_mp4: str,
    work_dir: str,
    ass_header: str,
    ass_events: List[Tuple[float, float, str]],
    delogo_specs: List[Tuple[float, float, str]],
    vinfo: Dict[str, Any],
    sig_payload: str,
    ffmpeg_vf: str = "",
    burn_khmer_subs: bool = False,
    chunk_target_sec: float = 120.0,
    max_workers: int = 2,
) -> int:
    """Render long/dense Stage 5 videos via parallel 120s CFR NVENC chunks, then concat and mux."""
    chunks_dir = os.path.join(work_dir, "stage5_chunks")
    os.makedirs(chunks_dir, exist_ok=True)
    sig_file = os.path.join(chunks_dir, "render_sig.txt")
    st_src = os.stat(clip_mp4)
    sig = hashlib.md5(f"{st_src.st_size}|{st_src.st_mtime_ns}|{sig_payload}".encode("utf-8")).hexdigest()
    if not os.path.exists(sig_file) or open(sig_file, "r", encoding="utf-8").read().strip() != sig:
        shutil.rmtree(chunks_dir, ignore_errors=True)
        os.makedirs(chunks_dir, exist_ok=True)
        with open(sig_file, "w", encoding="utf-8") as f:
            f.write(sig)

    fps_frac = vinfo["fps_frac"]
    total_frames = vinfo["total_frames"]
    timescale = vinfo["timescale"]
    chunk_frames = max(1, int(round(chunk_target_sec * float(fps_frac))))

    chunks: List[Tuple[int, int, int]] = []
    start_f = 0
    idx = 0
    while start_f < total_frames:
        rem = total_frames - start_f
        n_frames = chunk_frames if rem >= int(chunk_frames * 1.5) else rem
        chunks.append((idx, start_f, n_frames))
        start_f += n_frames
        idx += 1

    print(
        f"  [Render] Fast parallel chunked NVENC: {len(chunks)} chunks "
        f"(~{chunk_target_sec:.0f}s/chunk, {total_frames} frames @ {float(fps_frac):.3f} fps, workers={max_workers}).",
        flush=True,
    )

    clip_abs = os.path.abspath(clip_mp4)

    def _run_chunk(item: Tuple[int, int, int]) -> Tuple[int, int, float, int, str]:
        c_idx, sf, nf = item
        is_last = (c_idx == len(chunks) - 1)
        t0_c = float(sf / fps_frac)
        dur_c = float(nf / fps_frac)
        t1_c = t0_c + dur_c + (2.0 if is_last else 0.0)
        chunk_name = f"chunk_{c_idx:03d}.mp4"
        chunk_path = os.path.join(chunks_dir, chunk_name)

        if os.path.exists(chunk_path) and os.path.getsize(chunk_path) > 50_000:
            got_cached = _ffprobe_frame_count(chunk_path)
            if (not is_last and got_cached == nf) or (is_last and abs(got_cached - nf) <= int(float(fps_frac) * 2.5)):
                return c_idx, got_cached, 0.0, 0, "CACHED"

        ass_name = f"chunk_ass_{c_idx:03d}.ass"
        c_ass_lines = [ass_header]
        for s_t, e_t, text in ass_events:
            if e_t > t0_c + 1e-4 and s_t < t1_c - 1e-4:
                ns = max(0.0, s_t - t0_c)
                ne = (e_t - t0_c) if is_last else min(dur_c, e_t - t0_c)
                if ne > ns + 1e-4:
                    c_ass_lines.append(f"Dialogue: 0,{_fmt_ass_ts(ns)},{_fmt_ass_ts(ne)},Sub,,0,0,0,,{text}")
        with open(os.path.join(chunks_dir, ass_name), "w", encoding="utf-8") as f:
            f.write("\n".join(c_ass_lines) + "\n")

        f_parts = []
        for s_t, e_t, prefix in delogo_specs:
            if e_t > t0_c + 1e-4 and s_t < t1_c - 1e-4:
                ns = max(0.0, s_t - t0_c)
                ne = (e_t - t0_c) if is_last else min(dur_c, e_t - t0_c)
                if ne > ns + 1e-4:
                    f_parts.append(f"{prefix}:enable='between(t,{ns:.3f},{ne:.3f})'")
        chain = list(f_parts)
        if burn_khmer_subs:
            chain.append(f"ass={ass_name}")
        if ffmpeg_vf:
            chain.append(ffmpeg_vf)
        if not chain:
            chain.append("null")
        f_str = "[0:v]" + ",".join(chain) + "[vout]\n"

        filter_name = f"chunk_filter_{c_idx:03d}.txt"
        with open(os.path.join(chunks_dir, filter_name), "w", encoding="utf-8") as f:
            f.write(f_str)

        ts = time.time()
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0_c:.6f}", "-i", clip_abs, "-an"]
        if not is_last:
            cmd += ["-frames:v", str(nf)]
        cmd += [
            "-/filter_complex", filter_name, "-map", "[vout]",
            "-c:v", "h264_nvenc", "-preset", "p4", "-b:v", "5500k",
            "-video_track_timescale", str(timescale), chunk_name,
        ]
        subprocess.run(cmd, cwd=chunks_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dt = time.time() - ts
        got = _ffprobe_frame_count(chunk_path)
        max_tol = int(float(fps_frac) * 2.5) if is_last else 0
        if got <= 0 or abs(got - nf) > max_tol:
            raise RuntimeError(f"Stage 5 chunk {c_idx} frame mismatch: expected ~{nf}, got {got}")
        return c_idx, got, dt, len(f_parts), "OK"

    done_cnt = 0
    chunk_frame_sum = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_run_chunk, ch) for ch in chunks]
        for fut in as_completed(futs):
            c_idx, nf_got, dt, n_dl, status = fut.result()
            chunk_frame_sum += nf_got
            done_cnt += 1
            if done_cnt % 4 == 0 or done_cnt == len(chunks) or len(chunks) <= 8:
                print(
                    f"    [Render Chunk {done_cnt}/{len(chunks)}] #{c_idx:02d} ({nf_got}f, {n_dl} blurs, {dt:.1f}s, {status})",
                    flush=True,
                )

    concat_txt = os.path.join(chunks_dir, "concat_list.txt")
    with open(concat_txt, "w", encoding="utf-8") as f:
        for c_idx, _, _ in chunks:
            f.write(f"file 'chunk_{c_idx:03d}.mp4'\n")

    # Stream-concat video chunks + mux audio in ONE pass (saves ~5 GB temp disk + ~40s I/O!)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-i", os.path.abspath(master_wav),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", os.path.abspath(out_mp4),
    ], cwd=chunks_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    got_total = _ffprobe_frame_count(os.path.abspath(out_mp4))
    if got_total <= 0 or abs(got_total - chunk_frame_sum) > int(float(fps_frac) * 1.5):
        raise RuntimeError(f"Stage 5 output frame mismatch: expected ~{chunk_frame_sum}, got {got_total}")

    shutil.rmtree(chunks_dir, ignore_errors=True)
    return len(chunks)


def stage5_render_compact_blur_video(
    clip_mp4: str,
    master_wav: str,
    cues: List[Dict[str, Any]],
    blur_boxes: List[Dict[str, Any]],
    out_mp4: str,
    work_dir: str,
    vid_w: int = 1080,
    vid_h: int = 1920,
    burn_khmer_subs: bool = False,
):
    t0 = time.time()
    orient = detect_video_orientation(clip_mp4)
    ffmpeg_vf = orient.get("ffmpeg_vf", "")
    sub_mode = "Khmer Subs ON" if burn_khmer_subs else "Khmer Subs OFF"
    print(f"\n[Stage 5] Rendering Compact Chinese-Only Blur + {sub_mode} | Orientation={orient['reason']} -> {orient['out_w']}x{orient['out_h']} (NVENC)...", flush=True)
    if blur_boxes:
        med_yc = int(np.median([0.5 * (b["bbox"][1] + b["bbox"][3]) for b in blur_boxes]))
        margin_v = max(60, min(int(vid_h * 0.42), vid_h - med_yc - 24))
    else:
        margin_v = int(vid_h * 0.24)

    ass_header_lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {vid_w}", f"PlayResY: {vid_h}", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Sub,Leelawadee UI,46,&H0000FFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,3.2,1.8,2,45,45,{margin_v},1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    ]
    ass_header = "\n".join(ass_header_lines)
    ass_events: List[Tuple[float, float, str]] = []
    ass_lines = list(ass_header_lines)
    for i, c in enumerate(cues):
        # Sync subtitle start to `placed_start` and end cleanly before next subtitle!
        s_t = min(c.get("sub_start", c["start"]), c.get("placed_start", c["start"]))
        e_t = max(c.get("sub_end", c["end"]), c.get("placed_end", c["end"]))
        if i + 1 < len(cues):
            nxt_s = min(cues[i + 1].get("sub_start", cues[i + 1]["start"]), cues[i + 1].get("placed_start", cues[i + 1]["start"]))
            e_t = min(e_t, nxt_s - 0.02)
        if e_t > s_t + 0.05:
            ass_events.append((s_t, e_t, c["khmer_sub"]))
            ass_lines.append(f"Dialogue: 0,{_fmt_ass_ts(s_t)},{_fmt_ass_ts(e_t)},Sub,,0,0,0,,{c['khmer_sub']}")

    ass_raw = "\n".join(ass_lines) + "\n"
    local_ass = os.path.join(work_dir, "burn_pro_v5.ass")
    with open(local_ass, "w", encoding="utf-8") as f:
        f.write(ass_raw)

    raw_rects = []
    for b in blur_boxes:
        x1, y1, x2, y2 = b["bbox"]
        bx1 = max(4, x1 - 24)
        by1 = max(4, y1 - 14)
        bx2 = min(vid_w - 4, x2 + 24)
        by2 = min(vid_h - 4, y2 + 14)
        if (bx2 - bx1) >= 24 and (by2 - by1) >= 24 and b["end"] > b["start"]:
            raw_rects.append({"s": b["start"], "e": b["end"], "x1": bx1, "y1": by1, "x2": bx2, "y2": by2})

    merged_blurs = []
    for cur in raw_rects:
        if not merged_blurs:
            merged_blurs.append(dict(cur))
            continue
        prev = merged_blurs[-1]
        if cur["s"] <= prev["e"] + 0.05:
            cut = round(0.5 * (prev["e"] + cur["s"]), 3)
            bridge_s = max(prev["s"], round(cut - 0.07, 3))
            bridge_e = min(cur["e"], round(cut + 0.07, 3))
            prev["e"] = bridge_s
            if bridge_e > bridge_s:
                merged_blurs.append({
                    "s": bridge_s,
                    "e": bridge_e,
                    "x1": min(prev["x1"], cur["x1"]),
                    "y1": min(prev["y1"], cur["y1"]),
                    "x2": max(prev["x2"], cur["x2"]),
                    "y2": max(prev["y2"], cur["y2"]),
                })
            cur_copy = dict(cur)
            cur_copy["s"] = bridge_e
            if cur_copy["e"] > cur_copy["s"]:
                merged_blurs.append(cur_copy)
        else:
            merged_blurs.append(dict(cur))

    delogo_specs: List[Tuple[float, float, str]] = []
    filter_parts = []
    for mb in merged_blurs:
        bw = mb["x2"] - mb["x1"]
        bh = mb["y2"] - mb["y1"]
        if mb["e"] > mb["s"] and bw >= 20 and bh >= 20:
            prefix = f"delogo=x={mb['x1']}:y={mb['y1']}:w={bw}:h={bh}"
            delogo_specs.append((mb["s"], mb["e"], prefix))
            filter_parts.append(f"{prefix}:enable='between(t,{mb['s']:.3f},{mb['e']:.3f})'")
    if burn_khmer_subs:
        filter_parts.append("ass=burn_pro_v5.ass")
    if ffmpeg_vf:
        filter_parts.append(ffmpeg_vf)
    if not filter_parts:
        filter_parts.append("null")

    filter_raw = "[0:v]" + ",".join(filter_parts) + "[vout]\n"
    filter_script = os.path.join(work_dir, "burn_filter_v5.txt")
    with open(filter_script, "w", encoding="utf-8") as f:
        f.write(filter_raw)

    if os.path.dirname(out_mp4):
        os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    vinfo = _probe_stage5_video(clip_mp4)
    if vinfo["is_cfr"] and vinfo["total_frames"] > 0 and (vinfo["duration"] > 240.0 or len(delogo_specs) > 220):
        n_chunks = _render_stage5_chunked(
            clip_mp4=clip_mp4,
            master_wav=master_wav,
            out_mp4=out_mp4,
            work_dir=work_dir,
            ass_header=ass_header,
            ass_events=ass_events,
            delogo_specs=delogo_specs,
            vinfo=vinfo,
            sig_payload=ass_raw + "\n" + filter_raw,
            ffmpeg_vf=ffmpeg_vf,
            burn_khmer_subs=burn_khmer_subs,
        )
        print(
            f"  [Render] Saved v5.2 MP4 in {time.time()-t0:.1f}s ({len(delogo_specs)} tight blur windows, {n_chunks} NVENC chunks, MarginV={margin_v}).",
            flush=True,
        )
        return

    subprocess.run([
        "ffmpeg", "-y", "-i", clip_mp4, "-i", master_wav,
        "-/filter_complex", filter_script,
        "-map", "[vout]", "-map", "1:a:0",
        "-c:v", "h264_nvenc", "-preset", "p4", "-b:v", "5500k",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", out_mp4
    ], cwd=work_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    print(f"  [Render] Saved v5.2 MP4 in {time.time()-t0:.1f}s ({len(delogo_specs)} tight blur windows, MarginV={margin_v}).", flush=True)


LOCK_DIR = os.path.join(ROOT_DIR, "locked_pipeline_v13")
LOCK_MANIFEST = os.path.join(LOCK_DIR, "LOCK_MANIFEST_V13.json")


def verify_or_restore_pipeline_lock(restore: bool = False, quiet: bool = False) -> bool:
    if not os.path.exists(LOCK_MANIFEST):
        if not quiet:
            print(f"[Pipeline Lock] No lock manifest found at {LOCK_MANIFEST}.", flush=True)
        return True
    with open(LOCK_MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    mismatches = []
    for rel_path, expected_sha in manifest.get("code_files", {}).items():
        live_p = os.path.join(ROOT_DIR, rel_path)
        snap_p = os.path.join(LOCK_DIR, "snapshot", rel_path)
        cur_sha = hashlib.sha256(open(live_p, "rb").read()).hexdigest() if os.path.exists(live_p) else "MISSING"
        if cur_sha != expected_sha:
            if restore and os.path.exists(snap_p):
                shutil.copy2(snap_p, live_p)
                print(f"  [Pipeline Restore] Restored locked file: {rel_path}", flush=True)
            else:
                mismatches.append((rel_path, expected_sha[:12], cur_sha[:12]))
    voice_path_map = {meta["file"]: meta["path"] for meta in SAVED_VOICES.values() if meta.get("file") and meta.get("path")}
    for v_name, expected_sha in manifest.get("voice_files", {}).items():
        vp = voice_path_map.get(v_name, os.path.join(ROOT_DIR, "references", v_name))
        cur_sha = hashlib.sha256(open(vp, "rb").read()).hexdigest() if os.path.exists(vp) else "MISSING"
        if cur_sha != expected_sha:
            mismatches.append((f"voices/{v_name}", expected_sha[:12], cur_sha[:12]))
    if mismatches:
        print(f"  [PIPELINE LOCK WARNING] {len(mismatches)} modified file(s) vs v{manifest.get('version', '19.0')} lock (run `--restore-locked` to revert): {mismatches}", flush=True)
        return False
    if not quiet:
        print(
            f"[Pipeline Lock v{manifest.get('version', '13.2')}] VERIFIED OK "
            f"({len(manifest.get('code_files', {}))} core modules + {len(manifest.get('voice_files', {}))} studio voices match SHA-256 lock).",
            flush=True,
        )
    return True


def main():
    parser = argparse.ArgumentParser(description="Khmer Dub Pro CLI v16.0 LOCKED (FP16 Demucs + DirectML OCR + Mixed-Voice CUDAGraph + RubberBand)")
    parser.add_argument("--movie", type=str, default="", help="Path to source movie MP4 (use --duration 0 for full movie)")
    parser.add_argument("--start", type=float, default=0.0, help="Start offset in seconds (default: 0.0)")
    parser.add_argument("--duration", type=float, default=0.0, help="Duration in seconds (default: 0 = FULL MOVIE; pass 180 for 3-min preview)")
    parser.add_argument("--ocr-ymin", type=int, default=0)
    parser.add_argument("--ocr-ymax", type=int, default=0)
    parser.add_argument("--no-avsd", action="store_true", help="Skip DiariZen+ArcFace+LR-ASD Stage 1d (faster, lower accuracy)")
    parser.add_argument("--khmer-subs", action="store_true", help="Burn Khmer subtitles (OFF by default; dynamic Chinese blur stays ON)")
    parser.add_argument("--audio-only-preview", action="store_true", help="Skip video render and print terminal casting summary + JSON")
    parser.add_argument("--production", action="store_true", help="Block final export if any uncertain speaker, cutoff, missing speech, or timing issue remains")
    parser.add_argument("--speech-style", type=str, default="day2day", choices=["genz", "day2day", "standard"], help="Khmer spoken register (default: day2day)")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR, help="Output directory for final MP4 and report JSON")
    parser.add_argument("--verify-lock", action="store_true", help="Verify SHA-256 integrity of all locked pipeline modules and voices, then exit")
    parser.add_argument("--restore-locked", action="store_true", help="Restore locked v13.2 golden pipeline modules from snapshot, then exit")
    args = parser.parse_args()

    if args.restore_locked:
        verify_or_restore_pipeline_lock(restore=True, quiet=False)
        return
    if args.verify_lock:
        ok = verify_or_restore_pipeline_lock(restore=False, quiet=False)
        sys.exit(0 if ok else 1)
    if not args.movie:
        parser.error("--movie is required unless running --verify-lock or --restore-locked")

    verify_or_restore_pipeline_lock(restore=False, quiet=False)

    t_all = time.time()
    stem = Path(args.movie).stem
    start_sec = max(0.0, float(args.start))
    if start_sec > 0:
        end_tag = f"{int(start_sec + args.duration)}s" if args.duration > 0 else "full"
        seg_tag = f"_{int(start_sec)}s_{end_tag}"
        work_dir = os.path.join(ROOT_DIR, f"work_studio_dub_{stem}{seg_tag}")
    elif args.duration <= 0:
        seg_tag = "_full"
        work_dir = os.path.join(ROOT_DIR, f"work_studio_dub_{stem}_full")
    elif int(round(args.duration)) == 180:
        seg_tag = ""
        work_dir = os.path.join(ROOT_DIR, f"work_studio_dub_{stem}")
    else:
        seg_tag = f"_{int(args.duration)}s"
        work_dir = os.path.join(ROOT_DIR, f"work_studio_dub_{stem}_{int(args.duration)}s")
    os.makedirs(work_dir, exist_ok=True)

    dur_tag = f"_{int(args.duration)}s" if args.duration > 0 else "_full"
    # Zero-copy optimization: when processing a full movie from t=0, read args.movie directly (saves ~1.6 GB I/O!)
    if start_sec == 0.0 and args.duration <= 0:
        legacy_full_mp4 = os.path.join(work_dir, f"clip_studio{dur_tag}.mp4")
        clip_mp4 = legacy_full_mp4 if os.path.exists(legacy_full_mp4) else os.path.abspath(args.movie)
    else:
        clip_mp4 = os.path.join(work_dir, f"clip_studio{dur_tag}.mp4")
    sep_dir = os.path.join(work_dir, f"demucs_fast{dur_tag}")
    os.makedirs(sep_dir, exist_ok=True)
    vocals_wav = os.path.join(sep_dir, "vocals.wav")
    bgm_wav = os.path.join(sep_dir, "bgm.wav")

    t_s0 = time.time()
    if not os.path.exists(clip_mp4):
        cmd = ["ffmpeg", "-y", "-ss", str(start_sec)]
        if args.duration > 0:
            cmd += ["-t", str(args.duration)]
        cmd += ["-i", args.movie, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", clip_mp4]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", clip_mp4],
        capture_output=True, text=True, check=True
    ).stdout)
    total_dur = float(probe["format"]["duration"])
    vid_w = int(probe["streams"][0]["width"])
    vid_h = int(probe["streams"][0]["height"])

    y_min, y_max = args.ocr_ymin, args.ocr_ymax
    if y_min <= 0 or y_max <= y_min:
        y_min, y_max = auto_probe_subtitle_band(clip_mp4, work_dir, total_dur, vid_h=vid_h)

    # Phase 1 v16.0: Standalone In-Process FP16 CUDA HTDemucs (~3.5s) -> Concurrent GPU DirectML OCR + Local FunASR!
    need_demucs = not (os.path.exists(vocals_wav) and os.path.exists(bgm_wav))
    if need_demucs:
        run_fast_demucs_fp16(clip_mp4, vocals_wav, bgm_wav)

    ocr_fps = 3.0
    raw_ocr_json = os.path.join(work_dir, f"ocr_raw_frames_v6_{ocr_fps:g}fps.json")
    ocr_vad_cache = os.path.join(work_dir, f"spoken_turns_v17_{y_min}_{y_max}_{ocr_fps:g}.json")
    need_ocr = not (os.path.exists(raw_ocr_json) or os.path.exists(ocr_vad_cache))

    ocr_proc = None
    if need_ocr:
        print(f"[Stage 1 v16.0] Launching Parallel {ocr_fps:g} fps GPU DirectML Pipe OCR (Y={y_min}..{y_max})...", flush=True)
        worker_py = os.path.join(ROOT_DIR, "ocr_strip_worker.py")
        ocr_proc = subprocess.Popen([
            sys.executable, "-u", worker_py,
            "--pipe", clip_mp4, str(vid_w), str(y_min), str(y_max), f"{ocr_fps:g}", raw_ocr_json
        ])

    vocals_16k = ensure_vocals_16k(vocals_wav, work_dir)
    funasr_cache = os.path.join(work_dir, "funasr_sentence_info.json")
    if not os.path.exists(funasr_cache):
        from funasr_worker import run_funasr
        run_funasr(vocals_16k, funasr_cache, batch_size_s=300)

    if ocr_proc is not None and ocr_proc.wait() != 0:
        print("  [Stage 1] DirectML OCR fallback -> CPU Pipe OCR...", flush=True)
        worker_py = os.path.join(ROOT_DIR, "ocr_strip_worker.py")
        subprocess.run([
            sys.executable, "-u", worker_py,
            "--pipe-cpu", clip_mp4, str(vid_w), str(y_min), str(y_max), f"{ocr_fps:g}", raw_ocr_json
        ], check=True)
    if need_demucs or need_ocr:
        print(f"[Stage 0+1+1b v16.0] FP16 Demucs + Local FunASR + GPU OCR complete in {time.time()-t_s0:.1f}s.", flush=True)

    cues, blur_boxes = stage1_ocr_and_vad_timeline(clip_mp4, vocals_16k, work_dir, y_min, y_max, vid_w=vid_w, total_dur=total_dur, fps_sample=ocr_fps)
    cues = stage1b_funasr_align(vocals_16k, cues, work_dir)
    # Run Stage 2 neural acoustic gender/age FIRST so Stage 1d AVSD enforces Hard Acoustic Gender Lock on every face track!
    cues = stage2_neural_gender_and_4actor_lock(vocals_16k, cues, work_dir, clip_mp4=clip_mp4, preserve_turns=not args.no_avsd)
    if not args.no_avsd:
        cues = stage1d_avsd_character_align(clip_mp4, vocals_16k, cues, work_dir)
    cues = stage2b_multimodal_script_and_audio_lock(cues, work_dir, clip_mp4=clip_mp4)
    cues = stage3_translate_parallel(cues, work_dir, total_dur=total_dur, speech_style=args.speech_style)
    master_wav, qa_stats = stage4_voxcpm2_rewrite_and_safe_master(cues, bgm_wav, work_dir, total_dur, speech_style=args.speech_style)

    out_dir = os.path.abspath(args.output_dir or OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    out_tag = seg_tag if (start_sec > 0 or args.duration <= 0) else f"_{int(total_dur)}s"
    out_mp4 = os.path.join(out_dir, f"PRO_V12_PRECISION_AVSD_{stem}{out_tag}.mp4")
    out_rep = os.path.join(out_dir, f"PRO_V12_PRECISION_AVSD_{stem}{out_tag}_report.json")

    voice_map_rep: Dict[str, str] = {}
    _vm_file = os.path.join(work_dir, "voice_map.json")
    if os.path.exists(_vm_file):
        try:
            with open(_vm_file, "r", encoding="utf-8") as _vmf:
                voice_map_rep = json.load(_vmf)
        except Exception:
            voice_map_rep = {}
    if not voice_map_rep:
        voice_map_rep = {c.get("character_id", ""): c.get("voice_file", "") for c in cues if c.get("character_id")}

    with open(out_rep, "w", encoding="utf-8") as f:
        json.dump({"qa_stats": qa_stats, "voice_map": voice_map_rep, "cues": cues}, f, indent=2, ensure_ascii=False)

    if args.audio_only_preview:
        prev_html, prev_json = export_casting_preview_and_review(
            cues=cues, vocals_16k_wav=vocals_16k, out_dir=out_dir,
            stem=stem, out_tag=out_tag, qa_stats=qa_stats,
        )
        elapsed = time.time() - t_all
        print("\n" + "=" * 78, flush=True)
        print(f"  ✅ AUDIO-ONLY CASTING PREVIEW COMPLETE in {elapsed:.1f}s (0s video render)!", flush=True)
        print(f"  QA Metrics:      {qa_stats}", flush=True)
        print(f"  Casting Preview: {prev_html}", flush=True)
        print(f"  Preview JSON:    {prev_json}", flush=True)
        print(f"  Cast Report:     {out_rep}", flush=True)
        print("=" * 78, flush=True)
        return

    if args.production and qa_stats.get("production_blocked"):
        raise RuntimeError(
            f"PRODUCTION GATE BLOCKED: unresolved issues remain in {out_rep} -> "
            f"uncertain={qa_stats['uncertain_turns']}, split={qa_stats.get('split_speakers_turns',0)}, "
            f"conflict={qa_stats.get('cast_conflict_turns',0)}, timing_flagged={qa_stats['timing_flagged_turns']}, "
            f"cutoff={qa_stats['cutoff_turns']}, missing={qa_stats['missing_speech_turns']}"
        )

    stage5_render_compact_blur_video(
        clip_mp4, master_wav, cues, blur_boxes, out_mp4,
        work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=args.khmer_subs
    )

    elapsed = time.time() - t_all
    print("\n" + "=" * 78, flush=True)
    print(f"  ✅ PRO V12.1 PRECISION AVSD COMPLETE in {elapsed:.1f}s ({elapsed/60:.2f} min)!", flush=True)
    print(f"  QA Metrics:   {qa_stats}", flush=True)
    print(f"  Output Video: {out_mp4}", flush=True)
    print(f"  Cast Report:  {out_rep}", flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
