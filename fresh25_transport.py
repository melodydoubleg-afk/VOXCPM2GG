# -*- coding: utf-8 -*-
"""V22.2 hybrid. Local speaker and alignment checks run before translation."""
from __future__ import annotations

import argparse
import base64
import copy
import datetime
import difflib
import functools
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import khmer_dub_pro_v21_5_hybrid as v215
import khmer_dub_pro_v21_6_hybrid as v216

# Default multimodal auditor configuration (tunable via CLI flags)
V219_CFG: Dict[str, Any] = {
    "chunk_sec": 45.0,
    "chunk_pad": 3.0,
    "audit_fps": 2.0,
    "audit_res": "medium",
    "audit_models": [
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-helium",
    ],
    "thinking_level": "low",
    "skip_final_qc": False,
    "skip_source_audit": False,
    "video_width": 540,
}

_ACTIVE_SOURCE_AUDIT_RESULT: Optional[Dict[str, Any]] = None
_ACTIVE_VOCALS_16K: str = ""
_ACTIVE_TOTAL_DUR: float = 0.0
_ACTIVE_VIS_RICH: Dict[int, Dict[str, Any]] = {}
_V219_API_LOCK = threading.Lock()
_V219_API_COOLDOWN: Dict[Tuple[str, str], float] = {}
_V219_RR_CURSOR = 0

_ORIG_V216_STAGE1B = None
_ORIG_V216_STAGE2A = None
_ORIG_V216_STAGE2B = None


# ==============================================================================
# 1. EXACT SENIOR POST-PRODUCTION DIALOGUE & QC AUDITOR PROMPT TEMPLATE
# ==============================================================================
V219_AUDITOR_PROMPT_TEMPLATE = """# Role & Objective
You are a Senior Post-Production Dialogue & QC Auditor reviewing a **single time-bounded video chunk** of a final rendered movie.

Instead of transcribing from scratch, you are given **pre-extracted ASR & speaker-diarization candidates** (e.g., WhisperX / Pyannote) alongside the video clip. Treat those candidates as an **untrusted draft**. Your job is to audit the audio and continuous video frames to verify, correct, split, insert, or reject segments so the final log is millisecond-accurate on **who speaks** and **when they speak**.

# Chunk & Pipeline Inputs
- **Chunk ID:** `{{chunk_id}}`
- **Clip Duration:** `{{clip_duration}}` (clip-local time starts at `00:00.000`)
- **Lookbehind Padding:** `00:00.000` to `{{core_start}}` (typically 3.0s; for `chunk_001`, `00:00.000`)
- **Core Audit Window:** `{{core_start}}` to `{{core_end}}` (typically 30–60s)
- **Lookahead Padding:** `{{core_end}}` to `{{clip_duration}}` (typically 3.0s)
- **Character Roster:**
{{character_roster_visual_and_voice_profiles}}
- **Prior Chunk Continuity State:**
{{prior_chunk_continuity_json}}
- **Pre-Extracted ASR / Diarization Candidates (Untrusted Draft):**
{{whisperx_pyannote_candidates_json}}

# Overlap & Boundary Ownership Rules (Zero Duplicates / Zero Drops)
1. **Core Ownership:** Log ONLY utterances whose **true speech onset (`clip_start_time`)** falls within `[{{core_start}}, {{core_end}})`.
2. **Lookbehind (`< {{core_start}}`):** Use strictly for scene/voice context. Do NOT re-log lines whose true onset started before `{{core_start}}` (they were logged by the previous chunk).
3. **Lookahead (`>= {{core_end}}`):**
   - If a line **starts inside** `[{{core_start}}, {{core_end}})` and finishes inside the lookahead padding, capture its **full** `clip_end_time` in the lookahead window.
   - If that line is *still* speaking at `{{clip_duration}}`, log it up to `{{clip_duration}}` and set `"continues_in_next_chunk": true`.
   - Do NOT log new lines whose true onset starts at or after `{{core_end}}` (the next chunk owns them).
4. **Clip-Local Timestamps Only:** Report all timestamps in clip-local `MM:SS.mmm` format matching this video clip (`00:00.000` to `{{clip_duration}}`). Downstream code adds the global movie offset deterministically.

# Multimodal Audit Protocol
Known failure modes of WhisperX/Pyannote: boundary drift (100–400 ms), merging rapid speaker turns into one segment, failing on overlapping speech, dropping short interjections (*"Yeah"*, *"Wait"*, gasps), and hallucinating text during music/SFX.

For every candidate segment AND every gap between candidates in the Core Window:

1. **Audit Action Classification:**
   - `CONFIRM`: Candidate speaker identity, text, and boundaries (within ±80 ms) match audio + video.
   - `ADJUST_TIMING`: Candidate onset/offset drifts > 80 ms from true audio waveform or lip articulation; snap to exact `MM:SS.mmm`.
   - `REASSIGN_SPEAKER`: Map anonymous cluster IDs (`SPEAKER_00`) to exact Character Names, or fix misattributed speakers.
   - `SPLIT`: Break one merged candidate into multiple entries when speakers change rapidly or overlap.
   - `INSERT_MISSED`: Log audible character speech or meaningful vocalizations completely missed by ASR.
   - `REJECT_HALLUCINATION`: Discard phantom ASR candidates where no character is speaking (e.g., music/noise hallucinations).

2. **Visual Articulation & Reaction-Shot Check (On-Screen):**
   - Inspect continuous frame sequences across the utterance for synchronized lip/jaw articulation.
   - **Reaction-Shot Trap:** Editors frequently hold the camera on a *silent listener* while another character speaks. Never assign dialogue to an on-screen face whose mouth is closed or static.
   - Track **J-cuts** (audio starts before visual cut to speaker) and **L-cuts** (audio continues after cutting away from speaker) across shot boundaries.

3. **Acoustic & Continuity Matching (Off-Screen / Occluded):**
   - When the speaker's mouth is unseen (off-screen, back turned, mask, wide shot, voiceover), match voice timbre/cadence against confirmed on-screen lines in this chunk, the `Character Roster`, and `Prior Chunk Continuity State`.
   - Maintain consistent IDs for unnamed recurring voices (`UNKNOWN_MALE_1`, `UNKNOWN_GUARD_1`) carried over from `Prior Chunk Continuity State`.
   - Tag `delivery_mode` as `ON_SCREEN`, `OFF_SCREEN`, `VOICEOVER`, or `OVERLAP`.

# Final Movie QC Defect Checks
Independently of ASR errors, flag actual defects in the rendered movie file itself:
- `WRONG_SPEAKER`: Rendered voice in the movie belongs to the wrong character (e.g., dubbing/TTS voice swap).
- `LIP_SYNC_DRIFT`: Movie audio leads or lags visible on-screen lip movement by > 100 ms.
- `PHANTOM_AUDIO`: Character voice plays on screen while that character's visible mouth is closed (and it is not an intentional VO/internal monologue).
- `MISSING_AUDIO`: Character visibly speaks dialogue on screen, but the audio track is silent or muted.
- `TIMING_CLIP`: First or last syllables are audibly cut off in the movie mix.

# Anti-Hallucination Rule (Zero Silent Guessing)
- Every entry MUST cite concrete audio + visual evidence.
- If visual occlusion + overlapping/unfamiliar audio leaves speaker confidence below **0.95**, do NOT guess. Set `"speaker": "AMBIGUOUS"`, `"qc_status": "NEEDS_HUMAN_REVIEW"`, and explain the ambiguity in `"notes"`.

# Self-Audit Before Output
1. Did you exclude utterances starting before `{{core_start}}` or at/after `{{core_end}}`?
2. Did you check silent gaps between ASR candidates for missed short interjections?
3. Did you verify no off-screen line was assigned to a silent on-screen listener?
4. Is `clip_start_time < clip_end_time` for every entry?

# Required Output Format (Strict JSON Only)
Return a single valid JSON object matching this exact schema:

```json
{
  "chunk_summary": {
    "chunk_id": "chunk_014",
    "verdict": "PASS | FAIL | NEEDS_HUMAN_REVIEW",
    "counts": {
      "confirmed": 0,
      "adjusted_or_reassigned": 0,
      "split": 0,
      "inserted_missed": 0,
      "rejected_hallucinations": 0,
      "movie_qc_issues": 0,
      "needs_human_review": 0
    }
  },
  "audited_utterances": [
    {
      "utterance_id": "chunk_014_001",
      "matched_candidate_ids": ["cand_042"],
      "audit_action": "CONFIRM | ADJUST_TIMING | REASSIGN_SPEAKER | SPLIT | INSERT_MISSED",
      "clip_start_time": "00:04.120",
      "clip_end_time": "00:06.850",
      "continues_in_next_chunk": false,
      "speaker": "Elena",
      "delivery_mode": "ON_SCREEN | OFF_SCREEN | VOICEOVER | OVERLAP",
      "transcript": "Exact words spoken",
      "evidence": "Mapped SPEAKER_01 -> Elena; close-up lip sync matches waveform until L-cut to Marcus at 00:06.200.",
      "qc_status": "OK | MOVIE_DEFECT | NEEDS_HUMAN_REVIEW",
      "movie_defect_type": "NONE | WRONG_SPEAKER | LIP_SYNC_DRIFT | PHANTOM_AUDIO | MISSING_AUDIO | TIMING_CLIP",
      "confidence": 0.99,
      "notes": ""
    }
  ],
  "rejected_candidates": [
    {
      "candidate_id": "cand_045",
      "clip_start_time": "00:28.000",
      "clip_end_time": "00:29.100",
      "reason": "Whisper hallucinated 'Thank you' over orchestral swell; no vocal energy or lip movement."
    }
  ],
  "next_chunk_continuity": {
    "scene_setting": "Dimly lit kitchen; Elena and Marcus arguing across table.",
    "active_speakers": [
      {
        "speaker": "Elena",
        "visual_anchor": "Woman in dark green coat, left side of frame",
        "voice_anchor": "Mid-alto, urgent rasp"
      }
    ],
    "boundary_state_at_core_end": "Marcus begins speaking at 00:52.400 and finishes at 00:54.100 inside lookahead."
  }
}
```"""


# ==============================================================================
# 2. TIMESTAMP, CHUNKER, AND STAGE 1 TIMELINE PRECISION HELPERS ("WHEN")
# ==============================================================================
def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    total_ms = int(round(sec * 1000.0))
    mins = total_ms // 60000
    rem_ms = total_ms % 60000
    secs = rem_ms // 1000
    ms = rem_ms % 1000
    return f"{mins:02d}:{secs:02d}.{ms:03d}"


def _parse_mmss(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else None
    s = str(val).strip()
    if not s:
        return None
    if s.endswith("s") and ":" not in s:
        s = s[:-1].strip()
    if ":" not in s:
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except Exception:
            return None
    parts = s.split(":")
    try:
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    except Exception:
        return None
    return None


def _build_time_bounded_chunks(
    total_dur: float,
    core_sec: float = 45.0,
    pad_sec: float = 3.0,
) -> List[Dict[str, Any]]:
    total_dur = max(0.1, float(total_dur))
    core_sec = max(15.0, float(core_sec))
    pad_sec = max(0.0, float(pad_sec))

    core_spans: List[Tuple[float, float]] = []
    cur = 0.0
    while cur < total_dur - 1e-3:
        nxt = min(total_dur, cur + core_sec)
        if total_dur - nxt < 8.0 and nxt < total_dur:
            nxt = total_dur
        core_spans.append((round(cur, 3), round(nxt, 3)))
        cur = nxt

    chunks: List[Dict[str, Any]] = []
    for idx, (c_start, c_end) in enumerate(core_spans, start=1):
        clip_start = 0.0 if idx == 1 else max(0.0, round(c_start - pad_sec, 3))
        clip_end = min(total_dur, round(c_end + pad_sec, 3))
        clip_dur = round(max(0.1, clip_end - clip_start), 3)
        local_core_start = round(c_start - clip_start, 3)
        local_core_end = round(c_end - clip_start, 3)
        chunks.append({
            "chunk_index": idx,
            "chunk_id": f"chunk_{idx:03d}",
            "global_clip_start": clip_start,
            "global_clip_end": clip_end,
            "global_core_start": c_start,
            "global_core_end": c_end,
            "clip_duration": clip_dur,
            "local_core_start": local_core_start,
            "local_core_end": local_core_end,
        })
    return chunks


def _extract_chunk_mp4(
    src_mp4: str,
    clip_start: float,
    clip_dur: float,
    out_mp4: str,
    width: int = 540,
) -> str:
    if os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 25_000:
        return out_mp4
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{clip_start:.3f}",
        "-i", src_mp4,
        "-t", f"{clip_dur:.3f}",
        "-vf", f"scale='min({int(width)},iw)':-2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "64k",
        "-movflags", "+faststart",
        out_mp4,
    ]
    subprocess.run(cmd, check=True)
    return out_mp4


def _measure_local_vocal_rms(vocals_16k_arr: Optional[np.ndarray], start_s: float, end_s: float) -> Tuple[float, float]:
    if vocals_16k_arr is None or len(vocals_16k_arr) == 0:
        return 0.05, 0.25
    i0 = max(0, int(start_s * 16000))
    i1 = min(len(vocals_16k_arr), int(end_s * 16000))
    if i1 - i0 < 160:
        return 0.0, 0.0
    seg = vocals_16k_arr[i0:i1]
    rms = float(np.sqrt(np.mean(seg ** 2)))
    peak = float(np.max(np.abs(seg)))
    return round(rms, 5), round(peak, 4)


def _zh_only(txt: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff]+", str(txt or "")))


def _dedup_cut_echo_cues(cues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Deterministic Subtitle-Cut Echo Deduplicator:
      Merges consecutive hardsub cues separated by <= 0.45s whose Chinese text is an exact
      duplicate or trailing suffix (allowing 1-char OCR homograph typos like 承相 vs 丞相)
      AND whose FunASR sentence index matches (proving the actor spoke the line ONCE across
      a camera cut, NOT two distinct shouts like '将军！将军！').
    """
    if len(cues) < 2:
        return cues
    out: List[Dict[str, Any]] = [copy.deepcopy(cues[0])]
    n_merged = 0
    for nxt in cues[1:]:
        prev = out[-1]
        gap = float(nxt["start"]) - float(prev["end"])
        za = _zh_only(prev.get("chinese") or prev.get("ocr_text") or "")
        zb = _zh_only(nxt.get("chinese") or nxt.get("ocr_text") or "")
        s1 = int(prev.get("funasr_sent_idx", -1))
        s2 = int(nxt.get("funasr_sent_idx", -1))
        proven_two_sents = (s1 >= 0 and s2 >= 0 and s1 != s2)
        same_sent = (s1 >= 0 and s1 == s2)
        is_echo = False
        if -0.30 <= gap <= 0.45 and za and zb and len(zb) >= 2 and not proven_two_sents:
            if zb == za:
                is_echo = True
            elif len(zb) <= len(za) and difflib.SequenceMatcher(None, za[-len(zb):], zb).ratio() >= 0.78:
                is_echo = True
            elif len(za) >= 4 and difflib.SequenceMatcher(None, za, zb).ratio() >= 0.85:
                is_echo = True
        elif same_sent and -0.30 <= gap <= 0.65 and za and zb and len(zb) >= 2:
            if zb == za or (len(zb) <= len(za) and difflib.SequenceMatcher(None, za[-len(zb):], zb).ratio() >= 0.78):
                is_echo = True
        if is_echo:
            prev["end"] = max(float(prev["end"]), float(nxt["end"]))
            prev["sub_end"] = max(float(prev.get("sub_end", prev["end"])), float(nxt.get("sub_end", nxt["end"])))
            prev["clean_vocal_end"] = prev["end"]
            prev["duration"] = round(prev["end"] - float(prev["start"]), 3)
            prev["vocal_rms"] = max(float(prev.get("vocal_rms", 0.0) or 0.0), float(nxt.get("vocal_rms", 0.0) or 0.0))
            prev["vocal_peak"] = max(float(prev.get("vocal_peak", 0.0) or 0.0), float(nxt.get("vocal_peak", 0.0) or 0.0))
            n_merged += 1
        else:
            out.append(copy.deepcopy(nxt))
    if n_merged:
        for idx, c in enumerate(out, start=1):
            c["id"] = idx
            c["turn_id"] = f"TURN_{idx:04d}"
        print(f"  [v22.2 Cut-Echo Dedup] Collapsed {n_merged} duplicate camera-cut subtitle echo(es) ({len(cues)} -> {len(out)} cues).", flush=True)
    return out


def _recover_unsubtitled_funasr_cues(
    cues: List[Dict[str, Any]],
    work_dir: str,
    vocals_16k_path: str,
    total_dur: float,
) -> List[Dict[str, Any]]:
    """
    Runs BEFORE Stage 2a (`wav2vec2` + `CAM++` + `ArcFace`) so every audible Mandarin FunASR
    sentence missed by OCR (e.g., white-on-white subtitles on bright clothing, fast action lines)
    gets full neural gender, voiceprint, and visual face tracking, then is verified (and its
    homophones corrected from the actual screen/audio) by the Phase A Multimodal Video Auditor.
    """
    import soundfile as sf

    funasr_p = os.path.join(work_dir, "funasr_sentence_info.json")
    if not os.path.isfile(funasr_p):
        return cues
    try:
        sents = v216._load_json_bom_safe(funasr_p)
    except Exception:
        return cues
    if not isinstance(sents, list) or not sents:
        return cues

    vocals_arr: Optional[np.ndarray] = None
    if vocals_16k_path and os.path.isfile(vocals_16k_path):
        try:
            vocals_arr, _ = sf.read(vocals_16k_path, dtype="float32")
            if vocals_arr.ndim > 1:
                vocals_arr = vocals_arr.mean(axis=1)
        except Exception:
            vocals_arr = None

    noise_only_pat = re.compile(r"^[啊呀哦嗯哼哈呃唉哎哟噢哇喂嘛呢吧啦，。！？!?\s]+$")
    added: List[Dict[str, Any]] = []
    for s in sents:
        if not isinstance(s, dict):
            continue
        raw_s = float(s.get("start", 0.0) or 0.0)
        raw_e = float(s.get("end", 0.0) or 0.0)
        # FunASR sentence_info in this repo stores seconds, but guard ms just in case
        is_ms = raw_e > max(total_dur + 10.0, 500.0)
        st = raw_s / 1000.0 if is_ms else raw_s
        en = raw_e / 1000.0 if is_ms else raw_e
        dur = en - st
        if dur < 0.30 or dur > 6.5 or st < 0.0 or st >= total_dur - 0.15:
            continue
        en = min(total_dur, en)
        txt = str(s.get("text") or "").strip()
        zh_chars = re.findall(r"[\u4e00-\u9fff]", txt)
        if len(zh_chars) < 2 or noise_only_pat.fullmatch(txt):
            continue
        # Skip if already overlapped by an existing Stage 1 OCR cue
        if any(max(0.0, min(en, float(c["end"])) - max(st, float(c["start"]))) >= 0.15 for c in cues):
            continue
        rms_v, peak_v = _measure_local_vocal_rms(vocals_arr, st, en)
        if vocals_arr is not None and rms_v < 0.040:
            continue
        spk_raw = s.get("spk_id")
        if spk_raw is None:
            spk_raw = s.get("spk", -1)
        fspk = int(spk_raw) if spk_raw is not None else -1
        fsent_id = int(s.get("id", 0) or 0) - 1
        added.append({
            "id": 0,
            "start": round(st, 3),
            "end": round(en, 3),
            "duration": round(en - st, 3),
            "clean_vocal_start": round(st, 3),
            "clean_vocal_end": round(en, 3),
            "sub_start": round(st, 3),
            "sub_end": round(en, 3),
            "chinese": txt,
            "ocr_text": "",
            "funasr_text": txt,
            "funasr_spk": fspk,
            "funasr_sent_idx": fsent_id,
            "avsd_diar_spk": f"FSPK_{fspk}" if fspk >= 0 else "",
            "is_overlap": False,
            "overlap_with": [],
            "ocr_missed": True,
            "is_asr_only_candidate": True,
            "split_from_shared_sub": False,
            "joined_sub_fragments": False,
            "bbox": [300, 1260, 780, 1360],
            "vocal_rms": rms_v,
            "vocal_peak": peak_v,
            "voiced_sec": round(en - st, 3),
        })

    if not added:
        return cues

    combined = list(cues) + added
    combined.sort(key=lambda c: (float(c["start"]), float(c["end"])))
    for idx_i, c in enumerate(combined, start=1):
        c["id"] = idx_i
        c["turn_id"] = f"TURN_{idx_i:04d}"
    print(f"  [v22.2 White-on-White / Unsubtitled Recovery] Injected {len(added)} audible FunASR candidate(s) BEFORE Stage 2a.", flush=True)
    return combined


def _snap_cues_to_vocal_envelope(
    cues: List[Dict[str, Any]],
    vocals_16k_path: str,
    total_dur: float,
) -> List[Dict[str, Any]]:
    """
    10ms Clean-Vocal Speech Envelope Boundary Snapper:
      Tightens leading/trailing dead air inside each cue box against the clean HTDemucs
      16kHz vocal waveform (preserving soft aspirates with 30ms head / 50ms tail cushions)
      so Khmer dubbing locks within ±50ms of actual Mandarin articulation.
    """
    import soundfile as sf

    if not cues or not vocals_16k_path or not os.path.isfile(vocals_16k_path):
        return cues
    try:
        y, sr = sf.read(vocals_16k_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
    except Exception:
        return cues

    hop = max(1, int(sr * 0.010))  # 10ms frames
    n_f = len(y) // hop
    if n_f < 10:
        return cues
    rms_env = np.sqrt(np.mean(y[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
    n_snapped = 0

    for i, c in enumerate(cues):
        s0, e0 = float(c["start"]), float(c["end"])
        prev_e = float(cues[i - 1]["end"]) + 0.02 if i > 0 else 0.0
        next_s = float(cues[i + 1]["start"]) - 0.02 if i + 1 < len(cues) else total_dur

        f0 = max(0, int(max(prev_e, s0 - 0.12) * 100))
        f1 = min(n_f, int(min(next_s, e0 + 0.12) * 100))
        if f1 - f0 < 8:
            continue
        seg = rms_env[f0:f1]
        pk = float(np.max(seg))
        if pk < 0.015:
            continue
        thr = max(0.008, pk * 0.08)
        act = np.where(seg >= thr)[0]
        if len(act) == 0:
            continue
        # Only trim dead air inside the cue (max shift 0.22s inward, 0.10s outward)
        new_s = (f0 + int(act[0])) * 0.010 - 0.030
        new_e = (f0 + int(act[-1]) + 1) * 0.010 + 0.050
        new_s = max(prev_e, max(s0 - 0.10, min(s0 + 0.22, new_s)))
        new_e = min(next_s, min(e0 + 0.10, max(e0 - 0.22, new_e)))
        if new_e - new_s >= 0.22 and (abs(new_s - s0) >= 0.03 or abs(new_e - e0) >= 0.03):
            c["start"] = round(new_s, 3)
            c["end"] = round(new_e, 3)
            c["duration"] = round(new_e - new_s, 3)
            c["clean_vocal_start"] = c["start"]
            c["clean_vocal_end"] = c["end"]
            n_snapped += 1

    if n_snapped:
        print(f"  [v22.2 Vocal-Envelope Snap] Tightened {n_snapped}/{len(cues)} cue boundaries to ±50ms vocal onset/offset.", flush=True)
    return cues


# ==============================================================================
# 3. UPGRADED 5-FRAME MULTI-FACE ACTIVE-SPEAKER TRACKER (ZERO `faces[0]` TRAP)
# ==============================================================================
def _v219_extract_visual_faces(clip_mp4: str, cues: List[Dict[str, Any]], work_dir: str) -> Dict[int, str]:
    """
    Fast DirectML subprocess sampling 5 frames per cue (15%, 32%, 50%, 68%, 85%), tracking ALL
    detected faces (`det_score >= 0.55`) via ArcFace 512-D medoid clustering (`cos >= 0.48`),
    and ranking by lip-aperture dynamics (`ap_span + ap_std`) instead of largest bounding box.
    Populates `_ACTIVE_VIS_RICH` AND returns backward-compatible `{cue_id: "FACE_Mx(mouth_open)"}`!
    """
    global _ACTIVE_VIS_RICH
    out_map: Dict[int, str] = {}
    _ACTIVE_VIS_RICH = {}
    if not clip_mp4 or not os.path.isfile(clip_mp4) or not cues:
        return out_map

    cache_p = os.path.join(work_dir, f"v219_vis_faces_{len(cues)}.json")
    if os.path.isfile(cache_p):
        try:
            raw = v216._load_json_bom_safe(cache_p)
            for k_id, info in raw.items():
                ik = int(k_id)
                if isinstance(info, dict):
                    _ACTIVE_VIS_RICH[ik] = info
                    out_map[ik] = str(info.get("legacy_tag", "off_screen"))
                else:
                    out_map[ik] = str(info)
            return out_map
        except Exception:
            pass

    req_p = os.path.join(work_dir, f"_v219_vis_req_{len(cues)}.json")
    items = [(int(c["id"]), float(c["start"]), float(c["end"])) for c in cues]
    with open(req_p, "w", encoding="utf-8") as rf:
        json.dump({"clip_mp4": clip_mp4, "cache_p": cache_p, "items": items}, rf)

    worker = r"""
import cv2, json, sys, numpy as np
from insightface.app import FaceAnalysis

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
app = FaceAnalysis(name="buffalo_l", providers=["DmlExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(384, 384))
cap = cv2.VideoCapture(cfg["clip_mp4"])

# Medoid ArcFace face registry separated by gender
clusters = {"M": [], "F": []}  # each item: {"embs": [vec], "medoid": vec}

def match_face(emb, g):
    best_i, best_c = -1, -1.0
    for i, cl in enumerate(clusters[g]):
        cs = float(np.dot(emb, cl["medoid"]))
        if cs > best_c:
            best_c, best_i = cs, i
    if best_i >= 0 and best_c >= 0.48:
        cl = clusters[g][best_i]
        if len(cl["embs"]) < 40:
            cl["embs"].append(emb)
            mat = np.stack(cl["embs"])
            sims = mat @ mat.T
            cl["medoid"] = cl["embs"][int(np.argmax(sims.sum(axis=1)))]
        return f"FACE_{g}{best_i + 1}"
    clusters[g].append({"embs": [emb], "medoid": emb})
    return f"FACE_{g}{len(clusters[g])}"

res = {}
for cid, s, e in cfg["items"]:
    dur = max(0.10, e - s)
    ts_list = [s + dur * r for r in (0.15, 0.32, 0.50, 0.68, 0.85)]
    per_face = {}  # fid -> {"aps": [], "areas": [], "g": "M"|"F"}
    for ts in ts_list:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        fh, fw = frm.shape[:2]
        crop = frm[:int(fh * 0.86), :]
        if fw > 640:
            sc = 640.0 / fw
            crop = cv2.resize(crop, (640, int(crop.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        faces = [fc for fc in app.get(crop) if float(getattr(fc, "det_score", 0.0)) >= 0.55]
        for fc in faces:
            emb = np.asarray(fc.embedding, dtype=np.float32)
            nrm = float(np.linalg.norm(emb))
            if nrm <= 1e-6:
                continue
            emb = emb / nrm
            g = "M" if int(getattr(fc, "gender", 0)) == 1 else "F"
            fid = match_face(emb, g)
            ent = per_face.setdefault(fid, {"aps": [], "areas": [], "g": g})
            bw = max(1.0, float(fc.bbox[2] - fc.bbox[0]))
            bh = max(1.0, float(fc.bbox[3] - fc.bbox[1]))
            ent["areas"].append(bw * bh)
            lmk = getattr(fc, "landmark_2d_106", None)
            if lmk is not None and len(lmk) > 67:
                ap = max(0.0, float(lmk[53, 1] - lmk[67, 1])) / bh
                ent["aps"].append(ap)

    if not per_face:
        res[str(cid)] = {"active_face": "", "speaking": False, "visible_faces": [], "legacy_tag": "off_screen"}
        continue

    scored = []
    vis_list = []
    for fid, info in per_face.items():
        aps = info["aps"]
        span = float(max(aps) - min(aps)) if len(aps) >= 2 else 0.0
        std = float(np.std(aps)) if len(aps) >= 2 else 0.0
        mean_ap = float(np.mean(aps)) if aps else 0.0
        dyn = span + 0.8 * std
        is_spk = (span >= 0.015) or (dyn >= 0.022 and mean_ap >= 0.025)
        area_med = float(np.median(info["areas"])) if info["areas"] else 0.0
        scored.append((1 if is_spk else 0, dyn, len(info["areas"]), area_med, fid, is_spk, round(span, 4)))
        vis_list.append(f"{fid}({'speaking' if is_spk else 'silent'})")

    scored.sort(reverse=True)
    top = scored[0]
    best_fid, best_spk, best_span = top[4], top[5], top[6]
    legacy = f"{best_fid}({'mouth_open' if best_spk else 'mouth_closed/reaction'})"
    res[str(cid)] = {
        "active_face": best_fid,
        "speaking": bool(best_spk),
        "lip_span": best_span,
        "visible_faces": vis_list,
        "legacy_tag": legacy,
    }

cap.release()
json.dump(res, open(cfg["cache_p"], "w", encoding="utf-8"), ensure_ascii=False, indent=2)
"""
    try:
        t0 = time.time()
        subprocess.run([sys.executable, "-c", worker, req_p], check=True)
        if os.path.isfile(cache_p):
            raw = v216._load_json_bom_safe(cache_p)
            for k_id, info in raw.items():
                ik = int(k_id)
                _ACTIVE_VIS_RICH[ik] = info
                out_map[ik] = str(info.get("legacy_tag", "off_screen"))
            n_spk = sum(1 for v in _ACTIVE_VIS_RICH.values() if v.get("speaking"))
            n_faces = len({v["active_face"] for v in _ACTIVE_VIS_RICH.values() if v.get("active_face")})
            print(
                f"  [v22.2 5-Frame Multi-Face Vision] Tracked {n_faces} distinct ArcFace identities across "
                f"{len(out_map)}/{len(cues)} cues ({n_spk} active lip-speaking) in {time.time()-t0:.1f}s.",
                flush=True,
            )
    except Exception as e:
        print(f"  [v22.2 5-Frame Multi-Face Vision] Warning (non-fatal): {e}", flush=True)
    finally:
        try:
            os.remove(req_p)
        except Exception:
            pass
    return out_map


def _augment_clip_roster_with_dialogue_names(cast_lock: Dict[str, Any], cues: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extends the clip's active cast roster with recurring scene-local named characters mentioned
    in the clip's dialogue (e.g., '跟周扒皮干架' -> registers '周扒皮') so the Multimodal Video
    Auditor has an explicit canonical label instead of drifting across chunks.
    """
    lock = copy.deepcopy(cast_lock)
    chars: List[Dict[str, Any]] = lock.setdefault("characters", [])
    existing_norms: Set[str] = set()
    seen_cids: Set[str] = set()
    used_voices: Set[str] = set(v216.RESERVED_VOICES.values())
    for ch in chars:
        seen_cids.add(ch["cid"])
        if ch.get("rank") != "EXTRA" and ch.get("voice"):
            used_voices.add(ch["voice"])
        for a in [ch["canonical_name"], ch.get("english_name", ""), ch["cid"]] + list(ch.get("aliases") or []):
            nk = v215._norm_key(a)
            if nk:
                existing_norms.add(nk)

    # Detect explicit named antagonist/boss mentions like '跟<Name>干架' or '<Surname>总/老板/扒皮'
    pat_mentioned = re.compile(r"(?:跟|和|找|找那个|骂|打)([\u4e00-\u9fff]{2,3})(?:干架|吵架|说话|谈|要钱|拼了)")
    for c in cues:
        txt = str(c.get("chinese") or "")
        for m in pat_mentioned.finditer(txt):
            cand = m.group(1)
            if cand[0] not in v216._COMMON_ZH_SURNAMES:
                continue
            nk = v215._norm_key(cand)
            if not nk or nk in existing_norms:
                continue
            cid_new = v215._slug_cid(cand)
            if cid_new in seen_cids:
                continue
            pool = [v for v in ("USER_DRAMA_MALE", "PACK_M5_ACTION", "HERO_MALE", "PACK_M7_ANTIHERO", "PACK_M1_CINEMATIC") if v not in used_voices]
            v_new = pool[0] if pool else "USER_DRAMA_MALE"
            used_voices.add(v_new)
            seen_cids.add(cid_new)
            existing_norms.add(nk)
            py_en = v215._to_pinyin_key(cand).title()
            t_m = float(c.get("start", 0.0) or 0.0)
            chars.append({
                "cid": cid_new,
                "canonical_name": cand,
                "english_name": py_en,
                "rank": "SUPPORTING",
                "gender": "MALE",
                "age_tier": "ADULT",
                "role_note": f"Scene-local named character '{cand}' (mentioned near {t_m:.0f}s in '{txt}'; ONLY use in that scene/character, NOT for ancient guards/butlers in other scenes!)",
                "mentions_in_movie": 2,
                "aliases": [cand, py_en],
                "voice": v_new,
            })
            print(f"  [v22.2 Clip Roster Discovery] Registered scene-local character '{cand}' -> {v_new}", flush=True)
    return lock


def _format_character_roster(
    cast_lock: Optional[Dict[str, Any]],
    mode: str = "source",
) -> str:
    if not cast_lock or not cast_lock.get("characters"):
        return (
            "No pre-locked character roster provided. Use consistent recurring labels "
            "(e.g., `MALE_LEAD`, `FEMALE_LEAD`, `UNKNOWN_MALE_1`, `UNKNOWN_FEMALE_1`)."
        )
    lines: List[str] = []
    if cast_lock.get("movie_summary"):
        lines.append(f"  - Movie Context: {cast_lock['movie_summary']}")
    if mode == "source":
        lines.append(
            "  - IMPORTANT SPEAKER RULES:\n"
            "    1. Use the EXACT `canonical_name` below as `speaker` for any known character (or `UNKNOWN_MALE_1` / `UNKNOWN_FEMALE_1` "
            "for unnamed recurring bystanders — NEVER switch an actor's name across chunks!).\n"
            "    2. STRICTLY OBEY `global_confirmed_anchors` in `Prior Chunk Continuity State`: if a candidate has the same `visual_face_id` "
            "(e.g. `FACE_M2`) or same pure `diar_spk_id` (e.g. `SPEAKER_02`, `SPEAKER_03`) already confirmed for a character in an earlier chunk, "
            "assign that EXACT same character unless visible lip movement proves a different person is speaking!\n"
            "    3. Keep each separately-timed subtitle candidate as its OWN utterance when there is a pause or subtitle cut (>150 ms) so dubbed voices stay lip-synced.\n"
            "    4. Candidates marked `source: ASR_UNSUBTITLED` are audible speech missed by OCR (often faint white-on-white subtitles on bright clothing!). "
            "READ the screen and LISTEN to the audio carefully: KEEP every real spoken line with corrected exact Chinese text in `transcript`, and REJECT ONLY pure SFX/groans/singing."
        )
    else:
        lines.append(
            "  - FINAL MOVIE QC MODE: Check the rendered Khmer dubbed audio against the visual lip movements and "
            "assigned character voices below. Flag any WRONG_SPEAKER, LIP_SYNC_DRIFT, PHANTOM_AUDIO, MISSING_AUDIO, or TIMING_CLIP."
        )
    for ch in cast_lock.get("characters", []):
        if ch.get("rank") == "EXTRA":
            continue
        als = ", ".join(str(a) for a in (ch.get("aliases") or [])[:6])
        lines.append(
            f"  - `{ch['canonical_name']}` ({ch.get('english_name', '')}) | "
            f"rank={ch.get('rank', 'SUPPORTING')} | gender={ch.get('gender', '')} | "
            f"age={ch.get('age_tier', 'ADULT')} | voice={ch.get('voice', '')} | "
            f"aliases=[{als}] | profile: {ch.get('role_note', '')}"
        )
    return "\n".join(lines)


# ==============================================================================
# 4. GOOGLE GENAI INTERACTIONS API MULTIMODAL VIDEO AUDITOR CALLER
# ==============================================================================
def _parse_json_strict(raw_text: str) -> Dict[str, Any]:
    txt = str(raw_text or "").strip()
    if txt.startswith("```json"):
        txt = txt[7:]
    elif txt.startswith("```"):
        txt = txt[3:]
    if txt.endswith("```"):
        txt = txt[:-3]
    txt = txt.strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    i0 = txt.find("{")
    i1 = txt.rfind("}")
    if i0 >= 0 and i1 > i0:
        obj = json.loads(txt[i0 : i1 + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Auditor returned non-JSON object: {txt[:240]}")


def _call_gemini_video_auditor(
    chunk_mp4: str,
    prompt_text: str,
    key_offset: int = 0,
    models_override: Optional[List[str]] = None,
    audit_fps: float = 2.0,
    audit_res: str = "medium",
    thinking_level: str = "low",
    max_attempts: int = 6,
) -> Tuple[Dict[str, Any], str]:
    global _V219_RR_CURSOR
    from google import genai
    import khmer_dub_pro_cli as k

    api_keys = k.load_api_keys()
    if not api_keys:
        raise RuntimeError("[v22.2 Auditor] No Gemini API keys available in gemini_keys.json!")

    models = list(models_override or V219_CFG["audit_models"])
    file_size = os.path.getsize(chunk_mp4)
    use_inline_first = file_size < 18 * 1024 * 1024
    b64_video: Optional[str] = None
    if use_inline_first:
        with open(chunk_mp4, "rb") as vf:
            b64_video = base64.b64encode(vf.read()).decode("ascii")

    last_err = ""
    deadline=time.monotonic()+480
    for attempt in range(max_attempts):
        with _V219_API_LOCK:
            now = time.time()
            n_k = len(api_keys)
            start_i = (_V219_RR_CURSOR + key_offset + attempt) % n_k
            _V219_RR_CURSOR = (_V219_RR_CURSOR + 1) % n_k
            ordered_keys = [api_keys[(start_i + j) % n_k] for j in range(n_k)]
            ready_pairs = [
                (m, key)
                for m in models
                for key in ordered_keys
                if _V219_API_COOLDOWN.get((m, key), 0.0) <= now
            ]
            soonest_wait = min(
                (_V219_API_COOLDOWN.get((m, key), 0.0) - now for m in models for key in ordered_keys),
                default=0.0,
            )

        if not ready_pairs and soonest_wait > 0:
            sleep_s = min(18.0, soonest_wait + 0.5)
            print(f"  [v22.2 Auditor Cooldown] Sleeping {sleep_s:.1f}s ({last_err})...", flush=True)
            time.sleep(sleep_s)
            ready_pairs = [(m, key) for m in models for key in ordered_keys]

        pairs_to_try = ready_pairs or [(m, key) for m in models for key in ordered_keys]
        model_fails: Dict[str, int] = {}

        for m, api_key in pairs_to_try:
            if time.monotonic() >= deadline:
                raise TimeoutError("Audit blocked at chunk deadline. Retry from checkpoint.")
            if model_fails.get(m, 0) >= 1:
                continue
            uploaded_file = None
            try:
                from google.genai import types as gtypes
                client = genai.Client(
                    api_key=api_key,
                    http_options=gtypes.HttpOptions(
                        timeout=65_000,
                        retry_options=gtypes.HttpRetryOptions(attempts=1),
                    ),
                )
                if b64_video is not None and attempt < max_attempts - 1:
                    video_part: Dict[str, Any] = {
                        "type": "video",
                        "data": b64_video,
                        "mime_type": "video/mp4",
                        "processing": {"type": "static", "fps": float(audit_fps)},
                        "resolution": str(audit_res),
                    }
                else:
                    uploaded_file = client.files.upload(file=chunk_mp4)
                    t_wait = time.time()
                    while str(getattr(uploaded_file.state, "name", uploaded_file.state)) != "ACTIVE":
                        if time.time() - t_wait > 60.0:
                            raise TimeoutError(f"File API processing timed out for {uploaded_file.name}")
                        time.sleep(1.5)
                        uploaded_file = client.files.get(name=uploaded_file.name)
                    video_part = {
                        "type": "video",
                        "uri": uploaded_file.uri,
                        "mime_type": "video/mp4",
                        "processing": {"type": "static", "fps": float(audit_fps)},
                        "resolution": str(audit_res),
                    }

                gen_cfg: Dict[str, Any] = {"temperature": 0.1}
                if thinking_level:
                    gen_cfg["thinking_level"] = str(thinking_level)

                inter = client.interactions.create(
                    model=m,
                    store=False,
                    generation_config=gen_cfg,
                    input=[video_part, {"type": "text", "text": prompt_text}],
                    response_format={"type": "text", "mime_type": "application/json"},
                    timeout=75.0,
                )
                parsed = _parse_json_strict(inter.output_text or "")
                return parsed, m
            except Exception as exc:
                err_s = str(exc)
                last_err = f"{m}: {type(exc).__name__}: {err_s[:180]}"
                is_503 = ("503" in err_s) or ("UNAVAILABLE" in err_s)
                is_404 = ("404" in err_s) or ("NOT_FOUND" in err_s)
                model_fails[m] = 99 if (is_503 or is_404) else (model_fails.get(m, 0) + 1)
                cd = 45.0 if is_503 else (25.0 if ("429" in err_s or "RESOURCE_EXHAUSTED" in err_s) else (180.0 if is_404 else 15.0))
                with _V219_API_LOCK:
                    if is_503 or is_404:
                        for _ka in api_keys:
                            _V219_API_COOLDOWN[(m, _ka)] = time.time() + cd
                    else:
                        _V219_API_COOLDOWN[(m, api_key)] = time.time() + cd
                continue
            finally:
                if uploaded_file is not None:
                    try:
                        client.files.delete(name=uploaded_file.name)
                    except Exception:
                        pass

        time.sleep(min(12.0, 2.5 * (attempt + 1)))

    raise RuntimeError(f"[v22.2 Auditor] All Gemini video audit attempts failed: {last_err}")


# ==============================================================================
# 5. CORE CHUNK AUDIT LOOP WITH CUMULATIVE CROSS-CHUNK VISUAL/VOICE REGISTRY
# ==============================================================================
def _build_chunk_candidates_payload(
    all_candidates: List[Dict[str, Any]],
    chunk: Dict[str, Any],
    mode: str = "source",
) -> List[Dict[str, Any]]:
    g0 = float(chunk["global_clip_start"])
    g1 = float(chunk["global_clip_end"])
    c_dur = float(chunk["clip_duration"])
    out: List[Dict[str, Any]] = []
    for cand in all_candidates:
        s_g = float(cand["start"])
        e_g = float(cand["end"])
        if e_g <= g0 + 0.02 or s_g >= g1 - 0.02:
            continue
        ls = max(0.0, min(c_dur, s_g - g0))
        le = max(ls + 0.02, min(c_dur, e_g - g0))
        row: Dict[str, Any] = {
            "candidate_id": cand["candidate_id"],
            "clip_start_time": _fmt_mmss(ls),
            "clip_end_time": _fmt_mmss(le),
            "speaker_draft": cand.get("speaker_draft", "SPEAKER_00"),
            "transcript": cand.get("transcript", ""),
        }
        if mode == "source":
            row["source"] = "ASR_UNSUBTITLED" if cand.get("is_asr_only") else "HARDSUB"
            if cand.get("asr_text") and cand["asr_text"] != cand.get("transcript"):
                row["asr_text"] = cand["asr_text"]
            row["acoustic_gender_hint"] = cand.get("acoustic_gender_hint", "")
            if cand.get("funasr_spk", -1) >= 0:
                row["diar_spk_id"] = f"SPEAKER_{int(cand['funasr_spk']):02d}"
            if cand.get("active_face"):
                row["visual_face_id"] = cand["active_face"]
                row["visual_lip_speaking"] = bool(cand.get("face_speaking", False))
            if cand.get("visible_faces"):
                row["visible_faces"] = cand["visible_faces"]
        else:
            row["assigned_voice_id"] = cand.get("voice_id", "")
            row["source_chinese"] = cand.get("source_chinese", "")
            row["applied_speed"] = cand.get("applied_speed", 1.0)
            row["truncated_ms"] = cand.get("truncated_ms", 0)
        out.append(row)
    return out


def _enforce_and_normalize_chunk_output(
    raw_out: Dict[str, Any],
    chunk: Dict[str, Any],
    total_dur: float,
    seen_candidate_ids: Set[str],
    prior_carryover_end_global: float,
) -> Dict[str, Any]:
    g0 = float(chunk["global_clip_start"])
    c_dur = float(chunk["clip_duration"])
    lc_s = float(chunk["local_core_start"])
    lc_e = float(chunk["local_core_end"])
    cid_str = chunk["chunk_id"]

    clean_utts: List[Dict[str, Any]] = []
    dropped_boundary = 0
    raw_utts = raw_out.get("audited_utterances") or []
    if not isinstance(raw_utts, list):
        raw_utts = []

    valid_actions = {"CONFIRM", "ADJUST_TIMING", "REASSIGN_SPEAKER", "SPLIT", "INSERT_MISSED"}
    valid_modes = {"ON_SCREEN", "OFF_SCREEN", "VOICEOVER", "OVERLAP"}
    valid_defects = {"NONE", "WRONG_SPEAKER", "LIP_SYNC_DRIFT", "PHANTOM_AUDIO", "MISSING_AUDIO", "TIMING_CLIP"}

    for idx_u, u in enumerate(raw_utts, start=1):
        if not isinstance(u, dict):
            continue
        ls = _parse_mmss(u.get("clip_start_time"))
        le = _parse_mmss(u.get("clip_end_time"))
        if ls is None or le is None:
            dropped_boundary += 1
            continue
        if ls < lc_s - 0.04 or ls >= lc_e - 1e-4:
            dropped_boundary += 1
            continue
        ls = max(lc_s, min(c_dur - 0.02, ls))
        le = max(ls + 0.02, min(c_dur, le))
        if le <= ls + 0.01:
            dropped_boundary += 1
            continue

        gs = round(g0 + ls, 3)
        ge = round(min(total_dur, g0 + le), 3)

        matched = u.get("matched_candidate_ids") or []
        if isinstance(matched, str):
            matched = [matched]
        matched = [str(x).strip() for x in matched if str(x).strip()]

        if matched and all(m_id in seen_candidate_ids for m_id in matched):
            dropped_boundary += 1
            continue
        if prior_carryover_end_global > 0.0 and gs < prior_carryover_end_global - 0.08 and not matched:
            dropped_boundary += 1
            continue

        action = str(u.get("audit_action") or "CONFIRM").upper().strip()
        if action not in valid_actions:
            action = "CONFIRM"
        d_mode = str(u.get("delivery_mode") or "ON_SCREEN").upper().strip()
        if d_mode not in valid_modes:
            d_mode = "ON_SCREEN"
        defect = str(u.get("movie_defect_type") or "NONE").upper().strip()
        if defect not in valid_defects:
            defect = "NONE"

        try:
            conf = float(u.get("confidence", 0.96))
        except Exception:
            conf = 0.95
        conf = max(0.0, min(1.0, round(conf, 3)))

        speaker = str(u.get("speaker") or "AMBIGUOUS").strip()
        qc_status = str(u.get("qc_status") or "OK").upper().strip()
        if qc_status not in ("OK", "MOVIE_DEFECT", "NEEDS_HUMAN_REVIEW"):
            qc_status = "MOVIE_DEFECT" if defect != "NONE" else "OK"

        if conf < 0.95 and speaker.upper() != "AMBIGUOUS":
            if qc_status == "OK":
                qc_status = "NEEDS_HUMAN_REVIEW"
        if speaker.upper() == "AMBIGUOUS":
            qc_status = "NEEDS_HUMAN_REVIEW"
        if defect != "NONE" and qc_status == "OK":
            qc_status = "MOVIE_DEFECT"

        clean_utts.append({
            "utterance_id": str(u.get("utterance_id") or f"{cid_str}_{idx_u:03d}"),
            "matched_candidate_ids": matched,
            "audit_action": action,
            "clip_start_time": _fmt_mmss(ls),
            "clip_end_time": _fmt_mmss(le),
            "global_start_sec": gs,
            "global_end_sec": ge,
            "global_start_time": _fmt_mmss(gs),
            "global_end_time": _fmt_mmss(ge),
            "continues_in_next_chunk": bool(u.get("continues_in_next_chunk", False)),
            "speaker": speaker,
            "delivery_mode": d_mode,
            "transcript": str(u.get("transcript") or "").strip(),
            "evidence": str(u.get("evidence") or "").strip(),
            "qc_status": qc_status,
            "movie_defect_type": defect,
            "confidence": conf,
            "notes": str(u.get("notes") or "").strip(),
        })

    clean_utts.sort(key=lambda x: (x["global_start_sec"], x["global_end_sec"]))

    clean_rej: List[Dict[str, Any]] = []
    raw_rej = raw_out.get("rejected_candidates") or []
    if isinstance(raw_rej, list):
        for r in raw_rej:
            if not isinstance(r, dict) or not r.get("candidate_id"):
                continue
            reason_s = str(r.get("reason") or "").strip()
            reason_lo = reason_s.lower()
            if any(tok in reason_lo for tok in ("lookbehind", "lookahead", "outside core", "outside the core", "previous chunk", "next chunk")):
                continue
            ls = _parse_mmss(r.get("clip_start_time"))
            le = _parse_mmss(r.get("clip_end_time"))
            if ls is not None and (ls < lc_s - 0.05 or ls >= lc_e - 1e-4):
                continue
            clean_rej.append({
                "candidate_id": str(r["candidate_id"]).strip(),
                "clip_start_time": _fmt_mmss(ls) if ls is not None else str(r.get("clip_start_time", "")),
                "clip_end_time": _fmt_mmss(le) if le is not None else str(r.get("clip_end_time", "")),
                "global_start_sec": round(g0 + ls, 3) if ls is not None else None,
                "global_end_sec": round(min(total_dur, g0 + le), 3) if le is not None else None,
                "reason": reason_s,
            })

    counts = {
        "confirmed": sum(1 for u in clean_utts if u["audit_action"] == "CONFIRM"),
        "adjusted_or_reassigned": sum(1 for u in clean_utts if u["audit_action"] in ("ADJUST_TIMING", "REASSIGN_SPEAKER")),
        "split": sum(1 for u in clean_utts if u["audit_action"] == "SPLIT"),
        "inserted_missed": sum(1 for u in clean_utts if u["audit_action"] == "INSERT_MISSED"),
        "rejected_hallucinations": len(clean_rej),
        "movie_qc_issues": sum(1 for u in clean_utts if u["movie_defect_type"] != "NONE" or u["qc_status"] == "MOVIE_DEFECT"),
        "needs_human_review": sum(1 for u in clean_utts if u["qc_status"] == "NEEDS_HUMAN_REVIEW"),
    }
    verdict = "FAIL" if counts["movie_qc_issues"] > 0 else ("NEEDS_HUMAN_REVIEW" if counts["needs_human_review"] > 0 else "PASS")

    continuity = raw_out.get("next_chunk_continuity")
    if not isinstance(continuity, dict):
        continuity = {"scene_setting": "", "active_speakers": [], "boundary_state_at_core_end": ""}

    return {
        "chunk_meta": chunk,
        "boundary_excluded_count": dropped_boundary,
        "chunk_summary": {"chunk_id": cid_str, "verdict": verdict, "counts": counts},
        "audited_utterances": clean_utts,
        "rejected_candidates": clean_rej,
        "next_chunk_continuity": continuity,
    }


def _update_global_anchors_from_chunk(
    norm_chunk: Dict[str, Any],
    cand_meta_by_id: Dict[str, Dict[str, Any]],
    face_votes: Dict[str, Counter],
    spk_votes: Dict[str, Counter],
) -> Dict[str, Any]:
    """Accumulates confirmed (FACE_ID -> Speaker) and (SPEAKER_XX -> Speaker) bindings across ALL chunks."""
    for u in norm_chunk.get("audited_utterances") or []:
        spk = str(u.get("speaker") or "").strip()
        if not spk or spk.upper() == "AMBIGUOUS" or float(u.get("confidence", 0.0) or 0.0) < 0.88:
            continue
        for mid in (u.get("matched_candidate_ids") or []):
            cm = cand_meta_by_id.get(mid)
            if not cm:
                continue
            fid = cm.get("active_face", "")
            if fid and cm.get("face_speaking"):
                face_votes[fid][spk] += 1
            fspk = int(cm.get("funasr_spk", -1))
            if fspk >= 1:  # fspk=0 can be mixed; fspk>=1 is spectral-clustered
                spk_votes[f"SPEAKER_{fspk:02d}"][spk] += 1

    anchors: Dict[str, Any] = {"by_visual_face_id": {}, "by_diar_spk_id": {}}
    for fid, cnt in sorted(face_votes.items()):
        top_spk, top_n = cnt.most_common(1)[0]
        tot = sum(cnt.values())
        if top_n / max(1, tot) >= 0.65:
            anchors["by_visual_face_id"][fid] = f"{top_spk} (confirmed {top_n}/{tot}x)"
    for dspk, cnt in sorted(spk_votes.items()):
        top_spk, top_n = cnt.most_common(1)[0]
        tot = sum(cnt.values())
        if top_n >= 2 and (top_n / max(1, tot) >= 0.75):
            anchors["by_diar_spk_id"][dspk] = f"{top_spk} (confirmed {top_n}/{tot}x)"
    return anchors


def run_multimodal_chunk_auditor(
    video_mp4: str,
    candidates: List[Dict[str, Any]],
    cast_lock: Optional[Dict[str, Any]],
    work_dir: str,
    total_dur: float,
    mode: str = "source",
) -> Dict[str, Any]:
    t0 = time.time()
    chunks = _build_time_bounded_chunks(
        total_dur=total_dur,
        core_sec=float(V219_CFG["chunk_sec"]),
        pad_sec=float(V219_CFG["chunk_pad"]),
    )
    audit_dir = os.path.join(work_dir, f"v219_audit_{mode}")
    media_dir = os.path.join(audit_dir, "_chunk_mp4s")
    os.makedirs(media_dir, exist_ok=True)

    roster_text = _format_character_roster(cast_lock, mode=mode)
    cand_meta_by_id = {c["candidate_id"]: c for c in candidates}
    face_votes: Dict[str, Counter] = defaultdict(Counter)
    spk_votes: Dict[str, Counter] = defaultdict(Counter)

    prior_continuity: Dict[str, Any] = {
        "scene_setting": "Opening chunk of video clip.",
        "active_speakers": [],
        "boundary_state_at_core_end": "None (start of clip).",
        "global_confirmed_anchors": {"by_visual_face_id": {}, "by_diar_spk_id": {}},
    }

    seen_candidate_ids: Set[str] = set()
    prior_carryover_end_global = 0.0
    chunk_results: List[Dict[str, Any]] = []
    all_utterances: List[Dict[str, Any]] = []
    all_rejected: List[Dict[str, Any]] = []
    failed_chunks: List[str] = []

    tag = "Stage 2b-V22.2 Source Dialogue Auditor" if mode == "source" else "Stage 6-V22.2 Final Movie QC Auditor"
    print(
        f"\n[{tag}] Auditing {len(chunks)} overlapping chunk(s) "
        f"(core={V219_CFG['chunk_sec']:.0f}s, pad={V219_CFG['chunk_pad']:.1f}s, "
        f"fps={V219_CFG['audit_fps']}, res={V219_CFG['audit_res']}, model={V219_CFG['audit_models'][0]}, candidates={len(candidates)})...",
        flush=True,
    )

    # Prepare media concurrently, keep the original chain of speaker and context evidence.
    from concurrent.futures import ThreadPoolExecutor
    with_pool=ThreadPoolExecutor(max_workers=2)
    def prepare(ch):
        _extract_chunk_mp4(src_mp4=video_mp4, clip_start=ch['global_clip_start'],
            clip_dur=ch['clip_duration'],out_mp4=os.path.join(media_dir,ch['chunk_id']+'.mp4'),
            width=int(V219_CFG['video_width']))
    media_jobs={c['chunk_id']:with_pool.submit(prepare,c) for c in chunks
                if not glob.glob(os.path.join(audit_dir,c['chunk_id']+'_*.json'))}
    with_pool.shutdown(wait=False)
    for ch in chunks:
        cid_str = ch["chunk_id"]
        ch_cands = _build_chunk_candidates_payload(candidates, ch, mode=mode)
        cands_sig = hashlib.md5(
            json.dumps(
                [(x["candidate_id"], x["clip_start_time"], x["clip_end_time"], x["transcript"]) for x in ch_cands],
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:8]
        cache_json = os.path.join(audit_dir, f"{cid_str}_{cands_sig}.json")

        if os.path.isfile(cache_json):
            try:
                norm = v216._load_json_bom_safe(cache_json)
                if isinstance(norm, dict) and "audited_utterances" in norm:
                    chunk_results.append(norm)
                    for u in norm["audited_utterances"]:
                        seen_candidate_ids.update(u.get("matched_candidate_ids") or [])
                        all_utterances.append(u)
                    all_rejected.extend(norm.get("rejected_candidates") or [])
                    anchors = _update_global_anchors_from_chunk(norm, cand_meta_by_id, face_votes, spk_votes)
                    prior_continuity = dict(norm.get("next_chunk_continuity") or prior_continuity)
                    prior_continuity["global_confirmed_anchors"] = anchors
                    prior_carryover_end_global = max(
                        (float(u["global_end_sec"]) for u in norm["audited_utterances"] if float(u["global_end_sec"]) > float(ch["global_core_end"])),
                        default=0.0,
                    )
                    c_cnt = norm["chunk_summary"]["counts"]
                    print(
                        f"  [{cid_str}] Cached ({norm['chunk_summary']['verdict']}) | "
                        f"utts={len(norm['audited_utterances'])}, confirm={c_cnt['confirmed']}, "
                        f"adj/re={c_cnt['adjusted_or_reassigned']}, split={c_cnt['split']}, "
                        f"ins={c_cnt['inserted_missed']}, rej={c_cnt['rejected_hallucinations']}, "
                        f"qc_defects={c_cnt['movie_qc_issues']}",
                        flush=True,
                    )
                    continue
            except Exception:
                pass

        ch_mp4 = os.path.join(media_dir, f"{cid_str}.mp4")
        t_ch = time.time()
        if cid_str in media_jobs: media_jobs[cid_str].result()
        else: prepare(ch)
        prompt_text = (
            V219_AUDITOR_PROMPT_TEMPLATE
            .replace("{{chunk_id}}", cid_str)
            .replace("{{clip_duration}}", _fmt_mmss(ch["clip_duration"]))
            .replace("{{core_start}}", _fmt_mmss(ch["local_core_start"]))
            .replace("{{core_end}}", _fmt_mmss(ch["local_core_end"]))
            .replace("{{character_roster_visual_and_voice_profiles}}", roster_text)
            .replace("{{prior_chunk_continuity_json}}", json.dumps(prior_continuity, ensure_ascii=False, indent=2))
            .replace("{{whisperx_pyannote_candidates_json}}", json.dumps(ch_cands, ensure_ascii=False, indent=2))
        )

        try:
            raw_out, used_model = _call_gemini_video_auditor(
                chunk_mp4=ch_mp4,
                prompt_text=prompt_text,
                key_offset=ch["chunk_index"] - 1,
                audit_fps=float(V219_CFG["audit_fps"]),
                audit_res=str(V219_CFG["audit_res"]),
                thinking_level=str(V219_CFG["thinking_level"]),
            )
            norm = _enforce_and_normalize_chunk_output(
                raw_out=raw_out,
                chunk=ch,
                total_dur=total_dur,
                seen_candidate_ids=seen_candidate_ids,
                prior_carryover_end_global=prior_carryover_end_global,
            )
            norm["model_used"] = used_model
            norm["elapsed_sec"] = round(time.time() - t_ch, 2)
            with open(cache_json, "w", encoding="utf-8") as cf:
                json.dump(norm, cf, ensure_ascii=False, indent=2)

            chunk_results.append(norm)
            for u in norm["audited_utterances"]:
                seen_candidate_ids.update(u.get("matched_candidate_ids") or [])
                all_utterances.append(u)
            all_rejected.extend(norm.get("rejected_candidates") or [])
            anchors = _update_global_anchors_from_chunk(norm, cand_meta_by_id, face_votes, spk_votes)
            prior_continuity = dict(norm.get("next_chunk_continuity") or prior_continuity)
            prior_continuity["global_confirmed_anchors"] = anchors
            prior_carryover_end_global = max(
                (float(u["global_end_sec"]) for u in norm["audited_utterances"] if float(u["global_end_sec"]) > float(ch["global_core_end"])),
                default=0.0,
            )
            c_cnt = norm["chunk_summary"]["counts"]
            print(
                f"  [{cid_str}] {used_model} ({norm['elapsed_sec']:.1f}s) -> {norm['chunk_summary']['verdict']} | "
                f"utts={len(norm['audited_utterances'])}, confirm={c_cnt['confirmed']}, "
                f"adj/re={c_cnt['adjusted_or_reassigned']}, split={c_cnt['split']}, "
                f"ins={c_cnt['inserted_missed']}, rej={c_cnt['rejected_hallucinations']}, "
                f"qc_defects={c_cnt['movie_qc_issues']}, review={c_cnt['needs_human_review']}",
                flush=True,
            )
        except Exception as e:
            if isinstance(e,TimeoutError): raise
            failed_chunks.append(cid_str)
            print(f"  [{cid_str}] WARNING: Multimodal video audit failed ({e}); keeping fallback draft for this chunk.", flush=True)
        finally:
            try:
                if os.path.isfile(ch_mp4):
                    os.remove(ch_mp4)
            except Exception:
                pass

    try:
        if os.path.isdir(media_dir) and not os.listdir(media_dir):
            os.rmdir(media_dir)
    except Exception:
        pass

    agg_counts = {
        "chunks_total": len(chunks),
        "chunks_audited": len(chunk_results),
        "chunks_failed": len(failed_chunks),
        "audited_utterances": len(all_utterances),
        "confirmed": sum(c["chunk_summary"]["counts"]["confirmed"] for c in chunk_results),
        "adjusted_or_reassigned": sum(c["chunk_summary"]["counts"]["adjusted_or_reassigned"] for c in chunk_results),
        "split": sum(c["chunk_summary"]["counts"]["split"] for c in chunk_results),
        "inserted_missed": sum(c["chunk_summary"]["counts"]["inserted_missed"] for c in chunk_results),
        "rejected_hallucinations": len(all_rejected),
        "movie_qc_issues": sum(c["chunk_summary"]["counts"]["movie_qc_issues"] for c in chunk_results),
        "needs_human_review": sum(c["chunk_summary"]["counts"]["needs_human_review"] for c in chunk_results),
    }
    defects_by_type = dict(
        Counter(
            u["movie_defect_type"]
            for u in all_utterances
            if u.get("movie_defect_type") and u["movie_defect_type"] != "NONE"
        )
    )
    overall_verdict = (
        "FAIL"
        if agg_counts["movie_qc_issues"] > 0
        else ("NEEDS_HUMAN_REVIEW" if (agg_counts["needs_human_review"] > 0 or failed_chunks) else "PASS")
    )

    merged_report = {
        "version": "v22-MULTIMODAL-AUDITOR",
        "mode": mode,
        "video_path": video_mp4,
        "duration_sec": round(total_dur, 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall_verdict": overall_verdict,
        "summary_counts": agg_counts,
        "defects_by_type": defects_by_type,
        "failed_chunks": failed_chunks,
        "global_confirmed_anchors": prior_continuity.get("global_confirmed_anchors", {}),
        "flagged_qc_defects": [
            u for u in all_utterances if u.get("movie_defect_type", "NONE") != "NONE" or u.get("qc_status") == "MOVIE_DEFECT"
        ],
        "human_review_items": [
            u for u in all_utterances if u.get("qc_status") == "NEEDS_HUMAN_REVIEW"
        ],
        "audited_utterances": all_utterances,
        "rejected_candidates": all_rejected,
        "chunks": chunk_results,
    }
    merged_path = os.path.join(work_dir, f"v219_{mode}_audit.json")
    with open(merged_path, "w", encoding="utf-8") as mf:
        json.dump(merged_report, mf, ensure_ascii=False, indent=2)

    print(
        f"[{tag} DONE] Verdict={overall_verdict} in {merged_report['elapsed_sec']:.1f}s | "
        f"utts={agg_counts['audited_utterances']}, confirm={agg_counts['confirmed']}, "
        f"adj/re={agg_counts['adjusted_or_reassigned']}, split={agg_counts['split']}, "
        f"ins={agg_counts['inserted_missed']}, rej={agg_counts['rejected_hallucinations']}, "
        f"qc_defects={agg_counts['movie_qc_issues']}, review={agg_counts['needs_human_review']} -> {merged_path}",
        flush=True,
    )
    return merged_report


# ==============================================================================
# 6. PHASE A RECONCILIATION + PRECISION STAGE 2C (99% WHO & WHEN ENGINE)
# ==============================================================================
def _resolve_audited_speaker_to_label(
    speaker_label: str,
    base_cue: Optional[Dict[str, Any]],
    cast_lock: Dict[str, Any],
    by_cid: Dict[str, Dict[str, Any]],
    by_norm: Dict[str, Dict[str, Any]],
    by_pinyin: Dict[str, Dict[str, Any]],
) -> Tuple[str, str, bool]:
    """
    Maps an audited speaker string to `(canonical_or_recurring_label, gender_hint, is_ambiguous)`
    while PRESERVING distinct unnamed recurring IDs (`UNKNOWN_MALE_1`, `UNKNOWN_FEMALE_1`) so
    the Global Whole-Clip Consolidator can unify them cleanly instead of collapsing them early!
    """
    sp = str(speaker_label or "").strip()
    sp_up = sp.upper()

    if base_cue is not None:
        pm = float(base_cue.get("p_male_raw", 0.5) or 0.5)
        fallback_g = str(base_cue.get("locked_gender") or ("MALE" if pm >= 0.5 else "FEMALE")).upper()
        if fallback_g not in ("MALE", "FEMALE"):
            fallback_g = "MALE" if pm >= 0.5 else "FEMALE"
    else:
        fallback_g = "MALE"

    if not sp or sp_up == "AMBIGUOUS":
        return "AMBIGUOUS", fallback_g, True

    # Preserve distinct recurring unknown labels (`UNKNOWN_MALE_1`, `UNKNOWN_GUARD_1`, etc.)
    if sp_up.startswith("UNKNOWN_"):
        g_u = "FEMALE" if any(t in sp_up for t in ("FEMALE", "WOMAN", "GIRL", "LADY", "MAID")) else "MALE"
        return sp_up, g_u, False

    ent = (
        by_cid.get(sp)
        or by_norm.get(v215._norm_key(sp))
        or by_pinyin.get(v215._to_pinyin_key(sp))
    )
    if ent is not None:
        return ent["canonical_name"], ent["gender"], False

    sp_nk = v215._norm_key(sp)
    for ch in cast_lock.get("characters", []):
        if ch.get("rank") == "EXTRA":
            continue
        for alias in [ch["canonical_name"], ch.get("english_name", "")] + list(ch.get("aliases") or []):
            ank = v215._norm_key(alias)
            if ank and len(ank) >= 2 and (ank in sp_nk or (len(sp_nk) >= 2 and sp_nk in ank)):
                return ch["canonical_name"], ch["gender"], False

    if any(tok in sp_up for tok in ("FEMALE", "WOMAN", "GIRL", "LADY", "MAID", "MOTHER", "AUNT", "SISTER", "WIFE")):
        return sp, "FEMALE", False
    if any(tok in sp_up for tok in ("MALE", "MAN", "BOY", "GUARD", "BUTLER", "FATHER", "UNCLE", "GRANDPA", "GENERAL", "SOLDIER", "BOSS")):
        return sp, "MALE", False

    return sp, fallback_g, False


def _apply_source_audit_to_cues(
    orig_cues: List[Dict[str, Any]],
    audit_report: Dict[str, Any],
    cast_lock: Dict[str, Any],
    total_dur: float,
    vocals_16k_path: str = "",
) -> List[Dict[str, Any]]:
    """
    Reconciles Phase A Multimodal Video Audit onto the cue timeline:
      - Expands multi-candidate matches back onto EVERY individual timed cue (zero dead-air gaps!)
      - Accepts verified `ASR_UNSUBTITLED` candidates (updating their Chinese transcript from screen/audio!)
      - Rejects unverified `ASR_UNSUBTITLED` SFX/music hallucinations cleanly
      - Protects verified hardsub OCR cues from accidental omission
    """
    import soundfile as sf

    by_cid, by_norm, by_pinyin = v215._build_alias_lookup(cast_lock)
    cand_by_id: Dict[str, Dict[str, Any]] = {f"cand_{int(c['id']):03d}": c for c in orig_cues}

    failed_chunk_ids = set(audit_report.get("failed_chunks") or [])
    audited_chunks = audit_report.get("chunks") or []
    audited_spans = [
        (float(ch["chunk_meta"]["global_core_start"]), float(ch["chunk_meta"]["global_core_end"]))
        for ch in audited_chunks
        if ch["chunk_meta"]["chunk_id"] not in failed_chunk_ids
    ]

    def _in_audited_span(t_start: float) -> bool:
        return any(s0 - 0.05 <= t_start < s1 + 0.05 for s0, s1 in audited_spans)

    vocals_arr: Optional[np.ndarray] = None
    if vocals_16k_path and os.path.isfile(vocals_16k_path):
        try:
            vocals_arr, _ = sf.read(vocals_16k_path, dtype="float32")
            if vocals_arr.ndim > 1:
                vocals_arr = vocals_arr.mean(axis=1)
        except Exception:
            vocals_arr = None

    rejected_ids: Set[str] = set()
    for r in (audit_report.get("rejected_candidates") or []):
        if not isinstance(r, dict) or not r.get("candidate_id"):
            continue
        r_lo = str(r.get("reason") or "").lower()
        if any(tok in r_lo for tok in ("lookbehind", "lookahead", "outside core", "outside the core", "previous chunk", "next chunk")):
            continue
        rejected_ids.add(str(r["candidate_id"]).strip())

    utts = audit_report.get("audited_utterances") or []
    cand_claim_counts: Counter = Counter()
    for u in utts:
        for m in (u.get("matched_candidate_ids") or []):
            if m in cand_by_id:
                cand_claim_counts[m] += 1

    reconciled: List[Dict[str, Any]] = []
    seen_emitted_cands: Set[str] = set()
    n_confirm = n_adjust = n_reassign = n_split = n_insert = n_reject = n_preserved = n_expanded = n_asr_kept = 0

    for u in utts:
        action = u.get("audit_action", "CONFIRM")
        matched = [m for m in (u.get("matched_candidate_ids") or []) if m in cand_by_id]
        base = cand_by_id[matched[0]] if matched else None

        gs = float(u["global_start_sec"])
        ge = float(u["global_end_sec"])
        if ge <= gs + 0.08:
            continue

        tr_txt = str(u.get("transcript") or "").strip()
        has_zh_tr = bool(re.search(r"[\u4e00-\u9fff]", tr_txt))

        # CASE 1: Multi-candidate match -> preserve EVERY individual timed cue (zero dead air!)
        # Exception: if ALL matched candidates are unsubtitled ASR-only fragments (e.g., garbled FunASR split)
        # and the auditor produced one clean screen-read Chinese line, emit ONE clean cue with the corrected Chinese text!
        if len(matched) > 1:
            m_cues = sorted((cand_by_id[m] for m in matched), key=lambda x: float(x["start"]))
            if all(bool(mc.get("is_asr_only_candidate")) for mc in m_cues) and has_zh_tr:
                for mc in m_cues:
                    seen_emitted_cands.add(f"cand_{int(mc['id']):03d}")
                c_item = copy.deepcopy(m_cues[0])
                c_item["start"] = round(min(float(m_cues[0]["start"]), gs), 3)
                c_item["end"] = round(min(total_dur, max(float(m_cues[-1]["end"]), ge)), 3)
                c_item["duration"] = round(max(0.15, c_item["end"] - c_item["start"]), 3)
                c_item["clean_vocal_start"] = c_item["start"]
                c_item["clean_vocal_end"] = c_item["end"]
                c_item["chinese"] = tr_txt
                char_nm, llm_g, is_ambig = _resolve_audited_speaker_to_label(
                    u.get("speaker", ""), m_cues[0], cast_lock, by_cid, by_norm, by_pinyin
                )
                c_item["character_name"] = char_nm
                c_item["llm_gender"] = llm_g
                c_item["locked_gender"] = llm_g
                c_item["v219_utterance_id"] = u.get("utterance_id", "")
                c_item["v219_audit_action"] = action
                c_item["v219_delivery_mode"] = u.get("delivery_mode", "ON_SCREEN")
                c_item["v219_evidence"] = u.get("evidence", "")
                c_item["v219_confidence"] = u.get("confidence", 0.95)
                c_item["v219_qc_status"] = u.get("qc_status", "OK")
                c_item["v219_movie_defect"] = u.get("movie_defect_type", "NONE")
                c_item["v219_needs_human_review"] = bool(is_ambig or u.get("qc_status") == "NEEDS_HUMAN_REVIEW")
                c_item["v219_notes"] = u.get("notes", "")
                reconciled.append(c_item)
                n_asr_kept += 1
                continue

            for mc in m_cues:
                mc_key = f"cand_{int(mc['id']):03d}"
                if mc_key in seen_emitted_cands:
                    continue
                seen_emitted_cands.add(mc_key)
                c_item = copy.deepcopy(mc)
                if c_item.get("is_asr_only_candidate"):
                    n_asr_kept += 1
                char_nm, llm_g, is_ambig = _resolve_audited_speaker_to_label(
                    u.get("speaker", ""), mc, cast_lock, by_cid, by_norm, by_pinyin
                )
                c_item["character_name"] = char_nm
                c_item["llm_gender"] = llm_g
                c_item["locked_gender"] = llm_g
                c_item["v219_utterance_id"] = u.get("utterance_id", "")
                c_item["v219_audit_action"] = action
                c_item["v219_delivery_mode"] = u.get("delivery_mode", "ON_SCREEN")
                c_item["v219_evidence"] = u.get("evidence", "")
                c_item["v219_confidence"] = u.get("confidence", 0.95)
                c_item["v219_qc_status"] = u.get("qc_status", "OK")
                c_item["v219_movie_defect"] = u.get("movie_defect_type", "NONE")
                c_item["v219_needs_human_review"] = bool(is_ambig or u.get("qc_status") == "NEEDS_HUMAN_REVIEW")
                c_item["v219_notes"] = u.get("notes", "")
                reconciled.append(c_item)
                n_expanded += 1
            continue

        # CASE 2: Single matched candidate
        if base is not None:
            m_key = matched[0]
            is_true_split = (action == "SPLIT") or (cand_claim_counts[m_key] > 1)
            if not is_true_split and m_key in seen_emitted_cands:
                continue
            seen_emitted_cands.add(m_key)

            c_new = copy.deepcopy(base)
            is_asr_only = bool(c_new.get("is_asr_only_candidate"))
            if is_asr_only:
                n_asr_kept += 1
                # Always adopt the Multimodal Video Auditor's screen-read / audio-corrected Chinese transcript
                # for unsubtitled/white-on-white ASR candidates (fixes FunASR homophones like 强奸没了 -> 奖金没了!)
                if has_zh_tr:
                    c_new["chinese"] = tr_txt

            if is_true_split:
                c_new["start"] = round(max(0.0, gs), 3)
                c_new["end"] = round(min(total_dur, ge), 3)
                c_new["duration"] = round(max(0.10, c_new["end"] - c_new["start"]), 3)
                c_new["clean_vocal_start"] = c_new["start"]
                c_new["clean_vocal_end"] = c_new["end"]
                c_new["split_from_shared_sub"] = True
                if has_zh_tr:
                    c_new["chinese"] = tr_txt
            elif action == "ADJUST_TIMING":
                orig_s, orig_e = float(base["start"]), float(base["end"])
                if abs(gs - orig_s) <= 0.65 and abs(ge - orig_e) <= 0.65 and ge > gs + 0.12:
                    c_new["start"] = round(max(0.0, gs), 3)
                    c_new["end"] = round(min(total_dur, ge), 3)
                    c_new["duration"] = round(max(0.10, c_new["end"] - c_new["start"]), 3)
                    c_new["clean_vocal_start"] = c_new["start"]
                    c_new["clean_vocal_end"] = c_new["end"]
                if has_zh_tr and (is_asr_only or not c_new.get("chinese")):
                    c_new["chinese"] = tr_txt
            else:
                if has_zh_tr and (is_asr_only or not c_new.get("chinese")):
                    c_new["chinese"] = tr_txt
        else:
            # CASE 3: INSERT_MISSED — real spoken dialogue found directly by Multimodal Video Auditor!
            if not tr_txt or not has_zh_tr:
                continue
            if re.fullmatch(r"[\[\(\{].*[\]\)\}]", tr_txt):
                continue
            # Skip pure non-verbal scream/groan/sigh exclamations (e.g., "啊——！", "呃！")
            if re.fullmatch(r"[啊呀哦嗯哼哈呃唉哎哟噢哇喂嘛呢吧啦—\-~～…\.\s，。！？!?]+", tr_txt):
                continue
            rms_v, peak_v = _measure_local_vocal_rms(vocals_arr, gs, ge)
            if vocals_arr is not None and rms_v < 0.015:
                continue
            # Check if this INSERT_MISSED actually matches an unclaimed ASR_UNSUBTITLED candidate -> reuse its biometrics!
            matched_unclaimed_asr = None
            for ex in orig_cues:
                ex_k = f"cand_{int(ex['id']):03d}"
                ov = min(ge, float(ex["end"])) - max(gs, float(ex["start"]))
                un = max(ge, float(ex["end"])) - min(gs, float(ex["start"]))
                if un > 0 and (ov / un) >= 0.40:
                    if ex.get("is_asr_only_candidate") and ex_k not in seen_emitted_cands:
                        matched_unclaimed_asr = ex
                        seen_emitted_cands.add(ex_k)
                    else:
                        matched_unclaimed_asr = "DUP"
                    break
            if matched_unclaimed_asr == "DUP":
                continue
            if isinstance(matched_unclaimed_asr, dict):
                c_new = copy.deepcopy(matched_unclaimed_asr)
                c_new["start"] = round(max(0.0, gs), 3)
                c_new["end"] = round(min(total_dur, ge), 3)
                c_new["duration"] = round(max(0.10, c_new["end"] - c_new["start"]), 3)
                c_new["chinese"] = tr_txt
                n_asr_kept += 1
            else:
                c_new = {
                    "id": 0,
                    "start": round(max(0.0, gs), 3),
                    "end": round(min(total_dur, ge), 3),
                    "duration": round(max(0.10, min(total_dur, ge) - max(0.0, gs)), 3),
                    "clean_vocal_start": round(max(0.0, gs), 3),
                    "clean_vocal_end": round(min(total_dur, ge), 3),
                    "sub_start": round(max(0.0, gs), 3),
                    "sub_end": round(min(total_dur, ge), 3),
                    "chinese": tr_txt,
                    "ocr_text": "",
                    "funasr_text": tr_txt,
                    "funasr_spk": -1,
                    "funasr_sent_idx": -1,
                    "avsd_diar_spk": "",
                    "is_overlap": (u.get("delivery_mode") == "OVERLAP"),
                    "overlap_with": [],
                    "ocr_missed": True,
                    "split_from_shared_sub": False,
                    "joined_sub_fragments": False,
                    "bbox": [300, 1260, 780, 1360],
                    "vocal_rms": rms_v,
                    "vocal_peak": peak_v,
                    "voiced_sec": round(max(0.15, ge - gs), 3),
                    "p_male_raw": 0.5,
                    "p_female_raw": 0.5,
                    "p_male": 0.5,
                    "p_female": 0.5,
                    "est_age": 30,
                    "spk_cluster": "",
                    "actor_role": "",
                }
            n_insert += 1

        char_nm, llm_g, is_ambig = _resolve_audited_speaker_to_label(
            u.get("speaker", ""), base, cast_lock, by_cid, by_norm, by_pinyin
        )
        c_new["character_name"] = char_nm
        c_new["llm_gender"] = llm_g
        c_new["locked_gender"] = llm_g
        if base is None and not isinstance(c_new.get("p_male_raw"), float):
            c_new["p_male_raw"] = 0.85 if llm_g == "MALE" else 0.15
            c_new["p_female_raw"] = 0.15 if llm_g == "MALE" else 0.85

        c_new["v219_utterance_id"] = u.get("utterance_id", "")
        c_new["v219_audit_action"] = action
        c_new["v219_delivery_mode"] = u.get("delivery_mode", "ON_SCREEN")
        c_new["v219_evidence"] = u.get("evidence", "")
        c_new["v219_confidence"] = u.get("confidence", 0.95)
        c_new["v219_qc_status"] = u.get("qc_status", "OK")
        c_new["v219_movie_defect"] = u.get("movie_defect_type", "NONE")
        c_new["v219_needs_human_review"] = bool(is_ambig or u.get("qc_status") == "NEEDS_HUMAN_REVIEW")
        c_new["v219_notes"] = u.get("notes", "")

        if base is not None:
            if action == "CONFIRM":
                n_confirm += 1
            elif action == "ADJUST_TIMING":
                n_adjust += 1
            elif action == "REASSIGN_SPEAKER":
                n_reassign += 1
            elif action == "SPLIT":
                n_split += 1

        reconciled.append(c_new)

    # Preserve every verified hardsub OCR cue that was not emitted (zero silent drops!).
    # Unsubtitled ASR-only cues are dropped if rejected OR low-energy/unclustered (`fspk <= 0`),
    # EXCEPT high-energy unrejected diarized speech (`vocal_rms >= 0.18` & `funasr_spk >= 1`) that a chunk
    # auditor accidentally omitted (e.g. white-on-white lines right after a scene fade-in): rescue those
    # as AMBIGUOUS so the Global Consistency LLM + biometric pass resolves their speaker cleanly!
    for orig in orig_cues:
        cid_key = f"cand_{int(orig['id']):03d}"
        if cid_key in seen_emitted_cands:
            continue
        s0, e0 = float(orig["start"]), float(orig["end"])
        if orig.get("is_asr_only_candidate"):
            rms_o = float(orig.get("vocal_rms", 0.0) or 0.0)
            fspk_o = int(orig.get("funasr_spk", -1) or -1)
            zh_o = re.sub(r"[^\u4e00-\u9fff]", "", str(orig.get("chinese") or ""))
            ov_any = any(
                (min(e0, float(rc["end"])) - max(s0, float(rc["start"]))) / max(1e-6, max(e0, float(rc["end"])) - min(s0, float(rc["start"]))) >= 0.35
                for rc in reconciled
            )
            if (cid_key not in rejected_ids) and rms_o >= 0.18 and fspk_o >= 1 and len(zh_o) >= 2 and not ov_any:
                c_keep = copy.deepcopy(orig)
                c_keep["character_name"] = "AMBIGUOUS"
                c_keep["llm_gender"] = str(c_keep.get("locked_gender", "MALE")).upper()
                c_keep["v219_audit_action"] = "RESCUED_HIGH_RMS_ASR"
                reconciled.append(c_keep)
                n_asr_kept += 1
                n_preserved += 1
            else:
                n_reject += 1
            continue
        if cid_key in rejected_ids and _in_audited_span(float(orig["start"])) and float(orig.get("vocal_rms", 0.0) or 0.0) < 0.025:
            n_reject += 1
            continue
        if any(
            (min(e0, float(rc["end"])) - max(s0, float(rc["start"]))) / max(1e-6, max(e0, float(rc["end"])) - min(s0, float(rc["start"]))) >= 0.55
            for rc in reconciled
        ):
            continue
        c_keep = copy.deepcopy(orig)
        c_keep["character_name"] = "AMBIGUOUS"
        c_keep["llm_gender"] = str(c_keep.get("locked_gender", "MALE")).upper()
        c_keep["v219_audit_action"] = "PRESERVED_HARDSUB"
        reconciled.append(c_keep)
        n_preserved += 1

    reconciled.sort(key=lambda c: (float(c["start"]), float(c["end"])))
    for i in range(1, len(reconciled)):
        prev_c, cur_c = reconciled[i - 1], reconciled[i]
        if float(cur_c["start"]) < float(prev_c["end"]):
            mid_t = round(0.5 * (float(prev_c["end"]) + float(cur_c["start"])), 3)
            if mid_t > float(prev_c["start"]) + 0.12 and float(cur_c["end"]) > mid_t + 0.12:
                prev_c["end"] = mid_t
                prev_c["duration"] = round(prev_c["end"] - float(prev_c["start"]), 3)
                cur_c["start"] = mid_t
                cur_c["duration"] = round(float(cur_c["end"]) - cur_c["start"], 3)

    for idx_f, c in enumerate(reconciled, start=1):
        c["id"] = idx_f
        c["turn_id"] = f"TURN_{idx_f:04d}"

    print(
        f"  [v22.2 Source Reconcile] {len(orig_cues)} draft -> {len(reconciled)} audited cues "
        f"(confirm={n_confirm}, adjust={n_adjust}, reassign={n_reassign}, split={n_split}, "
        f"expanded_multi={n_expanded}, asr_recovered={n_asr_kept}, insert={n_insert}, "
        f"reject={n_reject}, preserved_hardsub={n_preserved}).",
        flush=True,
    )
    return reconciled


def _v219_stage2c_precision_lock(cues: List[Dict[str, Any]], work_dir: str = "") -> List[Dict[str, Any]]:
    """Resolve draft names and allocate voices before independent local QC."""
    import khmer_dub_pro_cli as k
    import khmer_dub_pro_v21_hybrid as v21

    if not cues:
        return cues

    cast_lock = copy.deepcopy(v216._ACTIVE_CAST_LOCK_OBJ or v215._load_active_cast_lock())
    if not cast_lock:
        raise RuntimeError("[v22] Active cast_lock JSON not loaded!")

    user_lock = v216.load_confirmations_bom_safe(work_dir)
    turn_ov = user_lock.get("turn_overrides") or {}
    char_voices_ov = user_lock.get("character_voices") or {}
    char_names_ov = user_lock.get("character_names") or {}
    char_genders_ov = user_lock.get("character_genders") or {}

    existing_cids = {ch["cid"] for ch in cast_lock["characters"]}
    for u_cid, u_voice in char_voices_ov.items():
        if u_cid not in existing_cids and u_voice in k.SAVED_VOICES:
            u_g = char_genders_ov.get(u_cid) or k.SAVED_VOICES[u_voice]["gender"]
            u_nm = char_names_ov.get(u_cid) or u_cid.replace("CHAR_", "").replace("_", " ").title()
            cast_lock["characters"].append({
                "cid": u_cid, "canonical_name": u_nm, "english_name": u_nm,
                "rank": "USER_LOCKED", "gender": u_g, "age_tier": "ADULT",
                "role_note": "User-confirmed lock", "mentions_in_movie": 99,
                "aliases": [u_nm, u_cid], "voice": u_voice,
            })
            existing_cids.add(u_cid)
        elif u_cid in existing_cids and u_voice in k.SAVED_VOICES:
            for ch in cast_lock["characters"]:
                if ch["cid"] == u_cid:
                    ch["voice"] = u_voice

    by_cid, by_norm, by_pinyin = v215._build_alias_lookup(cast_lock)

    # Apply BOM-safe user turn overrides first
    for c in cues:
        ov = turn_ov.get(c.get("turn_id", "")) or turn_ov.get(str(c.get("id", "")))
        u_cid = ov.get("character_id") if isinstance(ov, dict) else (ov if isinstance(ov, str) else None)
        if u_cid and u_cid in by_cid:
            ent = by_cid[u_cid]
            c["character_id"] = ent["cid"]
            c["character_name"] = ent["canonical_name"]
            c["locked_gender"] = ent["gender"]
            c["confirmed_by_user"] = True
        if isinstance(ov, dict) and str(ov.get("khmer_spoken", "")).strip():
            c["khmer_spoken"] = str(ov["khmer_spoken"]).strip()
            c["khmer_sub"] = str(ov["khmer_spoken"]).strip()

    # Map every cue's canonical speaker name onto cast_lock (auto-registering any recurring scene-local speaker!)
    extra_m = by_cid.get("CHAR_EXTRA_MALE") or next(c for c in cast_lock["characters"] if c["gender"] == "MALE" and c["rank"] == "EXTRA")
    extra_f = by_cid.get("CHAR_EXTRA_FEMALE") or next(c for c in cast_lock["characters"] if c["gender"] == "FEMALE" and c["rank"] == "EXTRA")

    # Count speaker mentions first so recurring unnamed/scene-local speakers (>=2 cues) get their own dedicated character_id!
    spk_counts = Counter(str(c.get("character_name") or "").strip() for c in cues)
    # Reserve ONLY the 4 Lead voices + voices of characters ACTUALLY active (or major >=5 mentions) in the clip,
    # so young/adult active speakers never get forced onto ELDER_MALE or PACK_M4_WHISPER while normal drama voices sit unused!
    reserved_set = set(v216.RESERVED_VOICES.values())
    active_names_raw = {str(c.get("character_name") or "").strip() for c in cues}
    used_voices: Set[str] = set(reserved_set)
    for ch in cast_lock["characters"]:
        if ch.get("rank") == "EXTRA" or not ch.get("voice"):
            continue
        if ch["canonical_name"] in active_names_raw or int(ch.get("mentions_in_movie", 0) or 0) >= 6:
            used_voices.add(ch["voice"])

    def _pick_unused_studio_voice(gender: str, age_tier: str = "ADULT") -> str:
        # Clean natural-voice ordering (keep PACK_M4_WHISPER last and never give ELDER_MALE to YOUNG!)
        pref_order = {
            ("MALE", "YOUNG"):  ["HERO_MALE", "PACK_M5_ACTION", "USER_DRAMA_MALE", "PACK_M1_CINEMATIC", "PACK_M7_ANTIHERO", "PACK_M4_WHISPER"],
            ("MALE", "ADULT"):  ["USER_DRAMA_MALE", "PACK_M5_ACTION", "HERO_MALE", "PACK_M7_ANTIHERO", "PACK_M1_CINEMATIC", "ELDER_MALE", "PACK_M4_WHISPER"],
            ("MALE", "SENIOR"): ["ELDER_MALE", "USER_DRAMA_MALE", "PACK_M1_CINEMATIC", "PACK_M7_ANTIHERO", "PACK_M5_ACTION", "PACK_M4_WHISPER"],
            ("FEMALE", "YOUNG"):  ["LIVELY_FEMALE", "PACK_S5_GRACEFUL", "PACK_F5_ACTION", "GENTLE_LADY_FEMALE", "PACK_F2_GENTLE"],
            ("FEMALE", "ADULT"):  ["PACK_F5_ACTION", "GENTLE_LADY_FEMALE", "PACK_S5_GRACEFUL", "LIVELY_FEMALE", "PACK_F2_GENTLE"],
            ("FEMALE", "SENIOR"): ["PACK_F1_SENIOR", "PACK_F2_GENTLE", "GENTLE_LADY_FEMALE", "PACK_F5_ACTION"],
        }
        pool = [v for v in pref_order.get((gender, age_tier), v216.SUPPORTING_POOL[gender]["ADULT"]) if v in k.SAVED_VOICES and v not in reserved_set]
        unused = [v for v in pool if v not in used_voices]
        if unused:
            return unused[0]
        all_g = [v for v, inf in sorted(k.SAVED_VOICES.items()) if inf["gender"] == gender and v not in reserved_set and v not in used_voices]
        if all_g:
            return all_g[0]
        return pool[0] if pool else ("PACK_M4_WHISPER" if gender == "MALE" else "GENTLE_LADY_FEMALE")

    for c in cues:
        if c.get("confirmed_by_user"):
            continue
        raw_nm = str(c.get("character_name") or "").strip()
        pm = float(c.get("p_male_raw", 0.5) or 0.5)
        g_hint = str(c.get("llm_gender") or ("MALE" if pm >= 0.5 else "FEMALE")).upper()
        if g_hint not in ("MALE", "FEMALE"):
            g_hint = "MALE" if pm >= 0.5 else "FEMALE"

        entry = None
        if raw_nm and raw_nm.upper() != "AMBIGUOUS":
            entry = by_cid.get(raw_nm) or by_norm.get(v215._norm_key(raw_nm)) or by_pinyin.get(v215._to_pinyin_key(raw_nm))
            if entry is None and spk_counts[raw_nm] >= 2:
                # Register recurring scene-local speaker (e.g. `周扒皮` or `UNKNOWN_MALE_1`) as a dedicated SUPPORTING character!
                cid_new = v215._slug_cid(raw_nm)
                if cid_new not in by_cid:
                    # Estimate acoustic gender from all cues of `raw_nm`
                    pms = [float(x.get("p_male_raw", 0.5) or 0.5) for x in cues if str(x.get("character_name") or "").strip() == raw_nm]
                    g_est = "MALE" if (float(np.median(pms)) >= 0.5 if pms else g_hint == "MALE") else "FEMALE"
                    if "FEMALE" in raw_nm.upper():
                        g_est = "FEMALE"
                    elif "MALE" in raw_nm.upper():
                        g_est = "MALE"
                    v_new = _pick_unused_studio_voice(g_est, "ADULT")
                    used_voices.add(v_new)
                    entry = {
                        "cid": cid_new, "canonical_name": raw_nm, "english_name": raw_nm,
                        "rank": "SUPPORTING", "gender": g_est, "age_tier": "ADULT",
                        "role_note": f"Scene-local recurring speaker ({spk_counts[raw_nm]} cues)",
                        "mentions_in_movie": spk_counts[raw_nm],
                        "aliases": [raw_nm], "voice": v_new,
                    }
                    cast_lock["characters"].append(entry)
                    by_cid[cid_new] = entry
                    nk = v215._norm_key(raw_nm)
                    if nk:
                        by_norm[nk] = entry
                    print(f"  [v22.2 Dynamic Scene Cast] Locked recurring speaker '{raw_nm}' ({g_est}, {spk_counts[raw_nm]}t) -> {v_new}", flush=True)
                else:
                    entry = by_cid[cid_new]
        if entry is None:
            entry = extra_m if g_hint == "MALE" else extra_f

        c["character_id"] = entry["cid"]
        c["character_name"] = entry["canonical_name"]
        c["locked_gender"] = entry["gender"]

    # Audio-Calibrated Cast Gender Lock (FIRST so characters like male-voiced System `统子` get calibrated!)
    active_cids_now = {c["character_id"] for c in cues}
    for cid in sorted(active_cids_now):
        ent = by_cid[cid]
        if ent["rank"] in ("USER_LOCKED", "MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD", "EXTRA"):
            continue
        char_cues = [c for c in cues if c["character_id"] == cid and float(c.get("voiced_sec", 0.0) or 0.0) >= 0.35]
        if len(char_cues) < 3:
            continue
        pms = [float(c.get("p_male_raw", 0.5) or 0.5) for c in char_cues]
        med_pm = float(np.median(pms))
        frac_m = sum(1 for p in pms if p >= 0.65) / len(pms)
        frac_f = sum(1 for p in pms if p <= 0.35) / len(pms)
        new_g = None
        if ent["gender"] == "FEMALE" and med_pm >= 0.76 and frac_m >= 0.68:
            new_g = "MALE"
        elif ent["gender"] == "MALE" and med_pm <= 0.24 and frac_f >= 0.68:
            new_g = "FEMALE"
        if new_g:
            old_g, old_v = ent["gender"], ent["voice"]
            ent["gender"] = new_g
            ent["voice"] = _pick_unused_studio_voice(new_g, ent.get("age_tier", "YOUNG"))
            used_voices.add(ent["voice"])
            for c in cues:
                if c["character_id"] == cid:
                    c["locked_gender"] = new_g
            print(
                f"  [v22.2 Audio-Calibrated Gender Lock] Recalibrated '{ent['canonical_name']}' "
                f"{old_g}({old_v}) -> {new_g}({ent['voice']}) based on {len(char_cues)} high-SNR cues (median p_male={med_pm:.2f})!",
                flush=True,
            )

    active_cids_now = {c["character_id"] for c in cues}

    # Guarantee 100% unique voice per active character (strict 1-to-1 bijection across 17 studio voices!)
    voice_owners: Dict[str, str] = {}
    used_active_vs: Set[str] = {by_cid[cid]["voice"] for cid in active_cids_now if cid in by_cid}
    for cid in sorted(
        active_cids_now,
        key=lambda x: (
            0 if (x in v216._LOCKED_PART_CIDS or by_cid[x]["rank"] in ("USER_LOCKED", "MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD")) else 1,
            -sum(1 for c in cues if c["character_id"] == x),
        ),
    ):
        ent = by_cid[cid]
        v_cur = ent["voice"]
        is_imm = (cid in v216._LOCKED_PART_CIDS) or (ent["rank"] in ("USER_LOCKED", "MALE_LEAD", "FEMALE_LEAD", "SECOND_MALE_LEAD", "SECOND_FEMALE_LEAD"))
        if v_cur in voice_owners and not is_imm:
            g_c, t_c = ent["gender"], ent.get("age_tier", "ADULT")
            alts = [v for v in v216.SUPPORTING_POOL[g_c].get(t_c, v216.SUPPORTING_POOL[g_c]["ADULT"]) if v in k.SAVED_VOICES and v not in reserved_set and v not in used_active_vs]
            if not alts:
                alts = [v for v, inf in sorted(k.SAVED_VOICES.items()) if inf["gender"] == g_c and v not in reserved_set and v not in used_active_vs]
            if alts:
                ent["voice"] = alts[0]
                used_active_vs.add(alts[0])
                v_cur = alts[0]
        voice_owners[v_cur] = cid

    # Apply final locked voices & enforce hard pre-TTS bijection assertions
    for c in cues:
        ent = by_cid[c["character_id"]]
        v_role = ent["voice"]
        if v_role not in k.SAVED_VOICES:
            raise ValueError(f"[v22.2 Cast Lock Error] Voice '{v_role}' for {ent['cid']} not in active 17-voice roster!")
        c["actor_role"] = v_role
        c["voice_id"] = v_role
        c["voice_file"] = k.SAVED_VOICES[v_role]["file"]
        c["locked_gender"] = k.SAVED_VOICES[v_role]["gender"]
        c.setdefault("split_speakers_needed", False)
        c.setdefault("cast_conflict", False)
        c.setdefault("conflict_reason", "")
        c["uncertain"] = bool(c.get("uncertain") or c.get("v219_needs_human_review") or c["cast_conflict"] or c["split_speakers_needed"])
        c["uncertainty_reason"] = c.get("uncertainty_reason") or c.get("v219_notes", "")

    char_to_voices: Dict[str, Set[str]] = defaultdict(set)
    voice_to_chars: Dict[str, Set[str]] = defaultdict(set)
    for c in cues:
        char_to_voices[c["character_id"]].add(c["voice_id"])
        voice_to_chars[c["voice_id"]].add(c["character_id"])

    multi_v = {cid: sorted(vs) for cid, vs in char_to_voices.items() if len(vs) > 1}
    if multi_v:
        raise AssertionError(f"[v22.2 HARD CHECK FAILED] Actor(s) assigned multiple voices: {multi_v}")
    for rank_name, res_voice in v216.RESERVED_VOICES.items():
        actual_holders = sorted(voice_to_chars.get(res_voice, set()))
        if len(actual_holders) > 1:
            raise AssertionError(f"[v22.2 HARD CHECK FAILED] Reserved {rank_name} voice '{res_voice}' shared: {actual_holders}")

    active_cids = sorted(char_to_voices.keys())
    if work_dir:
        with open(os.path.join(work_dir, "voice_map.json"), "w", encoding="utf-8") as vmf:
            json.dump({cid: k.SAVED_VOICES[by_cid[cid]["voice"]]["file"] for cid in active_cids}, vmf, indent=2, ensure_ascii=False)

    # Save updated cast lock back to v216._ACTIVE_CAST_LOCK_OBJ so Phase B Final QC sees calibrated genders/voices!
    v216._ACTIVE_CAST_LOCK_OBJ = cast_lock

    cnts = Counter(c["character_id"] for c in cues)
    summary = {
        f"{cid}:{by_cid[cid]['canonical_name']} ({by_cid[cid].get('rank', 'SUPP')}, {cnts[cid]}t)": f"{by_cid[cid]['voice']} [{k.SAVED_VOICES[by_cid[cid]['voice']]['file']}]"
        for cid in sorted(active_cids, key=lambda x: -cnts[x])
    }
    print(f"[Stage 2c v22 1-TO-1 BIJECTION PASSED] {len(active_cids)} actors <-> {len(voice_to_chars)} distinct voices -> {summary}", flush=True)
    # Validate after LR-ASD has supplied the active faces.
    return cues


def _v219_stage2b_multimodal_video_auditor(
    cues: List[Dict[str, Any]],
    work_dir: str,
    clip_mp4: str = "",
) -> List[Dict[str, Any]]:
    """
    Phase A Multimodal Video-Chunk Dialogue Auditor -> Precision Reconciliation ->
    10ms Vocal-Envelope Boundary Snap -> Precision Stage 2c 1-to-1 Bijection.
    """
    global _ACTIVE_SOURCE_AUDIT_RESULT
    import khmer_dub_pro_cli as k

    if V219_CFG.get("skip_source_audit") or not clip_mp4 or not os.path.isfile(clip_mp4) or not cues:
        return _ORIG_V216_STAGE2B(cues, work_dir, clip_mp4=clip_mp4)

    cast_lock = v216._ACTIVE_CAST_LOCK_OBJ or v215._load_active_cast_lock()
    if not cast_lock:
        return _ORIG_V216_STAGE2B(cues, work_dir, clip_mp4=clip_mp4)

    # Discover clip-local recurring named characters (e.g., 周扒皮) before running the video auditor
    cast_lock = _augment_clip_roster_with_dialogue_names(cast_lock, cues)
    v216._ACTIVE_CAST_LOCK_OBJ = cast_lock

    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", clip_mp4],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    total_dur = float(probe["format"]["duration"])

    # Attach rich 5-frame visual face metadata onto each cue
    cands: List[Dict[str, Any]] = []
    for c in cues:
        cid_num = int(c["id"])
        vr = _ACTIVE_VIS_RICH.get(cid_num, {})
        c["_vis_rich"] = vr
        c["_vis_hint"] = str(vr.get("legacy_tag", "off_screen"))
        pm = float(c.get("p_male_raw", 0.5) or 0.5)
        g_hint = f"{c.get('gender_lock', 'MALE' if pm >= 0.5 else 'FEMALE')} (p_male={pm:.2f})"
        cands.append({
            "candidate_id": f"cand_{cid_num:03d}",
            "start": float(c["start"]),
            "end": float(c["end"]),
            "speaker_draft": str(c.get("spk_cluster") or c.get("avsd_diar_spk") or "SPEAKER_00"),
            "transcript": str(c.get("chinese") or c.get("ocr_text") or "").strip(),
            "asr_text": str(c.get("funasr_text") or "").strip(),
            "acoustic_gender_hint": g_hint,
            "funasr_spk": int(c.get("funasr_spk", -1)),
            "is_asr_only": bool(c.get("is_asr_only_candidate", False)),
            "active_face": str(vr.get("active_face", "")),
            "face_speaking": bool(vr.get("speaking", False)),
            "visible_faces": list(vr.get("visible_faces") or []),
        })

    win_start = max(0.0, float(cues[0]["start"]) - 1.5) if v216._ACTIVE_WIN_TAG else 0.0
    win_end = min(total_dur, float(cues[-1]["end"]) + 1.5) if v216._ACTIVE_WIN_TAG else total_dur

    if v216._ACTIVE_WIN_TAG and (win_start > 1.0 or win_end < total_dur - 1.0):
        win_mp4 = os.path.join(work_dir, f"_v219_win_{v216._ACTIVE_WIN_TAG}.mp4")
        win_dur = round(max(1.0, win_end - win_start), 3)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{win_start:.3f}", "-i", clip_mp4, "-t", f"{win_dur:.3f}", "-c", "copy", win_mp4],
            check=True,
        )
        shifted_cands = [
            {**cd, "start": round(max(0.0, cd["start"] - win_start), 3), "end": round(max(0.05, cd["end"] - win_start), 3)}
            for cd in cands
        ]
        try:
            audit_rep = run_multimodal_chunk_auditor(
                video_mp4=win_mp4,
                candidates=shifted_cands,
                cast_lock=cast_lock,
                work_dir=work_dir,
                total_dur=win_dur,
                mode="source",
            )
            for u in audit_rep.get("audited_utterances", []):
                u["global_start_sec"] = round(float(u["global_start_sec"]) + win_start, 3)
                u["global_end_sec"] = round(float(u["global_end_sec"]) + win_start, 3)
                u["global_start_time"] = _fmt_mmss(u["global_start_sec"])
                u["global_end_time"] = _fmt_mmss(u["global_end_sec"])
            for ch_r in audit_rep.get("chunks", []):
                ch_r["chunk_meta"]["global_core_start"] = round(float(ch_r["chunk_meta"]["global_core_start"]) + win_start, 3)
                ch_r["chunk_meta"]["global_core_end"] = round(float(ch_r["chunk_meta"]["global_core_end"]) + win_start, 3)
        finally:
            try:
                if os.path.isfile(win_mp4):
                    os.remove(win_mp4)
            except Exception:
                pass
    else:
        audit_rep = run_multimodal_chunk_auditor(
            video_mp4=clip_mp4,
            candidates=cands,
            cast_lock=cast_lock,
            work_dir=work_dir,
            total_dur=total_dur,
            mode="source",
        )

    _ACTIVE_SOURCE_AUDIT_RESULT = audit_rep

    if audit_rep["summary_counts"]["chunks_audited"] == 0:
        print("  [v22.2 Stage 2b] Falling back to v21.6 contact-sheet Stage 2b (0 video chunks audited).", flush=True)
        return _ORIG_V216_STAGE2B(cues, work_dir, clip_mp4=clip_mp4)

    reconciled_cues = _apply_source_audit_to_cues(
        orig_cues=cues,
        audit_report=audit_rep,
        cast_lock=cast_lock,
        total_dur=total_dur,
        vocals_16k_path=_ACTIVE_VOCALS_16K,
    )
    reconciled_cues = _dedup_cut_echo_cues(reconciled_cues)
    reconciled_cues = _snap_cues_to_vocal_envelope(reconciled_cues, _ACTIVE_VOCALS_16K, total_dur)
    return k.stage2c_one_voice_per_character(reconciled_cues, work_dir=work_dir)


# ==============================================================================
# 7. PHASE B: STAGE 6 FINAL RENDERED MOVIE QC AUDITOR (+ STANDALONE --audit-only)
# ==============================================================================
def run_final_movie_qc_audit(
    rendered_mp4: str,
    placed_cues: List[Dict[str, Any]],
    cast_lock: Optional[Dict[str, Any]],
    work_dir: str,
    total_dur: float,
    out_qc_json: str,
) -> Dict[str, Any]:
    cands: List[Dict[str, Any]] = []
    for idx, c in enumerate(placed_cues, start=1):
        s_t = float(c.get("placed_start", c.get("start", 0.0)))
        e_t = float(c.get("placed_end", c.get("end", s_t + 0.5)))
        if e_t <= s_t + 0.02:
            e_t = s_t + max(0.2, float(c.get("duration", 0.5)))
        cands.append({
            "candidate_id": f"cand_{int(c.get('id', idx)):03d}",
            "start": s_t,
            "end": e_t,
            "speaker_draft": str(c.get("character_name") or c.get("character_id") or "SPEAKER_00"),
            "transcript": str(c.get("khmer_spoken") or c.get("khmer_sub") or c.get("chinese") or "").strip(),
            "source_chinese": str(c.get("chinese") or "").strip(),
            "voice_id": str(c.get("voice_id") or c.get("actor_role") or ""),
            "applied_speed": c.get("applied_speed", 1.0),
            "truncated_ms": c.get("truncated_ms", 0),
        })

    qc_rep = run_multimodal_chunk_auditor(
        video_mp4=rendered_mp4,
        candidates=cands,
        cast_lock=cast_lock,
        work_dir=work_dir,
        total_dur=total_dur,
        mode="final_qc",
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_qc_json)), exist_ok=True)
    with open(out_qc_json, "w", encoding="utf-8") as qf:
        json.dump(qc_rep, qf, ensure_ascii=False, indent=2)
    print(f"[v22.2 Final Movie QC Saved] {out_qc_json}", flush=True)
    return qc_rep


# ==============================================================================
# 8. ISOLATED WORK_V22 RUNNER, PATCH CHAIN, SPLIT-PARTS & SHA-256 LOCK
# ==============================================================================
def _v219_stage1b_wrapped(vocals_16k: str, cues: List[Dict[str, Any]], work_dir: str) -> List[Dict[str, Any]]:
    aligned = _ORIG_V216_STAGE1B(vocals_16k, cues, work_dir)
    # 1. Collapse camera-cut duplicate subtitle echoes (verified via FunASR sentence index)
    aligned = _dedup_cut_echo_cues(aligned)
    # 2. Recover white-on-white / unsubtitled audible FunASR speech BEFORE Stage 2a
    if not v216._ACTIVE_WIN_TAG:
        aligned = _recover_unsubtitled_funasr_cues(aligned, work_dir, vocals_16k, _ACTIVE_TOTAL_DUR or 3600.0)
    return aligned


def _v219_stage2a_wrapped(*args, **kwargs):
    # Always preserve 1:1 turns in Stage 2a so `<0.65s` cross-speaker micro-merges never corrupt turns!
    kwargs["preserve_turns"] = True
    return _ORIG_V216_STAGE2A(*args, **kwargs)


def _v219_run_movie(
    movie_path: str,
    start_sec: float = 0.0,
    duration_sec: float = 180.0,
    rotate_mode: str = "270",
    burn_subs: bool = True,
    speech_style: str = "day2day",
    output_dir: str = "",
    brand: str = "promelody",
):
    global _ACTIVE_VOCALS_16K, _ACTIVE_TOTAL_DUR, _ACTIVE_SOURCE_AUDIT_RESULT
    import khmer_dub_pro_cli as k
    import run_v8_mode as v8
    import khmer_dub_pro_v21_3_hybrid as v213

    if not output_dir:
        output_dir = k.OUTPUT_DIR
    t_all = time.time()
    stem = Path(movie_path).stem
    _ACTIVE_SOURCE_AUDIT_RESULT = None

    v215.CAST_LOCKS_DIR=str(Path(ROOT_DIR)/"turbo222_cast")
    lock_path = v215.get_cast_lock_path(movie_path)
    if not os.path.isfile(lock_path):
        base_lock = v216.build_cast_lock_v216(movie_path, force=False)
    else:
        base_lock = v216._load_json_bom_safe(lock_path)
    v215._ACTIVE_CAST_LOCK_PATH = lock_path
    print(f"[v22.2 Cast Lock] Active: {lock_path}", flush=True)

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
    work_dir = os.path.join(ROOT_DIR, f"work_t222_{stem}{dur_tag}")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    if os.environ.get("V219_NO_STAGE1_SEED", "0") != "1":
        for prev_prefix in ("work_v21_6_", "work_v21_5_", "work_v8_mode_"):
            prev_w = os.path.join(ROOT_DIR, f"{prev_prefix}{stem}{dur_tag}")
            if os.path.isdir(prev_w):
                v215._seed_stage1_raw(prev_w, work_dir, dur_tag)
                break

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
    existing_v16k = os.path.join(work_dir, "vocals_16k_mono.wav")
    if os.environ.get("V222_STAGE2C_ONLY", "0") == "1" and os.path.isfile(existing_v16k) and os.path.getsize(existing_v16k) > 50_000:
        vocals_16k = existing_v16k
    else:
        if not (os.path.exists(vocals_wav) and os.path.exists(bgm_wav)):
            v8._run_chunked_demucs_fp16(clip_mp4, vocals_wav, bgm_wav)
        vocals_16k = k.ensure_vocals_16k(vocals_wav, work_dir)
    _ACTIVE_VOCALS_16K = vocals_16k

    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", clip_mp4],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    total_dur = float(probe["format"]["duration"])
    _ACTIVE_TOTAL_DUR = total_dur
    vid_w = int(probe["streams"][0]["width"])
    vid_h = int(probe["streams"][0]["height"])

    y_min, y_max = k.auto_probe_subtitle_band(clip_mp4, work_dir, total_dur, vid_h=vid_h)
    cues, blur_boxes = k.stage1_ocr_and_vad_timeline(
        clip_mp4, vocals_16k, work_dir, y_min, y_max, vid_w=vid_w, total_dur=total_dur, fps_sample=5.0
    )
    cues = v216._v216_windowed_diarization_and_cast(
        clip_mp4=clip_mp4,
        vocals_16k=vocals_16k,
        raw_cues=cues,
        work_dir=work_dir,
        base_lock=base_lock,
        total_dur=total_dur,
    )
    from turbo222_speakers import run as refine_speakers
    cues = refine_speakers(clip_mp4, vocals_16k, cues, os.path.join(work_dir, "speaker_qc"), _ACTIVE_SOURCE_AUDIT_RESULT)
    from v222_edit import load_edit
    cues = load_edit(clip_mp4, cues, work_dir)
    k.validate_voice_consistency(cues)
    if os.environ.get("V222_STAGE2C_ONLY", "0") == "1":
        s2c_out = os.path.join(work_dir, f"stage2c_verified{dur_tag}.json")
        # Strip private _vis_rich keys before writing clean JSON
        clean_cues = [{kk: vv for kk, vv in c.items() if not kk.startswith("_")} for c in cues]
        with open(s2c_out, "w", encoding="utf-8") as sf_out:
            json.dump(
                {
                    "v22_review_count": sum(bool(c.get("uncertain")) for c in clean_cues),
                    "v219_source_audit_summary": (
                        {
                            "verdict": _ACTIVE_SOURCE_AUDIT_RESULT["overall_verdict"],
                            "counts": _ACTIVE_SOURCE_AUDIT_RESULT["summary_counts"],
                        }
                        if _ACTIVE_SOURCE_AUDIT_RESULT else None
                    ),
                    "cues": clean_cues,
                },
                sf_out,
                ensure_ascii=False,
                indent=2,
            )
        print(f"\n[v22.2 STAGE2C-ONLY DONE] Saved {len(clean_cues)} audited cues -> {s2c_out}", flush=True)
        return s2c_out, s2c_out, {}

    if not os.getenv("V222_PROJECT"):
        from turbo222_worker import start
        start()
        cues = k.stage3_translate_parallel(cues, work_dir, total_dur=total_dur, speech_style=speech_style)
    from turbo222_audio import master
    master_wav, qa_stats = master(
        cues, bgm_wav, work_dir, total_dur, speech_style=speech_style
    )

    brand_tag = f"_{brand}" if brand != "none" else ""
    out_mp4 = os.path.join(output_dir, f"Turbo_{stem}{dur_tag}{rot_tag}{brand_tag}.mp4")
    out_rep = os.path.join(output_dir, f"Turbo_{stem}{dur_tag}{rot_tag}{brand_tag}_report.json")
    out_qc = os.path.join(output_dir, f"Turbo_{stem}{dur_tag}{rot_tag}{brand_tag}_qc_audit.json")

    from concurrent.futures import ThreadPoolExecutor
    brand_job=None
    if brand != "none":
        stage5_tmp = os.path.join(work_dir, f"stage5_unbranded{dur_tag}.mp4")
        k.stage5_render_compact_blur_video(
            clip_mp4, master_wav, cues, blur_boxes, stage5_tmp,
            work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=burn_subs,
        )
        print(f"[Brand Overlay] Applying '{brand}' ttskh002 layout (rotate={rotate_mode})...", flush=True)
        brand_pool=ThreadPoolExecutor(1)
        brand_job=brand_pool.submit(v8._apply_brand_overlay,stage5_tmp,out_mp4,work_dir,brand,rotate_mode,total_dur)
        qc_target_mp4 = stage5_tmp
    else:
        k.stage5_render_compact_blur_video(
            clip_mp4, master_wav, cues, blur_boxes, out_mp4,
            work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=burn_subs,
        )
        qc_target_mp4 = out_mp4

    final_qc_summary = None
    if not V219_CFG.get("skip_final_qc"):
        qc_rep = run_final_movie_qc_audit(
            rendered_mp4=qc_target_mp4,
            placed_cues=cues,
            cast_lock=v216._ACTIVE_CAST_LOCK_OBJ or base_lock,
            work_dir=work_dir,
            total_dur=total_dur,
            out_qc_json=out_qc,
        )
        final_qc_summary = {
            "overall_verdict": qc_rep["overall_verdict"],
            "summary_counts": qc_rep["summary_counts"],
            "defects_by_type": qc_rep["defects_by_type"],
            "qc_audit_json": out_qc,
        }

    clean_cues = [{kk: vv for kk, vv in c.items() if not kk.startswith("_")} for c in cues]
    if brand_job:
        brand_job.result()
        brand_pool.shutdown()
    report_payload: Dict[str, Any] = {
        "pipeline_version": "v22.2-Turbo",
        "base_pipeline": "v21.6-HYBRID-LOCKED",
        "qa_stats": qa_stats,
        "v219_source_audit_summary": (
            {
                "overall_verdict": _ACTIVE_SOURCE_AUDIT_RESULT["overall_verdict"],
                "summary_counts": _ACTIVE_SOURCE_AUDIT_RESULT["summary_counts"],
                "human_review_count": len(_ACTIVE_SOURCE_AUDIT_RESULT.get("human_review_items") or []),
            }
            if _ACTIVE_SOURCE_AUDIT_RESULT else None
        ),
        "v219_final_qc_summary": final_qc_summary,
        "cues": clean_cues,
    }
    with open(out_rep, "w", encoding="utf-8") as rf:
        json.dump(report_payload, rf, ensure_ascii=False, indent=2)

    elapsed = round(time.time() - t_all, 1)
    print(f"\n[v22.2-Turbo DONE] {stem} in {elapsed}s -> {out_mp4}", flush=True)
    return out_mp4, out_rep, qa_stats


def _install_v22_hybrid_patches() -> None:
    global _ORIG_V216_STAGE1B, _ORIG_V216_STAGE2A, _ORIG_V216_STAGE2B
    import khmer_dub_pro_cli as k
    import run_v8_mode as v8

    # 1. Install exact v21.6-HYBRID-LOCKED foundation (17 voices, v21.2/v21.3/v21.5/v21.6)
    v216._install_v21_6_hybrid_patches()

    # 2. Wrap Stage 1b (cut-echo dedup + pre-Stage-2a white-on-white FunASR speech recovery)
    _ORIG_V216_STAGE1B = k.stage1b_funasr_align
    k.stage1b_funasr_align = _v219_stage1b_wrapped

    # 3. Wrap Stage 2a (`preserve_turns=True` -> zero cross-speaker `<0.65s` micro-merges!)
    _ORIG_V216_STAGE2A = k.stage2_neural_gender_and_4actor_lock
    k.stage2_neural_gender_and_4actor_lock = _v219_stage2a_wrapped

    # 4. Upgrade Active-Speaker Vision to 5-frame Multi-Face ArcFace + Lip Dynamics tracker
    v215._v215_extract_visual_active_speakers = _v219_extract_visual_faces

    # 5. Replace Stage 2b with Phase A Multimodal Video-Chunk Dialogue Auditor
    _ORIG_V216_STAGE2B = k.stage2b_multimodal_script_and_audio_lock
    k.stage2b_multimodal_script_and_audio_lock = _v219_stage2b_multimodal_video_auditor

    # 6. Replace Stage 2c with Draft cast allocation (local evidence fusion follows window assembly)
    k.stage2c_one_voice_per_character = _v219_stage2c_precision_lock
    v8._patch_v8_acoustic_gender_guard = lambda: setattr(k, "stage2c_one_voice_per_character", _v219_stage2c_precision_lock)

    # 7. Tighten Stage 4 lip-synced onset lead (45ms max instead of 140ms early)
    k.LEAD_MAX = 0.045

    # 8. Install isolated work_t222_* runner + Phase B Final Movie QC Auditor
    v8.run_movie = _v219_run_movie


def _cleanup_v219_part_heavy_temps(stem: str, dur_tag: str) -> None:
    wdir = os.path.join(ROOT_DIR, f"work_t222_{stem}{dur_tag}")
    if not os.path.isdir(wdir):
        return
    heavy_files = [
        os.path.join(wdir, f"clip_v8{dur_tag}.mp4"),
        os.path.join(wdir, f"stage5_unbranded{dur_tag}.mp4"),
        os.path.join(wdir, "pro_v5_voices_48k.wav"),
        os.path.join(wdir, "pro_v5_master_48k.wav"),
        os.path.join(wdir, f"demucs_fast{dur_tag}", "vocals.wav"),
        os.path.join(wdir, f"demucs_fast{dur_tag}", "bgm.wav"),
    ]
    freed = 0
    for hf in heavy_files:
        if os.path.isfile(hf):
            try:
                freed += os.path.getsize(hf)
                os.remove(hf)
            except Exception:
                pass
    if freed > 0:
        print(f"  [v22.2 Disk Guard] Freed {freed / (1024**3):.2f} GB of heavy temp media in {os.path.basename(wdir)}", flush=True)


def _run_split_parts_and_concat_v219(movie_path: str, part_sec: float, base_args: list, out_dir: str, brand: str, rotate: str) -> None:
    import gc
    import torch

    if not os.path.isfile(v215.get_cast_lock_path(movie_path)):
        v216.build_cast_lock_v216(movie_path, force=False)

    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", movie_path],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    total_dur = float(probe["format"]["duration"])
    stem = Path(movie_path).stem
    short_tag = re.sub(r"[^A-Za-z0-9]+", "_", stem)[:24].strip("_")
    parts_dir = os.path.join(out_dir, f"parts_v219_{short_tag}")
    os.makedirs(parts_dir, exist_ok=True)

    starts = []
    t = 0.0
    while t < total_dur - 5.0:
        starts.append(t)
        t += part_sec

    brand_tag = f"_{brand}" if brand and brand != "none" else ""
    rot_tag = f"_rot{rotate}" if rotate != "auto" else ""
    part_mp4s = []
    for idx_p, st in enumerate(starts, 1):
        rem = total_dur - st
        dur = min(part_sec, rem)
        dur_tag = f"_{int(st)}s_{int(st + dur)}s" if st > 0 else f"_{int(dur)}s"
        expected_mp4 = os.path.join(parts_dir, f"Turbo_{stem}{dur_tag}{rot_tag}{brand_tag}.mp4")
        if os.path.isfile(expected_mp4) and os.path.getsize(expected_mp4) > 500_000:
            print(f"  [Part {idx_p}/{len(starts)}] Reusing completed {os.path.basename(expected_mp4)}", flush=True)
            part_mp4s.append(expected_mp4)
            continue
        cmd = [
            sys.executable, "-X", "utf8", "-u", os.path.abspath(__file__),
            "--movie", movie_path,
            "--start", str(int(st)),
            "--duration", str(round(dur, 3)),
            "--output-dir", parts_dir,
        ] + base_args
        rc = 1
        for part_try in range(1, 4):
            rc = subprocess.run(cmd).returncode
            if rc == 0:
                break
            if part_try < 3:
                print(f"  [Part {idx_p}/{len(starts)} Retry {part_try}/2] Exited {rc}; sleeping 65s...", flush=True)
                time.sleep(65)
        if rc != 0:
            raise RuntimeError(f"Part {idx_p}/{len(starts)} failed with exit code {rc}")
        if os.path.isfile(expected_mp4):
            part_mp4s.append(expected_mp4)
            _cleanup_v219_part_heavy_temps(stem, dur_tag)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(part_mp4s) >= 2:
        concat_txt = os.path.join(parts_dir, "concat_list.txt")
        with open(concat_txt, "w", encoding="utf-8") as cf:
            for p in part_mp4s:
                safe_p = p.replace("'", "'\\''")
                cf.write(f"file '{safe_p}'\n")
        full_mp4 = os.path.join(out_dir, f"Turbo_{stem}_FULL{rot_tag}{brand_tag}.mp4")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", "-movflags", "+faststart", full_mp4],
            check=True,
        )
        full_probe = json.loads(
            subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", full_mp4],
                capture_output=True, text=True, check=True,
            ).stdout
        )
        full_dur = float(full_probe["format"]["duration"])
        sz_mb = os.path.getsize(full_mp4) / (1024 * 1024)
        print(f"\n[v22.2 Hybrid FULL DONE] {full_mp4} ({sz_mb:.1f} MB, {full_dur/60:.1f} min, {len(part_mp4s)} parts merged losslessly!)", flush=True)
        if abs(full_dur - total_dur) <= 5.0 and sz_mb >= 50.0:
            for p_mp4 in part_mp4s:
                try:
                    os.remove(p_mp4)
                except Exception:
                    pass


# ==============================================================================
def _consume_v219_flags(argv: List[str]) -> List[str]:
    clean: List[str] = [argv[0]]
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--chunk-sec" and i + 1 < len(argv):
            V219_CFG["chunk_sec"] = float(argv[i + 1]); i += 2
        elif a == "--chunk-pad" and i + 1 < len(argv):
            V219_CFG["chunk_pad"] = float(argv[i + 1]); i += 2
        elif a == "--audit-fps" and i + 1 < len(argv):
            V219_CFG["audit_fps"] = float(argv[i + 1]); i += 2
        elif a == "--audit-res" and i + 1 < len(argv):
            V219_CFG["audit_res"] = str(argv[i + 1]); i += 2
        elif a == "--audit-model" and i + 1 < len(argv):
            m = str(argv[i + 1]).strip()
            V219_CFG["audit_models"] = [m] + [x for x in V219_CFG["audit_models"] if x != m]
            i += 2
        elif a == "--thinking-level" and i + 1 < len(argv):
            V219_CFG["thinking_level"] = str(argv[i + 1]); i += 2
        elif a == "--skip-final-qc":
            V219_CFG["skip_final_qc"] = True; i += 1
        elif a == "--skip-source-audit":
            V219_CFG["skip_source_audit"] = True; i += 1
        elif a == "--stage2c-only":
            os.environ["V222_STAGE2C_ONLY"] = "1"; i += 1
        else:
            clean.append(a); i += 1
    return clean


def _run_standalone_audit_only(argv: List[str]) -> None:
    ap = argparse.ArgumentParser(description="Standalone v22 Senior Post-Production Dialogue & QC Auditor")
    ap.add_argument("--audit-only", required=True, help="Path to rendered MP4 video to audit")
    ap.add_argument("--candidates", default="", help="Optional report.json or cues JSON with draft ASR/dub cues")
    ap.add_argument("--cast-lock", default="", help="Optional cast_lock JSON with character visual/voice profiles")
    ap.add_argument("--output", default="", help="Optional output path for QC audit JSON")
    ap.add_argument("--mode", choices=["final_qc", "source"], default="final_qc")
    args, _ = ap.parse_known_args(argv[1:])

    video_mp4 = os.path.abspath(args.audit_only)
    if not os.path.isfile(video_mp4):
        raise FileNotFoundError(f"Video not found: {video_mp4}")

    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", video_mp4],
            capture_output=True, text=True, check=True,
        ).stdout
    )
    total_dur = float(probe["format"]["duration"])

    placed_cues: List[Dict[str, Any]] = []
    cand_path = args.candidates
    if not cand_path:
        auto_rep = os.path.splitext(video_mp4)[0] + "_report.json"
        if os.path.isfile(auto_rep):
            cand_path = auto_rep
    if cand_path and os.path.isfile(cand_path):
        raw_c = v216._load_json_bom_safe(cand_path)
        placed_cues = raw_c.get("cues", raw_c) if isinstance(raw_c, dict) else (raw_c if isinstance(raw_c, list) else [])

    cast_lock = None
    if args.cast_lock and os.path.isfile(args.cast_lock):
        cast_lock = v216._load_json_bom_safe(args.cast_lock)

    stem = Path(video_mp4).stem
    work_dir = os.path.join(ROOT_DIR, f"work_t222_audit_{stem[:60]}")
    os.makedirs(work_dir, exist_ok=True)
    out_qc = args.output or (os.path.splitext(video_mp4)[0] + "_v219_qc_audit.json")

    run_final_movie_qc_audit(
        rendered_mp4=video_mp4,
        placed_cues=placed_cues,
        cast_lock=cast_lock,
        work_dir=work_dir,
        total_dur=total_dur,
        out_qc_json=out_qc,
    )


def main():
    v215.CAST_LOCKS_DIR=str(Path(ROOT_DIR)/"turbo222_cast")
    sys.argv = _consume_v219_flags(list(sys.argv))

    if "--audit-only" in sys.argv:
        _run_standalone_audit_only(sys.argv)
        return

    if "--build-cast-lock" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--build-cast-lock", action="store_true")
        ap.add_argument("--force", action="store_true")
        ap.add_argument("--movie", action="append", required=True)
        args, _ = ap.parse_known_args()
        for mp in v216._expand_movie_inputs(args.movie):
            print(f"\n=== Building Whole-Movie Cast Lock (v22 / base v21.6): {os.path.basename(mp)} ===", flush=True)
            v216.build_cast_lock_v216(mp, force=args.force)
        return

    import khmer_dub_pro_cli as k
    import khmer_dub_pro_v21_hybrid as v21
    import khmer_dub_pro_v21_3_hybrid as v213

    v216.verify_v21_6_lock()
    v213.verify_v21_3_lock()
    v21.verify_v21_lock()

    if "--split-parts" in sys.argv:
        argv = list(sys.argv[1:])
        sp_idx = argv.index("--split-parts")
        part_sec = float(argv[sp_idx + 1])
        del argv[sp_idx : sp_idx + 2]
        raw_movies, base_args = [], []
        out_dir = os.path.join(k.OUTPUT_DIR, "v222_turbo_full_movies")
        brand, rotate = "promelody", "270"
        i = 0
        while i < len(argv):
            a = argv[i]
            if a == "--movie" and i + 1 < len(argv):
                raw_movies.append(argv[i + 1]); i += 2
            elif a == "--output-dir" and i + 1 < len(argv):
                out_dir = argv[i + 1]; i += 2
            elif a in ("--start", "--duration") and i + 1 < len(argv):
                i += 2
            else:
                if a == "--brand" and i + 1 < len(argv):
                    brand = argv[i + 1]
                elif a == "--rotate" and i + 1 < len(argv):
                    rotate = argv[i + 1]
                base_args.append(a); i += 1
        movies = v216._expand_movie_inputs(raw_movies)
        os.makedirs(out_dir, exist_ok=True)
        for idx_m, mp in enumerate(movies, 1):
            print(f"\n==================== [v22.2 Movie {idx_m}/{len(movies)}] {os.path.basename(mp)} ====================", flush=True)
            _run_split_parts_and_concat_v219(mp, part_sec, base_args, out_dir, brand, rotate)
        return

    new_argv = [sys.argv[0]]
    idx_a = 1
    while idx_a < len(sys.argv):
        if sys.argv[idx_a] == "--movie" and idx_a + 1 < len(sys.argv):
            for exp_m in v216._expand_movie_inputs([sys.argv[idx_a + 1]]):
                new_argv.extend(["--movie", exp_m])
            idx_a += 2
        else:
            new_argv.append(sys.argv[idx_a])
            idx_a += 1
    sys.argv = new_argv

    _install_v22_hybrid_patches()
    import run_v8_mode as v8
    v8.main()


if __name__ == "__main__":
    main()


