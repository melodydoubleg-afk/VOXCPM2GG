"""
Cue Voice Studio — NLE Video-Editor Web UI for Reviewing & Assigning Khmer Voices
==================================================================================
Serves a video-editor style interface at http://127.0.0.1:5050 where you can:
  - Play/scrub the Dubbed Output video or Original Source video side-by-side (HTTP 206 Range)
  - Inspect & navigate a multi-track speaker/voice timeline synced to the playhead
  - Play isolated Original Vocals, Khmer TTS wav, and 15 studio reference voices per cue
  - Reassign Khmer voice on any individual cue or across an entire character
  - Save locks into <work_dir>/cast_confirmations.json (honored by v19 & v20.4)
  - Trigger a re-render via khmer_dub_pro_v20.py with live log output
"""

import argparse
import glob
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import wave
from uuid import uuid4
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
import uvicorn

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
REALTALK_DIR = os.path.join(os.path.expanduser("~"), r"Videos\4K Video Downloader+\RealTalk")

import khmer_dub_pro_cli as cli
from precision_turn_builder import load_confirmations_lockfile, save_confirmations_lockfile

app = FastAPI(title="VOXCPM2 Cue Voice Studio")

_RENDER_STATE: Dict[str, Any] = {
    "running": False,
    "returncode": None,
    "cmd": "",
    "logs": [],
    "started_at": None,
    "finished_at": None,
}
_RENDER_LOCK = threading.Lock()
_SAVE_LOCK = threading.Lock()

_TTS_LOCK = threading.Lock()
_TTS_CACHE: Dict[str, Any] = {"vox": None, "prompts": {}}
_STUDIO_TTS_MODEL_ID = "ravuthz/VoxCPM2-khmer"
_STUDIO_TTS_TIMESTEPS = 8
_STUDIO_TTS_CFG = 2.05
_STUDIO_TTS_SR = 48000
_STUDIO_CLEAN_REF_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "DRAMA_FEMALE":     {"slice": (0.76, 2.04), "ver": "v16clean"},
    "PRO_DRAMA_FEMALE": {"slice": (1.42, 3.42), "ver": "v16clean"},
    "ELDER_MALE":       {"slice": (0.24, 3.14), "ver": "v16clean"},
    "HERO_MALE":        {"slice": (0.48, 2.58), "ver": "v16clean"},
}


def _fmt_ts(sec: float) -> str:
    sec = max(0.0, float(sec or 0.0))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def _find_vocals_or_video(work_dir: str) -> Optional[str]:
    if not work_dir or not os.path.isdir(work_dir):
        return None
    for pat in ("demucs*/**/vocals.wav", "demucs*/vocals.wav", "*vocals*.wav", "clip_studio_*.mp4", "*.mp4"):
        hits = sorted(glob.glob(os.path.join(work_dir, pat), recursive=True))
        if hits:
            return hits[0]
    return None


def _find_input_video_for_work_dir(work_dir: str) -> str:
    if not work_dir or not os.path.isdir(work_dir):
        return ""
    for pat in ("clip_studio_*.mp4", "*.mp4"):
        hits = sorted(glob.glob(os.path.join(work_dir, pat)))
        if hits:
            return hits[0]
    return ""


def _find_dub_video(report_path: str, work_dir: str) -> str:
    latest = os.path.join(work_dir, "studio_latest.json") if work_dir else ""
    if latest and os.path.isfile(latest):
        try:
            with open(latest, encoding="utf-8") as f:
                video = json.load(f).get("video", "")
            if os.path.isfile(video):
                return video
        except (OSError, ValueError):
            pass
    if report_path and report_path.endswith("_report.json"):
        cand = report_path[:-len("_report.json")] + ".mp4"
        if os.path.isfile(cand):
            return cand
    if work_dir:
        tag = os.path.basename(work_dir).replace("work_studio_dub_", "")
        search_roots = [ROOT_DIR]
        if os.path.isdir(REALTALK_DIR):
            search_roots.append(REALTALK_DIR)
        best = ""
        best_mt = -1.0
        for sr in search_roots:
            for mp in glob.glob(os.path.join(sr, "**", "*.mp4"), recursive=True):
                if os.path.abspath(mp).startswith(os.path.abspath(work_dir)):
                    continue
                if tag and tag in os.path.basename(mp):
                    mt = os.path.getmtime(mp)
                    if mt > best_mt:
                        best_mt = mt
                        best = mp
        if best:
            return best
    return ""


def _match_work_dir_for_report(report_path: str) -> str:
    base = os.path.basename(report_path)
    m = re.match(r"PRO_V\d+_PRECISION_AVSD_(.+?)_report\.json$", base)
    if m:
        stem = m.group(1)
        cand = os.path.join(ROOT_DIR, f"work_studio_dub_{stem}")
        if os.path.isdir(cand):
            return cand
    for d in sorted(glob.glob(os.path.join(ROOT_DIR, "work_studio_dub_*"))):
        tag = os.path.basename(d).replace("work_studio_dub_", "")
        if tag and tag in base:
            return d
    return ""


def _find_report_for_work_dir(work_dir: str) -> str:
    tag = os.path.basename(work_dir).replace("work_studio_dub_", "")
    search_roots = [ROOT_DIR]
    if os.path.isdir(REALTALK_DIR):
        search_roots.append(REALTALK_DIR)
    best = ""
    best_mtime = -1.0
    for sr in search_roots:
        for rp in glob.glob(os.path.join(sr, "**", "*_report.json"), recursive=True):
            if tag and tag in os.path.basename(rp):
                mt = os.path.getmtime(rp)
                if mt > best_mtime:
                    best_mtime = mt
                    best = rp
    return best


def _discover_projects() -> List[Dict[str, str]]:
    projects: List[Dict[str, str]] = []
    seen_keys = set()

    report_files: List[str] = []
    if os.path.isdir(REALTALK_DIR):
        report_files.extend(glob.glob(os.path.join(REALTALK_DIR, "**", "*_report.json"), recursive=True))
    report_files.extend(glob.glob(os.path.join(ROOT_DIR, "*_report.json")))
    report_files.sort(key=lambda p: os.path.getmtime(p), reverse=True)

    for rp in report_files:
        wd = _match_work_dir_for_report(rp)
        key = (os.path.abspath(rp), os.path.abspath(wd) if wd else "")
        if key in seen_keys:
            continue
        seen_keys.add(key)
        rel_rp = os.path.basename(os.path.dirname(rp)) + "/" + os.path.basename(rp)
        projects.append({
            "id": rp,
            "label": f"[Report] {rel_rp}" + (f"  (work: {os.path.basename(wd)})" if wd else ""),
            "report_path": rp,
            "work_dir": wd,
        })

    for wd in sorted(glob.glob(os.path.join(ROOT_DIR, "work_studio_dub_*")), key=os.path.getmtime, reverse=True):
        if not os.path.isdir(wd):
            continue
        if any(p["work_dir"] and os.path.abspath(p["work_dir"]) == os.path.abspath(wd) for p in projects):
            continue
        rp = _find_report_for_work_dir(wd)
        projects.append({
            "id": wd,
            "label": f"[WorkDir] {os.path.basename(wd)}",
            "report_path": rp,
            "work_dir": wd,
        })

    return projects


def _load_cues_from_project(report_path: str, work_dir: str) -> List[Dict[str, Any]]:
    if report_path and os.path.isfile(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("cues"), list):
            return data["cues"]
        if isinstance(data, list):
            return data

    if work_dir and os.path.isdir(work_dir):
        for pat in ("pro_v16_translated_*.json", "spoken_turns_*.json"):
            hits = sorted(glob.glob(os.path.join(work_dir, pat)), key=os.path.getmtime, reverse=True)
            if hits:
                with open(hits[0], "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    return data
                if isinstance(data, dict) and isinstance(data.get("cues"), list):
                    return data["cues"]
    return []


@app.get("/api/voices")
def api_voices() -> JSONResponse:
    import khmer_dub_pro_v20 as v20
    ordered_ids = v20.CUSTOM_CAST_POOL["FEMALE"] + v20.CUSTOM_CAST_POOL["MALE"]
    extra_ids = [vid for vid in cli.SAVED_VOICES if vid not in ordered_ids and vid not in v20.REMOVED_STUDIO_VOICES]
    voices = []
    for vid in ordered_ids + extra_ids:
        meta = cli.SAVED_VOICES.get(vid)
        if not meta or vid in v20.REMOVED_STUDIO_VOICES:
            continue
        voices.append({
            "voice_id": vid,
            "label": v20.VOICE_ROLE_LABELS.get(vid, vid.replace("_", " ")),
            "gender": meta.get("gender", "FEMALE"),
            "file": meta.get("file", ""),
            "path": meta.get("path", ""),
            "exists": bool(meta.get("path") and os.path.isfile(meta["path"])),
        })
    return JSONResponse({"voices": voices})


@app.get("/api/projects")
def api_projects() -> JSONResponse:
    return JSONResponse({"projects": _discover_projects()})


@app.get("/api/cues")
def api_cues(report_path: str = "", work_dir: str = "") -> JSONResponse:
    cues_raw = _load_cues_from_project(report_path, work_dir)
    lock_data = load_confirmations_lockfile(work_dir) if (work_dir and os.path.isdir(work_dir)) else {
        "turn_overrides": {}, "character_names": {}, "character_voices": {}, "character_genders": {}
    }

    turn_ov = lock_data.get("turn_overrides") or {}
    char_names_ov = lock_data.get("character_names") or {}
    char_voices_ov = lock_data.get("character_voices") or {}

    cues_out = []
    chars_map: Dict[str, Dict[str, Any]] = {}
    max_end = 0.0

    for idx, c in enumerate(cues_raw):
        cid_num = c.get("id", idx)
        tid = c.get("turn_id", "")
        orig_char_id = str(c.get("character_id", "") or f"CHAR_{idx}")
        eff_char_id = orig_char_id

        ov_entry = turn_ov.get(tid) or turn_ov.get(str(cid_num))
        if isinstance(ov_entry, dict) and ov_entry.get("character_id"):
            eff_char_id = str(ov_entry["character_id"])
        elif isinstance(ov_entry, str) and ov_entry:
            eff_char_id = ov_entry

        if eff_char_id.startswith("CHAR_VOICE_"):
            eff_char_name = str(c.get("character_name") or orig_char_id)
        else:
            eff_char_name = str(char_names_ov.get(eff_char_id) or c.get("character_name") or eff_char_id)

        eff_voice = char_voices_ov.get(eff_char_id)
        if not eff_voice and eff_char_id.startswith("CHAR_VOICE_"):
            cand_v = eff_char_id[len("CHAR_VOICE_"):]
            if cand_v in cli.SAVED_VOICES:
                eff_voice = cand_v
        if not eff_voice:
            eff_voice = c.get("voice_id") or c.get("actor_role") or ""

        eff_khmer = c.get("khmer_spoken", "")
        if isinstance(ov_entry, dict) and str(ov_entry.get("khmer_spoken", "")).strip():
            eff_khmer = str(ov_entry["khmer_spoken"]).strip()

        start = float(c.get("start", 0.0) or 0.0)
        end = float(c.get("end", start) or start)
        if end > max_end:
            max_end = end

        tts_wav = str(c.get("tts_wav", "") or "")
        orig_khmer = c.get("khmer_spoken", "")
        orig_voice = c.get("voice_id") or c.get("actor_role") or ""
        needs_regen = eff_voice != orig_voice or eff_khmer != orig_khmer
        if tts_wav and not os.path.isabs(tts_wav) and work_dir:
            tts_wav = os.path.join(work_dir, tts_wav)
        orig_tts_wav = tts_wav if (tts_wav and os.path.isfile(tts_wav)) else ""

        # If a newer generated preview wav exists for (cid_num, eff_voice, eff_khmer), prefer it
        if work_dir and eff_voice in cli.SAVED_VOICES:
            cand_h = _compute_tts_cache_key(eff_voice, eff_khmer)
            try:
                cand_wav = os.path.join(work_dir, "voxcpm2_pro_v5_cache", f"cue_{int(cid_num):04d}_{eff_voice}_{cand_h}.wav")
                if os.path.isfile(cand_wav):
                    tts_wav = cand_wav
                    needs_regen = False
            except Exception:
                pass

        is_locked = bool(ov_entry or (orig_char_id in char_voices_ov) or eff_char_id.startswith("CHAR_VOICE_"))

        cue_item = {
            "id": cid_num,
            "turn_id": tid,
            "start": round(start, 2),
            "end": round(end, 2),
            "time_label": f"{_fmt_ts(start)} - {_fmt_ts(end)}",
            "duration": round(float(c.get("duration", max(0.0, end - start)) or 0.0), 2),
            "chinese": c.get("chinese", ""),
            "orig_khmer_spoken": orig_khmer,
            "khmer_spoken": eff_khmer,
            "character_id": eff_char_id,
            "orig_character_id": orig_char_id,
            "character_name": eff_char_name,
            "gender": str(c.get("locked_gender", "FEMALE")).upper(),
            "voice_id": eff_voice,
            "orig_voice_id": orig_voice,
            "uncertain": bool(c.get("uncertain", False)),
            "uncertainty_reason": c.get("uncertainty_reason", ""),
            "timing_flagged": bool(c.get("timing_flagged", False)),
            "applied_speed": round(float(c.get("applied_speed", 1.0) or 1.0), 2),
            "orig_tts_wav": orig_tts_wav,
            "tts_wav": tts_wav if (tts_wav and os.path.isfile(tts_wav)) else "",
            "locked": is_locked,
            "needs_regen": needs_regen,
        }
        cues_out.append(cue_item)

        if not eff_char_id.startswith("CHAR_VOICE_"):
            ent = chars_map.setdefault(eff_char_id, {
                "character_id": eff_char_id,
                "character_name": eff_char_name,
                "voice_id": eff_voice,
                "gender": cue_item["gender"],
                "cue_count": 0,
            })
            ent["cue_count"] += 1

    dub_video = _find_dub_video(report_path, work_dir)
    source_video = _find_input_video_for_work_dir(work_dir)
    has_source_audio = bool(_find_vocals_or_video(work_dir))

    return JSONResponse({
        "work_dir": work_dir,
        "report_path": report_path,
        "dub_video_path": dub_video,
        "source_video_path": source_video,
        "has_source_audio": has_source_audio,
        "total_duration": round(max_end + 2.0, 2),
        "cues": cues_out,
        "characters": sorted(chars_map.values(), key=lambda x: x["cue_count"], reverse=True),
        "lock_data": lock_data,
    })


@app.get("/api/video")
def api_video(request: Request, path: str = Query(...)):
    """Stream .mp4 with HTTP 206 Range support for instant video scrubbing and cue seeking."""
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Video file not found")

    file_size = os.path.getsize(path)
    range_header = request.headers.get("range")
    chunk_size = 1024 * 1024

    def _iter_file(start_byte: int, end_byte: int):
        with open(path, "rb") as f:
            f.seek(start_byte)
            remaining = end_byte - start_byte + 1
            while remaining > 0:
                data = f.read(min(chunk_size, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    if range_header:
        m = re.match(r"bytes=(\d+)-(\d*)", range_header.strip())
        if not m:
            raise HTTPException(status_code=416, detail="Invalid Range header")
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else min(start + chunk_size * 2 - 1, file_size - 1)
        end = min(end, file_size - 1)
        if start >= file_size or start > end:
            raise HTTPException(status_code=416, detail="Range out of bounds")
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(end - start + 1),
        }
        return StreamingResponse(_iter_file(start, end), status_code=206, headers=headers, media_type="video/mp4")

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
    }
    return StreamingResponse(_iter_file(0, file_size - 1), status_code=200, headers=headers, media_type="video/mp4")


@app.get("/api/audio/voice/{voice_id}")
def api_audio_voice(voice_id: str):
    meta = cli.SAVED_VOICES.get(voice_id)
    if not meta or not meta.get("path") or not os.path.isfile(meta["path"]):
        raise HTTPException(status_code=404, detail="Voice reference file not found")
    return FileResponse(meta["path"], media_type="audio/wav")


@app.get("/api/audio/tts")
def api_audio_tts(path: str = Query(...)):
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="TTS wav not found")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/audio/source")
def api_audio_source(work_dir: str = Query(...), start: float = Query(...), end: float = Query(...)):
    src = _find_vocals_or_video(work_dir)
    if not src or not os.path.isfile(src):
        raise HTTPException(status_code=404, detail="Source audio/video not found in work_dir")

    pad_start = max(0.0, float(start) - 0.15)
    dur = max(0.4, (float(end) - pad_start) + 0.15)

    if src.lower().endswith(".wav"):
        try:
            with wave.open(src, "rb") as wf:
                sr = wf.getframerate()
                nch = wf.getnchannels()
                sw = wf.getsampwidth()
                f0 = int(pad_start * sr)
                nf = int(dur * sr)
                wf.setpos(min(f0, wf.getnframes()))
                raw = wf.readframes(nf)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as out:
                out.setnchannels(nch)
                out.setsampwidth(sw)
                out.setframerate(sr)
                out.writeframes(raw)
            return Response(content=buf.getvalue(), media_type="audio/wav")
        except Exception:
            pass

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{pad_start:.3f}", "-t", f"{dur:.3f}",
        "-i", src, "-vn", "-ac", "1", "-ar", "24000", "-f", "wav", "pipe:1"
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise HTTPException(status_code=500, detail="ffmpeg slice failed")
    return Response(content=proc.stdout, media_type="audio/wav")


@app.post("/api/save")
def api_save(payload: Dict[str, Any]) -> JSONResponse:
    # Serialize read/modify/write so two browser saves cannot lose overrides.
    with _SAVE_LOCK:
        return _save_payload(payload)


def _save_payload(payload: Dict[str, Any]) -> JSONResponse:
    work_dir = str(payload.get("work_dir", "") or "").strip()
    if not work_dir or not os.path.isdir(work_dir):
        raise HTTPException(status_code=400, detail="Valid work_dir is required to save cast_confirmations.json")

    for cu in payload.get("cue_updates", []) or []:
        if cu.get("voice_id") not in cli.SAVED_VOICES:
            raise HTTPException(status_code=400, detail="Select a valid voice for every edited cue")
        if not str(cu.get("khmer_spoken", "")).strip():
            raise HTTPException(status_code=400, detail=f"Cue {cu.get('id')}: Khmer text cannot be empty")
    for ch in payload.get("character_updates", []) or []:
        if ch.get("voice_id") not in cli.SAVED_VOICES:
            raise HTTPException(status_code=400, detail="Unknown character voice")

    lock_data = load_confirmations_lockfile(work_dir)
    turn_ov = lock_data.setdefault("turn_overrides", {})
    char_names = lock_data.setdefault("character_names", {})
    char_voices = lock_data.setdefault("character_voices", {})
    char_genders = lock_data.setdefault("character_genders", {})

    for ch in payload.get("character_updates", []) or []:
        cid = str(ch.get("character_id", "")).strip()
        if not cid:
            continue
        if ch.get("character_name"):
            char_names[cid] = str(ch["character_name"]).strip()
        vid = str(ch.get("voice_id", "")).strip()
        if vid and vid in cli.SAVED_VOICES:
            char_voices[cid] = vid
            char_genders[cid] = cli.SAVED_VOICES[vid]["gender"]

    for cu in payload.get("cue_updates", []) or []:
        cue_id = str(cu.get("id", "")).strip()
        turn_id = str(cu.get("turn_id", "")).strip()
        vid = str(cu.get("voice_id", "")).strip()
        target_cid = str(cu.get("character_id", "")).strip()
        mode = str(cu.get("mode", "per_cue")).strip()

        if not vid or vid not in cli.SAVED_VOICES:
            continue
        v_meta = cli.SAVED_VOICES[vid]

        if mode == "character" and target_cid and not target_cid.startswith("CHAR_VOICE_"):
            char_voices[target_cid] = vid
            char_genders[target_cid] = v_meta["gender"]
            if cu.get("character_name"):
                char_names[target_cid] = str(cu["character_name"]).strip()
            mapped_cid = target_cid
        else:
            mapped_cid = f"CHAR_VOICE_{vid}"
            char_voices[mapped_cid] = vid
            char_genders[mapped_cid] = v_meta["gender"]

        ov_payload: Dict[str, Any] = {"character_id": mapped_cid, "voice_id": vid}
        if cu.get("khmer_spoken") is not None and str(cu.get("khmer_spoken")).strip():
            ov_payload["khmer_spoken"] = str(cu["khmer_spoken"]).strip()

        if turn_id:
            turn_ov[turn_id] = dict(ov_payload)
        if cue_id:
            turn_ov[cue_id] = dict(ov_payload)

    saved_path = os.path.join(work_dir, "cast_confirmations.json")
    temp_path = saved_path + "." + uuid4().hex + ".tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(lock_data, f, ensure_ascii=False, indent=2)
        os.replace(temp_path, saved_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    return JSONResponse({
        "ok": True,
        "saved_path": saved_path,
        "turn_overrides_count": len(turn_ov),
        "character_voices_count": len(char_voices),
    })


def _compute_tts_cache_key(voice_id: str, khmer_text: str) -> str:
    v_meta = cli.SAVED_VOICES.get(voice_id, {})
    v_hash = v_meta.get("audio_sha256") or cli._sha256_audio_file(v_meta.get("path", ""))
    ov_tag = f"|{_STUDIO_CLEAN_REF_OVERRIDES[voice_id]['ver']}" if voice_id in _STUDIO_CLEAN_REF_OVERRIDES else "|v16ref"
    key_raw = f"{_STUDIO_TTS_MODEL_ID}|t={_STUDIO_TTS_TIMESTEPS}|cfg={_STUDIO_TTS_CFG}|sr={_STUDIO_TTS_SR}|{v_hash}{ov_tag}|{khmer_text}"
    return hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:12]


@app.post("/api/tts/preview")
def api_tts_preview(payload: Dict[str, Any]) -> JSONResponse:
    """Generate/fetch single-cue Khmer TTS immediately so user can hear changes on the fly."""
    work_dir = str(payload.get("work_dir", "") or "").strip()
    if not work_dir or not os.path.isdir(work_dir):
        raise HTTPException(status_code=400, detail="Valid work_dir is required to generate preview audio")

    cue_id = int(payload.get("cue_id", 0) or 0)
    voice_id = str(payload.get("voice_id", "") or "").strip()
    khmer_spoken = str(payload.get("khmer_spoken", "") or "").strip()
    avail_sec = float(payload.get("avail_sec", 2.0) or 2.0)

    if voice_id not in cli.SAVED_VOICES:
        raise HTTPException(status_code=400, detail=f"Unknown voice_id: {voice_id}")
    if not khmer_spoken:
        raise HTTPException(status_code=400, detail="Khmer text cannot be empty")

    tts_dir = os.path.join(work_dir, "voxcpm2_pro_v5_cache")
    os.makedirs(tts_dir, exist_ok=True)
    h = _compute_tts_cache_key(voice_id, khmer_spoken)
    out_wav = os.path.join(tts_dir, f"cue_{cue_id:04d}_{voice_id}_{h}.wav")

    if not os.path.isfile(out_wav):
        import numpy as np
        import soundfile as sf
        import torch
        from voxcpm import VoxCPM

        with _TTS_LOCK:
            if _RENDER_STATE["running"]:
                raise HTTPException(status_code=409, detail="Wait for the video render to finish before generating a voice")
            if not os.path.isfile(out_wav):
                vox = _TTS_CACHE.get("vox")
                if vox is None:
                    try:
                        vox = VoxCPM.from_pretrained(_STUDIO_TTS_MODEL_ID, load_denoiser=False, optimize=False, local_files_only=True)
                    except Exception:
                        vox = VoxCPM.from_pretrained(_STUDIO_TTS_MODEL_ID, load_denoiser=False, optimize=False)
                    _TTS_CACHE["vox"] = vox

                prompts = _TTS_CACHE["prompts"]
                if voice_id not in prompts:
                    v_path = cli.SAVED_VOICES[voice_id]["path"]
                    if voice_id in _STUDIO_CLEAN_REF_OVERRIDES:
                        clean_ref_dir = os.path.join(work_dir, "_sanitized_voice_refs_v16")
                        os.makedirs(clean_ref_dir, exist_ok=True)
                        ov_cfg = _STUDIO_CLEAN_REF_OVERRIDES[voice_id]
                        san_path = os.path.join(clean_ref_dir, f"{voice_id}_{ov_cfg['ver']}.wav")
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
                        prompts[voice_id] = vox.tts_model.build_prompt_cache(reference_wav_path=san_path, trim_silence_vad=False)
                    else:
                        prompts[voice_id] = vox.tts_model.build_prompt_cache(reference_wav_path=v_path)

                exp_sec = max(0.55, cli.estimate_khmer_tts_sec(khmer_spoken, voice_id))
                dyn_max_len = min(145, max(12, int(math.ceil((exp_sec * 1.65 + 0.55) / 0.16))))
                with torch.inference_mode():
                    wav_t, _, _ = vox.tts_model.generate_with_prompt_cache(
                        target_text=khmer_spoken,
                        prompt_cache=prompts[voice_id],
                        min_len=2,
                        max_len=dyn_max_len,
                        inference_timesteps=_STUDIO_TTS_TIMESTEPS,
                        cfg_value=_STUDIO_TTS_CFG,
                        retry_badcase=True,
                        retry_badcase_max_times=2,
                        retry_badcase_ratio_threshold=3.6,
                    )
                wav = wav_t.squeeze().cpu().numpy()
                act = np.flatnonzero(np.abs(wav) > max(0.0012, float(np.max(np.abs(wav))) * 0.004))
                if len(act):
                    wav = wav[max(0, int(act[0]) - 1600) : min(len(wav), int(act[-1]) + 2000)]
                slot_cap = max(1.85, avail_sec * 2.15)
                if (len(wav) / 48000.0) > slot_cap:
                    solo_max = min(90, max(10, int(math.ceil((avail_sec * 1.45 + 0.35) / 0.16))))
                    with torch.inference_mode():
                        solo_t, _, _ = vox.tts_model.generate_with_prompt_cache(
                            target_text=khmer_spoken,
                            prompt_cache=prompts[voice_id],
                            min_len=2,
                            max_len=solo_max,
                            inference_timesteps=_STUDIO_TTS_TIMESTEPS,
                            cfg_value=2.25,
                            retry_badcase=False,
                        )
                    wav2 = solo_t.squeeze().cpu().numpy()
                    act2 = np.flatnonzero(np.abs(wav2) > max(0.0012, float(np.max(np.abs(wav2))) * 0.004))
                    if len(act2):
                        wav2 = wav2[max(0, int(act2[0]) - 1200) : min(len(wav2), int(act2[-1]) + 1600)]
                    if len(wav2) < len(wav):
                        wav = wav2
                mastered = cli.fast_in_memory_master(wav)
                sf.write(out_wav, mastered, _STUDIO_TTS_SR)

    dur_sec = 0.0
    try:
        with wave.open(out_wav, "rb") as wf:
            dur_sec = round(wf.getnframes() / float(wf.getframerate()), 2)
    except Exception:
        pass

    return JSONResponse({
        "ok": True,
        "tts_wav": out_wav,
        "duration_sec": dur_sec,
        "voice_id": voice_id,
    })


@app.post("/api/khmer/day2day")
def api_khmer_day2day(payload: Dict[str, Any]) -> JSONResponse:
    """Rewrite one or more cues into natural everyday spoken Cambodian (day-to-day speak)."""
    cues_in = payload.get("cues") or []
    if not isinstance(cues_in, list) or not cues_in:
        raise HTTPException(status_code=400, detail="cues list is required")

    import khmer_dub_pro_v20 as v20
    norm_cues = []
    for c in cues_in:
        if not isinstance(c, dict) or "id" not in c:
            continue
        norm_cues.append({
            "id": int(c["id"]),
            "chinese": str(c.get("chinese", "") or ""),
            "khmer_spoken": str(c.get("khmer_spoken", "") or ""),
            "character_name": str(c.get("character_name", "") or ""),
            "locked_gender": str(c.get("gender", "FEMALE") or "FEMALE").upper(),
            "actor_role": str(c.get("voice_id", "") or ""),
            "avail_sec": float(c.get("duration", 1.8) or 1.8),
        })
    updates = v20.rewrite_cues_day2day_khmer(norm_cues, work_dir="")
    return JSONResponse({
        "ok": True,
        "updates": {str(cid): txt for cid, txt in updates.items()},
    })


@app.post("/api/render")
def api_render(payload: Dict[str, Any]) -> JSONResponse:
    work_dir = str(payload.get("work_dir", "") or "").strip()
    if not work_dir or not os.path.isdir(work_dir):
        raise HTTPException(status_code=400, detail="Valid work_dir is required")

    with _RENDER_LOCK:
        if _RENDER_STATE["running"]:
            raise HTTPException(status_code=409, detail="A render job is already running")
        if _TTS_LOCK.locked():
            raise HTTPException(status_code=409, detail="Wait for voice generation to finish before rendering")

        inp_video = _find_input_video_for_work_dir(work_dir)
        if not inp_video:
            raise HTTPException(status_code=400, detail="No input .mp4 found inside work_dir to re-render")

        out_dir = os.path.dirname(str(payload.get("report_path", "") or "")) or os.path.join(ROOT_DIR, "output_studio")
        os.makedirs(out_dir, exist_ok=True)
        report_path = str(payload.get("report_path", "") or "")
        raw = _load_cues_from_project(report_path, work_dir)
        effective = json.loads(api_cues(report_path, work_dir).body)["cues"]
        if not raw:
            raise HTTPException(status_code=400, detail="No cues available to render")
        cues = [dict(original, **{key: edited[key] for key in
                ("id", "voice_id", "khmer_spoken", "character_id", "character_name")})
                for original, edited in zip(raw, effective)]
        if any(c.get("voice_id") not in cli.SAVED_VOICES or not str(c.get("khmer_spoken", "")).strip() for c in cues):
            raise HTTPException(status_code=400, detail="Every cue needs a valid voice and Khmer text before rendering")
        bgms = sorted(glob.glob(os.path.join(work_dir, "demucs*", "**", "bgm.wav"), recursive=True))
        blur_files = sorted(glob.glob(os.path.join(work_dir, "spoken_turns_*.json")), key=os.path.getmtime, reverse=True)
        blur_boxes = None
        for path in blur_files:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("blur_boxes"), list):
                blur_boxes = data["blur_boxes"]
                break
        if len(bgms) != 1 or blur_boxes is None:
            raise HTTPException(status_code=400, detail="Render needs one unambiguous background-audio file and a saved subtitle blur track. Complete the original pipeline first.")
        run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6]
        run_dir = os.path.join(work_dir, "studio_renders", run_id)
        os.makedirs(run_dir)
        output = os.path.join(out_dir, os.path.basename(work_dir).replace("work_studio_dub_", "") + "_studio_" + run_id + ".mp4")
        job_path = os.path.join(run_dir, "job.json")
        with open(job_path, "w", encoding="utf-8") as f:
            json.dump(dict(work_dir=work_dir, video=inp_video, bgm=bgms[0], cues=cues,
                           blur_boxes=blur_boxes, output=output), f, ensure_ascii=False)
        cmd = [sys.executable, "-u", os.path.join(ROOT_DIR, "studio_render_worker.py"), "--job", job_path]
        # Release the preview model before the isolated renderer needs GPU memory.
        _TTS_CACHE["vox"] = None
        _TTS_CACHE["prompts"].clear()
        if "torch" in sys.modules:
            import gc
            gc.collect()
            sys.modules["torch"].cuda.empty_cache()
        _RENDER_STATE.update({
            "running": True,
            "returncode": None,
            "cmd": " ".join(cmd),
            "logs": [f"[Studio] Starting: {' '.join(cmd)}"],
            "started_at": time.time(),
            "finished_at": None,
            "work_dir": work_dir,
            "output": output,
        })

    def _runner():
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                with _RENDER_LOCK:
                    _RENDER_STATE["logs"].append(line.rstrip("\r\n"))
                    if len(_RENDER_STATE["logs"]) > 500:
                        _RENDER_STATE["logs"] = _RENDER_STATE["logs"][-500:]
            rc = proc.wait()
            with _RENDER_LOCK:
                _RENDER_STATE["returncode"] = rc
                _RENDER_STATE["running"] = False
                _RENDER_STATE["finished_at"] = time.time()
                _RENDER_STATE["logs"].append(f"[Studio] Finished with exit code {rc}")
        except Exception as exc:
            with _RENDER_LOCK:
                _RENDER_STATE["returncode"] = -1
                _RENDER_STATE["running"] = False
                _RENDER_STATE["finished_at"] = time.time()
                _RENDER_STATE["logs"].append(f"[Studio] Error: {exc}")

    threading.Thread(target=_runner, daemon=True).start()
    return JSONResponse({"ok": True, "started": True})


@app.get("/api/render/status")
def api_render_status() -> JSONResponse:
    with _RENDER_LOCK:
        return JSONResponse({
            "running": _RENDER_STATE["running"],
            "returncode": _RENDER_STATE["returncode"],
            "logs": _RENDER_STATE["logs"][-150:],
            "started_at": _RENDER_STATE["started_at"],
            "finished_at": _RENDER_STATE["finished_at"],
            "work_dir": _RENDER_STATE.get("work_dir", ""),
            "output": _RENDER_STATE.get("output", "") if _RENDER_STATE["returncode"] == 0 else "",
        })


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VOXCPM2 — Cue Voice Studio</title>
<style>
  :root {
    --bg: #0a0d12; --panel: #121721; --panel2: #171e2b; --border: #263145;
    --accent: #5b8cff; --ok: #34d399; --warn: #fbbf24; --danger: #f87171;
    --text: #e5e7eb; --muted: #8b95a7; --playhead: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; overflow: hidden; background: var(--bg); color: var(--text); font-family: 'Segoe UI', system-ui, sans-serif; }
  .app { display: flex; flex-direction: column; height: 100vh; }

  /* Top Bar */
  .topbar {
    height: 46px; background: var(--panel); border-bottom: 1px solid var(--border);
    padding: 0 12px; display: flex; align-items: center; gap: 8px; flex-shrink: 0;
  }
  .brand { font-weight: 700; font-size: .92rem; color: var(--accent); white-space: nowrap; margin-right: 4px; }
  select, input[type=text], textarea {
    background: #0c1018; border: 1px solid var(--border); color: var(--text);
    border-radius: 6px; padding: 5px 8px; font-size: .8rem; font-family: inherit;
  }
  select:focus, input:focus, textarea:focus { outline: 1px solid var(--accent); }
  .btn {
    border: none; border-radius: 6px; padding: 6px 11px; font-size: .78rem; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; gap: 5px; white-space: nowrap;
  }
  .btn:hover:not(:disabled) { opacity: .9; }
  .btn:disabled { opacity: .45; cursor: not-allowed; }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-ok { background: var(--ok); color: #04281b; }
  .btn-warn { background: var(--warn); color: #261802; }
  .btn-ghost { background: #1e2636; color: var(--text); border: 1px solid var(--border); }
  .btn-active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .btn-sm { padding: 4px 8px; font-size: .74rem; }
  .spacer { flex: 1; }

  /* 3-Column Workspace */
  .workspace { flex: 1; display: flex; min-height: 0; overflow: hidden; }

  /* Col 1: Compact Video Monitor */
  .monitor-pane {
    flex: 0 0 340px; display: flex; flex-direction: column; background: #07090d;
    border-right: 1px solid var(--border);
  }
  .monitor-header {
    height: 34px; background: var(--panel2); border-bottom: 1px solid var(--border);
    padding: 0 10px; display: flex; align-items: center; gap: 6px; font-size: .75rem; flex-shrink: 0;
  }
  .video-stage {
    flex: 1; position: relative; display: flex; align-items: center; justify-content: center;
    background: #000; min-height: 160px; overflow: hidden;
  }
  video#videoPlayer { width: 100%; height: 100%; max-height: 225px; object-fit: contain; outline: none; }
  .video-empty { color: var(--muted); font-size: .82rem; text-align: center; padding: 14px; }
  .sub-overlay {
    position: absolute; bottom: 34px; left: 50%; transform: translateX(-50%);
    background: rgba(8, 11, 18, 0.86); border: 1px solid rgba(255,255,255,0.14);
    border-radius: 6px; padding: 4px 9px; max-width: 92%; text-align: center; pointer-events: none; display: none;
  }
  .sub-overlay .s-meta { font-size: .66rem; color: var(--accent); font-weight: 700; }
  .sub-overlay .s-zh { font-size: .74rem; color: #fde68a; }
  .sub-overlay .s-km { font-size: .78rem; color: #a7f3d0; font-weight: 600; }

  .transport {
    background: var(--panel); border-top: 1px solid var(--border);
    padding: 7px 10px; display: flex; flex-wrap: wrap; align-items: center; gap: 6px; flex-shrink: 0;
  }
  .timecode { font-family: Consolas, monospace; font-size: .77rem; color: #f8fafc; margin-right: auto; }

  /* Col 2: Cue Voice Editor Table (Current vs Edit) */
  .table-pane {
    flex: 1; display: flex; flex-direction: column; background: var(--panel); min-width: 0; min-height: 0;
  }
  .pane-title {
    height: 34px; background: var(--panel2); border-bottom: 1px solid var(--border);
    padding: 0 12px; display: flex; align-items: center; justify-content: space-between;
    font-size: .76rem; font-weight: 700; color: var(--muted); text-transform: uppercase; flex-shrink: 0;
  }
  .list-scroll { flex: 1; overflow: auto; }
  table.cue-table { width: 100%; border-collapse: collapse; table-layout: fixed; }
  table.cue-table th {
    position: sticky; top: 0; z-index: 3; background: #101520; color: var(--muted);
    font-size: .74rem; text-transform: uppercase; letter-spacing: .4px; font-weight: 700;
    padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left;
  }
  table.cue-table td {
    padding: 10px; border-bottom: 1px solid var(--border); vertical-align: top;
  }
  tr.cue-row { cursor: pointer; }
  tr.cue-row:hover td { background: rgba(91, 140, 255, 0.05); }
  tr.cue-row.selected td { background: rgba(91, 140, 255, 0.13); }
  tr.cue-row.selected td:first-child { border-left: 4px solid var(--accent); }
  tr.cue-row.uncertain:not(.selected) td:first-child { border-left: 4px solid var(--warn); }
  tr.cue-row.locked:not(.selected) td:first-child { border-left: 4px solid var(--ok); }
  tr.cue-row.dirty td { background: rgba(251, 191, 36, 0.07); }

  .cur-pill {
    display: inline-block; padding: 2px 7px; border-radius: 5px; font-size: .72rem;
    font-weight: 700; background: #1d2536; color: #cbd5e1; border: 1px solid var(--border);
  }
  .zh-line { color: #fde68a; font-size: 14px; line-height: 1.5; margin: 5px 0 3px; overflow-wrap: anywhere; }
  .km-cur { color: #94e2c2; font-size: 14px; line-height: 1.5; margin-bottom: 7px; overflow-wrap: anywhere; }
  .edit-km { width: 100%; color: #a7f3d0; font-size: 15px; line-height: 1.5; min-height: 54px; resize: vertical; margin-bottom: 7px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 10px; font-size: .69rem; font-weight: 700; margin-top: 4px; margin-right: 3px; }
  .b-warn { background: rgba(251, 191, 36, .18); color: var(--warn); }
  .b-ok { background: rgba(52, 211, 153, .18); color: var(--ok); }
  .b-accent { background: rgba(91, 140, 255, .2); color: var(--accent); }
  .b-danger { background: rgba(248, 113, 113, .18); color: var(--danger); }
  .row { display: flex; gap: 6px; align-items: center; }
  .review-inline { font-size: 11px; color: var(--warn); margin-top: 4px; line-height: 1.35; }

  /* Bottom Timeline */
  .timeline-pane {
    height: 172px; flex-shrink: 0; background: #0d1119; border-top: 2px solid var(--border);
    display: flex; flex-direction: column;
  }
  .tl-toolbar {
    height: 30px; background: var(--panel2); border-bottom: 1px solid var(--border);
    padding: 0 12px; display: flex; align-items: center; gap: 8px; font-size: .74rem; flex-shrink: 0;
  }
  .tl-scroll { flex: 1; overflow-x: auto; overflow-y: hidden; position: relative; display: flex; }
  .tl-labels {
    width: 112px; flex-shrink: 0; background: var(--panel); border-right: 1px solid var(--border);
    z-index: 4; display: flex; flex-direction: column;
  }
  .tl-label-ruler { height: 22px; border-bottom: 1px solid var(--border); font-size: .68rem; color: var(--muted); display: flex; align-items: center; padding-left: 8px; }
  .tl-label-track { flex: 1; border-bottom: 1px solid var(--border); font-size: .72rem; font-weight: 600; color: var(--muted); display: flex; align-items: center; padding-left: 8px; }
  .tl-canvas { position: relative; flex: 1; min-width: 100%; height: 100%; cursor: pointer; }
  .tl-ruler { height: 22px; background: #101520; border-bottom: 1px solid var(--border); position: relative; }
  .tl-tick { position: absolute; top: 0; bottom: 0; border-left: 1px solid #2a3449; font-size: .65rem; color: var(--muted); padding-left: 3px; line-height: 22px; pointer-events: none; }
  .tl-track { position: relative; height: calc((100% - 22px) / 2); border-bottom: 1px solid var(--border); }

  .clip {
    position: absolute; top: 5px; bottom: 5px; border-radius: 4px; padding: 2px 6px;
    font-size: .7rem; overflow: hidden; white-space: nowrap; text-overflow: ellipsis;
    cursor: pointer; border: 1px solid rgba(255,255,255,0.2); color: #fff; user-select: none;
    display: flex; align-items: center;
  }
  .clip.selected { outline: 2px solid #fff; z-index: 3; }
  .clip.uncertain { background-image: repeating-linear-gradient(45deg, transparent, transparent 5px, rgba(251,191,36,0.25) 5px, rgba(251,191,36,0.25) 10px); }
  .clip.locked { border-bottom: 3px solid var(--ok); }
  .clip.dirty { border-top: 3px solid var(--warn); }

  .playhead { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--playhead); z-index: 5; pointer-events: none; }
  .playhead::before {
    content: ""; position: absolute; top: 0; left: -5px; border-left: 6px solid transparent;
    border-right: 6px solid transparent; border-top: 8px solid var(--playhead);
  }

  /* Cast Modal & Log Drawer */
  .modal-bg {
    position: fixed; inset: 0; background: rgba(0,0,0,0.65); display: none;
    align-items: center; justify-content: center; z-index: 50;
  }
  .modal {
    width: 520px; max-width: 92vw; max-height: 78vh; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px; display: flex; flex-direction: column;
  }
  .modal-head {
    padding: 12px 16px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center;
  }
  .modal-body { padding: 12px 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
  .log-drawer {
    position: fixed; right: 14px; bottom: 184px; width: 520px; max-height: 220px; background: #070a0f;
    border: 1px solid var(--accent); border-radius: 8px; padding: 10px; font-family: Consolas, monospace;
    font-size: .73rem; overflow-y: auto; white-space: pre-wrap; display: none; z-index: 30;
  }
  .toast {
    position: fixed; top: 54px; right: 14px; background: #141d2b; border: 1px solid var(--ok); color: var(--ok);
    padding: 8px 14px; border-radius: 7px; font-size: .8rem; display: none; z-index: 60;
  }
  /* Flexible 2-pane editing workspace (Monitor | Cue Voice Table). */
  .topbar { height:auto; min-height:54px; flex-wrap:wrap; padding:9px 12px; }
  .workspace { display:grid; grid-template-rows:minmax(0,1fr); grid-template-columns:minmax(260px, 28fr) 6px minmax(520px, 72fr); }
  .monitor-pane, .table-pane { min-width:0; min-height:0; width:auto; }
  #projectSelect { max-width:230px !important; }
  #saveStatus { max-width:140px; }
  .splitter { background:var(--border); cursor:col-resize; touch-action:none; }
  .splitter:hover, .splitter:focus { background:var(--accent); }
  video#videoPlayer { max-height:none; min-height:0; }
  .video-stage { min-height:0; }
  .btn { min-height:30px; }
  button:focus-visible, tr.cue-row:focus-visible { outline:2px solid var(--accent); outline-offset:-2px; }
  .status-line { color:var(--muted); font-size:12px; }
  .empty-state { padding:28px 18px; text-align:center; color:var(--muted); line-height:1.7; }
  .tl-labels { position:sticky; left:0; }
  .tl-toolbar { height:auto; min-height:36px; flex-wrap:wrap; padding:4px 12px; }
  .log-drawer { width:min(560px, 92vw); max-height:300px; }
  #renderLogs { white-space:pre-wrap; margin-top:8px; }
  #renderSummary { font-family:'Segoe UI',sans-serif; white-space:normal; }
  .modal-bg .modal { padding:0; }
  .modal-actions { padding:16px; display:flex; gap:8px; justify-content:flex-end; }
  @media (max-width:1050px) {
    html, body { overflow:auto; }
    .app { height:auto; min-height:100vh; }
    .workspace { display:flex; flex-direction:column; overflow:visible; }
    .splitter { display:none; }
    .monitor-pane { height:360px; }
    .table-pane { height:520px; }
    .timeline-pane { position:sticky; bottom:0; }
  }
  @media (max-width:620px) {
    .monitor-pane { height:320px; }
    .table-pane { height:460px; }
    .topbar .spacer { display:none; }
    .topbar select, .topbar input { max-width:100% !important; }
    .timeline-pane { position:static; }
  }
</style>
</head>
<body>
<div class="app">
  <!-- TOPBAR -->
  <div class="topbar">
    <span class="brand">VOXCPM2 Studio</span>
    <select id="projectSelect" aria-label="Project" style="max-width:300px;"></select>
    <input type="text" id="searchBox" placeholder="Search ZH / KM / 01:47..." style="width:175px;" oninput="onFilterChange()">
    <select id="filterMode" onchange="onFilterChange()">
      <option value="all">All Cues</option>
      <option value="uncertain">Uncertain</option>
      <option value="dirty">Edited</option>
      <option value="timing">Timing issues</option>
    </select>
    <select id="charFilter" onchange="onFilterChange()" style="max-width:140px;">
      <option value="">All Characters</option>
    </select>
    <button class="btn btn-ghost" onclick="openCastModal()">Cast (<span id="castCount">0</span>)</button>
    <button class="btn btn-ghost" id="btnDay2DayAll" title="Rewrite filtered cues into everyday spoken Cambodian" onclick="day2dayBatch()">✨ Day-to-Day All</button>
    <div class="spacer"></div>
    <span id="saveStatus" class="status-line" role="status">Loading projects…</span>
    <button class="btn btn-ghost" id="btnUndo" onclick="undoEdit()" disabled>Undo</button>
    <button class="btn btn-ok" id="btnSave" onclick="saveAll()" disabled>Save</button>
    <button class="btn btn-primary" id="btnRender" onclick="triggerRender()" disabled>Render video</button>
  </div>

  <!-- 3-COLUMN WORKSPACE -->
  <div class="workspace">
    <!-- 1. COMPACT VIDEO MONITOR -->
    <div class="monitor-pane">
      <div class="monitor-header">
        <button id="btnModeDub" class="btn btn-sm btn-active" onclick="setVideoMode('dub')">Dubbed</button>
        <button id="btnModeSrc" class="btn btn-sm btn-ghost" onclick="setVideoMode('source')">Original</button>
        <div class="spacer"></div>
        <select id="speedSelect" onchange="videoEl.playbackRate = Number(this.value)" style="padding:2px 5px;font-size:.73rem;">
          <option value="0.75">0.75x</option>
          <option value="1" selected>1.0x</option>
          <option value="1.25">1.25x</option>
          <option value="1.5">1.5x</option>
        </select>
      </div>

      <div class="video-stage">
        <video id="videoPlayer" controls playsinline></video>
        <div id="videoEmpty" class="video-empty" style="display:none;">No .mp4 found for this mode.</div>
        <div id="subOverlay" class="sub-overlay">
          <div class="s-meta" id="ovMeta"></div>
          <div class="s-zh" id="ovZh"></div>
          <div class="s-km" id="ovKm"></div>
        </div>
      </div>

      <div class="transport">
        <span id="timecode" class="timecode">00:00.0 / 00:00.0</span>
        <span id="liveSwapBadge" class="badge b-ok" title="Dialogue audition only. Render video for the final background mix." style="display:none;">Dialogue audition</span>
        <button class="btn btn-ghost btn-sm" onclick="stepCue(-1)">⏮</button>
        <button class="btn btn-primary btn-sm" onclick="playActiveCue()">▶ Play Cue</button>
        <button class="btn btn-ghost btn-sm" onclick="togglePlayPause()">⏯</button>
        <button class="btn btn-ghost btn-sm" onclick="stepCue(1)">⏭</button>
      </div>
    </div>

    <div class="splitter" role="separator" aria-label="Resize video panel" aria-orientation="vertical" tabindex="0" data-split="0"></div>
    <!-- 2. CUE VOICE EDITOR TABLE (Current vs Edit) -->
    <div class="table-pane">
      <div class="pane-title">
        <span>Cue Voice Editor Table (<span id="listCount">0</span>)</span>
        <span style="font-weight:400;font-size:.7rem;">Current = pipeline output · Edit = what we want to change · Amber = needs review · Green = saved</span>
      </div>
      <div class="list-scroll" id="cueTableWrap">
        <table class="cue-table">
          <thead>
            <tr>
              <th style="width:105px;"># / Time</th>
              <th style="width:42%;">Current (Speaker · Dialogue · Audio)</th>
              <th>Edit (Change Khmer Speak &amp; Voice)</th>
            </tr>
          </thead>
          <tbody id="cueListContainer"></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- BOTTOM TIMELINE -->
  <div class="timeline-pane">
    <div class="tl-toolbar">
      <strong>Timeline</strong>
      <button class="btn btn-ghost btn-sm" onclick="adjustZoom(0.75)">−</button>
      <span id="zoomLabel" style="color:var(--muted);min-width:48px;text-align:center;">100%</span>
      <button class="btn btn-ghost btn-sm" onclick="adjustZoom(1.33)">+</button>
      <button class="btn btn-ghost btn-sm" onclick="fitTimeline()">Fit project</button>
      <button class="btn btn-ghost btn-sm" onclick="fitTimeline(true)">Fit cue</button>
      <input id="jumpTime" type="text" aria-label="Jump to time" placeholder="mm:ss" style="width:76px" onkeydown="if(event.key==='Enter') jumpToTime()">
      <label style="display:flex;align-items:center;gap:4px;cursor:pointer;margin-left:6px;">
        <input type="checkbox" id="chkFollow" checked> Follow
      </label>
      <span style="color:var(--muted);margin-left:8px;">Click block = jump &amp; inspect · Double-click = play cue</span>
    </div>
    <div class="tl-scroll" id="tlScroll">
      <div class="tl-labels">
        <div class="tl-label-ruler">Time</div>
        <div class="tl-label-track">T1: Speaker</div>
        <div class="tl-label-track">T2: Khmer Voice</div>
      </div>
      <div class="tl-canvas" id="tlCanvas">
        <div class="tl-ruler" id="tlRuler"></div>
        <div class="tl-track" id="trackSpeaker"></div>
        <div class="tl-track" id="trackVoice"></div>
        <div class="playhead" id="playhead" style="left:0px;"></div>
      </div>
    </div>
  </div>
</div>

<!-- CAST VOICES MODAL -->
<div id="castModalBg" class="modal-bg" onclick="if(event.target===this) closeCastModal()">
  <div class="modal">
    <div class="modal-head">
      <strong>Character Voice Assignment</strong>
      <button class="btn btn-ghost btn-sm" onclick="closeCastModal()">Close</button>
    </div>
    <div class="modal-body" id="castContainer"></div>
  </div>
</div>

<div id="logDrawer" class="log-drawer"><div id="renderSummary" role="status"></div><button class="btn btn-ghost btn-sm" onclick="this.parentElement.style.display='none'">Hide</button><pre id="renderLogs"></pre></div>
<div id="toast" class="toast" role="status" aria-live="polite"></div>
<div id="unsavedDialog" class="modal-bg" role="dialog" aria-modal="true" aria-labelledby="unsavedTitle">
  <div class="modal"><div class="modal-head"><strong id="unsavedTitle">Save your changes?</strong></div>
  <div class="modal-body">This project has unsaved changes. Save them before switching, or discard this draft.</div>
  <div class="modal-actions"><button class="btn btn-ghost" onclick="resolveUnsaved('cancel')">Cancel</button><button class="btn btn-ghost" onclick="resolveUnsaved('discard')">Discard</button><button class="btn btn-ok" onclick="resolveUnsaved('save')">Save &amp; switch</button></div></div>
</div>

<script>
const PALETTE = ["#3b82f6","#10b981","#ec4899","#f59e0b","#8b5cf6","#06b6d4","#ef4444","#14b8a6","#a855f7","#6366f1"];
let PROJECTS = [], VOICES = [], CUES = [], CHARACTERS = [];
let CURRENT = { work_dir: "", report_path: "", dub_video_path: "", source_video_path: "", has_source_audio: false, total_duration: 180 };
let VIDEO_MODE = "dub", SELECTED_CUE_ID = null, PLAY_CUE_UNTIL = null, PX_PER_SEC = 28;
let DIRTY_CUES = {}, DIRTY_CHARS = {}, LIVE_SWAP_MAP = {}, ACTIVE_SWAP_CUE_ID = null;
let ACTIVE_PROJECT = '', BUSY = false, RENDERING = false, LOADING = false, GENERATING = false, swapMutedBefore=false;
let UNDO = [], EDIT_REV = 0, LOAD_REV = 0, unsavedResolver = null, toastTimer;
const hasChanges = () => Object.keys(DIRTY_CUES).length + Object.keys(DIRTY_CHARS).length > 0;
const draftKey = () => 'voxcpm-studio-draft:' + CURRENT.work_dir + ':' + CURRENT.report_path;
function storeDraft() {
  try {
    if (hasChanges()) localStorage.setItem(draftKey(), JSON.stringify({cues:DIRTY_CUES, chars:DIRTY_CHARS}));
    else localStorage.removeItem(draftKey());
  } catch (_) { document.getElementById('saveStatus').textContent += ' · Draft storage unavailable'; }
}
function rememberEdit() {
  UNDO.push(JSON.stringify({cues:CUES, chars:CHARACTERS, dirty:DIRTY_CUES, dirtyChars:DIRTY_CHARS}));
  if (UNDO.length > 60) UNDO.shift();
  EDIT_REV++;
}
function undoEdit() {
  if (!UNDO.length || BUSY || GENERATING || LOADING) return;
  const old = JSON.parse(UNDO.pop());
  CUES=old.cues; CHARACTERS=old.chars; DIRTY_CUES=old.dirty; DIRTY_CHARS=old.dirtyChars;
  LIVE_SWAP_MAP={}; stopLiveSwapAudio(); EDIT_REV++;
  renderCueList(); renderTimeline(); renderCast();
  highlightSelected(SELECTED_CUE_ID);
  updateSubOverlay();
  updateStatus(); storeDraft();
}
async function api(url, options) {
  const res=await fetch(url, options);
  let data;
  try { data=await res.json(); } catch (_) { throw new Error('Server returned an invalid response. Try again.'); }
  if(!res.ok) throw new Error(typeof data.detail==='string' ? data.detail : 'Request failed ('+res.status+')');
  return data;
}
function resolveUnsaved(choice) {
  document.getElementById('unsavedDialog').style.display='none';
  if(unsavedResolver) unsavedResolver(choice);
  unsavedResolver=null;
}
async function switchProject() {
  const select=document.getElementById('projectSelect'), target=select.value;
  select.value=ACTIVE_PROJECT;
  if(hasChanges()) {
    document.getElementById('unsavedDialog').style.display='flex';
    document.querySelector('#unsavedDialog button').focus();
    const choice=await new Promise(resolve=>unsavedResolver=resolve);
    if(choice==='cancel') return;
    if(choice==='save' && !(await saveAll())) return;
    if(choice==='discard') { try { localStorage.removeItem(draftKey()); } catch(_) {} }
  }
  select.value=target;
  await loadSelectedProject();
}

const videoEl = document.getElementById("videoPlayer");
const auxAudio = new Audio();
const swapAudio = new Audio();

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, ch => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[ch]));
}
function fmtSec(sec) {
  sec = Math.max(0, Number(sec || 0));
  const m = Math.floor(sec / 60);
  const s = (sec - m * 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}
function colorForKey(key) {
  let h = 0;
  for (const ch of String(key || "")) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return PALETTE[h % PALETTE.length];
}
function showToast(msg, isErr=false) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.borderColor = isErr ? "var(--danger)" : "var(--ok)";
  t.style.color = isErr ? "var(--danger)" : "var(--ok)";
  t.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer=setTimeout(() => { t.style.display = "none"; }, isErr ? 7000 : 4000);
}
function voiceOptionsHtml(selectedVoice) {
  const mk = (g) => VOICES.filter(v => v.gender === g).map(v =>
    `<option value="${v.voice_id}" ${v.voice_id === selectedVoice ? "selected" : ""} ${v.exists===false?'disabled':''}>${esc(v.label || v.voice_id.replaceAll('_',' '))}${v.exists===false?' (unavailable)':''}</option>`
  ).join("");
  const hasSelected = selectedVoice && VOICES.some(v => v.voice_id === selectedVoice);
  const legacyOpt = (!hasSelected && selectedVoice) ? `<option value="${esc(selectedVoice)}" selected>${esc(selectedVoice)} (Removed)</option>` : "";
  return `${legacyOpt}<optgroup label="Female">${mk("FEMALE")}</optgroup><optgroup label="Male">${mk("MALE")}</optgroup>`;
}

async function init() {
  const [vRes, pRes] = await Promise.all([api("/api/voices"), api("/api/projects")]);
  VOICES = vRes.voices || [];
  PROJECTS = pRes.projects || [];
  const sel = document.getElementById("projectSelect");
  sel.innerHTML = PROJECTS.map((pr, i) => `<option value="${i}" title="${esc(pr.label)}">${esc(pr.label.replace('[Report] ', '').replace('[WorkDir] ', '').replace(/PRO_V\d+_PRECISION_AVSD_/,'').replace(/_report\.json.*$/,'').replace('work_studio_dub_',''))}${pr.work_dir?'':' · View only'}</option>`).join("");
  sel.onchange = switchProject;
  if (PROJECTS.length) await loadSelectedProject();
  else { document.getElementById('cueListContainer').innerHTML='<div class="empty-state">No projects found. Run the dubbing pipeline to create a project, then reload.</div>'; updateStatus(); }
  pollRender().catch(err=>showToast(err.message,true));
}

async function loadSelectedProject() {
  const pr = PROJECTS[document.getElementById("projectSelect").value];
  if (!pr) return;
  const request=++LOAD_REV;
  LOADING=true; updateStatus();
  videoEl.pause(); auxAudio.pause();
  stopLiveSwapAudio();
  const qs = new URLSearchParams({ report_path: pr.report_path || "", work_dir: pr.work_dir || "" });
  let data;
  try { data=await api('/api/cues?'+qs.toString()); }
  catch(err) { showToast(err.message,true); document.getElementById('projectSelect').value=ACTIVE_PROJECT; LOADING=false; updateStatus(); return; }
  if(request!==LOAD_REV) return;
  DIRTY_CUES = {}; DIRTY_CHARS = {}; LIVE_SWAP_MAP = {}; UNDO=[]; EDIT_REV++;
  ACTIVE_PROJECT=document.getElementById('projectSelect').value;
  document.getElementById('projectSelect').title=pr.label;
  document.getElementById('searchBox').value='';
  document.getElementById('filterMode').value='all';
  document.getElementById('subOverlay').style.display='none';
  SELECTED_CUE_ID=null;
  CUES = data.cues || [];
  CHARACTERS = data.characters || [];
  CURRENT = {
    work_dir: data.work_dir || "", report_path: data.report_path || "",
    dub_video_path: data.dub_video_path || "", source_video_path: data.source_video_path || "",
    has_source_audio: data.has_source_audio, total_duration: data.total_duration || 180,
  };
  try {
    const draft=JSON.parse(localStorage.getItem(draftKey()) || 'null');
    if(draft) {
      DIRTY_CUES=draft.cues || {}; DIRTY_CHARS=draft.chars || {};
      CUES.forEach(c=>{
        const dc=DIRTY_CUES[c.id], ch=DIRTY_CHARS[c.orig_character_id || c.character_id];
        if(ch) c.voice_id=ch.voice_id;
        if(dc) { c.voice_id=dc.voice_id; c.khmer_spoken=dc.khmer_spoken; }
        if(dc || ch) c.needs_regen=true;
      });
      CHARACTERS.forEach(c=>{if(DIRTY_CHARS[c.character_id]) c.voice_id=DIRTY_CHARS[c.character_id].voice_id;});
      showToast('Recovered unsaved draft. Review and Save to apply.');
    }
  } catch(_) { showToast('Could not restore this project draft.',true); }
  document.getElementById("charFilter").innerHTML =
    '<option value="">All Characters</option>' +
    CHARACTERS.map(ch => `<option value="${esc(ch.character_id)}">${esc(ch.character_name)} (${ch.cue_count})</option>`).join("");

  VIDEO_MODE = (!CURRENT.dub_video_path && CURRENT.source_video_path) ? "source" : "dub";
  loadVideoSource(0);
  renderTimeline();
  renderCueList();
  renderCast();
  if (CUES.length) selectCue(CUES[0].id, false);
  LOADING=false;
  updateStatus();
}

function setVideoMode(mode) {
  const curT = videoEl.currentTime || 0, wasPlaying = !videoEl.paused;
  VIDEO_MODE = mode;
  loadVideoSource(curT, wasPlaying);
}

function loadVideoSource(seekTo=0, autoPlay=false) {
  document.getElementById("btnModeDub").className = "btn btn-sm " + (VIDEO_MODE === "dub" ? "btn-active" : "btn-ghost");
  document.getElementById("btnModeSrc").className = "btn btn-sm " + (VIDEO_MODE === "source" ? "btn-active" : "btn-ghost");
  const path = VIDEO_MODE === "dub" ? CURRENT.dub_video_path : CURRENT.source_video_path;
  const empty = document.getElementById("videoEmpty");
  videoEl.pause(); stopLiveSwapAudio();
  if (!path) { videoEl.removeAttribute('src'); videoEl.load(); videoEl.style.display = "none"; empty.style.display = "block"; return; }
  empty.style.display = "none";
  videoEl.style.display = "block";
  videoEl.src = "/api/video?path=" + encodeURIComponent(path);
  videoEl.onloadedmetadata = () => {
    videoEl.playbackRate=Number(document.getElementById('speedSelect').value);
    if (seekTo > 0) videoEl.currentTime = seekTo;
    if (videoEl.duration > CURRENT.total_duration) { CURRENT.total_duration = videoEl.duration; renderTimeline(); }
    if (autoPlay) videoEl.play().catch(() => {});
  };
}

function togglePlayPause() {
  PLAY_CUE_UNTIL = null;
  if (videoEl.paused) { auxAudio.pause(); videoEl.play().catch(() => {}); }
  else videoEl.pause();
}

function playActiveCue() {
  const cue = CUES.find(c => String(c.id) === String(SELECTED_CUE_ID)) || CUES[0];
  if (!cue) return;
  auxAudio.pause();
  videoEl.currentTime = cue.start;
  PLAY_CUE_UNTIL = cue.end;
  videoEl.play().catch(() => {});
}

function stepCue(delta) {
  if (!CUES.length) return;
  let idx = CUES.findIndex(c => String(c.id) === String(SELECTED_CUE_ID));
  const next = Math.max(0, Math.min(CUES.length - 1, (idx < 0 ? 0 : idx) + delta));
  selectCue(CUES[next].id, true);
}

function selectCue(cueId, seekVideo=true, playCue=false) {
  SELECTED_CUE_ID = cueId;
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (!cue) return;
  if (seekVideo && videoEl.style.display !== "none") {
    videoEl.currentTime = cue.start;
    PLAY_CUE_UNTIL = playCue ? cue.end : null;
    if (playCue) { auxAudio.pause(); videoEl.play().catch(() => {}); }
  }
  highlightSelected(cueId);
  const row = document.getElementById("crow-" + cueId);
  if (row && !seekVideo) row.scrollIntoView({ block: "nearest" });
  updatePlayheadUI(seekVideo ? cue.start : (videoEl.currentTime || 0));
}

function playAuxUrl(url) {
  videoEl.pause();
  stopLiveSwapAudio();
  auxAudio.src = url;
  auxAudio.play().catch(e => showToast("Audio error: " + e.message, true));
}
function playCueSource(cueId) {
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (cue && CURRENT.work_dir) playAuxUrl(`/api/audio/source?work_dir=${encodeURIComponent(CURRENT.work_dir)}&start=${cue.start}&end=${cue.end}`);
}
function playCueOrigTts(cueId) {
  const cue = CUES.find(c => String(c.id) === String(cueId));
  const w = cue && (cue.orig_tts_wav || cue.tts_wav);
  if (w) playAuxUrl(`/api/audio/tts?path=${encodeURIComponent(w)}&v=${Date.now()}`);
}
function playCueNewTts(cueId) {
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (!cue || !cue.tts_wav) return;
  const swap = LIVE_SWAP_MAP[String(cue.id)];
  playAuxUrl(swap ? swap.url : `/api/audio/tts?path=${encodeURIComponent(cue.tts_wav)}&v=${Date.now()}`);
}
function playAuxVoice(vid=null) {
  if (vid) playAuxUrl(`/api/audio/voice/${encodeURIComponent(vid)}`);
}
function playRowSample(cueId) {
  const cue = CUES.find(c => String(c.id) === String(cueId));
  const sel = document.getElementById("voiceSel-" + cueId);
  const v = (sel && sel.value) || (cue && cue.voice_id);
  if (v) playAuxVoice(v);
}

function syncRowControlsInPlace(cue) {
  const row = document.getElementById("crow-" + cue.id);
  if (row) {
    row.classList.toggle("dirty", !!DIRTY_CUES[cue.id]);
    row.classList.toggle("locked", !!cue.locked);
  }
  const genBtn = document.getElementById("genBtn-" + cue.id);
  if (genBtn) {
    genBtn.disabled = !CURRENT.work_dir || BUSY || GENERATING || LOADING || RENDERING;
    genBtn.textContent = cue.needs_regen ? "⚡ Generate *" : (LIVE_SWAP_MAP[String(cue.id)] ? "⚡ Regenerate" : "⚡ Generate");
  }
  const newBtn = document.getElementById("playNewBtn-" + cue.id);
  if (newBtn) {
    newBtn.disabled = !cue.tts_wav || cue.needs_regen;
  }
  const st = document.getElementById("genStatus-" + cue.id);
  if (st) {
    if (cue.needs_regen) {
      st.textContent = "Changed — click ⚡ Generate";
      st.style.color = "var(--warn)";
    } else if (LIVE_SWAP_MAP[String(cue.id)]) {
      st.textContent = "⚡ Ready — Play New KM or Video";
      st.style.color = "var(--ok)";
    } else {
      st.textContent = "";
    }
  }
}

function markCueDirty(cue) {
  cue.needs_regen = true;
  delete LIVE_SWAP_MAP[String(cue.id)];
  stopLiveSwapAudio(); auxAudio.pause();
  DIRTY_CUES[cue.id] = {
    id: cue.id, turn_id: cue.turn_id, voice_id: cue.voice_id,
    khmer_spoken: cue.khmer_spoken, character_id: cue.orig_character_id || cue.character_id,
    character_name: cue.character_name, mode: "per_cue",
  };
  updateSubOverlay();
  updateStatus();
  storeDraft();
}
function onRowKmInput(cueId, val) {
  if (BUSY || GENERATING || LOADING) return;
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (!cue) return;
  rememberEdit();
  SELECTED_CUE_ID = cue.id;
  cue.khmer_spoken = val;
  markCueDirty(cue);
  highlightSelected(cue.id);
  syncRowControlsInPlace(cue);
}
function onRowVoiceChange(cueId, voiceId) {
  if (BUSY || GENERATING || LOADING) return;
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (!cue || !voiceId) return;
  rememberEdit();
  SELECTED_CUE_ID = cue.id;
  cue.voice_id = voiceId;
  markCueDirty(cue);
  highlightSelected(cue.id);
  syncRowControlsInPlace(cue);
  renderTimeline();
}
function applyVoiceToCharacter(cueId) {
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (!cue) return;
  const sel = document.getElementById("voiceSel-" + cueId);
  const voiceId = (sel && sel.value) || cue.voice_id;
  const cid = cue.orig_character_id || cue.character_id;
  setCharacterVoice(cid, voiceId);
  showToast(`Applied ${voiceId} to all "${cue.character_name}" cues`);
}
function setCharacterVoice(cid, voiceId) {
  if (!CURRENT.work_dir || BUSY || GENERATING) return;
  rememberEdit();
  DIRTY_CHARS[cid] = { character_id: cid, voice_id: voiceId };
  CHARACTERS.forEach(ch => { if (ch.character_id === cid) ch.voice_id = voiceId; });
  CUES.forEach(c => {
    if (c.orig_character_id === cid || c.character_id === cid) {
      c.voice_id = voiceId;
      markCueDirty(c);
    }
  });
  renderCast();
  renderTimeline();
  renderCueList();
  updateStatus();
}

async function generateCueVoice(cueId) {
  if (GENERATING || BUSY || RENDERING) return;
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (!cue || !CURRENT.work_dir) { showToast("Missing work_dir", true); return; }
  const sel = document.getElementById("voiceSel-" + cue.id);
  const ta = document.getElementById("kmEdit-" + cue.id);
  const voiceId = (sel && sel.value) || cue.voice_id;
  const kmText = ((ta && ta.value) || cue.khmer_spoken || "").trim();
  if (!kmText) { showToast("Khmer text cannot be empty.", true); return; }

  const project = ACTIVE_PROJECT, revision = EDIT_REV;
  GENERATING = true; SELECTED_CUE_ID = cue.id; updateStatus();
  cue.voice_id = voiceId; cue.khmer_spoken = kmText;

  const btn = document.getElementById("genBtn-" + cue.id), st = document.getElementById("genStatus-" + cue.id);
  if (btn) { btn.disabled = true; btn.textContent = "Generating..."; }
  if (st) { st.textContent = "Synthesizing VoxCPM2 voice..."; st.style.color = "var(--accent)"; }
  try {
    const res = await fetch("/api/tts/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ work_dir: CURRENT.work_dir, cue_id: cue.id, voice_id: voiceId, khmer_spoken: kmText, avail_sec: cue.duration || 2.0 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "TTS failed");
    if (project !== ACTIVE_PROJECT || revision !== EDIT_REV) return;
    const audioUrl = `/api/audio/tts?path=${encodeURIComponent(data.tts_wav)}&v=${Date.now()}`;
    cue.tts_wav = data.tts_wav; cue.needs_regen = false;
    markCueDirty(cue); cue.needs_regen = false;
    LIVE_SWAP_MAP[String(cue.id)] = { url: audioUrl, start: cue.start, end: cue.end };
    renderTimeline(); renderCueList(); updateStatus();
    showToast(`Generated #${cue.id} ${voiceId} (${data.duration_sec}s)`);
    playAuxUrl(audioUrl);
  } catch (err) {
    if (st) { st.textContent = err.message; st.style.color = "var(--danger)"; }
    showToast(err.message, true);
  } finally {
    GENERATING = false; updateStatus();
    syncRowControlsInPlace(cue);
  }
}

async function day2dayRewriteList(cueList, btnEl=null) {
  if (GENERATING || BUSY || LOADING || !cueList.length) return;
  const project = ACTIVE_PROJECT, revision = EDIT_REV;
  const origLabel = btnEl ? btnEl.textContent : "";
  if (btnEl) { btnEl.disabled = true; btnEl.textContent = "Rewriting..."; }
  try {
    const data = await api("/api/khmer/day2day", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        work_dir: CURRENT.work_dir,
        cues: cueList.map(c => ({
          id: c.id, chinese: c.chinese, khmer_spoken: c.khmer_spoken,
          character_name: c.character_name, gender: c.gender,
          duration: c.duration, voice_id: c.voice_id,
        })),
      }),
    });
    if (project !== ACTIVE_PROJECT || revision !== EDIT_REV) return;
    const updates = data.updates || {};
    const changedIds = Object.keys(updates).filter(id => {
      const c = CUES.find(x => String(x.id) === String(id));
      return c && updates[id] && updates[id] !== c.khmer_spoken;
    });
    if (!changedIds.length) {
      showToast("Already natural day-to-day Khmer.");
      return;
    }
    rememberEdit();
    changedIds.forEach(id => {
      const c = CUES.find(x => String(x.id) === String(id));
      c.khmer_spoken = updates[id];
      markCueDirty(c);
    });
    renderCueList();
    showToast(`Updated ${changedIds.length} cue(s) to everyday spoken Khmer!`);
  } catch (err) {
    showToast("Day-to-Day rewrite failed: " + err.message, true);
  } finally {
    if (btnEl) { btnEl.disabled = false; btnEl.textContent = origLabel; }
    updateStatus();
  }
}
function day2dayCue(cueId) {
  const cue = CUES.find(c => String(c.id) === String(cueId));
  if (cue) day2dayRewriteList([cue], document.getElementById("d2dBtn-" + cueId));
}
function day2dayBatch() {
  const list = filteredCues();
  if (list.length) day2dayRewriteList(list, document.getElementById("btnDay2DayAll"));
}

function filteredCues() {
  const q = (document.getElementById("searchBox").value || "").trim().toLowerCase();
  const mode = document.getElementById("filterMode").value;
  const charF = document.getElementById("charFilter").value;
  return CUES.filter(c => {
    if (mode === "uncertain" && !c.uncertain) return false;
    if (mode === "dirty" && !DIRTY_CUES[c.id]) return false;
    if (mode === 'timing' && !c.timing_flagged) return false;
    if (charF && c.character_id !== charF && c.orig_character_id !== charF) return false;
    if (q && !`${c.id} ${c.time_label} ${c.chinese} ${c.orig_khmer_spoken} ${c.khmer_spoken} ${c.character_name} ${c.orig_voice_id} ${c.voice_id}`.toLowerCase().includes(q)) return false;
    return true;
  });
}
function onFilterChange() { renderTimeline(); renderCueList(); }

function renderCueList() {
  const list = filteredCues();
  document.getElementById("listCount").textContent = list.length;
  const disabledAttr = (!CURRENT.work_dir || BUSY || GENERATING) ? "disabled" : "";
  document.getElementById("cueListContainer").innerHTML = list.map(c => {
    const isSel = String(c.id) === String(SELECTED_CUE_ID);
    const isLive = !!LIVE_SWAP_MAP[String(c.id)];
    const changedVoice = c.voice_id !== c.orig_voice_id;
    const changedKm = c.khmer_spoken !== c.orig_khmer_spoken;
    const warnTxt = [c.uncertain ? (c.uncertainty_reason || "Needs review") : "", c.timing_flagged ? `Timing · ${c.applied_speed}×` : ""].filter(Boolean).join(" · ");
    let badges = "";
    if (c.uncertain) badges += `<span class="badge b-warn">Review</span>`;
    if (c.locked && !DIRTY_CUES[c.id]) badges += `<span class="badge b-ok">Saved</span>`;
    if (DIRTY_CUES[c.id]) badges += `<span class="badge b-warn">Edited</span>`;
    if (isLive) badges += `<span class="badge b-accent">⚡ Live</span>`;

    return `
    <tr id="crow-${c.id}" class="cue-row ${isSel ? "selected" : ""} ${c.uncertain ? "uncertain" : ""} ${c.locked ? "locked" : ""} ${DIRTY_CUES[c.id] ? "dirty" : ""}"
        onclick="selectCue('${c.id}', true)">
      <td>
        <div><strong>#${c.id}</strong></div>
        <div style="font-size:12px;color:var(--muted);">${fmtSec(c.start)}–${fmtSec(c.end)}</div>
        <div style="font-size:11px;color:var(--muted);">${c.duration}s</div>
        <div>${badges}</div>
        <button class="btn btn-primary btn-sm" style="margin-top:6px;" onclick="event.stopPropagation();selectCue('${c.id}', true, true)">▶ Cue</button>
      </td>
      <td>
        <div class="row" style="flex-wrap:wrap;">
          <span class="cur-pill">${esc(c.character_name)}</span>
          <span class="cur-pill" style="color:${changedVoice ? 'var(--warn)' : '#93c5fd'};">${esc(c.orig_voice_id || c.voice_id)}</span>
        </div>
        <div class="zh-line">${esc(c.chinese)}</div>
        <div class="km-cur">${esc(c.orig_khmer_spoken)}</div>
        ${warnTxt ? `<div class="review-inline">⚠ ${esc(warnTxt)}</div>` : ""}
        <div class="row" style="margin-top:6px;flex-wrap:wrap;">
          <button class="btn btn-ghost btn-sm" ${!CURRENT.has_source_audio ? "disabled" : ""} onclick="event.stopPropagation();playCueSource('${c.id}')">▶ Original</button>
          <button class="btn btn-ghost btn-sm" ${!(c.orig_tts_wav || c.tts_wav) ? "disabled" : ""} onclick="event.stopPropagation();playCueOrigTts('${c.id}')">▶ Current KM</button>
        </div>
      </td>
      <td onclick="event.stopPropagation(); if(String(SELECTED_CUE_ID)!=='${c.id}') selectCue('${c.id}', true, false);">
        <textarea id="kmEdit-${c.id}" class="edit-km" ${disabledAttr}
          style="${changedKm ? 'border-color:var(--warn);' : ''}"
          oninput="onRowKmInput('${c.id}', this.value)">${esc(c.khmer_spoken)}</textarea>
        <div class="row">
          <select id="voiceSel-${c.id}" style="flex:1;${changedVoice ? 'border-color:var(--warn);' : ''}" ${disabledAttr}
            onchange="onRowVoiceChange('${c.id}', this.value)">${voiceOptionsHtml(c.voice_id)}</select>
          <button class="btn btn-ghost btn-sm" title="Preview studio voice sample" onclick="playRowSample('${c.id}')">▶ Ref</button>
        </div>
        <div class="row" style="margin-top:7px;flex-wrap:wrap;">
          <button id="d2dBtn-${c.id}" class="btn btn-ghost btn-sm" ${disabledAttr} title="Rewrite to everyday spoken Khmer" onclick="day2dayCue('${c.id}')">✨ Day-to-Day</button>
          <button id="genBtn-${c.id}" class="btn btn-warn btn-sm" ${disabledAttr || RENDERING ? "disabled" : ""} onclick="generateCueVoice('${c.id}')">${c.needs_regen ? "⚡ Generate *" : (isLive ? "⚡ Regenerate" : "⚡ Generate")}</button>
          <button id="playNewBtn-${c.id}" class="btn btn-primary btn-sm" ${(!c.tts_wav || c.needs_regen) ? "disabled" : ""} onclick="playCueNewTts('${c.id}')">▶ New KM</button>
          <button class="btn btn-ghost btn-sm" ${disabledAttr} onclick="applyVoiceToCharacter('${c.id}')">All ${esc(c.character_name)}</button>
        </div>
        <div id="genStatus-${c.id}" style="margin-top:4px;font-size:12px;color:${c.needs_regen ? 'var(--warn)' : (isLive ? 'var(--ok)' : 'var(--muted)')};">
          ${c.needs_regen ? "Changed — click ⚡ Generate" : (isLive ? "⚡ Ready — Play New KM or Video" : "")}
        </div>
      </td>
    </tr>`;
  }).join("") || `<tr><td colspan="3" class="empty-state">${CUES.length ? "No matching cues. Clear search or change the filters." : "This project has no reviewable cues."}</td></tr>`;
}

function openCastModal() { document.getElementById("castModalBg").style.display = "flex"; document.querySelector('#castModalBg button').focus(); }
function closeCastModal() { document.getElementById("castModalBg").style.display = "none"; }
function renderCast() {
  document.getElementById("castCount").textContent = CHARACTERS.length;
  document.getElementById("castContainer").innerHTML = CHARACTERS.map(ch => `
    <div class="card">
      <div class="row" style="justify-content:space-between;margin-bottom:6px;">
        <strong>${esc(ch.character_name)} (${ch.cue_count} cues)</strong>
        <span style="font-size:.72rem;color:var(--muted);">${esc(ch.gender)}</span>
      </div>
      <div class="row">
        <select aria-label="Voice for ${esc(ch.character_name)}" style="flex:1;" ${!CURRENT.work_dir || BUSY || GENERATING?'disabled':''} onchange="setCharacterVoice('${esc(ch.character_id)}', this.value)">${voiceOptionsHtml(ch.voice_id)}</select>
        <button class="btn btn-ghost btn-sm" aria-label="Preview ${esc(ch.character_name)} voice" onclick="playAuxVoice('${esc(ch.voice_id)}')">▶</button>
      </div>
    </div>
  `).join("");
}

function adjustZoom(mult) {
  PX_PER_SEC = Math.max(0.01, Math.min(200, PX_PER_SEC * mult));
  document.getElementById("zoomLabel").textContent = `${Math.round(PX_PER_SEC / 28 * 100)}%`;
  renderTimeline();
}

function renderTimeline() {
  const dur = Math.max(30, CURRENT.total_duration || 180);
  document.getElementById("tlCanvas").style.minWidth = Math.max(800, Math.ceil(dur * PX_PER_SEC)) + "px";
  const step = Math.max(1, Math.ceil(100 / PX_PER_SEC));
  let ticks = "";
  for (let t = 0; t <= dur; t += step) ticks += `<div class="tl-tick" style="left:${t * PX_PER_SEC}px;">${fmtSec(t)}</div>`;
  document.getElementById("tlRuler").innerHTML = ticks;

  const list = filteredCues();
  let h1 = "", h2 = "";
  for (const c of list) {
    const left = c.start * PX_PER_SEC, width = Math.max(16, (c.end - c.start) * PX_PER_SEC);
    const cls = `clip ${String(c.id)===String(SELECTED_CUE_ID)?"selected":""} ${c.uncertain?"uncertain":""} ${c.locked?"locked":""} ${DIRTY_CUES[c.id]?"dirty":""}`;
    h1 += `<div id="clip1-${c.id}" class="${cls}" style="left:${left}px;width:${width}px;background:${colorForKey(c.orig_character_id||c.character_id)}cc;"
             onclick="event.stopPropagation();selectCue('${c.id}',true,false)" ondblclick="event.stopPropagation();selectCue('${c.id}',true,true)">#${c.id} ${esc(c.character_name)}</div>`;
    h2 += `<div id="clip2-${c.id}" class="${cls}" style="left:${left}px;width:${width}px;background:${colorForKey(c.voice_id)}cc;"
             onclick="event.stopPropagation();selectCue('${c.id}',true,false)" ondblclick="event.stopPropagation();selectCue('${c.id}',true,true)">${esc(c.voice_id.replace("_FEMALE"," (F)").replace("_MALE"," (M)"))}</div>`;
  }
  document.getElementById("trackSpeaker").innerHTML = h1;
  document.getElementById("trackVoice").innerHTML = h2;
  updatePlayheadUI(videoEl.currentTime || 0);
}

function highlightSelected(cueId) {
  document.querySelectorAll(".clip.selected,.cue-row.selected").forEach(el => el.classList.remove("selected"));
  ["clip1-" + cueId, "clip2-" + cueId, "crow-" + cueId].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.add("selected");
  });
}

function updatePlayheadUI(t) {
  const x = Math.max(0, t * PX_PER_SEC);
  document.getElementById("playhead").style.left = x + "px";
  document.getElementById("timecode").textContent = `${fmtSec(t)} / ${fmtSec(videoEl.duration || CURRENT.total_duration || 0)}`;
  if (document.getElementById("chkFollow").checked && !videoEl.paused) {
    const sc = document.getElementById("tlScroll"), viewW = sc.clientWidth - 112;
    if (x < sc.scrollLeft || x > sc.scrollLeft + viewW - 60) sc.scrollLeft = Math.max(0, x - viewW * 0.3);
  }
}

function updateSubOverlay(t=null) {
  const cur = (t === null ? (videoEl.currentTime || 0) : t);
  const active = CUES.find(c => cur >= c.start && cur <= c.end);
  const ov = document.getElementById("subOverlay");
  ov.style.display = active ? "block" : "none";
  if (active) {
    document.getElementById("ovMeta").textContent = `#${active.id} · ${active.character_name} · ${active.voice_id}`;
    document.getElementById("ovZh").textContent = active.chinese;
    document.getElementById("ovKm").textContent = active.khmer_spoken;
  }
  return active;
}

function stopLiveSwapAudio() {
  if (!swapAudio.paused) swapAudio.pause();
  if(ACTIVE_SWAP_CUE_ID !== null) videoEl.muted = swapMutedBefore;
  ACTIVE_SWAP_CUE_ID = null;
  document.getElementById("liveSwapBadge").style.display = "none";
}

function syncLiveSwapAudio(t, active) {
  const swap = (VIDEO_MODE === "dub" && active) ? LIVE_SWAP_MAP[String(active.id)] : null;
  if (!videoEl.paused && swap) {
    document.getElementById("liveSwapBadge").style.display = "inline-block";
    if (String(ACTIVE_SWAP_CUE_ID) !== String(active.id)) {
      if(ACTIVE_SWAP_CUE_ID===null) swapMutedBefore=videoEl.muted;
      videoEl.muted = true;
      ACTIVE_SWAP_CUE_ID = active.id;
      swapAudio.src = swap.url;
      swapAudio.playbackRate = videoEl.playbackRate || 1.0;
      swapAudio.currentTime = Math.max(0, t - active.start);
      swapAudio.play().catch(() => {});
    }
  } else if (ACTIVE_SWAP_CUE_ID !== null) {
    stopLiveSwapAudio();
  }
}

videoEl.addEventListener("pause", stopLiveSwapAudio);
videoEl.addEventListener("ended", stopLiveSwapAudio);
videoEl.addEventListener("seeked", () => {
  stopLiveSwapAudio();
  const t = videoEl.currentTime || 0;
  syncLiveSwapAudio(t, updateSubOverlay(t));
});
videoEl.addEventListener("timeupdate", () => {
  const t = videoEl.currentTime || 0;
  updatePlayheadUI(t);
  const active = updateSubOverlay(t);
  syncLiveSwapAudio(t, active);
  if (PLAY_CUE_UNTIL !== null && t >= PLAY_CUE_UNTIL) { videoEl.pause(); PLAY_CUE_UNTIL = null; }
  if (active && String(active.id) !== String(SELECTED_CUE_ID)) {
    SELECTED_CUE_ID = active.id;
    highlightSelected(active.id);
    const row = document.getElementById("crow-" + active.id);
    if (row) row.scrollIntoView({ block: "nearest" });
  }
});

document.getElementById("tlCanvas").addEventListener("click", (e) => {
  const rect = e.currentTarget.getBoundingClientRect();
  const t = Math.max(0, e.clientX - rect.left) / PX_PER_SEC;
  PLAY_CUE_UNTIL = null;
  if (videoEl.style.display !== "none") videoEl.currentTime = t;
  updatePlayheadUI(t);
  updateSubOverlay(t);
});

function updateStatus() {
  const dc = Object.keys(DIRTY_CUES).length + Object.keys(DIRTY_CHARS).length;
  const btn = document.getElementById("btnSave");
  btn.textContent = BUSY ? 'Saving…' : dc > 0 ? `Save (${dc})` : "Saved";
  btn.disabled=!dc || !CURRENT.work_dir || BUSY || LOADING || GENERATING;
  document.getElementById('saveStatus').textContent=LOADING ? 'Loading project…' : BUSY ? 'Saving changes…' : !CURRENT.work_dir ? 'View only · No working files' : dc ? 'Unsaved changes · Draft kept locally' : 'All changes saved';
  document.getElementById('btnUndo').disabled=!UNDO.length || BUSY || LOADING || GENERATING;
  document.getElementById('projectSelect').disabled=BUSY || LOADING || GENERATING;
  const render=document.getElementById('btnRender');
  render.disabled=!CURRENT.work_dir || !CURRENT.source_video_path || !CUES.length || BUSY || LOADING || GENERATING || RENDERING;
  render.textContent=RENDERING ? 'Rendering…' : 'Render video';
  const d2dAll = document.getElementById('btnDay2DayAll');
  if (d2dAll) d2dAll.disabled = !CUES.length || BUSY || LOADING || GENERATING;
}

async function saveAll() {
  if(BUSY || GENERATING || LOADING || !CURRENT.work_dir) return false;
  if(!hasChanges()) return true;
  BUSY=true; updateStatus();
  try {
    await api('/api/save', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({work_dir:CURRENT.work_dir, character_updates:Object.values(DIRTY_CHARS), cue_updates:Object.values(DIRTY_CUES)})});
    CUES.forEach(c=>{if(DIRTY_CUES[c.id]) c.locked=true;});
    DIRTY_CUES={}; DIRTY_CHARS={}; UNDO=[]; storeDraft();
    showToast('Changes saved. Render video to update the export.');
    renderCueList(); renderTimeline();
    return true;
  } catch(err) { showToast('Save failed: '+err.message,true); return false; }
  finally {
    BUSY=false; updateStatus();
  }
}

async function triggerRender() {
  if(RENDERING || BUSY || GENERATING || LOADING || !CURRENT.work_dir) return;
  if(hasChanges() && !(await saveAll())) return;
  RENDERING=true; updateStatus();
  try {
    await api('/api/render', {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({work_dir:CURRENT.work_dir, report_path:CURRENT.report_path})});
    document.getElementById('logDrawer').style.display='block';
    showToast('Render started from saved edits.');
    await pollRender();
  } catch(err) { RENDERING=false; updateStatus(); showToast(err.message,true); }
}

async function pollRender() {
  try {
    const st=await api('/api/render/status');
    const wasRunning=RENDERING; RENDERING=st.running; updateStatus();
    const box=document.getElementById('renderLogs');
    box.textContent=(st.logs || []).join('\n');
    const elapsed=st.started_at ? Math.round((st.finished_at || Date.now()/1000)-st.started_at) : 0;
    const stage=(st.logs || []).filter(l=>l.startsWith('[Studio]')).at(-1) || 'Preparing render';
    document.getElementById('renderSummary').textContent=st.running ? `${stage} · ${elapsed}s elapsed` : st.returncode===0 ? `Render complete · ${elapsed}s` : st.returncode!==null ? 'Render failed. Review the log and retry.' : 'No render in progress';
    if(st.running) { document.getElementById('logDrawer').style.display='block'; setTimeout(pollRender,1500); }
    else if(st.returncode===0 && st.output) {
      const link=document.createElement('a'); link.textContent='Open rendered video'; link.href='/api/video?path='+encodeURIComponent(st.output); link.target='_blank'; link.rel='noopener'; link.style.color='#9dbbff';
      document.getElementById('renderSummary').append(' · ',link);
      if(wasRunning) {
        showToast('Render complete. Your exported video is ready.');
        if(st.work_dir===CURRENT.work_dir) { CURRENT.dub_video_path=st.output; if(VIDEO_MODE==='dub') loadVideoSource(videoEl.currentTime || 0); }
      }
    } else if(wasRunning && st.returncode!==null) showToast('Render failed. Open the render log for details.',true);
  } catch(err) {
    showToast('Cannot read render status: '+err.message,true);
    if(RENDERING) setTimeout(pollRender,3000);
  }
}

function fitTimeline(selection=false) {
  const cue=CUES.find(c=>String(c.id)===String(SELECTED_CUE_ID));
  const span=selection && cue ? Math.max(2,cue.end-cue.start+2) : Math.max(1,CURRENT.total_duration);
  PX_PER_SEC=Math.max(.01,(document.getElementById('tlScroll').clientWidth-130)/span);
  adjustZoom(1);
  document.getElementById('tlScroll').scrollLeft=selection && cue ? Math.max(0,(cue.start-1)*PX_PER_SEC) : 0;
}
function jumpToTime() {
  const value=document.getElementById('jumpTime').value.trim();
  if(!/^\d+(?::[0-5]?\d){0,2}(?:\.\d+)?$/.test(value)) return showToast('Enter seconds, mm:ss, or hh:mm:ss.',true);
  const t=value.split(':').reduce((a,v)=>a*60+Number(v),0);
  videoEl.currentTime=Math.min(t,videoEl.duration || CURRENT.total_duration);
  document.getElementById('tlScroll').scrollLeft=Math.max(0,t*PX_PER_SEC-100);
}
window.addEventListener('beforeunload',e=>{if(hasChanges()){e.preventDefault();e.returnValue='';}});
videoEl.addEventListener('ratechange',()=>{swapAudio.playbackRate=videoEl.playbackRate;});
videoEl.addEventListener('error',()=>showToast('Video could not be loaded. Check the source file or try the other video mode.',true));
document.addEventListener('keydown',e=>{
  const dialog=['unsavedDialog','castModalBg'].map(id=>document.getElementById(id)).find(el=>el.style.display==='flex');
  if(dialog) {
    if(e.key==='Escape') { if(dialog.id==='unsavedDialog') resolveUnsaved('cancel'); else closeCastModal(); }
    if(e.key==='Tab') {
      const items=Array.from(dialog.querySelectorAll('button:not(:disabled),select:not(:disabled)'));
      const first=items[0],last=items.at(-1);
      if(e.shiftKey && document.activeElement===first){e.preventDefault();last.focus();}
      else if(!e.shiftKey && document.activeElement===last){e.preventDefault();first.focus();}
    }
    return;
  }
  if((e.ctrlKey || e.metaKey) && e.key.toLowerCase()==='s'){e.preventDefault();saveAll();return;}
  if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)) return;
  if((e.ctrlKey || e.metaKey) && e.key.toLowerCase()==='z'){e.preventDefault();undoEdit();}
  if(e.code==='Space'){e.preventDefault();togglePlayPause();}
  if(e.key==='ArrowDown'){e.preventDefault();stepCue(1);}
  if(e.key==='ArrowUp'){e.preventDefault();stepCue(-1);}
});
document.querySelectorAll('.splitter').forEach(handle=>{
  const workspace=document.querySelector('.workspace');
  function resize(delta) {
    const panels=['.monitor-pane','.table-pane'].map(s=>document.querySelector(s));
    const widths=panels.map(p=>p.getBoundingClientRect().width), i=Number(handle.dataset.split);
    delta=Math.max(240-widths[i],Math.min(widths[i+1]-240,delta));
    widths[i]+=delta; widths[i+1]-=delta;
    workspace.style.gridTemplateColumns=`${widths[0]}fr 6px ${widths[1]}fr`;
  }
  handle.addEventListener('pointerdown',e=>{
    handle.setPointerCapture(e.pointerId);let x=e.clientX;
    handle.onpointermove=ev=>{resize(ev.clientX-x);x=ev.clientX;};
    handle.onpointerup=()=>handle.onpointermove=null;
    handle.onpointercancel=()=>handle.onpointermove=null;
  });
  handle.addEventListener('keydown',e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();resize(e.key==='ArrowLeft'?-20:20);}});
});
init().catch(err=>{showToast('Could not load Studio: '+err.message,true);document.getElementById('saveStatus').textContent='Connection failed · Reload to retry';});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(HTML_PAGE)


def main():
    parser = argparse.ArgumentParser(description="VOXCPM2 Cue Voice Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    print(f"Starting VOXCPM2 Cue Voice Studio on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
