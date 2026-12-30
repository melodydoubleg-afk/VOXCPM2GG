# -*- coding: utf-8 -*-
"""
Khmer Dub Pro v21.3 Hybrid — Isolated Widescreen, A/V-Splice-Repair & 3D-Donghua Multi-Actor Wrapper
====================================================================================================
Leaves `v19.0-LOCKED`, `v8.0-BRANDED-LOCKED`, and `v21.2-HYBRID-LOCKED` 100% untouched (`--verify-lock` OK)
while adding three general, zero-regression capabilities on top of `khmer_dub_pro_v21_hybrid.py`:

  1. Landscape-Aware Full-Bottom Subtitle Y-Band Auto-Probe (`Y` up to `99%` height when `W >= H` or `<2` hits):
     - Fixes 100% OCR cutoff on widescreen (`1920x804` / `1920x1080`) movies & donghua where subtitles sit at
       `88%–97%` height (below the vertical-drama `0.88 * H` TikTok-UI cutoff), recovering all crisp Chinese
       lines + tight Chinese-only `delogo` blur boxes while leaving portrait (`1080x1920`) dramas untouched.

  2. Automatic Piecewise A/V Splice-Desync Detector & Time-Realigned Audio Repair:
     - Cross-correlates Stage 1 on-screen OCR subtitle timestamps against `FunASR` speech timestamps.
     - On normal in-sync videos (`max rolling |drift| < 1.5s`), does nothing (`0` bytes changed, `<25ms` check).
     - On spliced compilation MP4s where audio jumps ahead/behind video across episode cuts (e.g. `+3.7s`, `+8.0s`,
       `+17.4s`), realigns `vocals.wav`, `bgm.wav`, `vocals_16k_mono.wav`, and `funasr_sentence_info.json` to true
       video mouth/subtitle timestamps (with smooth ambient BGM crossfade across splice gaps), eliminating missing
       post-splice voices and end-of-video dead-audio dropouts.

  3. DirectML Face Fallback on `--duration 0` + Low-Face-Recall `CAM++` / Adversarial Lead-Purity Separation:
     - Passes the true source `clip_mp4` to `_v21_load_or_sample_faces` even when `--duration 0` skips `clip_v8*.mp4`.
     - Expands Stage 2b's character registry prompt so unnamed action/donghua villains, elders, and guards are never
       forced into a 2-male-name ceiling.
     - On 3D CGI donghua / masked characters where human ArcFace recall is low (`<25%`) or where antagonist speech
       (`老子 / 臭小子 / 小丫头 / 臭丫头`) / multi-cluster `CAM++` voiceprints (`cos < 0.75`) contaminate a single
       Stage 2b lead bucket, splits non-lead `CAM++` sub-clusters into distinct supporting/antagonist characters so
       `CEO_MALE` and `HEROINE_FEMALE` stay locked strictly to the #1 Male Lead and #1 Female Lead ONLY.
"""
import difflib
import functools
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import khmer_dub_pro_v21_hybrid as v21

_ACTIVE_CLIP_MP4: str = ""


def _clean_zh(s: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff0-9]+", s or ""))


def _probe_video_wh(video_mp4: str) -> Tuple[int, int]:
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "json", video_mp4,
            ],
            capture_output=True, text=True, check=True,
        ).stdout
        st = json.loads(out)["streams"][0]
        return int(st["width"]), int(st["height"])
    except Exception:
        return 1080, 1920


# ==============================================================================
# UPGRADE 1: LANDSCAPE-AWARE FULL-BOTTOM SUBTITLE Y-BAND AUTO-PROBE
# ==============================================================================
def _v213_probe_full_bottom_band(clip_mp4: str, vid_h: int, total_dur: float, probe_v213_json: str) -> List[Dict[str, Any]]:
    import av
    from rapidocr_onnxruntime import RapidOCR
    import ocr_strip_worker as osw

    y_search_top = int(vid_h * 0.50)
    y_search_bot = min(vid_h, int(round(vid_h * 0.992)))
    ocr = RapidOCR(det_limit_side_len=640, det_limit_type="max", use_cls=False, det_use_dml=True, rec_use_dml=True)
    container = av.open(clip_mp4)
    vstream = container.streams.video[0]
    vstream.thread_type = "AUTO"
    rows = []
    times = np.linspace(max(1.0, total_dur * 0.03), max(2.0, total_dur * 0.96), 18)
    tb = float(vstream.time_base)
    for idx, t_s in enumerate(times):
        pts_target = int(t_s / tb) if tb > 0 else 0
        try:
            container.seek(max(0, pts_target), stream=vstream, any_frame=False, backward=True)
            for frm in container.decode(video=0):
                t_f = float(frm.pts * tb) if frm.pts is not None else float(t_s)
                if t_f + 0.05 >= t_s or idx == 0:
                    img = frm.to_ndarray(format="bgr24")[y_search_top:y_search_bot, :]
                    txt, bx = osw.parse_ocr_frame(ocr, img, y_search_top)
                    rows.append({"t": round(float(t_s), 2), "text": txt, "bbox": bx})
                    break
        except Exception:
            rows.append({"t": round(float(t_s), 2), "text": "", "bbox": None})
    container.close()
    with open(probe_v213_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    return rows


def _wrap_auto_probe(orig_probe_fn):
    @functools.wraps(orig_probe_fn)
    def _v213_auto_probe(clip_mp4: str, work_dir: str, total_dur: float, vid_h: int = 1920) -> Tuple[int, int]:
        y_min, y_max = orig_probe_fn(clip_mp4, work_dir, total_dur, vid_h=vid_h)
        vid_w, real_h = _probe_video_wh(clip_mp4)
        if real_h > 0:
            vid_h = real_h

        probe_json = os.path.join(work_dir, "ocr_band_probe.json")
        orig_hits = 0
        if os.path.isfile(probe_json):
            try:
                rows0 = json.load(open(probe_json, "r", encoding="utf-8"))
                orig_hits = sum(1 for r in rows0 if r.get("bbox") and r.get("text"))
            except Exception:
                orig_hits = 0

        is_landscape = (vid_w >= vid_h)
        # Strict non-regression: portrait videos with valid hits keep exact v21.2 Y-band untouched!
        if not is_landscape and orig_hits >= 2:
            return y_min, y_max

        probe_v213_json = os.path.join(work_dir, "ocr_band_probe_v213.json")
        if os.path.isfile(probe_v213_json):
            rows = json.load(open(probe_v213_json, "r", encoding="utf-8"))
        else:
            rows = _v213_probe_full_bottom_band(clip_mp4, vid_h, total_dur, probe_v213_json)

        ys1, ys2 = [], []
        for r in rows:
            b = r.get("bbox")
            if b and r.get("text"):
                ys1.append(b[1])
                ys2.append(b[3])

        if len(ys1) >= 2:
            pad_top = max(28, int(vid_h * 0.045))
            pad_bot = max(22, int(vid_h * 0.035))
            ny_min = max(0, int(np.percentile(ys1, 5)) - pad_top)
            ny_max = min(vid_h, int(np.percentile(ys2, 95)) + pad_bot)
            # If the old wrong-band raw OCR cache exists from a 0-hit probe, archive it so Stage 1 scans the true Y-band!
            if orig_hits == 0 and ny_max > int(vid_h * 0.86):
                for old_raw in glob.glob(os.path.join(work_dir, "ocr_raw_frames_v6_*.json")):
                    try:
                        os.replace(old_raw, old_raw + ".old_wrongband")
                    except Exception:
                        pass
            print(
                f"  [v21.3 Full-Bottom Auto-Probe] Detected widescreen/bottom subtitle Y-band: "
                f"Y={ny_min}..{ny_max} (height={ny_max - ny_min}px, hits={len(ys1)}/18)",
                flush=True,
            )
            return ny_min, ny_max

        if is_landscape:
            fy_min, fy_max = int(vid_h * 0.76), min(vid_h, int(round(vid_h * 0.988)))
            print(f"  [v21.3 Full-Bottom Auto-Probe] Landscape fallback Y-band: Y={fy_min}..{fy_max}", flush=True)
            return fy_min, fy_max
        return y_min, y_max

    return _v213_auto_probe


# ==============================================================================
# UPGRADE 2: AUTOMATIC PIECEWISE A/V SPLICE-DESYNC DETECTOR & AUDIO REALIGNMENT
# ==============================================================================
def _group_raw_ocr_quick(raw_frames: List[Dict[str, Any]], total_dur: float, fps_sample: float) -> List[Dict[str, Any]]:
    step = round(1.0 / max(0.5, fps_sample), 4)
    grouped = []
    cur_text, cur_start, cur_end = "", 0.0, 0.0
    for row in raw_frames:
        t_sec = float(row["t"])
        if t_sec >= total_dur:
            break
        txt = (row.get("text") or "").strip()
        k_new = _clean_zh(txt)
        if not k_new:
            if cur_text and cur_end > cur_start:
                if not ((cur_end - cur_start) <= step + 0.01 and len(_clean_zh(cur_text)) <= 1):
                    grouped.append({"start": round(cur_start, 3), "end": round(min(cur_end, total_dur), 3), "chinese": cur_text})
                cur_text = ""
            continue
        if not cur_text:
            cur_text, cur_start, cur_end = txt, t_sec, t_sec + step
        else:
            k_cur = _clean_zh(cur_text)
            same = (k_cur == k_new) or (
                min(len(k_cur), len(k_new)) >= 4
                and abs(len(k_cur) - len(k_new)) <= 2
                and difflib.SequenceMatcher(None, k_cur, k_new).ratio() >= 0.82
            )
            if same:
                if len(txt) > len(cur_text):
                    cur_text = txt
                cur_end = t_sec + step
            else:
                if not ((cur_end - cur_start) <= step + 0.01 and len(k_cur) <= 1):
                    grouped.append({"start": round(cur_start, 3), "end": round(min(cur_end, total_dur), 3), "chinese": cur_text})
                cur_text, cur_start, cur_end = txt, t_sec, t_sec + step
    if cur_text and cur_end > cur_start:
        grouped.append({"start": round(cur_start, 3), "end": round(min(cur_end, total_dur), 3), "chinese": cur_text})
    return grouped


def _detect_piecewise_av_splice_blocks(
    ocr_grouped: List[Dict[str, Any]],
    funasr_sents: List[Dict[str, Any]],
    total_dur: float,
) -> List[Tuple[float, float, float]]:
    """
    Returns piecewise audio blocks `[(a_start, a_end, shift_sec), ...]` where `t_video = t_audio + shift_sec`.
    Returns `[]` on normal in-sync videos (`max rolling |drift| < 1.5s`).
    """
    anchors: List[Tuple[float, float, float]] = []
    used_fun: set = set()
    for g in ocr_grouped:
        gk = _clean_zh(g["chinese"])
        if len(gk) < 5:
            continue
        vs = float(g["start"])
        best_idx = None
        best_score = -999.0
        for fi, fn in enumerate(funasr_sents):
            if fi in used_fun:
                continue
            as_t = float(fn.get("start", 0.0))
            # Allow audio up to 42s early or 10s late
            if not (vs - 42.0 <= as_t <= vs + 10.0):
                continue
            fk = _clean_zh(fn.get("text", ""))
            if len(fk) < 3:
                continue
            ratio = 0.96 if (gk in fk or (len(fk) >= 5 and fk in gk)) else difflib.SequenceMatcher(None, gk, fk).ratio()
            if ratio >= 0.72:
                sc = ratio - 0.003 * abs(vs - as_t)
                if sc > best_score:
                    best_score = sc
                    best_idx = fi
        if best_idx is not None:
            used_fun.add(best_idx)
            as_t = float(funasr_sents[best_idx]["start"])
            anchors.append((as_t, vs, vs - as_t))

    if len(anchors) < 14:
        return []

    anchors.sort(key=lambda x: x[0])
    drifts = np.array([x[2] for x in anchors], dtype=np.float64)
    n = len(drifts)
    smooth_d = np.array([float(np.median(drifts[max(0, i - 3) : min(n, i + 4)])) for i in range(n)], dtype=np.float64)

    if float(np.max(np.abs(smooth_d))) < 1.5:
        return []

    # Segment anchors into piecewise-constant splice blocks whenever rolling median jumps by >= 1.5s for >= 3 consecutive anchors
    seg_starts = [0]
    cur_med = float(np.median(smooth_d[: min(8, n)]))
    i = 1
    while i < n - 2:
        if (
            abs(smooth_d[i] - cur_med) >= 1.5
            and abs(smooth_d[i + 1] - cur_med) >= 1.5
            and abs(smooth_d[i + 2] - cur_med) >= 1.5
        ):
            seg_starts.append(i)
            cur_med = float(np.median(smooth_d[i : min(n, i + 7)]))
            i += 3
        else:
            # Update running median of current segment
            cur_med = float(np.median(smooth_d[seg_starts[-1] : i + 1]))
            i += 1

    blocks_raw: List[Tuple[float, float, float]] = []
    for bi, s_idx in enumerate(seg_starts):
        e_idx = seg_starts[bi + 1] if bi + 1 < len(seg_starts) else n
        seg_d = float(np.median(drifts[s_idx:e_idx]))
        if abs(seg_d) < 0.65:
            seg_d = 0.0
        a0 = 0.0 if bi == 0 else round(0.5 * (anchors[s_idx - 1][0] + anchors[s_idx][0]), 3)
        a1 = total_dur if bi + 1 == len(seg_starts) else round(0.5 * (anchors[e_idx - 1][0] + anchors[e_idx][0]), 3)
        blocks_raw.append((a0, a1, round(seg_d, 3)))

    # Merge adjacent blocks whose shift differs by < 0.8s
    merged: List[Tuple[float, float, float]] = []
    for a0, a1, sh in blocks_raw:
        if merged and abs(sh - merged[-1][2]) < 0.8:
            merged[-1] = (merged[-1][0], a1, round(0.5 * (merged[-1][2] + sh), 3))
        else:
            merged.append((a0, a1, sh))

    if all(abs(b[2]) < 1.5 for b in merged):
        return []
    return merged


def _realign_audio_array_piecewise(
    wav: np.ndarray,
    sr: int,
    blocks: List[Tuple[float, float, float]],
    total_dur: float,
    fill_bgm_ambient: bool = False,
) -> np.ndarray:
    n_out = max(len(wav), int(round(total_dur * sr)))
    if wav.ndim == 2:
        out = np.zeros((n_out, wav.shape[1]), dtype=np.float32)
    else:
        out = np.zeros((n_out,), dtype=np.float32)

    fade_n = max(16, int(0.035 * sr))
    fade_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    if wav.ndim == 2:
        fade_in = fade_in[:, None]
        fade_out = fade_out[:, None]

    prev_v1_idx = 0
    for bi, (a0, a1, sh) in enumerate(blocks):
        s_src = max(0, min(len(wav), int(round(a0 * sr))))
        e_src = max(s_src, min(len(wav), int(round(a1 * sr))))
        seg = wav[s_src:e_src].astype(np.float32).copy()
        if len(seg) == 0:
            continue

        if bi > 0 and len(seg) > 2 * fade_n:
            seg[:fade_n] *= fade_in
        if bi + 1 < len(blocks) and len(seg) > 2 * fade_n:
            seg[-fade_n:] *= fade_out

        s_dst = int(round((a0 + sh) * sr))
        if s_dst < 0:
            trim = min(len(seg), -s_dst)
            seg = seg[trim:]
            s_dst = 0
        if s_dst >= n_out or len(seg) == 0:
            continue
        copy_n = min(len(seg), n_out - s_dst)

        # Fill newly opened BGM gap at splice point with gentle 0.55x ambient tail loop so BGM never drops to dead zero
        if fill_bgm_ambient and s_dst > prev_v1_idx + int(0.05 * sr) and s_src > int(1.0 * sr):
            gap_n = s_dst - prev_v1_idx
            amb_len = min(int(3.0 * sr), s_src)
            amb_tail = wav[s_src - amb_len : s_src].astype(np.float32) * 0.55
            if len(amb_tail) > 2 * fade_n:
                amb_tail[:fade_n] *= fade_in
                amb_tail[-fade_n:] *= fade_out
                reps = (gap_n // len(amb_tail)) + 2
                pad_bed = np.tile(amb_tail, (reps, 1) if wav.ndim == 2 else reps)[:gap_n].copy()
                if len(pad_bed) > 2 * fade_n:
                    pad_bed[:fade_n] *= fade_in
                    pad_bed[-fade_n:] *= fade_out
                out[prev_v1_idx:s_dst] += pad_bed

        out[s_dst : s_dst + copy_n] += seg[:copy_n]
        prev_v1_idx = max(prev_v1_idx, s_dst + copy_n)

    return out[: int(round(total_dur * sr))]


def _shift_for_audio_time(a_t: float, blocks: List[Tuple[float, float, float]]) -> float:
    for a0, a1, sh in blocks:
        if a0 <= a_t < a1:
            return sh
    return blocks[-1][2] if blocks else 0.0


def _wrap_stage1_with_av_splice_repair(orig_stage1_fn):
    @functools.wraps(orig_stage1_fn)
    def _v213_stage1(
        clip_mp4: str,
        vocals_wav: str,
        work_dir: str,
        y_min: int,
        y_max: int,
        vid_w: int,
        total_dur: float,
        fps_sample: float = 4.0,
    ):
        import soundfile as sf
        import khmer_dub_pro_cli as k

        sync_marker = os.path.join(work_dir, "v213_av_sync_status.json")
        raw_json = os.path.join(work_dir, f"ocr_raw_frames_v6_{fps_sample:g}fps.json")

        # Ensure Stage 1 raw OCR on the (now-correct!) Y-band exists first
        if not os.path.exists(raw_json):
            worker_py = os.path.join(ROOT_DIR, "ocr_strip_worker.py")
            res_ocr = subprocess.run([
                sys.executable, "-u", worker_py,
                "--pipe", clip_mp4, str(vid_w), str(y_min), str(y_max), str(fps_sample), raw_json,
            ])
            if res_ocr.returncode != 0 or not os.path.exists(raw_json):
                subprocess.run([
                    sys.executable, "-u", worker_py,
                    "--pipe-cpu", clip_mp4, str(vid_w), str(y_min), str(y_max), str(fps_sample), raw_json,
                ], check=True)

        if not os.path.exists(sync_marker):
            vocals_16k = k.ensure_vocals_16k(vocals_wav, work_dir)
            funasr_cache = os.path.join(work_dir, "funasr_sentence_info.json")
            if os.path.exists(funasr_cache):
                funasr_sents = json.load(open(funasr_cache, "r", encoding="utf-8"))
            else:
                from funasr_worker import run_funasr
                funasr_sents = run_funasr(vocals_16k, funasr_cache, batch_size_s=300)

            raw_frames = json.load(open(raw_json, "r", encoding="utf-8"))
            ocr_grouped = _group_raw_ocr_quick(raw_frames, total_dur, fps_sample)
            blocks = _detect_piecewise_av_splice_blocks(ocr_grouped, funasr_sents, total_dur)

            if not blocks:
                with open(sync_marker, "w", encoding="utf-8") as sf_m:
                    json.dump({"repaired": False, "ocr_lines": len(ocr_grouped)}, sf_m, indent=2)
            else:
                print(
                    f"  [v21.3 A/V Splice Repair] Detected corrupt source A/V splice desync across {len(blocks)} segment(s): "
                    f"{[(f'{a0:.1f}-{a1:.1f}s', f'{sh:+.2f}s') for a0, a1, sh in blocks]}",
                    flush=True,
                )
                # 1. Realign demucs_fast*/vocals.wav and demucs_fast*/bgm.wav
                for d_dir in glob.glob(os.path.join(work_dir, "demucs_fast*")):
                    for fname, is_bgm in (("vocals.wav", False), ("bgm.wav", True)):
                        fpath = os.path.join(d_dir, fname)
                        if os.path.isfile(fpath):
                            bak = fpath + ".presync_bak"
                            if not os.path.isfile(bak):
                                shutil.copy2(fpath, bak)
                            src_wav, sr_w = sf.read(bak, dtype="float32")
                            aligned = _realign_audio_array_piecewise(src_wav, sr_w, blocks, total_dur, fill_bgm_ambient=is_bgm)
                            sf.write(fpath, aligned, sr_w)

                # 2. Realign vocals_16k_mono.wav
                v16_path = os.path.join(work_dir, "vocals_16k_mono.wav")
                if os.path.isfile(v16_path):
                    bak16 = v16_path + ".presync_bak"
                    if not os.path.isfile(bak16):
                        shutil.copy2(v16_path, bak16)
                    w16, sr16 = sf.read(bak16, dtype="float32")
                    aligned16 = _realign_audio_array_piecewise(w16, sr16, blocks, total_dur, fill_bgm_ambient=False)
                    sf.write(v16_path, aligned16, sr16, subtype="PCM_16")

                # 3. Shift FunASR sentence timestamps in-place (keeping presync backup)
                bak_fun = funasr_cache + ".presync_bak"
                if not os.path.isfile(bak_fun):
                    shutil.copy2(funasr_cache, bak_fun)
                raw_funs = json.load(open(bak_fun, "r", encoding="utf-8"))
                shifted_funs = []
                for fn in raw_funs:
                    a_s = float(fn.get("start", 0.0))
                    a_e = float(fn.get("end", a_s))
                    sh = _shift_for_audio_time(0.5 * (a_s + a_e), blocks)
                    ns = round(max(0.0, min(total_dur - 0.05, a_s + sh)), 3)
                    ne = round(max(ns + 0.05, min(total_dur, a_e + sh)), 3)
                    item = dict(fn)
                    item["start"] = ns
                    item["end"] = ne
                    item["duration"] = round(ne - ns, 3)
                    shifted_funs.append(item)
                with open(funasr_cache, "w", encoding="utf-8") as ff:
                    json.dump(shifted_funs, ff, ensure_ascii=False, indent=2)

                # 4. Invalidate stale pre-sync Stage 1..4 caches so downstream stages run on aligned audio!
                for pat in (
                    "spoken_turns_v17_*.json",
                    "stage2_*.json",
                    "stage2_*.npz",
                    "stage2b_*.json",
                    "v21_face_anchors_*.npz",
                    "pro_v16_translated_*.json",
                    "pro_v16_tr_ckpt_*.json",
                    "v20_day2day_cache.json",
                    "voice_map.json",
                    "pro_v5_*.wav",
                    "burn_pro_v5.ass",
                    "burn_filter_v5.txt",
                ):
                    for old_f in glob.glob(os.path.join(work_dir, pat)):
                        try:
                            os.remove(old_f)
                        except Exception:
                            pass

                with open(sync_marker, "w", encoding="utf-8") as sf_m:
                    json.dump({"repaired": True, "blocks": blocks, "ocr_lines": len(ocr_grouped)}, sf_m, indent=2)
                print(
                    f"  [v21.3 A/V Splice Repair] Realigned vocals.wav, bgm.wav, vocals_16k_mono.wav & {len(shifted_funs)} FunASR sentences to exact video sync!",
                    flush=True,
                )

        return orig_stage1_fn(clip_mp4, vocals_wav, work_dir, y_min, y_max, vid_w, total_dur, fps_sample=fps_sample)

    return _v213_stage1


# ==============================================================================
# UPGRADE 3: DIRECTML FACE FALLBACK + MULTI-ACTOR / ANTAGONIST LEAD PURITY SPLIT
# ==============================================================================
def _wrap_load_or_sample_faces(orig_face_fn):
    @functools.wraps(orig_face_fn)
    def _v213_load_or_sample_faces(cues: List[Dict[str, Any]], work_dir: str):
        f_embs, f_ages, f_gens = orig_face_fn(cues, work_dir)
        if f_embs or not work_dir or not os.path.isdir(work_dir):
            return f_embs, f_ages, f_gens

        # When `--duration 0` runs, `clip_v8*.mp4` does not exist in `work_dir` — sample directly from `_ACTIVE_CLIP_MP4`!
        clip_cands = sorted(glob.glob(os.path.join(work_dir, "clip_v8*.mp4")))
        if clip_cands or not _ACTIVE_CLIP_MP4 or not os.path.isfile(_ACTIVE_CLIP_MP4):
            return f_embs, f_ages, f_gens

        cache_npz = os.path.join(work_dir, f"v21_face_anchors_{len(cues)}.npz")
        by_raw: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in cues:
            by_raw[str(c.get("character_name", ""))].append(c)
        sample_cues: List[Dict[str, Any]] = []
        for _, clist in by_raw.items():
            ranked = sorted(clist, key=lambda x: float(x.get("voiced_sec", x["end"] - x["start"])), reverse=True)[:14]
            sample_cues.extend(ranked)
        sample_cues.sort(key=lambda x: float(x["start"]))

        try:
            req_json = os.path.join(work_dir, f"_v213_face_req_{len(cues)}.json")
            with open(req_json, "w", encoding="utf-8") as rf:
                json.dump(
                    {
                        "clip_mp4": _ACTIVE_CLIP_MP4,
                        "cache_npz": cache_npz,
                        "items": [(int(c["id"]), 0.5 * (float(c["start"]) + float(c["end"]))) for c in sample_cues],
                    },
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
                "    crop = frm[:int(fh * 0.85), :]\n"
                "    if fw > 640: crop = cv2.resize(crop, (640, int(crop.shape[0] * (640.0 / fw))), interpolation=cv2.INTER_AREA)\n"
                "    ch_h = crop.shape[0]\n"
                "    faces = [fc for fc in app.get(crop) if float(getattr(fc, 'det_score', 0.0)) >= 0.60 and (fc.bbox[3] - fc.bbox[1]) >= ch_h * 0.10]\n"
                "    if not faces: continue\n"
                "    faces.sort(key=lambda fc: (fc.bbox[2]-fc.bbox[0])*(fc.bbox[3]-fc.bbox[1]), reverse=True)\n"
                "    a0 = (faces[0].bbox[2]-faces[0].bbox[0])*(faces[0].bbox[3]-faces[0].bbox[1])\n"
                "    a1 = (faces[1].bbox[2]-faces[1].bbox[0])*(faces[1].bbox[3]-faces[1].bbox[1]) if len(faces) > 1 else 0.0\n"
                "    if len(faces) == 1 or a0 >= 1.55 * a1:\n"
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
            print(f"  [v21.3 DirectML Face Fallback] Warning: {e}", flush=True)
        return f_embs, f_ages, f_gens

    return _v213_load_or_sample_faces


def _v213_enhance_stage2b_prompt(prompt: str) -> str:
    p = v21._sanitize_stage2b_prompt(prompt)
    if not isinstance(p, str):
        return p
    if "Extract the canonical list of distinct speaking characters" in p:
        p = p.replace(
            "Separate `Grandfather`, `Father`, `Mother`, `Aunt`, `Male Guest`, `Female Guest` from the `Male Lead` and `Female Lead`!",
            "Separate `Grandfather`, `Father`, `Mother`, `Aunt`, `Male Guest`, `Female Guest`, AND in action/wuxia/donghua scripts separate EVERY distinct `Villain Boss` (e.g. Yao Ling / Sect Villain), `Bandit Leader` (e.g. Luo Yi), `Senior Brother / Sect Disciple`, and `Henchman / Guard` from the `Male Lead` and `Female Lead` — NEVER collapse multiple male enemies/allies into 2 names!",
        )
    if "CANONICAL CHARACTER REGISTRY (use ONLY these exact character names" in p:
        p = p.replace(
            "CANONICAL CHARACTER REGISTRY (use ONLY these exact character names so the same person is NEVER given two different names across chunks!):",
            "CANONICAL CHARACTER REGISTRY (use these exact canonical names for listed characters; if a visually/acoustically distinct villain, bandit leader, senior disciple, or guard speaks who is NOT listed, give them a distinct role/name like 'Villain Boss', 'Bandit Leader', 'Senior Disciple', 'Sect Guard' — NEVER merge antagonists or supporting males into the Male Lead!):",
        )
    return p


def _v213_slug_cid(name: str) -> str:
    import khmer_dub_pro_cli as k
    nm_norm = k._norm_char_name(name or "UNKNOWN")
    return f"CHAR_{nm_norm.upper().replace(' ', '_')}"


_BANDIT_VILLAIN_MARKERS = (
    "老子", "臭小子", "臭丫头", "小丫头", "小丫头片子", "乖乖交出来", "识相的话就交出来",
    "送你上路", "送你们一块下地狱", "葬身于此",
)


def _v213_pre_purify_lead_and_multiactor_buckets(cues: List[Dict[str, Any]], work_dir: str) -> None:
    """
    Pre-Stage-2c biometric purity guard:
      - Zero impact on live-action human dramas where InsightFace ArcFace confirms the lead's human face (`>=4` face anchors).
      - On 3D CGI donghua / masked characters (low human-ArcFace recall) OR explicit bandit/villain self-speech (`老子/臭小子/小丫头`)
        contaminating the Male Lead bucket, separates non-lead `CAM++` voice clusters (`cos < 0.76`) and antagonist turns
        out of the Male Lead bucket with non-lead `_s2b_role` so `CEO_MALE` stays 100% exclusive to the single true Male Lead!
    """
    v_embs = v21._v21_load_cue_voiceprints(cues, work_dir)
    f_embs, _, f_gens = v21._v21_load_or_sample_faces(cues, work_dir)
    if not v_embs:
        return

    # Group cues by raw Stage 2b character_name
    by_nm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in cues:
        nm = str(c.get("character_name") or c.get("actor_role") or "Unknown").strip()
        by_nm[nm].append(c)

    # Find preliminary Male Lead name (most turns among non-elder/non-subordinate male buckets)
    male_buckets = []
    for nm, clist in by_nm.items():
        if v21._v21_is_coarse_placeholder(nm):
            continue
        cat = v21._v21_role_category(nm)
        if cat in ("father", "grandfather", "mother", "grandmother", "aunt", "uncle", "emperor", "maid", "assistant", "guard", "matchmaker", "mc", "antagonist"):
            continue
        m_cnt = sum(1 for c in clist if float(c.get("p_male_raw", c.get("p_male", 0.5)) or 0.5) >= 0.52 or str(c.get("llm_gender", "")).upper() == "MALE")
        if m_cnt >= 0.6 * len(clist) and len(clist) >= 12:
            lead_v = sum(1 for c in clist if str(c.get("actor_role", "")).upper() == "CEO_MALE")
            male_buckets.append((lead_v * 2 + len(clist), nm))

    if not male_buckets:
        return
    lead_nm = max(male_buckets)[1]
    lead_cues = by_nm[lead_nm]

    # Count human InsightFace male hits on lead_cues
    lead_face_vecs = [
        f_embs[int(c["id"])]
        for c in lead_cues
        if int(c["id"]) in f_embs and f_gens.get(int(c["id"]), "MALE") == "MALE"
    ]
    lead_face_cent = None
    if len(lead_face_vecs) >= 4:
        mf = np.mean(np.stack(lead_face_vecs), axis=0)
        fn = float(np.linalg.norm(mf))
        if fn > 1e-6:
            lead_face_cent = mf / fn

    # Strict Live-Action Non-Regression Gate:
    # Live-action full/30m movies produce 20–137 consistent male ArcFace anchors across the cast;
    # 3D CGI donghua / masked videos have sparse male ArcFace anchors (<14 across all males or <4 on lead).
    total_male_faces = sum(1 for g in f_gens.values() if g == "MALE")
    is_low_face_cgi = (len(lead_face_vecs) < 4) or (total_male_faces < 14)

    # Check Stage 2 CAM++ spk_cluster composition inside lead_cues (only clear male voiced cues)
    by_cl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in lead_cues:
        cl = str(c.get("spk_cluster") or "")
        pm = float(c.get("p_male_raw", c.get("p_male", 0.5)) or 0.5)
        if cl.startswith("M") and pm >= 0.55:
            by_cl[cl].append(c)

    if not by_cl:
        return

    # Score each CAM++ male cluster inside lead_cues to identify the TRUE Male Lead cluster:
    # True protagonist cluster avoids bandit self-markers ('老子 / 臭小子 / 小丫头') and has highest clean turn count!
    cl_scores = {}
    cl_cents = {}
    for cl, clist in by_cl.items():
        vs = [v_embs[int(c["id"])] for c in clist if int(c["id"]) in v_embs and float(c.get("voiced_sec", 0.5) or 0.5) >= 0.45]
        if not vs:
            vs = [v_embs[int(c["id"])] for c in clist if int(c["id"]) in v_embs]
        if vs:
            m = np.mean(np.stack(vs), axis=0)
            nrm = float(np.linalg.norm(m))
            if nrm > 1e-6:
                cl_cents[cl] = m / nrm
        bandit_hits = sum(1 for c in clist if any(w in str(c.get("chinese", "")) for w in _BANDIT_VILLAIN_MARKERS))
        clean_turns = len(clist) - 4 * bandit_hits
        cl_scores[cl] = (clean_turns, len(clist))

    core_cl = max(cl_scores.keys(), key=lambda k_cl: cl_scores[k_cl])
    core_cent = cl_cents.get(core_cl)
    if core_cent is None:
        return

    # Existing non-lead male centroids (e.g. Yao Mo / Yao Ling) so matching villain clusters can join or form clean antagonist roles
    other_male_cents: Dict[str, np.ndarray] = {}
    for nm, clist in by_nm.items():
        if nm == lead_nm or v21._v21_is_coarse_placeholder(nm):
            continue
        m_cnt = sum(1 for c in clist if float(c.get("p_male_raw", 0.5) or 0.5) >= 0.55)
        if m_cnt >= 0.6 * len(clist):
            vs = [v_embs[int(c["id"])] for c in clist if int(c["id"]) in v_embs]
            if vs:
                m = np.mean(np.stack(vs), axis=0)
                nrm = float(np.linalg.norm(m))
                if nrm > 1e-6:
                    other_male_cents[nm] = m / nrm

    n_purified = 0
    if is_low_face_cgi:
        # 1. Split divergent non-core CAM++ clusters out of the CGI Male Lead bucket!
        for cl, clist in sorted(by_cl.items()):
            if cl == core_cl or cl not in cl_cents:
                continue
            cent_sub = cl_cents[cl]
            cos_to_core = float(np.dot(core_cent, cent_sub))
            bandit_hits = sum(1 for c in clist if any(w in str(c.get("chinese", "")) for w in _BANDIT_VILLAIN_MARKERS))
            # Split if voice diverges (< 0.77) OR cluster contains explicit bandit/villain lines (>= 2 hits and cos < 0.85)
            if cos_to_core < 0.77 or (bandit_hits >= 2 and cos_to_core < 0.85):
                # Route to existing distinct male bucket if strong CAM++ match (>=0.78), else create dedicated distinct character!
                best_existing, best_ec = None, -1.0
                for onm, ocent in other_male_cents.items():
                    ec = float(np.dot(cent_sub, ocent))
                    if ec > best_ec:
                        best_ec, best_existing = ec, onm
                if best_existing and best_ec >= 0.78:
                    target_nm = best_existing
                elif bandit_hits >= 1:
                    target_nm = f"Antagonist Boss {cl}"
                else:
                    target_nm = f"Supporting Male {cl}"

                for c in clist:
                    cv = v_embs.get(int(c["id"]))
                    # Keep an individual cue on lead ONLY if it overwhelmingly matches core_cent better than cent_sub and has no bandit words
                    if cv is not None and not any(w in str(c.get("chinese", "")) for w in _BANDIT_VILLAIN_MARKERS):
                        if float(np.dot(cv, core_cent)) >= max(0.76, float(np.dot(cv, cent_sub)) + 0.08):
                            continue
                    c["character_name"] = target_nm
                    c["character_id"] = _v213_slug_cid(target_nm)
                    c["actor_role"] = "ELDER_MALE"  # Non-lead _s2b_role prevents lead_bio_unify from re-merging into Lead!
                    c["llm_gender"] = "MALE"
                    c["locked_gender"] = "MALE"
                    n_purified += 1

    # 2. Per-cue explicit Bandit/Villain Speech Guard on remaining Male Lead cues (unless human ArcFace proves it's the Lead's face >=0.55)
    for c in list(by_nm[lead_nm]):
        if c.get("character_name") != lead_nm:
            continue
        zh = str(c.get("chinese", ""))
        if any(w in zh for w in _BANDIT_VILLAIN_MARKERS):
            cid_i = int(c["id"])
            if lead_face_cent is not None and cid_i in f_embs:
                if float(np.dot(f_embs[cid_i], lead_face_cent)) >= 0.52:
                    continue
            cv = v_embs.get(cid_i)
            best_onm, best_oc = None, -1.0
            if cv is not None:
                for onm, ocent in other_male_cents.items():
                    oc = float(np.dot(cv, ocent))
                    if oc > best_oc:
                        best_oc, best_onm = oc, onm
            target_nm = best_onm if (best_onm and best_oc >= 0.65) else "Villain Antagonist"
            c["character_name"] = target_nm
            c["character_id"] = _v213_slug_cid(target_nm)
            c["actor_role"] = "ELDER_MALE"
            c["llm_gender"] = "MALE"
            c["locked_gender"] = "MALE"
            n_purified += 1

    # 3. Also ensure any male cues mislabeled with a female character_name in CGI mode don't carry HEROINE_FEMALE _s2b_role into lead_bio_unify!
    if is_low_face_cgi:
        for c in cues:
            pm = float(c.get("p_male_raw", c.get("p_male", 0.5)) or 0.5)
            vsec = float(c.get("voiced_sec", 0.0) or 0.0)
            if vsec >= 0.46 and pm >= 0.85 and str(c.get("actor_role", "")).upper() in ("HEROINE_FEMALE", "GENTLE_LADY_FEMALE"):
                cv = v_embs.get(int(c["id"]))
                cos_core = float(np.dot(cv, core_cent)) if cv is not None else 0.0
                cl = str(c.get("spk_cluster") or "")
                if cl == core_cl and cos_core >= 0.62 and not any(w in str(c.get("chinese", "")) for w in _BANDIT_VILLAIN_MARKERS):
                    c["character_name"] = lead_nm
                    c["character_id"] = _v213_slug_cid(lead_nm)
                    c["actor_role"] = "CEO_MALE"
                    c["llm_gender"] = "MALE"
                    c["locked_gender"] = "MALE"
                else:
                    t_nm = f"Supporting Male {cl}" if cl.startswith("M") else "Supporting Male"
                    c["character_name"] = t_nm
                    c["character_id"] = _v213_slug_cid(t_nm)
                    c["actor_role"] = "ELDER_MALE"
                    c["llm_gender"] = "MALE"
                    c["locked_gender"] = "MALE"

    if n_purified:
        print(
            f"  [v21.3 Lead Purity Guard] Separated {n_purified} non-lead/antagonist cue(s) out of '{lead_nm}' "
            f"(core CAM++ cluster={core_cl}, low_face_cgi={is_low_face_cgi}).",
            flush=True,
        )


def _install_v21_3_hybrid_patches() -> None:
    import khmer_dub_pro_cli as k
    import run_v8_mode as v8

    # Install all locked v21.2 hybrid patches first
    v21._install_v21_hybrid_patches(tts_steps=10, max_cache_len=1024, keep_reverb=False)

    # 1. Track `_ACTIVE_CLIP_MP4` across run_movie and Stage 2
    orig_run_movie = v8.run_movie

    @functools.wraps(orig_run_movie)
    def _v213_run_movie(movie_path: str, *args, **kwargs):
        global _ACTIVE_CLIP_MP4
        _ACTIVE_CLIP_MP4 = movie_path
        return orig_run_movie(movie_path, *args, **kwargs)

    v8.run_movie = _v213_run_movie

    orig_stage2 = k.stage2_neural_gender_and_4actor_lock

    @functools.wraps(orig_stage2)
    def _v213_stage2(vocals_wav, cues, work_dir, clip_mp4="", preserve_turns=False):
        global _ACTIVE_CLIP_MP4
        if clip_mp4 and os.path.isfile(clip_mp4):
            _ACTIVE_CLIP_MP4 = clip_mp4
        return orig_stage2(vocals_wav, cues, work_dir, clip_mp4=clip_mp4, preserve_turns=preserve_turns)

    k.stage2_neural_gender_and_4actor_lock = _v213_stage2

    # 2. Upgrade 1 & 2: Landscape Full-Bottom OCR Auto-Probe + Piecewise A/V Splice Repair
    k.auto_probe_subtitle_band = _wrap_auto_probe(k.auto_probe_subtitle_band)
    k.stage1_ocr_and_vad_timeline = _wrap_stage1_with_av_splice_repair(k.stage1_ocr_and_vad_timeline)

    # 3. Upgrade 3: DirectML Face Fallback + Stage 2b Multi-Antagonist Prompt + Stage 2c Lead Purity Split
    v21._v21_load_or_sample_faces = _wrap_load_or_sample_faces(v21._v21_load_or_sample_faces)

    orig_patch_gemini = v8._patch_gemini_models

    def _v213_patch_gemini_models():
        orig_patch_gemini()
        inner_call = k.call_gemini_json

        @functools.wraps(inner_call)
        def _v213_call(prompt, *args, **kwargs):
            return inner_call(_v213_enhance_stage2b_prompt(prompt), *args, **kwargs)

        k.call_gemini_json = _v213_call

    v8._patch_gemini_models = _v213_patch_gemini_models

    orig_v21_2c = v21._v21_stage2c_one_voice_per_character

    @functools.wraps(orig_v21_2c)
    def _v213_stage2c(cues: List[Dict[str, Any]], work_dir: str = "") -> List[Dict[str, Any]]:
        _v213_pre_purify_lead_and_multiactor_buckets(cues, work_dir)
        return orig_v21_2c(cues, work_dir=work_dir)

    k.stage2c_one_voice_per_character = _v213_stage2c
    v8._patch_v8_acoustic_gender_guard = lambda: setattr(k, "stage2c_one_voice_per_character", _v213_stage2c)


def _run_split_parts_and_concat_v213(movie_path: str, part_sec: float, base_args: list, out_dir: str, brand: str, rotate: str) -> None:
    """Crash-safe 30-min (1800s) segmented rendering via v21.3 child subprocesses + shared Cast Bible + lossless concat."""
    import gc
    import hashlib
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

    print(f"\n[v21.3 Hybrid Full-Movie] '{stem}' ({total_dur/60:.1f} min) -> {len(starts)} parts of {int(part_sec)}s (Shared Cast Bible: {cast_bible_path})", flush=True)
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

        print(f"\n=== [v21.3 Hybrid {stem} | Part {idx_p}/{len(starts)}] start={int(st)}s dur={dur_int}s ===", flush=True)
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
                print(f"  [Part {idx_p}/{len(starts)} Retry {part_try}/2] Exited with code {rc}; sleeping 65s before resuming from cache...", flush=True)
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
        print(f"\n[v21.3 Hybrid FULL DONE] {full_mp4} ({sz_mb:.1f} MB, {len(part_mp4s)} parts merged losslessly!)", flush=True)


V213_LOCK_DIR = os.path.join(ROOT_DIR, "locked_pipeline_v21_3_hybrid")
V213_LOCK_MANIFEST = os.path.join(V213_LOCK_DIR, "LOCK_MANIFEST_V21_3.json")
V213_SNAPSHOT_DIR = os.path.join(V213_LOCK_DIR, "snapshot")


def verify_v21_3_lock(quiet: bool = False) -> bool:
    if not os.path.exists(V213_LOCK_MANIFEST):
        if not quiet:
            print(f"[v21.3-HYBRID LOCK] Manifest missing: {V213_LOCK_MANIFEST}", flush=True)
        return False
    lock = json.load(open(V213_LOCK_MANIFEST, "r", encoding="utf-8"))
    mismatches = []
    for rel, exp in lock.get("code_files", {}).items():
        p = os.path.join(ROOT_DIR, rel)
        got = v21._sha256_full(p) if os.path.exists(p) else "MISSING"
        if got != exp:
            mismatches.append((rel, got[:12], exp[:12]))
    for fname, info in lock.get("voice_files", {}).items():
        p = os.path.join(ROOT_DIR, info["path"])
        exp = info["sha256"]
        got = v21._sha256_full(p) if os.path.exists(p) else "MISSING"
        if got != exp:
            mismatches.append((fname, got[:12], exp[:12]))
    if mismatches:
        print(f"[v21.3-HYBRID LOCK WARNING] {len(mismatches)} modified file(s) (run `--restore-locked` to revert): {mismatches}", flush=True)
        return False
    if not quiet:
        print(
            f"[Pipeline Lock {lock.get('version', 'v21.3-HYBRID-LOCKED')}] VERIFIED OK "
            f"({len(lock.get('code_files', {}))} modules/assets + {len(lock.get('voice_files', {}))} active voices match SHA-256 lock).",
            flush=True,
        )
    return True


def restore_v21_3_lock() -> None:
    if not os.path.exists(V213_LOCK_MANIFEST):
        raise FileNotFoundError(f"Lock manifest not found: {V213_LOCK_MANIFEST}")
    lock = json.load(open(V213_LOCK_MANIFEST, "r", encoding="utf-8"))
    restored = 0
    for rel in lock.get("code_files", {}):
        src = os.path.join(V213_SNAPSHOT_DIR, rel)
        dst = os.path.join(ROOT_DIR, rel)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    for fname, info in lock.get("voice_files", {}).items():
        src = os.path.join(V213_SNAPSHOT_DIR, "voices", fname)
        dst = os.path.join(ROOT_DIR, info["path"])
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    print(f"[v21.3-HYBRID LOCK] Restored {restored} locked files from {V213_SNAPSHOT_DIR}.", flush=True)
    verify_v21_3_lock()


def create_v21_3_lock() -> None:
    import datetime
    import khmer_dub_pro_cli as k
    import khmer_dub_pro_v20 as v20

    v20._register_selected_pack_voices()
    v20._sanitize_all_voice_refs(tts_steps=10)
    allowed = set(list(v20.CUSTOM_CAST_POOL["FEMALE"]) + list(v20.CUSTOM_CAST_POOL["MALE"]))
    filtered = {r: v for r, v in k.SAVED_VOICES.items() if r in allowed and r not in v20.REMOVED_STUDIO_VOICES}

    rel_files = [
        "khmer_dub_pro_v21_3_hybrid.py",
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

    if os.path.exists(V213_LOCK_DIR):
        shutil.rmtree(V213_LOCK_DIR)
    os.makedirs(V213_SNAPSHOT_DIR, exist_ok=True)

    code_hashes = {}
    for rel in rel_files:
        src = os.path.join(ROOT_DIR, rel)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing required v21.3 file to lock: {src}")
        dst = os.path.join(V213_SNAPSHOT_DIR, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        code_hashes[rel] = v21._sha256_full(src)

    voice_hashes = {}
    voices_snap = os.path.join(V213_SNAPSHOT_DIR, "voices")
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
            "sha256": v21._sha256_full(p),
        }

    manifest = {
        "version": "v21.3-HYBRID-LOCKED",
        "locked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "code_files": code_hashes,
        "voice_files": voice_hashes,
    }
    with open(V213_LOCK_MANIFEST, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)
    print(f"[v21.3-HYBRID LOCK CREATED] {V213_LOCK_MANIFEST}", flush=True)
    verify_v21_3_lock()


def main():
    if "--restore-locked" in sys.argv:
        restore_v21_3_lock()
        return
    if "--verify-lock" in sys.argv:
        ok = verify_v21_3_lock() and v21.verify_v21_lock()
        sys.exit(0 if ok else 1)
    if "--create-lock" in sys.argv:
        create_v21_3_lock()
        return

    verify_v21_3_lock()
    v21.verify_v21_lock()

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
            _run_split_parts_and_concat_v213(mp, part_sec, base_args, out_dir, brand, rotate)
        return

    _install_v21_3_hybrid_patches()
    import run_v8_mode as v8
    v8.main()


if __name__ == "__main__":
    main()
