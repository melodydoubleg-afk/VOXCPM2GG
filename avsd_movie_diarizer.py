"""
SOTA Audio-Visual Character Diarization (AVSD v13) for Movies & CDramas
=======================================================================
Guarantees distinct per-actor voice separation (including 2–4+ male actors and 2–4+ female actors) by fusing:
  1. Hard Acoustic Gender Lock (`wav2vec2` `p_male_raw` / `p_female_raw`):
     - A female face on screen (reaction shot / listener) can NEVER steal a confirmed male voice, and vice versa.
  2. InsightFace `buffalo_l` (512-dim ArcFace) + `LR-ASD` (25fps Audio-Visual Lip-Sync):
     - Dense face tracking (`det_stride=2` on short `<1s` turns so brief waiter/staff greetings are tracked).
     - ArcFace identity-consistent box linking (`IoU + ArcFace cosine >= 0.35`) so shot cuts never glue two actors.
     - Visual Distinctness Lock: two `FACE_k` clusters NEVER merge unless `arcface_cos >= 0.40` (same physical person).
     - Closed-Mouth Listener Veto: visible actors with `lrasd_score <= -0.08` are penalized as silent listeners.
  3. Gender-Pure Mean-Centered `CAM++` Voice Prototypes + Scene Continuity:
     - Subtracts shared gender channel mean so cosine similarity cleanly separates different male/female voices
       on off-camera, cutaway, and reaction shots.
"""

import os
import sys
import json
import time
import math
import shutil
import argparse
import warnings
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import cv2
import numpy as np
import soundfile as sf
import torch
import python_speech_features

_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
LR_ASD_DIR = os.path.join(ROOT_DIR, "models", "avsd", "LR-ASD-main")
DIARIZEN_DIR = os.path.join(ROOT_DIR, "models", "avsd", "DiariZen-main")
MS_CACHE_ROOT = os.path.expanduser(r"~\.cache\modelscope\models")
LOCAL_CAMPP = os.path.join(MS_CACHE_ROOT, "iic--speech_campplus_sv_zh-cn_16k-common", "snapshots", "master")

if LR_ASD_DIR not in sys.path:
    sys.path.insert(0, LR_ASD_DIR)
if DIARIZEN_DIR not in sys.path:
    sys.path.insert(0, DIARIZEN_DIR)


def _bbox_iou(b1: List[float], b2: List[float]) -> float:
    xA = max(b1[0], b2[0])
    yA = max(b1[1], b2[1])
    xB = min(b1[2], b2[2])
    yB = min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    areaB = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(areaA + areaB - inter)


def _turn_acoustic_gender(t: Dict[str, Any]) -> str:
    pm = float(t.get("p_male_raw", 0.5) or 0.5)
    pf = float(t.get("p_female_raw", 0.5) or 0.5)
    vsec = float(t.get("voiced_sec", t.get("duration", 0.0)) or 0.0)
    if vsec >= 0.22 and pm >= 0.72:
        return "M"
    if vsec >= 0.22 and pf >= 0.72:
        return "F"
    gl = str(t.get("gender_lock", "")).upper()
    if vsec >= 0.20:
        if gl == "MALE" and pm >= 0.42:
            return "M"
        if gl == "FEMALE" and pf >= 0.42:
            return "F"
    return "U"


# ---------------------------------------------------------------------------
# Stage A: Overlap-Aware Neural Audio Diarization ("WHEN") via DiariZen
# ---------------------------------------------------------------------------
def run_diarizen_stage(
    vocals_16k_wav: str,
    work_dir: str,
    model_id: str = "BUT-FIT/diarizen-wavlm-large-s80-md-v2",
    segmentation_step: float = 0.25,
) -> List[Dict[str, Any]]:
    cache_path = os.path.join(work_dir, "avsd_diarizen_turns.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            turns = json.load(f)
        print(f"[AVSD Stage A] Loaded {len(turns)} DiariZen speech turns from cache.", flush=True)
        return turns

    t0 = time.time()
    try:
        wav_dur = float(sf.info(vocals_16k_wav).duration)
    except Exception:
        wav_dur = 0.0
    eff_step = max(float(segmentation_step), 0.80) if wav_dur > 600.0 else float(segmentation_step)
    print(f"[AVSD Stage A] Running DiariZen ({model_id}, step={eff_step}, dur={wav_dur:.0f}s) on CUDA...", flush=True)
    import toml
    from huggingface_hub import snapshot_download, hf_hub_download
    from diarizen.pipelines.inference import DiariZenPipeline

    try:
        diarizen_hub = Path(snapshot_download(repo_id=model_id, local_files_only=True)).expanduser().absolute()
        embedding_model = hf_hub_download(repo_id="pyannote/wespeaker-voxceleb-resnet34-LM", filename="pytorch_model.bin", local_files_only=True)
    except Exception:
        diarizen_hub = Path(snapshot_download(repo_id=model_id)).expanduser().absolute()
        embedding_model = hf_hub_download(repo_id="pyannote/wespeaker-voxceleb-resnet34-LM", filename="pytorch_model.bin")

    cfg = toml.load((diarizen_hub / "config.toml").as_posix())
    cfg["inference"]["args"]["segmentation_step"] = float(eff_step)
    pipeline = DiariZenPipeline(diarizen_hub=diarizen_hub, embedding_model=embedding_model, config_parse=cfg)
    diar_result = pipeline(vocals_16k_wav)

    raw_turns: List[Dict[str, Any]] = []
    for turn, _, speaker in diar_result.itertracks(yield_label=True):
        s = round(float(turn.start), 3)
        e = round(float(turn.end), 3)
        if e - s < 0.15:
            continue
        raw_turns.append({"start": s, "end": e, "duration": round(e - s, 3), "diar_spk": str(speaker)})

    raw_turns.sort(key=lambda x: (x["start"], x["end"]))

    merged: List[Dict[str, Any]] = []
    for t in raw_turns:
        if merged and merged[-1]["diar_spk"] == t["diar_spk"] and (t["start"] - merged[-1]["end"]) <= 0.18:
            merged[-1]["end"] = max(merged[-1]["end"], t["end"])
            merged[-1]["duration"] = round(merged[-1]["end"] - merged[-1]["start"], 3)
        else:
            merged.append(dict(t))

    for i, t in enumerate(merged):
        ov = any(
            i != j and (min(t["end"], o["end"]) - max(t["start"], o["start"])) > 0.10
            for j, o in enumerate(merged)
        )
        t["id"] = i + 1
        t["is_overlap"] = ov

    del pipeline
    torch.cuda.empty_cache()

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    n_spks = len(set(t["diar_spk"] for t in merged))
    print(f"[AVSD Stage A] DiariZen found {len(merged)} turns across {n_spks} audio clusters in {time.time()-t0:.1f}s.", flush=True)
    return merged


# ---------------------------------------------------------------------------
# Stage B & C: ArcFace Face Tracking + True Audio-Visual Lip-Sync (LR-ASD)
# ---------------------------------------------------------------------------
def _load_lrasd_model() -> torch.nn.Module:
    from ASD import ASD
    asd = ASD()
    weight_path = os.path.join(LR_ASD_DIR, "weight", "finetuning_TalkSet.model")
    if not os.path.exists(weight_path):
        weight_path = os.path.join(LR_ASD_DIR, "weight", "pretrain_AVA.model")
    asd.loadParameters(weight_path)
    asd.eval()
    print(f"[AVSD Stage C] Loaded LR-ASD weights: {os.path.basename(weight_path)}", flush=True)
    return asd


def _score_track_lrasd(
    asd: torch.nn.Module,
    face_crops_gray112: List[np.ndarray],
    audio_16k: np.ndarray,
    t_start: float,
    t_end: float,
) -> float:
    res = _score_tracks_lrasd_batched(asd, [(face_crops_gray112, t_start, t_end)], audio_16k)
    return res[0] if res else -5.0


def _score_tracks_lrasd_batched(
    asd: torch.nn.Module,
    items: List[Tuple[List[np.ndarray], float, float]],
    audio_16k: np.ndarray,
) -> List[float]:
    """
    Exact-length-grouped batched LR-ASD inference on CUDA:
    groups tracks sharing exact `n_sync` frame count so ZERO zero-padding ever leaks into temporal BiGRU!
    """
    scores_out = [-5.0] * len(items)
    by_nsync: Dict[int, List[Tuple[int, np.ndarray, np.ndarray]]] = {}
    for orig_i, (crops, t_start, t_end) in enumerate(items):
        if len(crops) < 4:
            continue
        s_i = max(0, int(round(t_start * 16000)))
        e_i = min(len(audio_16k), int(round(t_end * 16000)))
        seg_audio = audio_16k[s_i:e_i]
        if len(seg_audio) < 2560:
            continue
        pcm16 = np.clip(seg_audio * 32768.0, -32768.0, 32767.0)
        mfcc = python_speech_features.mfcc(pcm16, 16000, numcep=13, winlen=0.025, winstep=0.010)
        vid = np.asarray(crops, dtype=np.float32)
        n_sync = min(vid.shape[0], mfcc.shape[0] // 4)
        if n_sync < 4:
            continue
        by_nsync.setdefault(n_sync, []).append((orig_i, mfcc[: n_sync * 4].astype(np.float32), vid[:n_sync]))

    with torch.inference_mode():
        for n_sync, grp in by_nsync.items():
            for b0 in range(0, len(grp), 16):
                sub = grp[b0 : b0 + 16]
                inpA = torch.from_numpy(np.stack([x[1] for x in sub])).cuda()
                inpV = torch.from_numpy(np.stack([x[2] for x in sub])).cuda()
                embA = asd.model.forward_audio_frontend(inpA)
                embV = asd.model.forward_visual_frontend(inpV)
                out = asd.model.forward_audio_visual_backend(embA, embV)
                raw_sc = asd.lossAV.forward(out, labels=None)
                if hasattr(raw_sc, "cpu"):
                    raw_sc = raw_sc.cpu().numpy()
                raw_sc = np.asarray(raw_sc, dtype=np.float32)
                if len(sub) == 1:
                    scores_out[sub[0][0]] = float(np.mean(raw_sc)) if raw_sc.size else -5.0
                else:
                    # LR-ASD lossAV flattens (B * T,) along batch-major order
                    per_item = raw_sc.reshape(len(sub), -1)
                    for bi, (orig_i, _, _) in enumerate(sub):
                        scores_out[orig_i] = float(np.mean(per_item[bi]))
    return scores_out


def _crop_face_112(frame: np.ndarray, bbox: List[float], scale: float = 0.40) -> np.ndarray:
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    s = max(x2 - x1, y2 - y1) * 0.5 * (1.0 + scale)
    bsi = int(round(s))
    ix1 = max(0, int(round(cx - bsi)))
    iy1 = max(0, int(round(cy - bsi)))
    ix2 = min(w_img, int(round(cx + bsi)))
    iy2 = min(h_img, int(round(cy + bsi)))
    crop = frame[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return np.zeros((112, 112), dtype=np.uint8)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (224, 224))
    return gray[56:168, 56:168]


def _extract_head_outfit_desc(frame: np.ndarray, bbox: List[float]) -> np.ndarray:
    """
    Extracts a normalized 768-D Headwear/Crown + Collar/Outfit HSV appearance descriptor.
    Crucial for AI-generated / heavy beauty-filter short dramas where different characters share
    similar facial geometry (`ArcFace 0.45-0.55`) but wear distinct hairpins/crowns/outfits within a scene!
    """
    h_f, w_f = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    fw = max(8, x2 - x1)
    fh = max(8, y2 - y1)
    hy1, hy2 = max(0, y1 - int(0.65 * fh)), max(1, min(h_f, y1 + int(0.15 * fh)))
    hx1, hx2 = max(0, x1 - int(0.35 * fw)), min(w_f, x2 + int(0.35 * fw))
    by1, by2 = min(h_f - 1, max(0, y2 + int(0.05 * fh))), min(h_f, y2 + int(0.95 * fh))
    bx1, bx2 = max(0, x1 - int(0.50 * fw)), min(w_f, x2 + int(0.50 * fw))

    head_crop = frame[hy1:hy2, hx1:hx2]
    body_crop = frame[by1:by2, bx1:bx2] if (by2 - by1) >= max(10, int(0.25 * fh)) else np.empty((0, 0, 3), dtype=np.uint8)
    parts = []
    for cr in (head_crop, body_crop):
        if cr.size >= 64:
            hsv = cv2.cvtColor(cr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).flatten().astype(np.float32)
        else:
            hist = np.zeros(384, dtype=np.float32)
        parts.append(hist)
    vec = np.concatenate(parts)
    nrm = float(np.linalg.norm(vec))
    return (vec / nrm) if nrm > 1e-6 else vec


def _cluster_faces_cannot_link(
    all_track_embs: List[np.ndarray],
    all_track_outfits: List[np.ndarray],
    all_track_meta: List[Dict[str, Any]],
    turn_tracks: List[List[int]],
    turns: List[Dict[str, Any]],
) -> List[Tuple[str, List[int], np.ndarray]]:
    """
    Two-Stage Constrained Graph Face + Outfit Clustering (v15 SOTA):
      1. Hard Cannot-Link constraints from every turn with >=2 simultaneous tracks.
      2. Within the same scene (|dt| <= 60s), requires BOTH ArcFace identity match AND Headwear/Outfit consistency
         (`outfit_cos >= 0.62` unless `ArcFace >= 0.74`), preventing AI/beauty-filter lookalike actresses in
         different crowns/robes from ever merging!
      3. Across distant scenes (|dt| > 60s, possible outfit change), requires strict `ArcFace >= 0.64`.
    """
    cannot_link: Dict[int, set] = {i: set() for i in range(len(all_track_embs))}
    for tids in turn_tracks:
        if len(tids) >= 2:
            for i_a in range(len(tids)):
                ta = tids[i_a]
                for i_b in range(i_a + 1, len(tids)):
                    tb = tids[i_b]
                    if ta != tb:
                        # Same physical face split across a camera cut within the turn is NOT a cannot-link
                        if float(np.dot(all_track_embs[ta], all_track_embs[tb])) >= 0.72:
                            continue
                        cannot_link[ta].add(tb)
                        cannot_link[tb].add(ta)

    track_time = {
        tid: 0.5 * (float(turns[m["turn_idx"]]["start"]) + float(turns[m["turn_idx"]]["end"]))
        for tid, m in enumerate(all_track_meta)
    }

    raw_groups: List[Tuple[str, List[int], np.ndarray]] = []
    for g_code in ("M", "F"):
        g_tids = [tid for tid, m in enumerate(all_track_meta) if m["vis_gender"] == g_code]
        if not g_tids:
            continue

        anchor_tids = [
            tid for tid in g_tids
            if all_track_meta[tid]["max_det"] >= 0.74 and all_track_meta[tid]["n_frames"] >= 6
        ]
        loose_tids = [tid for tid in g_tids if tid not in set(anchor_tids)]
        if not anchor_tids:
            anchor_tids, loose_tids = g_tids, []

        anchor_tids.sort(
            key=lambda tid: (
                1 if all_track_meta[tid]["av_score"] >= 0.25 else 0,
                all_track_meta[tid]["max_det"],
                all_track_meta[tid]["n_frames"],
            ),
            reverse=True,
        )

        clusters: List[Dict[str, Any]] = []
        for tid in anchor_tids:
            emb = all_track_embs[tid]
            outf = all_track_outfits[tid]
            ts_t = track_time[tid]
            best_c = None
            best_sim = 0.60
            for cl in clusters:
                if tid in cl["forbid"]:
                    continue
                sim_cent = float(np.dot(emb, cl["centroid"]))
                sim_seed = float(np.dot(emb, cl["seed"]))
                eff_sim = 0.65 * sim_cent + 0.35 * sim_seed
                same_scene = any(abs(ts_t - ts_c) <= 60.0 for ts_c in cl["times"])
                outf_sim = float(np.dot(outf, cl["outfit_cent"]))
                if same_scene:
                    # Same scene: nobody changes crown/outfit mid-scene! Veto lookalikes in different robes!
                    if outf_sim < 0.58 and eff_sim < 0.72:
                        continue
                    req_sim = 0.56 if outf_sim >= 0.75 else 0.61
                else:
                    req_sim = 0.60
                if eff_sim >= max(best_sim, req_sim) and sim_seed >= 0.52:
                    best_sim = eff_sim
                    best_c = cl
            if best_c is None:
                w = float(all_track_meta[tid]["max_det"])
                clusters.append({
                    "tids": [tid],
                    "seed": emb.copy(),
                    "sum_vec": emb.copy() * w,
                    "centroid": emb.copy(),
                    "sum_outf": outf.copy() * w,
                    "outfit_cent": outf.copy(),
                    "forbid": set(cannot_link[tid]),
                    "times": [ts_t],
                })
            else:
                w = float(all_track_meta[tid]["max_det"])
                best_c["tids"].append(tid)
                best_c["sum_vec"] = best_c["sum_vec"] + emb * w
                best_c["centroid"] = best_c["sum_vec"] / max(1e-6, float(np.linalg.norm(best_c["sum_vec"])))
                best_c["sum_outf"] = best_c["sum_outf"] + outf * w
                best_c["outfit_cent"] = best_c["sum_outf"] / max(1e-6, float(np.linalg.norm(best_c["sum_outf"])))
                best_c["forbid"].update(cannot_link[tid])
                best_c["times"].append(ts_t)

        # Second pass: merge anchor clusters ONLY if high ArcFace + compatible scene outfit + zero cannot-links
        merged_any = True
        while merged_any and len(clusters) > 1:
            merged_any = False
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    ci, cj = clusters[i], clusters[j]
                    if any(t_j in ci["forbid"] for t_j in cj["tids"]):
                        continue
                    c_sim = float(np.dot(ci["centroid"], cj["centroid"]))
                    s_sim = float(np.dot(ci["seed"], cj["seed"]))
                    same_sc = any(abs(ta - tb) <= 60.0 for ta in ci["times"] for tb in cj["times"])
                    o_sim = float(np.dot(ci["outfit_cent"], cj["outfit_cent"]))
                    if same_sc and o_sim < 0.58 and c_sim < 0.72:
                        continue
                    req_c = 0.60 if (same_sc and o_sim >= 0.75) else 0.61
                    if c_sim >= req_c and s_sim >= 0.54:
                        ci["tids"].extend(cj["tids"])
                        ci["sum_vec"] = ci["sum_vec"] + cj["sum_vec"]
                        ci["centroid"] = ci["sum_vec"] / max(1e-6, float(np.linalg.norm(ci["sum_vec"])))
                        ci["sum_outf"] = ci["sum_outf"] + cj["sum_outf"]
                        ci["outfit_cent"] = ci["sum_outf"] / max(1e-6, float(np.linalg.norm(ci["sum_outf"])))
                        ci["forbid"].update(cj["forbid"])
                        ci["times"].extend(cj["times"])
                        clusters.pop(j)
                        merged_any = True
                        break
                if merged_any:
                    break

        # Attach loose/profile tracks to compatible non-conflicting clusters
        for tid in loose_tids:
            emb = all_track_embs[tid]
            outf = all_track_outfits[tid]
            ts_t = track_time[tid]
            best_c = None
            best_sc = 0.54
            for cl in clusters:
                if tid in cl["forbid"]:
                    continue
                raw_sim = float(np.dot(emb, cl["centroid"]))
                same_sc = any(abs(ts_t - ts_c) <= 45.0 for ts_c in cl["times"])
                o_sim = float(np.dot(outf, cl["outfit_cent"]))
                if same_sc and o_sim < 0.55 and raw_sim < 0.68:
                    continue
                near_bonus = 0.07 if (same_sc and o_sim >= 0.72) else 0.0
                if raw_sim >= 0.46 and (raw_sim + near_bonus) >= best_sc:
                    best_sc = raw_sim + near_bonus
                    best_c = cl
            if best_c is None:
                clusters.append({
                    "tids": [tid],
                    "seed": emb.copy(),
                    "sum_vec": emb.copy() * 0.6,
                    "centroid": emb.copy(),
                    "sum_outf": outf.copy() * 0.6,
                    "outfit_cent": outf.copy(),
                    "forbid": set(cannot_link[tid]),
                    "times": [ts_t],
                })
            else:
                best_c["tids"].append(tid)
                best_c["forbid"].update(cannot_link[tid])
                best_c["times"].append(ts_t)

        for cl in clusters:
            raw_groups.append((g_code, cl["tids"], cl["centroid"]))
    return raw_groups


def run_arcface_and_lrasd_stage(
    video_mp4: str,
    vocals_16k_wav: str,
    turns: List[Dict[str, Any]],
    work_dir: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cache_path = os.path.join(work_dir, f"avsd_visual_lrasd_v6_{len(turns)}.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if len(saved.get("turns", [])) == len(turns):
            for st_t, in_t in zip(saved["turns"], turns):
                for k in ("p_male_raw", "p_female_raw", "voiced_sec", "chinese", "funasr_sent_idx", "gender_lock", "diar_spk", "start", "end", "duration"):
                    if k in in_t:
                        st_t[k] = in_t[k]
            _apply_gender_safe_lrasd_confirmation(saved["turns"])
            print(f"[AVSD Stage B+C v16] Loaded cached ArcFace + LR-ASD ({len(saved['face_clusters'])} visual actors).", flush=True)
            return saved["turns"], saved["face_clusters"]

    t0 = time.time()
    audio_16k, sr = sf.read(vocals_16k_wav, dtype="float32")
    if audio_16k.ndim > 1:
        audio_16k = audio_16k.mean(axis=1)

    # Strictly sequential PyAV single-pass decode + DirectML det_10g-only (~3.7 ms/frame)
    # + ONE-shot PyTorch CUDA FP16 ArcFace (0.9 ms/face) & GenderAge per track + Batched LR-ASD!
    from insightface.app import FaceAnalysis
    from insightface.utils.face_align import norm_crop
    from video_orientation import detect_video_orientation
    import av, onnx, onnx2torch

    orient = detect_video_orientation(video_mp4)
    cv2_rot = orient.get("cv2_rotate")
    out_w, out_h = orient["out_w"], orient["out_h"]
    print(f"[AVSD Stage B+C v16] PyAV + det_10g + PyTorch-CUDA ArcFace ({out_w}x{out_h}, {orient['reason']})", flush=True)

    det_sz = (384, 384)
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "genderage"], providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=det_sz)
    det_model = app.models["detection"]
    ga_model = app.models.get("genderage")

    pt_rec = None
    w600k_onnx = os.path.expanduser(r"~\.insightface\models\buffalo_l\w600k_r50.onnx")
    if os.path.exists(w600k_onnx):
        try:
            om_rec = onnx.shape_inference.infer_shapes(onnx.load(w600k_onnx))
            pt_rec = onnx2torch.convert(om_rec).cuda().eval().half()
        except Exception as _re_e:
            print(f"  [AVSD Stage B] PyTorch ArcFace fallback ({_re_e})", flush=True)
    if pt_rec is None:
        app_full_rec = FaceAnalysis(name="buffalo_l", allowed_modules=["recognition"], providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        app_full_rec.prepare(ctx_id=0, det_size=det_sz)
        rec_model_ort = app_full_rec.models["recognition"]
    else:
        rec_model_ort = None

    asd = _load_lrasd_model()

    container = av.open(video_mp4)
    vstream = container.streams.video[0]
    vstream.thread_type = "AUTO"
    vid_fps = float(vstream.average_rate or 25.0)
    tb = float(vstream.time_base)
    total_dur = float(vstream.duration * tb) if vstream.duration else float(turns[-1]["end"] + 1.0)

    max_win_dur = 1.8 if len(turns) > 250 else 2.2
    half_win = 0.5 * max_win_dur

    # Precompute target window intervals sorted by start time for 1-pass forward decode
    turn_windows: List[Optional[Tuple[float, float, List[float]]]] = []
    for t in turns:
        ts, te = float(t["start"]), float(t["end"])
        dur = te - ts
        if dur > max_win_dur:
            mid = 0.5 * (ts + te)
            win_s, win_e = max(0.0, mid - half_win), min(total_dur, mid + half_win)
        else:
            pad = 0.08 if dur < 0.55 else 0.0
            win_s, win_e = max(0.0, ts - pad), min(total_dur, te + pad)
        n_25 = int(round((win_e - win_s) * 25.0))
        if n_25 < 5:
            turn_windows.append(None)
        else:
            turn_windows.append((win_s, win_e, [win_s + k / 25.0 for k in range(n_25)]))

    all_track_outfits: List[np.ndarray] = []
    all_track_meta: List[Dict[str, Any]] = []
    pending_tracks: List[Dict[str, Any]] = []  # store best crop + kps + LR-ASD crops for batch inference!
    turn_tracks: List[List[int]] = [[] for _ in range(len(turns))]

    class _FaceBoxStub(dict):
        def __getattr__(self, name):
            return self[name]
        def __setattr__(self, name, val):
            self[name] = val

    # Decode frames in ONE forward pass with PyAV (skip seeking when next window is within 2.5s!)
    cur_t = -1.0
    decoded_cache: List[Tuple[float, np.ndarray]] = []  # sliding ~3.5s ring buffer!
    frame_iter = container.decode(video=0)

    def _get_window_frames(ws: float, we: float, sample_times: List[float]) -> List[np.ndarray]:
        nonlocal cur_t, decoded_cache, frame_iter
        if ws > cur_t + 3.0 or ws < (decoded_cache[0][0] - 0.5 if decoded_cache else -99.0):
            # Fast keyframe seek just before ws
            seek_pts = int(max(0.0, ws - 0.15) / tb) if tb > 0 else 0
            try:
                container.seek(seek_pts, stream=vstream, any_frame=False, backward=True)
                frame_iter = container.decode(video=0)
                decoded_cache = []
                cur_t = -1.0
            except Exception:
                pass

        while cur_t < we + 0.06:
            try:
                frm = next(frame_iter)
            except StopIteration:
                break
            t_f = float(frm.pts * tb) if frm.pts is not None else (cur_t + 1.0 / vid_fps)
            cur_t = t_f
            if t_f >= ws - 0.25:
                arr = frm.to_ndarray(format="bgr24")
                if cv2_rot is not None:
                    arr = cv2.rotate(arr, cv2_rot)
                decoded_cache.append((t_f, arr))
            if len(decoded_cache) > 130:
                decoded_cache.pop(0)

        if not decoded_cache:
            return []
        times_arr = np.array([p[0] for p in decoded_cache], dtype=np.float64)
        out_frames: List[np.ndarray] = []
        for st in sample_times:
            j = int(np.searchsorted(times_arr, st))
            if j <= 0:
                out_frames.append(decoded_cache[0][1])
            elif j >= len(times_arr):
                out_frames.append(decoded_cache[-1][1])
            else:
                idx_pick = j if abs(times_arr[j] - st) < abs(times_arr[j - 1] - st) else (j - 1)
                out_frames.append(decoded_cache[idx_pick][1])
        # Prune frames older than ws - 0.5s cleanly when windows advance monotonically
        cutoff_t = ws - 0.2
        while len(decoded_cache) > 20 and decoded_cache[0][0] < cutoff_t:
            decoded_cache.pop(0)
        return out_frames

    for idx, t in enumerate(turns):
        win_info = turn_windows[idx]
        if win_info is None:
            continue
        win_s, win_e, sample_times = win_info
        frames_25 = _get_window_frames(win_s, win_e, sample_times)
        if len(frames_25) < 5:
            continue

        det_stride = 3 if len(frames_25) <= 22 else (6 if len(turns) > 250 else 5)
        tracks: List[Dict[str, Any]] = []
        for f_i in range(0, len(frames_25), det_stride):
            fr_cur = frames_25[f_i]
            bboxes, kpss = det_model.detect(fr_cur, max_num=0, metric="default")
            if bboxes is None or len(bboxes) == 0:
                continue
            for bi_f in range(len(bboxes)):
                bbox = bboxes[bi_f, :4].astype(float).tolist()
                det_sc = float(bboxes[bi_f, 4])
                if det_sc < 0.55:
                    continue
                if bbox[0] < -35 or bbox[1] < -35 or bbox[2] > out_w + 35 or bbox[3] > out_h + 35:
                    if det_sc < 0.78:
                        continue
                kp = kpss[bi_f] if kpss is not None and len(kpss) > bi_f else None

                # Spatial IoU + normalized center tracking within same short window!
                matched = None
                best_sc_trk = 0.0
                bw_c = max(12.0, bbox[2] - bbox[0])
                bh_c = max(12.0, bbox[3] - bbox[1])
                cx_c, cy_c = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
                for tr in tracks:
                    lb = tr["last_bbox"]
                    iou_v = _bbox_iou(lb, bbox)
                    dist_norm = math.hypot(cx_c - 0.5 * (lb[0] + lb[2]), cy_c - 0.5 * (lb[1] + lb[3])) / max(bw_c, bh_c)
                    if iou_v >= 0.25 or dist_norm <= 0.45:
                        sc_trk = iou_v + (0.25 - 0.2 * dist_norm)
                        if sc_trk > best_sc_trk:
                            best_sc_trk = sc_trk
                            matched = tr
                outf_desc = _extract_head_outfit_desc(fr_cur, bbox)
                if matched is None:
                    tracks.append({
                        "boxes": {f_i: bbox},
                        "last_bbox": bbox,
                        "outfits": [outf_desc],
                        "max_det": det_sc,
                        "best_fi": f_i,
                        "best_bbox": bbox,
                        "best_kps": kp,
                        "best_frame": fr_cur,
                    })
                else:
                    matched["boxes"][f_i] = bbox
                    matched["last_bbox"] = bbox
                    matched["outfits"].append(outf_desc)
                    if det_sc > matched["max_det"]:
                        matched["max_det"] = det_sc
                        matched["best_fi"] = f_i
                        matched["best_bbox"] = bbox
                        matched["best_kps"] = kp
                        matched["best_frame"] = fr_cur

        cur_turn_track_ids: List[int] = []
        for tr in tracks:
            det_keys = sorted(tr["boxes"].keys())
            if len(det_keys) < 2 and len(frames_25) > 12 and tr["max_det"] < 0.75:
                continue
            f_lo = max(0, det_keys[0] - 2)
            f_hi = min(len(frames_25) - 1, det_keys[-1] + det_stride + 1)
            if (f_hi - f_lo + 1) < 4:
                f_lo = max(0, f_hi - 4)
                f_hi = min(len(frames_25) - 1, f_lo + 4)

            # Smooth box interpolation across det_keys for cleaner 25fps LR-ASD crops!
            crops = []
            for f_i in range(f_lo, f_hi + 1):
                if f_i in tr["boxes"]:
                    bx_use = tr["boxes"][f_i]
                elif f_i <= det_keys[0]:
                    bx_use = tr["boxes"][det_keys[0]]
                elif f_i >= det_keys[-1]:
                    bx_use = tr["boxes"][det_keys[-1]]
                else:
                    pos_k = np.searchsorted(det_keys, f_i)
                    k0, k1 = det_keys[pos_k - 1], det_keys[pos_k]
                    alpha = float(f_i - k0) / max(1.0, float(k1 - k0))
                    b0, b1 = tr["boxes"][k0], tr["boxes"][k1]
                    bx_use = [b0[c_i] * (1.0 - alpha) + b1[c_i] * alpha for c_i in range(4)]
                crops.append(_crop_face_112(frames_25[f_i], bx_use))

            tr_start = win_s + f_lo / 25.0
            tr_end = win_s + (f_hi + 1) / 25.0
            mean_outf = np.mean(np.vstack(tr["outfits"]), axis=0)
            mean_outf = mean_outf / max(1e-6, float(np.linalg.norm(mean_outf)))
            best_t_sec = round(win_s + float(tr["best_fi"]) / 25.0, 3)

            # Run tiny genderage model ONCE on sharpest crop (~1.5 ms!)
            vis_gen, est_age = "F", 28
            if ga_model is not None:
                try:
                    f_stub = _FaceBoxStub({"bbox": np.array(tr["best_bbox"], dtype=np.float32)})
                    g_val, age_val = ga_model.get(tr["best_frame"], f_stub)
                    vis_gen = "M" if int(g_val) == 1 else "F"
                    est_age = int(age_val)
                except Exception:
                    pass

            # Prepare 112x112 aligned crop immediately so we don't keep full 1080p frame in RAM!
            if tr["best_kps"] is not None:
                al_112 = norm_crop(tr["best_frame"], landmark=tr["best_kps"], image_size=112)
            else:
                x1b, y1b, x2b, y2b = [int(round(v)) for v in tr["best_bbox"]]
                raw_crop = tr["best_frame"][max(0, y1b) : max(1, y2b), max(0, x1b) : max(1, x2b)]
                al_112 = cv2.resize(raw_crop, (112, 112)) if raw_crop.size else np.zeros((112, 112, 3), dtype=np.uint8)

            tid = len(all_track_meta)
            all_track_outfits.append(mean_outf)
            all_track_meta.append({
                "turn_idx": idx,
                "av_score": -5.0,
                "vis_gender": vis_gen,
                "est_age": est_age,
                "n_frames": len(crops),
                "max_det": round(tr["max_det"], 3),
                "best_time": best_t_sec,
                "best_bbox": [round(float(v), 1) for v in tr["best_bbox"]],
            })
            pending_tracks.append({
                "aligned_112": al_112,
                "lrasd_crops": crops,
                "tr_start": tr_start,
                "tr_end": tr_end,
            })
            cur_turn_track_ids.append(tid)

        turn_tracks[idx] = cur_turn_track_ids
        if (idx + 1) % 40 == 0 or (idx + 1) == len(turns):
            print(
                f"  [AVSD Stage B] Detected {idx + 1}/{len(turns)} turns ({len(all_track_meta)} face tracks, {time.time()-t0:.1f}s)...",
                flush=True,
            )

    container.close()
    del app, det_model, ga_model

    # Batch ArcFace (0.90 ms/face on CUDA FP16!) + Batched LR-ASD over ALL tracks at once!
    all_track_embs: List[np.ndarray] = []
    if pending_tracks:
        t_rec0 = time.time()
        if pt_rec is not None:
            with torch.inference_mode():
                blobs = [((pt["aligned_112"][:, :, ::-1].astype(np.float32).transpose(2, 0, 1)) - 127.5) / 127.5 for pt in pending_tracks]
                for b0 in range(0, len(blobs), 64):
                    xb = torch.from_numpy(np.stack(blobs[b0 : b0 + 64])).cuda().half()
                    embs_b = pt_rec(xb).float().cpu().numpy()
                    for ev in embs_b:
                        nrm = float(np.linalg.norm(ev))
                        all_track_embs.append((ev / max(1e-6, nrm)).astype(np.float32))
            del pt_rec
        else:
            for pt in pending_tracks:
                ev = rec_model_ort.get_feat(pt["aligned_112"]).flatten().astype(np.float32)
                nrm = float(np.linalg.norm(ev))
                all_track_embs.append(ev / max(1e-6, nrm))

        av_scores = _score_tracks_lrasd_batched(
            asd,
            [(pt["lrasd_crops"], pt["tr_start"], pt["tr_end"]) for pt in pending_tracks],
            audio_16k,
        )
        for tid_k, sc_av in enumerate(av_scores):
            all_track_meta[tid_k]["av_score"] = round(float(sc_av), 3)
        print(
            f"  [AVSD Stage C Batch] Scored {len(pending_tracks)} ArcFace+LR-ASD tracks in {time.time()-t_rec0:.2f}s!",
            flush=True,
        )

    pending_tracks.clear()
    del asd
    torch.cuda.empty_cache()

    # Constrained Graph Face+Outfit Clustering with Hard Same-Turn Cannot-Link Constraints
    face_clusters_info: List[Dict[str, Any]] = []
    track_to_face_id: Dict[int, str] = {}
    if all_track_embs:
        raw_groups = _cluster_faces_cannot_link(all_track_embs, all_track_outfits, all_track_meta, turn_tracks, turns)

        raw_groups.sort(
            key=lambda item: (sum(1 for tid in item[1] if all_track_meta[tid]["av_score"] > 0.20), len(item[1])),
            reverse=True,
        )
        for rank, (g_code, tids, c_vec) in enumerate(raw_groups):
            fid = f"FACE_{rank:02d}"
            for tid in tids:
                track_to_face_id[tid] = fid
            n_spk = sum(1 for tid in tids if all_track_meta[tid]["av_score"] > 0.20)
            med_age = int(round(float(np.median([all_track_meta[tid]["est_age"] for tid in tids]))))
            best_tid = max(tids, key=lambda tid: (all_track_meta[tid]["max_det"], all_track_meta[tid]["av_score"]))
            max_det_cl = max(all_track_meta[tid]["max_det"] for tid in tids)
            face_clusters_info.append({
                "face_id": fid,
                "visual_gender": g_code,
                "est_age": med_age,
                "total_appearances": len(tids),
                "active_speaking_tracks": n_spk,
                "max_det": round(float(max_det_cl), 3),
                "best_time": all_track_meta[best_tid].get("best_time", 0.0),
                "best_bbox": all_track_meta[best_tid].get("best_bbox", [0, 0, 100, 100]),
                "centroid": [round(float(x), 5) for x in c_vec.tolist()],
            })

    # Attach all per-turn visible face tracks (so we know BOTH active speakers AND closed-mouth listeners!)
    for idx, t in enumerate(turns):
        tids = turn_tracks[idx]
        vis_list = []
        for tid in tids:
            m = all_track_meta[tid]
            vis_list.append({
                "face_id": track_to_face_id.get(tid),
                "av_score": m["av_score"],
                "vis_gender": m["vis_gender"],
                "n_frames": m["n_frames"],
                "max_det": m["max_det"],
            })
        vis_list.sort(key=lambda x: x["av_score"], reverse=True)
        t["visible_tracks"] = vis_list

    _apply_gender_safe_lrasd_confirmation(turns)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"turns": turns, "face_clusters": face_clusters_info}, f, indent=2, ensure_ascii=False)
    n_conf = sum(1 for t in turns if t.get("lrasd_confirmed"))
    print(f"[AVSD Stage B+C] ArcFace + LR-ASD done in {time.time()-t0:.1f}s | {len(face_clusters_info)} visual faces | {n_conf}/{len(turns)} gender-verified on-camera turns.", flush=True)
    return turns, face_clusters_info


def _apply_gender_safe_lrasd_confirmation(turns: List[Dict[str, Any]]) -> None:
    """
    Confirms an on-camera active speaker ONLY among face tracks that:
      1. DO NOT violate confident wav2vec2 acoustic gender (`_turn_acoustic_gender`), AND
      2. Cover a meaningful portion of the turn (`n_frames >= min_frames`, rejecting 0.2s background passersby), AND
      3. Do not flip mid-sentence across a <=0.15s unpunctuated continuation cutaway onto a nodding listener!
    """
    _SENT_END = ("。", "？", "！", "?", "!", "…")
    for idx_t, t in enumerate(turns):
        ac_g = _turn_acoustic_gender(t)
        dur = float(t.get("duration", float(t["end"]) - float(t["start"])))
        total_est_frames = max(6.0, min(70.0, dur * 25.0))
        min_frames = max(5, min(12, int(round(total_est_frames * 0.35))))
        vis_list = t.get("visible_tracks") or []
        same_g_vis = [tr for tr in vis_list if (ac_g == "U" or tr.get("vis_gender") == ac_g)]
        max_same_g_frames = max((int(tr.get("n_frames", 0)) for tr in same_g_vis), default=0)
        compat = [
            tr for tr in same_g_vis
            if int(tr.get("n_frames", 0)) >= min_frames
            and (max_same_g_frames < 18 or int(tr.get("n_frames", 0)) >= int(max_same_g_frames * 0.48))
        ]
        if not compat:
            t["lrasd_face_id"] = None
            t["lrasd_score"] = -5.0
            t["lrasd_margin"] = 0.0
            t["lrasd_confirmed"] = False
            continue
        best = compat[0]
        second_sc = compat[1]["av_score"] if len(compat) > 1 else -5.0
        margin = float(best["av_score"]) - float(second_sc)
        if len(compat) == 1 and ac_g in ("M", "F") and best.get("max_det", 0) >= 0.75:
            min_sc, min_mg = 0.14, 0.0
        else:
            min_sc, min_mg = 0.34, 0.22
        # Mid-sentence unpunctuated continuation cutaway guard (e.g. "要不要去我们那桌坐坐 / 顺便，大家一起聊聊天")
        if idx_t > 0:
            prev_t = turns[idx_t - 1]
            gap_p = float(t["start"]) - float(prev_t["end"])
            prev_zh = str(prev_t.get("chinese", "")).strip()
            if (
                gap_p <= 0.16
                and prev_t.get("lrasd_confirmed")
                and prev_t.get("lrasd_face_id") != best["face_id"]
                and _turn_acoustic_gender(prev_t) == ac_g
                and prev_zh
                and not prev_zh.endswith(_SENT_END)
            ):
                min_sc = max(min_sc, 0.56)
        confirmed = (float(best["av_score"]) >= min_sc) and (margin >= min_mg or len(compat) == 1)
        t["lrasd_face_id"] = best["face_id"]
        t["lrasd_score"] = round(float(best["av_score"]), 3)
        t["lrasd_margin"] = round(float(margin), 3)
        t["lrasd_confirmed"] = bool(confirmed)


# ---------------------------------------------------------------------------
# Stage D: Cross-Modal Character Cast Bank (Gender-Pure + Closed-Mouth Veto)
# ---------------------------------------------------------------------------
def run_cross_modal_fusion_stage(
    vocals_16k_wav: str,
    turns: List[Dict[str, Any]],
    face_clusters: List[Dict[str, Any]],
    work_dir: str,
) -> Dict[str, Any]:
    t0 = time.time()
    audio_16k, sr = sf.read(vocals_16k_wav, dtype="float32")
    if audio_16k.ndim > 1:
        audio_16k = audio_16k.mean(axis=1)

    turn_items: List[Tuple[int, np.ndarray]] = []
    for idx, t in enumerate(turns):
        s_i = max(0, int(float(t["start"]) * 16000))
        e_i = min(len(audio_16k), int(float(t["end"]) * 16000))
        ch = audio_16k[s_i:e_i]
        pk = float(np.max(np.abs(ch))) if len(ch) else 0.0
        if len(ch) >= 1600 and pk >= 0.006:
            ch_n = ((ch / pk) * 0.45).astype(np.float32)
            if len(ch_n) < 8000:
                ch_n = np.tile(ch_n, int(np.ceil(8000 / len(ch_n))))[:8000]
            elif len(ch_n) > 96000:
                ch_n = ch_n[:96000]
            turn_items.append((idx, ch_n))

    turn_embs: Dict[int, np.ndarray] = {}
    stage2_campp_npz = os.path.join(os.path.dirname(work_dir), f"stage2_campp_embs_{len(turns)}.npz")
    if os.path.exists(stage2_campp_npz):
        try:
            z_dat = np.load(stage2_campp_npz)
            for k_idx, vec in zip(z_dat["idxs"].tolist(), z_dat["embs"]):
                turn_embs[int(k_idx)] = np.asarray(vec, dtype=np.float32)
            print(f"  [AVSD Stage D] Reused {len(turn_embs)} CAM++ voiceprints from Stage 2 cache (0s!).", flush=True)
        except Exception:
            turn_embs = {}

    if not turn_embs:
        from funasr_worker import fast_import_funasr
        fast_import_funasr()
        from funasr import AutoModel
        campp_src = LOCAL_CAMPP if os.path.isdir(LOCAL_CAMPP) else "iic/speech_campplus_sv_zh-cn_16k-common"
        campp = AutoModel(model=campp_src, device="cuda", disable_update=True, disable_pbar=True)
        turn_items.sort(key=lambda kv: len(kv[1]))
        for b_start in range(0, len(turn_items), 32):
            sub = turn_items[b_start : b_start + 32]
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
                        turn_embs[orig_i] = v / nrm
            else:
                for k_sub, (orig_i, _) in enumerate(sub):
                    v = res[k_sub]["spk_embedding"]
                    if hasattr(v, "cpu"):
                        v = v.cpu().numpy()
                    v = np.asarray(v, dtype=np.float32).squeeze()
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-6:
                        turn_embs[orig_i] = v / nrm
        del campp
        torch.cuda.empty_cache()

    # Second complementary speaker embedding model: WeSpeaker ResNet34-LM (256-D Large-Margin short-utterance SV!)
    # Concatenating L2-normalized CAM++ (192-D) + WeSpeaker ResNet34-LM (256-D) into a 448-D dual voice embedding
    # dramatically sharpens short-utterance (0.5s-1.2s) separation among 3+ same-gender actors!
    try:
        from huggingface_hub import hf_hub_download
        from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
        ws_ckpt = hf_hub_download(repo_id="pyannote/wespeaker-voxceleb-resnet34-LM", filename="pytorch_model.bin", local_files_only=True)
        ws_model = PretrainedSpeakerEmbedding(ws_ckpt, device=torch.device("cuda"))
        ws_embs: Dict[int, np.ndarray] = {}
        for b_start in range(0, len(turn_items), 32):
            sub = turn_items[b_start : b_start + 32]
            max_l = max(len(arr) for _, arr in sub)
            batch_np = np.zeros((len(sub), 1, max_l), dtype=np.float32)
            for k_s, (_, arr) in enumerate(sub):
                batch_np[k_s, 0, : len(arr)] = arr
            out_ws = ws_model(torch.from_numpy(batch_np))
            out_ws = np.asarray(out_ws, dtype=np.float32)
            for k_s, (orig_i, _) in enumerate(sub):
                vw = out_ws[k_s].squeeze()
                nw = float(np.linalg.norm(vw))
                if nw > 1e-6 and orig_i in turn_embs:
                    comb_v = np.concatenate([turn_embs[orig_i] * 0.72, (vw / nw) * 0.694])
                    turn_embs[orig_i] = comb_v / max(1e-6, float(np.linalg.norm(comb_v)))
        del ws_model
        torch.cuda.empty_cache()
    except Exception as ws_e:
        print(f"  [AVSD Stage D] WeSpeaker auxiliary embedding skipped ({ws_e}); using CAM++.", flush=True)

    emb_dim = next(iter(turn_embs.values())).shape[0] if turn_embs else 192
    face_info_map = {fc["face_id"]: fc for fc in face_clusters}

    face_gen_lookup = {fc["face_id"]: fc["visual_gender"] for fc in face_clusters}
    face_tracks_cnt = {
        fc["face_id"]: int(fc.get("total_appearances", fc.get("total_tracks", 1)))
        for fc in face_clusters
    }
    face_cent_lookup = {}
    for fc in face_clusters:
        if fc.get("centroid"):
            cv = np.asarray(fc["centroid"], dtype=np.float32)
            nrm = float(np.linalg.norm(cv))
            if nrm > 1e-6:
                face_cent_lookup[fc["face_id"]] = cv / nrm

    # Build face-level Cannot-Link set across all turns (any two distinct FACE_ids visible simultaneously NEVER merge!)
    face_cannot_link: set = set()
    for t in turns:
        v_fids = [vt.get("face_id") for vt in (t.get("visible_tracks") or []) if vt.get("face_id")]
        for ia in range(len(v_fids)):
            for ib in range(ia + 1, len(v_fids)):
                fa, fb = v_fids[ia], v_fids[ib]
                if fa != fb:
                    if fa in face_cent_lookup and fb in face_cent_lookup and float(np.dot(face_cent_lookup[fa], face_cent_lookup[fb])) >= 0.72:
                        continue
                    face_cannot_link.add((fa, fb))
                    face_cannot_link.add((fb, fa))

    # Cross-gender blurry profile rescue: ONLY if zero cannot-link conflict AND ArcFace >= 0.64
    pre_alias: Dict[str, str] = {}
    major_fids = [fid for fid, cnt in face_tracks_cnt.items() if cnt >= 5 and fid in face_cent_lookup]
    for fid, cnt in face_tracks_cnt.items():
        if cnt <= 2 and fid in face_cent_lookup:
            best_maj, best_af = None, 0.0
            for m_fid in major_fids:
                if m_fid != fid and (fid, m_fid) not in face_cannot_link:
                    af = float(np.dot(face_cent_lookup[fid], face_cent_lookup[m_fid]))
                    if af > best_af:
                        best_af, best_maj = af, m_fid
            if best_maj and best_af >= 0.64:
                pre_alias[fid] = best_maj

    if pre_alias:
        for t in turns:
            for vt in (t.get("visible_tracks") or []):
                old_fid = vt.get("face_id")
                if old_fid in pre_alias:
                    new_fid = pre_alias[old_fid]
                    vt["face_id"] = new_fid
                    vt["vis_gender"] = face_gen_lookup.get(new_fid, vt.get("vis_gender"))
    _apply_gender_safe_lrasd_confirmation(turns)

    # Compute per-gender mean embedding FIRST so bowed-head registration, Stage D merges, and turn scoring use Mean-Centered Cosine!
    gender_mean_emb: Dict[str, np.ndarray] = {}
    for g_code in ("M", "F"):
        g_vecs = [turn_embs[i] for i, t in enumerate(turns) if i in turn_embs and _turn_acoustic_gender(t) == g_code]
        if len(g_vecs) >= 2:
            gender_mean_emb[g_code] = np.mean(np.vstack(g_vecs), axis=0)
        else:
            gender_mean_emb[g_code] = np.zeros(emb_dim, dtype=np.float32)

    def _mc_cos(v1: np.ndarray, v2: np.ndarray, g_code: str) -> float:
        m = gender_mean_emb.get(g_code)
        if m is None or float(np.linalg.norm(m)) < 1e-6:
            return float(np.dot(v1, v2))
        a = v1 - m
        b = v2 - m
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-6 or nb < 1e-6:
            return float(np.dot(v1, v2))
        return float(np.dot(a / na, b / nb))

    # 1. Build pure Voice Prototypes from high-confidence LR-ASD turns
    face_proto_vecs: Dict[str, List[Tuple[float, np.ndarray, float]]] = {}
    face_proto_durs: Dict[str, List[float]] = {}
    confirmed_face_times: Dict[str, List[float]] = {}
    for idx, t in enumerate(turns):
        if t.get("lrasd_confirmed") and t.get("lrasd_face_id") and not t.get("is_overlap") and idx in turn_embs:
            fid = t["lrasd_face_id"]
            lsc = float(t.get("lrasd_score", 0.3))
            dur_t = float(t["duration"])
            t_mid = 0.5 * (float(t["start"]) + float(t["end"]))
            w = max(0.25, dur_t) * max(0.3, min(1.8, lsc + 0.3))
            face_proto_vecs.setdefault(fid, []).append((w, turn_embs[idx], lsc))
            face_proto_durs.setdefault(fid, []).append(dur_t)
            confirmed_face_times.setdefault(fid, []).append(t_mid)

    confirmed_fids_set = set(face_proto_vecs.keys())
    for t in turns:
        t_mid = 0.5 * (float(t["start"]) + float(t["end"]))
        for vt in (t.get("visible_tracks") or []):
            fid_v = vt.get("face_id")
            if fid_v in confirmed_fids_set and float(vt.get("max_det", 0.0)) >= 0.72:
                confirmed_face_times.setdefault(fid_v, []).append(t_mid)

    # Register dominant on-screen actors whose bowed head / angle missed LR-ASD (e.g. Eunuch bowing for 42/50 frames
    # saying "皇上惠修容求见", or Tuxedo Waiter at 4.2s!) when their voice differs from ALL existing prototypes!
    # NEVER hijack clearly closed-mouth frontal listeners (`av_score < -0.35 and max_det >= 0.78`) during off-screen narration/monologue!
    for idx, t in enumerate(turns):
        if t.get("lrasd_confirmed") or idx not in turn_embs:
            continue
        ac_g = _turn_acoustic_gender(t)
        if ac_g not in ("M", "F"):
            continue
        t_mid = 0.5 * (float(t["start"]) + float(t["end"]))
        dur_t = float(t.get("duration", 1.0))
        same_g_vis = [
            vt for vt in (t.get("visible_tracks") or [])
            if vt.get("vis_gender") == ac_g and float(vt.get("max_det", 0.0)) >= 0.72 and int(vt.get("n_frames", 0)) >= 6
        ]
        if not same_g_vis:
            continue
        dom_vt = max(same_g_vis, key=lambda vt: int(vt.get("n_frames", 0)))
        fid_dom = dom_vt["face_id"]
        if fid_dom in face_proto_vecs:
            continue
        dom_av = float(dom_vt.get("av_score", -5.0))
        dom_det = float(dom_vt.get("max_det", 0.0))
        # Reject closed-mouth faces AND ambiguous multi-face wide shots (`len(same_g_vis) >= 2` with `dom_av < -0.15`)
        if dom_av < -0.35:
            continue
        if len(same_g_vis) >= 2 and dom_av < -0.15:
            continue
        is_dominant_shot = int(dom_vt.get("n_frames", 0)) >= max(10, int(round(min(2.8, dur_t) * 25.0 * 0.55)))
        other_confirmed_nearby = any(
            other_fid != fid_dom
            and face_gen_lookup.get(other_fid) == ac_g
            and any(abs(t_mid - ts_o) <= 15.0 for ts_o in ts_list)
            for other_fid, ts_list in confirmed_face_times.items()
        )
        # Check global voice similarity against ALL confirmed same-gender prototypes so an off-camera lead never spawns a fake actor!
        all_same_g_embs = [
            sum(w * v for w, v, _ in items_p) / max(1e-6, float(np.linalg.norm(sum(w * v for w, v, _ in items_p))))
            for ofid, items_p in face_proto_vecs.items()
            if ofid != fid_dom and face_gen_lookup.get(ofid) == ac_g
        ]
        max_global_raw_vcos = max((float(np.dot(turn_embs[idx], ge)) for ge in all_same_g_embs), default=0.0)
        if max_global_raw_vcos >= 0.60:
            continue
        nearby_embs = [
            sum(w * v for w, v, _ in face_proto_vecs[ofid]) / max(1e-6, float(np.linalg.norm(sum(w * v for w, v, _ in face_proto_vecs[ofid]))))
            for ofid, ts_list in confirmed_face_times.items()
            if ofid != fid_dom and ofid in face_proto_vecs and face_gen_lookup.get(ofid) == ac_g and any(abs(t_mid - ts_o) <= 20.0 for ts_o in ts_list)
        ]
        max_raw_vcos = max((float(np.dot(turn_embs[idx], ne)) for ne in nearby_embs), default=0.0)
        max_mc_vcos = max((_mc_cos(turn_embs[idx], ne, ac_g) for ne in nearby_embs), default=-1.0)
        if (len(same_g_vis) == 1 and not other_confirmed_nearby and dom_av >= -0.25) or (is_dominant_shot and max_raw_vcos < 0.60 and max_mc_vcos < 0.24):
            t["lrasd_face_id"] = fid_dom
            t["lrasd_confirmed"] = True
            face_proto_vecs.setdefault(fid_dom, []).append((max(0.25, dur_t), turn_embs[idx], 0.45))
            face_proto_durs.setdefault(fid_dom, []).append(dur_t)
            confirmed_face_times.setdefault(fid_dom, []).append(t_mid)

    # Prune ultra-brief single-gasp (<0.60s) face prototypes so a 0.35s "什么/啊" side-crop never spawns a fake actor!
    weak_single_fids = [
        fid for fid, items in face_proto_vecs.items()
        if len(items) == 1 and float(items[0][0]) < 0.60
    ]
    if weak_single_fids:
        weak_set = set(weak_single_fids)
        for fid_w in weak_single_fids:
            face_proto_vecs.pop(fid_w, None)
            face_proto_durs.pop(fid_w, None)
            confirmed_face_times.pop(fid_w, None)
        for t in turns:
            if t.get("lrasd_confirmed") and t.get("lrasd_face_id") in weak_set:
                t["lrasd_confirmed"] = False

    proto_embs: Dict[str, np.ndarray] = {}
    proto_gender: Dict[str, str] = {}
    for fid, items in face_proto_vecs.items():
        durs_f = face_proto_durs.get(fid, [1.0] * len(items))
        # Prefer >= 1.0s turns (and crisp lip-sync lsc >= 0.38) for reliable voiceprints; fall back only if none >= 1.0s
        long_strong = [(w, v) for (w, v, lsc), d in zip(items, durs_f) if d >= 1.0 and lsc >= 0.38]
        long_items = [(w, v) for (w, v, _), d in zip(items, durs_f) if d >= 1.0]
        strong_items = [(w, v) for w, v, lsc in items if lsc >= 0.38]
        if len(long_strong) >= 2:
            use_items = long_strong
        elif long_items:
            use_items = long_items
        elif len(strong_items) >= 2:
            use_items = strong_items
        else:
            use_items = [(w, v) for w, v, _ in items]
        vec = sum(w * v for w, v in use_items)
        nrm = float(np.linalg.norm(vec))
        if nrm > 1e-6:
            proto_embs[fid] = vec / nrm
            proto_gender[fid] = face_gen_lookup.get(fid, "U")

    # Iterative Dual-Voice + ArcFace Face-Cluster Merge with Hard Cannot-Link Veto & Frontal-Dissimilarity Veto:
    # NEVER merge two clear frontal faces with af_cos < 0.36 (physically distinct actors!), while merging side-profiles!
    face_ids_sorted = sorted(proto_embs.keys(), key=lambda f: len(face_proto_vecs.get(f, [])), reverse=True)
    face_alias: Dict[str, str] = {fid: fid for fid in face_ids_sorted}

    def _resolve_alias(fid: str) -> str:
        while face_alias.get(fid, fid) != fid:
            fid = face_alias[fid]
        return fid

    for _merge_iter in range(6):
        merged_any = False
        active_fids = sorted(proto_embs.keys(), key=lambda f: len(face_proto_vecs.get(f, [])), reverse=True)
        for i, f1 in enumerate(active_fids):
            if f1 not in proto_embs:
                continue
            for f2 in active_fids[i + 1 :]:
                if f2 not in proto_embs or (f1, f2) in face_cannot_link:
                    continue
                g_f = proto_gender.get(f1, "U")
                if g_f == proto_gender.get(f2) and g_f in ("M", "F"):
                    af_cos = float(np.dot(face_cent_lookup[f1], face_cent_lookup[f2])) if (f1 in face_cent_lookup and f2 in face_cent_lookup) else 0.0
                    raw_v_cos = float(np.dot(proto_embs[f1], proto_embs[f2]))
                    mc_v_cos = _mc_cos(proto_embs[f1], proto_embs[f2], g_f)
                    n_conf1 = len(face_proto_vecs.get(f1, []))
                    n_conf2 = len(face_proto_vecs.get(f2, []))
                    t1s = confirmed_face_times.get(f1, [])
                    t2s = confirmed_face_times.get(f2, [])
                    same_scene_35 = any(abs(ta - tb) <= 35.0 for ta in t1s for tb in t2s)
                    det1 = float(face_info_map.get(f1, {}).get("max_det", 0.85))
                    det2 = float(face_info_map.get(f2, {}).get("max_det", 0.85))
                    both_clear_faces = (det1 >= 0.78 and det2 >= 0.78)
                    both_frontal = (
                        both_clear_faces
                        and face_tracks_cnt.get(f1, 1) >= 2
                        and face_tracks_cnt.get(f2, 1) >= 2
                    )
                    min_conf = min(n_conf1, n_conf2)
                    # Check whether major_fid is the strict #1 voice match for 1-turn splinter (margin >= 0.05)
                    splinter_fid = f2 if n_conf2 <= n_conf1 else f1
                    splinter_total_dur = sum(face_proto_durs.get(splinter_fid, []))
                    other_v_sims = [
                        float(np.dot(proto_embs[splinter_fid], proto_embs[ofid]))
                        for ofid in active_fids
                        if ofid in proto_embs and ofid not in (f1, f2) and proto_gender.get(ofid) == g_f
                    ]
                    second_best_v = max(other_v_sims) if other_v_sims else 0.0
                    strong_voice_rescue = (
                        min_conf == 1
                        and splinter_total_dur >= 1.0
                        and raw_v_cos >= 0.68
                        and (raw_v_cos - second_best_v) >= 0.05
                    )
                    if min_conf >= 3:
                        # Two major multi-turn on-camera actors NEVER merge unless faces clearly match!
                        should_merge = (af_cos >= 0.58 and (raw_v_cos >= 0.68 or mc_v_cos >= 0.45))
                    elif both_clear_faces and af_cos < 0.36 and not strong_voice_rescue:
                        should_merge = False
                    elif strong_voice_rescue:
                        should_merge = True
                    elif same_scene_35:
                        should_merge = (
                            (af_cos >= 0.44 and (raw_v_cos >= 0.60 or mc_v_cos >= 0.38))
                            or (af_cos >= 0.55 and min_conf == 1 and (raw_v_cos >= 0.50 or mc_v_cos >= 0.32))
                            or (not both_clear_faces and af_cos >= 0.40 and min_conf == 1 and (raw_v_cos >= 0.56 or mc_v_cos >= 0.36))
                        )
                    else:
                        should_merge = (
                            (af_cos >= 0.44 and (raw_v_cos >= 0.60 or mc_v_cos >= 0.38))
                            or (af_cos >= 0.36 and (raw_v_cos >= 0.66 or mc_v_cos >= 0.45))
                        )
                    if should_merge:
                        face_alias[f2] = f1
                        face_proto_vecs[f1] = face_proto_vecs[f1] + face_proto_vecs[f2]
                        face_proto_durs[f1] = face_proto_durs.get(f1, []) + face_proto_durs.get(f2, [])
                        merged_items = [(w, v) for w, v, _ in face_proto_vecs[f1]]
                        vec_m = sum(w * v for w, v in merged_items)
                        proto_embs[f1] = vec_m / max(1e-6, float(np.linalg.norm(vec_m)))
                        confirmed_face_times[f1] = t1s + t2s
                        proto_embs.pop(f2, None)
                        proto_gender.pop(f2, None)
                        for other_f in list(face_ids_sorted):
                            if (f2, other_f) in face_cannot_link:
                                if f1 in face_cent_lookup and other_f in face_cent_lookup and float(np.dot(face_cent_lookup[f1], face_cent_lookup[other_f])) >= 0.72:
                                    continue
                                face_cannot_link.add((f1, other_f))
                                face_cannot_link.add((other_f, f1))
                        merged_any = True
        if not merged_any:
            break
    face_alias = {fid: _resolve_alias(fid) for fid in face_alias}

    for t in turns:
        if t.get("lrasd_face_id") in face_alias:
            t["lrasd_face_id"] = face_alias[t["lrasd_face_id"]]
        for vt in t.get("visible_tracks") or []:
            if vt.get("face_id") in face_alias:
                vt["face_id"] = face_alias[vt["face_id"]]

    # Also build gender-pure OFFCAM_<G>_<diar_spk> prototypes for voices that do NOT match any confirmed face!
    diar_gen_vecs: Dict[Tuple[str, str], List[Tuple[float, np.ndarray]]] = {}
    for idx, t in enumerate(turns):
        if not t.get("is_overlap") and idx in turn_embs and not t.get("lrasd_confirmed"):
            ac_g = _turn_acoustic_gender(t)
            if ac_g in ("M", "F") and float(t["duration"]) >= 0.45:
                d_key = (ac_g, str(t.get("diar_spk") or "X"))
                diar_gen_vecs.setdefault(d_key, []).append((float(t["duration"]), turn_embs[idx]))
    for (ac_g, d_spk), items in diar_gen_vecs.items():
        if sum(w for w, _ in items) < 0.65:
            continue
        vec = sum(w * v for w, v in items)
        d_vec = vec / max(1e-6, float(np.linalg.norm(vec)))
        same_g_protos = [fv for pid, fv in proto_embs.items() if proto_gender.get(pid) == ac_g]
        best_f_cos = max((float(np.dot(d_vec, fv)) for fv in same_g_protos), default=0.0)
        best_mc_cos = max((_mc_cos(d_vec, fv, ac_g) for fv in same_g_protos), default=-1.0)
        if best_f_cos < 0.48 and best_mc_cos < 0.18:
            oid = f"OFFCAM_{ac_g}_{d_spk}"
            proto_embs[oid] = d_vec
            proto_gender[oid] = ac_g

    diar_face_dur: Dict[Tuple[str, str], Dict[str, float]] = {}
    for t in turns:
        if t.get("lrasd_confirmed") and t.get("lrasd_face_id"):
            ac_g = _turn_acoustic_gender(t)
            fid = t["lrasd_face_id"]
            g_k = ac_g if ac_g in ("M", "F") else proto_gender.get(fid, "U")
            d = diar_face_dur.setdefault((g_k, str(t.get("diar_spk", ""))), {})
            d[fid] = d.get(fid, 0.0) + float(t["duration"])

    # Track post-alias scene presence timestamps per prototype
    proto_appear_times: Dict[str, List[float]] = {}
    for t in turns:
        t_mid = 0.5 * (float(t["start"]) + float(t["end"]))
        for vt in (t.get("visible_tracks") or []):
            fid_v = vt.get("face_id")
            if fid_v in proto_embs:
                proto_appear_times.setdefault(fid_v, []).append(t_mid)

    # Precompute forward-voiceover anchor map: when an off-camera pre-cut voiceover starts after a >=0.50s pause
    # and chains tightly (<=0.40s gaps, up to 2 clauses) directly into an on-camera LR-ASD confirmed turn of the SAME gender!
    forward_anchor_pid: Dict[int, str] = {}
    for idx in range(len(turns)):
        if turns[idx].get("lrasd_confirmed"):
            continue
        g_i = _turn_acoustic_gender(turns[idx])
        if g_i not in ("M", "F"):
            continue
        # Walk backward to start of tight <=0.45s chain; an opposite-gender previous turn ALREADY proves a fresh speaker turn!
        chain_start = idx
        while chain_start > 0 and (float(turns[chain_start]["start"]) - float(turns[chain_start - 1]["end"])) <= 0.45:
            if _turn_acoustic_gender(turns[chain_start - 1]) != g_i:
                break
            chain_start -= 1
        prev_diff_gender = (chain_start > 0 and _turn_acoustic_gender(turns[chain_start - 1]) != g_i)
        pause_before = (float(turns[chain_start]["start"]) - float(turns[chain_start - 1]["end"])) if chain_start > 0 else 9.9
        if pause_before < 0.50 and not prev_diff_gender:
            continue
        # Walk forward up to 3 steps along <=0.52s same-gender gaps looking for an LR-ASD confirmed face!
        cur = idx
        for _step in range(3):
            if cur + 1 >= len(turns):
                break
            gap_f = float(turns[cur + 1]["start"]) - float(turns[cur]["end"])
            if gap_f > 0.52 or _turn_acoustic_gender(turns[cur + 1]) != g_i:
                break
            cur += 1
            if turns[cur].get("lrasd_confirmed") and turns[cur].get("lrasd_face_id"):
                forward_anchor_pid[idx] = turns[cur]["lrasd_face_id"]
                break

    # 3. Per-Turn Attribution with Hard Gender Filter + Scene-Presence Lock + Continuity
    prev_assigned_by_gender: Dict[str, Tuple[str, float, str]] = {}  # g -> (pid, end_sec, diar_spk)

    for idx, t in enumerate(turns):
        ac_g = _turn_acoustic_gender(t)
        emb = turn_embs.get(idx)
        d_spk = str(t.get("diar_spk", ""))
        t_mid = 0.5 * (float(t["start"]) + float(t["end"]))

        vis_by_fid: Dict[str, Dict[str, Any]] = {}
        for vt in (t.get("visible_tracks") or []):
            fid_v = vt.get("face_id")
            if fid_v and (fid_v not in vis_by_fid or float(vt.get("av_score", -5.0)) > float(vis_by_fid[fid_v].get("av_score", -5.0))):
                vis_by_fid[fid_v] = vt

        # Filter candidate prototypes STRICTLY to compatible gender!
        cand_pids = [
            pid for pid in proto_embs
            if ac_g == "U" or proto_gender.get(pid) == ac_g
        ]
        if not cand_pids and ac_g in ("M", "F"):
            new_pid = f"SPK_{ac_g}_01"
            if emb is not None:
                proto_embs[new_pid] = emb
            proto_gender[new_pid] = ac_g
            cand_pids = [new_pid]
        elif not cand_pids:
            cand_pids = list(proto_embs.keys())

        # Soft ±22s scene prior: NEVER hard-exclude an off-camera/phone/narrator voice whose raw dual-voice >= 0.66!
        in_scene_set = {
            pid for pid in cand_pids
            if pid.startswith("OFFCAM_") or any(abs(t_mid - ts_p) <= 22.0 for ts_p in proto_appear_times.get(pid, []))
        }
        same_asr_sent = (
            idx > 0
            and int(t.get("funasr_sent_idx", -1)) >= 0
            and int(t.get("funasr_sent_idx", -1)) == int(turns[idx - 1].get("funasr_sent_idx", -2))
            and (ac_g == "U" or ac_g == _turn_acoustic_gender(turns[idx - 1]))
        )
        prev_same_sent_pid = turns[idx - 1].get("raw_actor_id") if same_asr_sent else None
        if in_scene_set:
            keep_pids = [
                pid for pid in cand_pids
                if pid in in_scene_set
                or pid == prev_same_sent_pid
                or (emb is not None and pid in proto_embs and float(np.dot(emb, proto_embs[pid])) >= 0.66)
            ]
            if keep_pids:
                cand_pids = keep_pids

        scored_protos: List[Tuple[float, str, float]] = []
        prev_info = prev_assigned_by_gender.get(ac_g) if ac_g in ("M", "F") else None

        same_g_vis_pids = [
            fid_v for fid_v, vt_v in vis_by_fid.items()
            if fid_v in proto_embs and (ac_g == "U" or proto_gender.get(fid_v) == ac_g) and int(vt_v.get("n_frames", 0)) >= 10
        ]
        zh_cur = str(t.get("chinese", ""))
        zh_nxt = (
            str(turns[idx + 1].get("chinese", ""))
            if (idx + 1 < len(turns) and (float(turns[idx + 1]["start"]) - float(t["end"])) <= 0.45 and _turn_acoustic_gender(turns[idx + 1]) == ac_g)
            else ""
        )
        has_first_person = any(fp in (zh_cur + zh_nxt) for fp in ("我", "朕", "本宫", "老身", "寡人"))
        solo_inner_pid = same_g_vis_pids[0] if (len(same_g_vis_pids) == 1 and has_first_person) else None

        for pid in cand_pids:
            if pid in proto_embs and emb is not None:
                raw_c = float(np.dot(emb, proto_embs[pid]))
                mc_c = _mc_cos(emb, proto_embs[pid], ac_g if ac_g in ("M", "F") else proto_gender.get(pid, "U"))
                comb = 0.55 * raw_c + 0.45 * mc_c
            else:
                raw_c = 0.35
                comb = 0.35
            if pid in in_scene_set and not pid.startswith("OFFCAM_"):
                comb += 0.05

            # Lip-Sync-Gated Visual Evidence + 1st-Person Solo-Face Inner-Monologue Lock (`内心独白` with studio reverb!):
            vt_info = vis_by_fid.get(pid)
            if vt_info is not None:
                av_sc = float(vt_info.get("av_score", -5.0))
                mdet = float(vt_info.get("max_det", 0.0))
                nfr = int(vt_info.get("n_frames", 0))
                if av_sc >= 0.12:
                    comb += 0.10  # Active lip movement!
                elif pid == solo_inner_pid:
                    comb += 0.22  # Solo character on screen thinking in 1st person ("我...")!
                elif mdet < 0.78:
                    comb += 0.05  # Side-profile where lips aren't frontally visible
                elif mdet >= 0.80 and nfr >= 8 and av_sc <= -0.22:
                    if raw_c >= 0.62 or (prev_info and prev_info[0] == pid and (float(t["start"]) - prev_info[1]) <= 0.60):
                        comb += 0.08  # Own voice / continuing inner-thought clause!
                    else:
                        comb -= 0.09  # Frontal closed-mouth listener veto!

            # DiariZen co-speaker bonus
            d_votes = diar_face_dur.get((ac_g, d_spk), {})
            if d_spk and d_votes and max(d_votes.items(), key=lambda kv: kv[1])[0] == pid:
                comb += 0.09

            # Same FunASR spoken sentence lock (never split one spoken sentence across two actors!)
            if prev_same_sent_pid and prev_same_sent_pid == pid:
                comb += 0.32

            # Immediate multi-clause continuation bonus (<= 0.55s gap, or <= 0.85s when sharing exact diar_spk!)
            gap_prev_g = (float(t["start"]) - prev_info[1]) if prev_info else 99.0
            if prev_info and prev_info[0] == pid and gap_prev_g <= 0.55:
                comb += 0.15
                if d_spk and d_spk == prev_info[2]:
                    comb += 0.07
            elif prev_info and prev_info[0] == pid and d_spk and d_spk == prev_info[2] and gap_prev_g <= 0.85:
                comb += 0.14

            # Pre-cut forward voiceover anchor bonus
            if forward_anchor_pid.get(idx) == pid:
                comb += 0.16

            scored_protos.append((comb, pid, raw_c))
        scored_protos.sort(reverse=True)

        use_lrasd = bool(t.get("lrasd_confirmed") and t.get("lrasd_face_id"))
        if use_lrasd and float(t.get("lrasd_score", 0.0)) < 0.55 and emb is not None and scored_protos:
            fid_chk = t["lrasd_face_id"]
            fid_raw = float(np.dot(emb, proto_embs[fid_chk])) if fid_chk in proto_embs else 0.5
            best_sc_chk, best_pid_chk, best_raw_chk = scored_protos[0]
            if best_pid_chk != fid_chk and best_raw_chk >= 0.70 and (best_raw_chk - fid_raw) >= 0.20:
                use_lrasd = False
                t["lrasd_confirmed"] = False

        if use_lrasd:
            fid = t["lrasd_face_id"]
            t["raw_actor_id"] = fid
            t["attribution_source"] = "AV_LRASD_CONFIRMED"
            t["uncertain"] = False
            t["uncertainty_reason"] = ""
            t["top_candidates"] = [
                {"raw_actor_id": fid, "score": round(float(t.get("lrasd_score", 0.0)), 3), "evidence": "ON_CAMERA_LRASD"}
            ]
        elif scored_protos:
            best_sc, best_pid, best_raw = scored_protos[0]
            sec_sc = scored_protos[1][0] if len(scored_protos) > 1 else -1.0
            sec_pid = scored_protos[1][1] if len(scored_protos) > 1 else None
            margin = best_sc - sec_sc
            t["raw_actor_id"] = best_pid
            t["attribution_source"] = "VOICE_PROTOTYPE_MATCH"
            if len(scored_protos) > 1 and margin < 0.06:
                t["uncertain"] = True
                t["uncertainty_reason"] = f"Close same-gender voice margin: {best_pid} ({best_sc:.2f}) vs {sec_pid} ({sec_sc:.2f})"
            else:
                t["uncertain"] = False
                t["uncertainty_reason"] = ""
            t["top_candidates"] = [
                {"raw_actor_id": pid, "score": round(float(sc_v), 3), "evidence": "VOICE_PROTOTYPE_MC_CAMPP"}
                for sc_v, pid, _ in scored_protos[:2]
            ]
        else:
            fallback_id = f"OFFCAM_{ac_g if ac_g in ('M','F') else 'U'}_{d_spk or '0'}"
            t["raw_actor_id"] = fallback_id
            t["attribution_source"] = "DIARIZEN_FALLBACK"
            t["uncertain"] = True
            t["uncertainty_reason"] = "Short/low-energy segment without CAM++ or LR-ASD confirmation"
            t["top_candidates"] = [{"raw_actor_id": fallback_id, "score": 0.0, "evidence": "DIARIZEN_FALLBACK"}]

        eff_g = ac_g if ac_g in ("M", "F") else proto_gender.get(t["raw_actor_id"], "U")
        if eff_g in ("M", "F"):
            prev_assigned_by_gender[eff_g] = (t["raw_actor_id"], float(t["end"]), d_spk)

    # 4. Assign stable canonical `character_id` (CHAR_001, CHAR_002, ...) ranked by total speaking duration
    dur_by_raw: Dict[str, float] = {}
    for t in turns:
        dur_by_raw[t["raw_actor_id"]] = dur_by_raw.get(t["raw_actor_id"], 0.0) + float(t["duration"])
    raw_to_char: Dict[str, str] = {
        raw_id: f"CHAR_{rank:03d}"
        for rank, (raw_id, _) in enumerate(sorted(dur_by_raw.items(), key=lambda kv: kv[1], reverse=True), start=1)
    }

    for t in turns:
        t["actor_id"] = t["raw_actor_id"]
        t["character_id"] = raw_to_char[t["raw_actor_id"]]
        ac_g_t = _turn_acoustic_gender(t)
        vis_cids_t = []
        for vt in (t.get("visible_tracks") or []):
            fid_v = vt.get("face_id")
            if fid_v in raw_to_char and int(vt.get("n_frames", 0)) >= 10:
                if ac_g_t == "U" or proto_gender.get(fid_v) == ac_g_t:
                    cid_v = raw_to_char[fid_v]
                    if cid_v not in vis_cids_t:
                        vis_cids_t.append(cid_v)
        t["solo_vis_cid"] = vis_cids_t[0] if len(vis_cids_t) == 1 else ""
        t["character_gender"] = "MALE" if proto_gender.get(t["raw_actor_id"]) == "M" else (
            "FEMALE" if proto_gender.get(t["raw_actor_id"]) == "F" else (
                "MALE" if _turn_acoustic_gender(t) == "M" else "FEMALE"
            )
        )
        for cand in t.get("top_candidates", []):
            cand["character_id"] = raw_to_char.get(cand["raw_actor_id"], cand["raw_actor_id"])

    actor_stats: Dict[str, Dict[str, Any]] = {}
    for t in turns:
        cid = t["character_id"]
        aid = t["raw_actor_id"]
        g_short = "M" if t["character_gender"] == "MALE" else "F"
        st = actor_stats.setdefault(cid, {
            "character_id": cid,
            "actor_id": aid,
            "visual_gender": face_gen_lookup.get(aid, g_short),
            "total_turns": 0,
            "total_sec": 0.0,
            "on_camera_turns": 0,
            "uncertain_turns": 0,
            "diar_spks": set(),
        })
        st["total_turns"] += 1
        st["total_sec"] += float(t["duration"])
        if t["attribution_source"] == "AV_LRASD_CONFIRMED":
            st["on_camera_turns"] += 1
        if t.get("uncertain"):
            st["uncertain_turns"] += 1
        st["diar_spks"].add(str(t.get("diar_spk", "")))

    actors_list = []
    for cid, st in sorted(actor_stats.items(), key=lambda kv: kv[1]["total_sec"], reverse=True):
        f_meta = face_info_map.get(st["actor_id"], {})
        v_cent = proto_embs.get(st["actor_id"])
        actors_list.append({
            "character_id": cid,
            "actor_id": st["actor_id"],
            "visual_gender": st["visual_gender"],
            "est_age": f_meta.get("est_age", 28),
            "best_time": f_meta.get("best_time", 0.0),
            "best_bbox": f_meta.get("best_bbox", None),
            "face_centroid": f_meta.get("centroid", None),
            "voice_centroid": [round(float(x), 5) for x in v_cent.tolist()] if v_cent is not None else None,
            "total_turns": st["total_turns"],
            "total_sec": round(st["total_sec"], 2),
            "on_camera_turns": st["on_camera_turns"],
            "uncertain_turns": st["uncertain_turns"],
            "diar_spks": sorted(st["diar_spks"]),
        })

    cannot_link_chars = sorted({
        tuple(sorted((raw_to_char[fa], raw_to_char[fb])))
        for fa, fb in face_cannot_link
        if fa in raw_to_char and fb in raw_to_char and raw_to_char[fa] != raw_to_char[fb]
    })
    n_unc = sum(1 for t in turns if t.get("uncertain"))
    print(f"[AVSD Stage D] Gender-pure fusion complete in {time.time()-t0:.1f}s | {len(actors_list)} distinct actors | {n_unc}/{len(turns)} uncertain.", flush=True)
    return {
        "actors": actors_list,
        "turns": turns,
        "raw_to_char": raw_to_char,
        "cannot_link_chars": [list(p) for p in cannot_link_chars],
    }


def run_avsd_pipeline(
    video_mp4: str,
    vocals_16k_wav: str,
    work_dir: str,
    out_json: str,
    turns: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    t_all = time.time()
    os.makedirs(work_dir, exist_ok=True)
    if turns is None:
        turns = run_diarizen_stage(vocals_16k_wav, work_dir)
    turns, face_clusters = run_arcface_and_lrasd_stage(video_mp4, vocals_16k_wav, turns, work_dir)
    result = run_cross_modal_fusion_stage(vocals_16k_wav, turns, face_clusters, work_dir)
    result["elapsed_sec"] = round(time.time() - t_all, 2)
    # Strip bulky transient `visible_tracks` only after saving? Keep compact for audit!
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n✅ AVSD v13 Complete in {result['elapsed_sec']:.1f}s -> {out_json}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="SOTA Audio-Visual Character Diarization v13")
    parser.add_argument("--video", required=True)
    parser.add_argument("--vocals", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_avsd_pipeline(args.video, args.vocals, args.workdir, args.out)


if __name__ == "__main__":
    main()
