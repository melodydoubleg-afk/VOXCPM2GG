"""
Visual Face/Lip Landmark Active Speaker Worker (v5.1)
Uses InsightFace (buffalo_l: RetinaFace + GenderAge + 2d106det Lip Landmarks)
to determine visual active speaker (Gender & Lip Aperture Motion) for each speech cue.
Zero video cropping or reframing: operates purely as a metadata tie-breaker.
"""

import sys
import os
import json
import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

try:
    from insightface.app import FaceAnalysis
except ImportError:
    print("Error: insightface not installed in environment", file=sys.stderr)
    sys.exit(1)


def compute_lip_aperture(landmark_106, bbox):
    """
    Computes normalized vertical lip opening aperture from 2D-106 landmarks.
    Landmark 67: Upper lip center
    Landmark 53: Lower lip center
    Bbox: [x1, y1, x2, y2]
    """
    face_h = max(1.0, float(bbox[3] - bbox[1]))
    y_upper = landmark_106[67, 1]
    y_lower = landmark_106[53, 1]
    return max(0.0, float(y_lower - y_upper)) / face_h


def bbox_iou(b1, b2):
    xA = max(b1[0], b2[0])
    yA = max(b1[1], b2[1])
    xB = min(b1[2], b2[2])
    yB = min(b1[3], b2[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    areaB = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(areaA + areaB - inter)


def _grab_scaled_frame_bgr(args):
    video_path, ts, out_w, out_h = args
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-ss", f"{ts:.3f}", "-i", video_path,
        "-frames:v", "1", "-vf", f"scale={out_w}:{out_h}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    res = subprocess.run(cmd, capture_output=True)
    expected = out_w * out_h * 3
    if res.returncode == 0 and len(res.stdout) >= expected:
        return np.frombuffer(res.stdout[:expected], dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
    return None


def analyze_cues(video_path, cues, sample_fps=2.5):
    if not cues:
        return []
    t0 = time.time()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    vid_fps = max(1.0, float(cap.get(cv2.CAP_PROP_FPS)))
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    vid_w = max(2, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    vid_h = max(2, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    total_duration = total_frames / vid_fps
    out_w = (vid_w // 2 // 2) * 2 if vid_w > 640 else (vid_w // 2) * 2
    out_h = (vid_h // 2 // 2) * 2 if vid_w > 640 else (vid_h // 2) * 2

    app = FaceAnalysis(name='buffalo_l', providers=['DmlExecutionProvider', 'CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(480, 480))
    print(f"[VisualFace] InsightFace buffalo_l loaded in {time.time()-t0:.2f}s", flush=True)

    t_start_proc = time.time()
    # Pre-fetch all sampled cue frames in parallel via instant MP4 stss keyframe seek (~10x faster than cv2.set!)
    grab_jobs = []
    cue_job_slices = []
    for cue in cues:
        start = float(cue.get("start", 0.0))
        end = float(cue.get("end", 0.0))
        dur = max(0.1, end - start)
        n_samples = 2 if dur < 1.2 else 3
        sample_times = [
            float(ts) for ts in np.linspace(start + min(0.08, dur * 0.2), end - min(0.08, dur * 0.2), n_samples)
            if 0.0 <= ts <= total_duration
        ]
        s_idx = len(grab_jobs)
        for ts in sample_times:
            grab_jobs.append((video_path, ts, out_w, out_h))
        cue_job_slices.append((s_idx, len(grab_jobs)))

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        grabbed_frames = list(ex.map(_grab_scaled_frame_bgr, grab_jobs))

    results = []
    for idx, cue in enumerate(cues):
        s_idx, e_idx = cue_job_slices[idx]
        frames_data = []
        for frame in grabbed_frames[s_idx:e_idx]:
            if frame is None:
                continue
            faces = app.get(frame)
            frame_faces = []
            for f in faces:
                if f.det_score < 0.5:
                    continue
                bbox = f.bbox.astype(float).tolist()
                gender = "M" if int(f.gender) == 1 else "F"
                aperture = 0.0
                if hasattr(f, 'landmark_2d_106') and f.landmark_2d_106 is not None:
                    aperture = compute_lip_aperture(f.landmark_2d_106, bbox)
                gs = getattr(f, 'gender_score', 0.9)
                gs_val = float(gs) if gs is not None else 0.9
                frame_faces.append({
                    "bbox": bbox,
                    "gender": gender,
                    "gender_score": gs_val,
                    "aperture": aperture,
                    "det_score": float(f.det_score) if f.det_score is not None else 0.9,
                    "area": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                })
            frames_data.append(frame_faces)
        
        # Track faces across frames and score lip movement
        # Face track: list of face dicts
        tracks = []
        for frame_faces in frames_data:
            for ff in frame_faces:
                matched = False
                for tr in tracks:
                    last_f = tr[-1]
                    if bbox_iou(last_f["bbox"], ff["bbox"]) > 0.35:
                        tr.append(ff)
                        matched = True
                        break
                if not matched:
                    tracks.append([ff])
        
        # Analyze tracks
        best_active_track = None
        max_active_score = -1.0
        
        for tr in tracks:
            genders = [f["gender"] for f in tr]
            m_count = genders.count("M")
            f_count = genders.count("F")
            track_gender = "M" if m_count > f_count else "F"
            
            apertures = [f["aperture"] for f in tr]
            ap_var = float(np.var(apertures)) if len(apertures) > 1 else 0.0
            ap_span = float(max(apertures) - min(apertures)) if len(apertures) > 1 else 0.0
            max_ap = float(max(apertures)) if apertures else 0.0
            avg_area = float(np.mean([f["area"] for f in tr]))
            
            # Active speaker score: combination of lip variation, aperture span, and screen presence
            # Lip motion is the strongest indicator of speech
            active_score = (ap_span * 2.0) + (ap_var * 10.0) + (max_ap * 0.5)
            
            # Bias slightly towards larger/foreground face if lip motion is detectable
            if ap_span > 0.012:
                active_score += 0.02
                
            if active_score > max_active_score:
                max_active_score = active_score
                best_active_track = {
                    "gender": track_gender,
                    "score": active_score,
                    "ap_span": ap_span,
                    "ap_var": ap_var,
                    "avg_area": avg_area,
                    "frame_count": len(tr)
                }
        
        # Determine cue visual attribution: ONLY mark visual_on_camera=True when actual lip motion is detected!
        cue_res = dict(cue)
        if best_active_track and best_active_track["ap_span"] >= 0.015 and best_active_track["frame_count"] >= 2:
            cue_res["visual_gender"] = best_active_track["gender"]
            cue_res["visual_confidence"] = min(0.98, 0.65 + best_active_track["score"] * 2.0)
            cue_res["visual_on_camera"] = True
            cue_res["lip_span"] = round(best_active_track["ap_span"], 4)
        elif best_active_track:
            # Face visible but speaking motion is subtle/unconfirmed
            cue_res["visual_gender"] = best_active_track["gender"]
            cue_res["visual_confidence"] = 0.55
            cue_res["visual_on_camera"] = False
            cue_res["lip_span"] = round(best_active_track["ap_span"], 4)
        else:
            # No face detected in this segment (off-camera or scenery)
            cue_res["visual_gender"] = "UNKNOWN"
            cue_res["visual_confidence"] = 0.0
            cue_res["visual_on_camera"] = False
            cue_res["lip_span"] = 0.0
            
        results.append(cue_res)

    print(f"[VisualFace] Processed {len(cues)} cues in {time.time()-t_start_proc:.2f}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description="InsightFace Visual Face/Lip Speaker Detection")
    parser.add_argument("--video", required=True, help="Path to input video MP4")
    parser.add_argument("--cues", required=True, help="Path to input cues JSON")
    parser.add_argument("--out", required=True, help="Path to output cues JSON")
    parser.add_argument("--sample_fps", type=float, default=3.0, help="Sampling FPS per cue segment")
    args = parser.parse_args()

    with open(args.cues, "r", encoding="utf-8") as f:
        cues = json.load(f)

    results = analyze_cues(args.video, cues, sample_fps=args.sample_fps)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[VisualFace] Saved {len(results)} cues to {args.out}")


if __name__ == "__main__":
    main()
