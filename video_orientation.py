"""
Shared Video Orientation & Rotation Metadata Detector (v2.0).
Checks stream rotation metadata (`side_data_list` / `tags.rotate`) first.
When portrait (`raw_h > raw_w`) has no rotation tag, verifies upright vs sideways-90
using real frontal-face detection + RapidOCR horizontal CJK text verification.
Defaults safely to upright (`False`) unless sideways evidence overwhelmingly dominates.
"""
import json
import re
import subprocess
from typing import Dict, Any
import cv2
import numpy as np

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ORIENT_CACHE: Dict[str, Dict[str, Any]] = {}


def detect_video_orientation(video_path: str) -> Dict[str, Any]:
    if video_path in _ORIENT_CACHE:
        return dict(_ORIENT_CACHE[video_path])

    probe = json.loads(subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,side_data_list:stream_tags=rotate",
            "-of", "json", video_path,
        ],
        capture_output=True, text=True, check=True,
    ).stdout)
    st = probe["streams"][0]
    raw_w = int(st["width"])
    raw_h = int(st["height"])

    rot = 0
    tags = st.get("tags") or {}
    if "rotate" in tags:
        try:
            rot = int(float(tags["rotate"]))
        except Exception:
            rot = 0
    for sd in st.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rot = int(float(sd["rotation"]))
            except Exception:
                pass

    rot_norm = rot % 360
    if rot_norm == 90:
        res = {
            "raw_w": raw_w, "raw_h": raw_h, "rotation_tag": rot,
            "cv2_rotate": cv2.ROTATE_90_CLOCKWISE, "ffmpeg_vf": "transpose=1",
            "need_transpose_ccw": False, "out_w": raw_h, "out_h": raw_w,
            "reason": f"metadata_rotation={rot}",
        }
        _ORIENT_CACHE[video_path] = res
        return dict(res)
    if rot_norm == 270:
        res = {
            "raw_w": raw_w, "raw_h": raw_h, "rotation_tag": rot,
            "cv2_rotate": cv2.ROTATE_90_COUNTERCLOCKWISE, "ffmpeg_vf": "transpose=2",
            "need_transpose_ccw": True, "out_w": raw_h, "out_h": raw_w,
            "reason": f"metadata_rotation={rot}",
        }
        _ORIENT_CACHE[video_path] = res
        return dict(res)
    if rot_norm == 180:
        res = {
            "raw_w": raw_w, "raw_h": raw_h, "rotation_tag": rot,
            "cv2_rotate": cv2.ROTATE_180, "ffmpeg_vf": "transpose=2,transpose=2",
            "need_transpose_ccw": False, "out_w": raw_w, "out_h": raw_h,
            "reason": f"metadata_rotation={rot}",
        }
        _ORIENT_CACHE[video_path] = res
        return dict(res)

    if raw_w >= raw_h:
        res = {
            "raw_w": raw_w, "raw_h": raw_h, "rotation_tag": 0,
            "cv2_rotate": None, "ffmpeg_vf": "",
            "need_transpose_ccw": False, "out_w": raw_w, "out_h": raw_h,
            "reason": "native_landscape",
        }
        _ORIENT_CACHE[video_path] = res
        return dict(res)

    is_sideways_90 = _probe_portrait_sideways(video_path, raw_w, raw_h)
    if is_sideways_90:
        res = {
            "raw_w": raw_w, "raw_h": raw_h, "rotation_tag": 0,
            "cv2_rotate": cv2.ROTATE_90_COUNTERCLOCKWISE, "ffmpeg_vf": "transpose=2",
            "need_transpose_ccw": True, "out_w": raw_h, "out_h": raw_w,
            "reason": "portrait_container_sideways_content_ccw90",
        }
    else:
        res = {
            "raw_w": raw_w, "raw_h": raw_h, "rotation_tag": 0,
            "cv2_rotate": None, "ffmpeg_vf": "",
            "need_transpose_ccw": False, "out_w": raw_w, "out_h": raw_h,
            "reason": "native_upright_portrait",
        }
    _ORIENT_CACHE[video_path] = res
    return dict(res)


def _count_horizontal_cjk(ocr_engine, bgr_img: np.ndarray) -> int:
    if ocr_engine is None:
        return 0
    try:
        res, _ = ocr_engine(bgr_img)
    except Exception:
        return 0
    n_cjk = 0
    for item in (res or []):
        box, txt, sc = item[0], str(item[1] or ""), float(item[2] or 0.0)
        if sc < 0.65:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        bw = max(xs) - min(xs)
        bh = max(1.0, max(ys) - min(ys))
        # Multi-character horizontal subtitle line must be wider than tall
        cjk_chars = len(_CJK_RE.findall(txt))
        if cjk_chars >= 2 and bw >= bh * 1.35:
            n_cjk += cjk_chars
    return n_cjk


def _probe_portrait_sideways(video_path: str, raw_w: int, raw_h: int) -> bool:
    """
    Verifies 6 sampled frames in upright (360x640) vs CCW-90 rotated (640x360) using
    OpenCV frontal face detection + RapidOCR horizontal CJK subtitle detection.
    Returns True ONLY when CCW-90 has clear upright faces/horizontal subtitles AND raw upright has virtually none.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    n_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    sample_idxs = [int(n_f * r) for r in (0.08, 0.22, 0.38, 0.54, 0.70, 0.86)]

    face_cascade = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    ocr_engine = None
    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr_engine = RapidOCR()
    except Exception:
        ocr_engine = None

    upright_pts = 0.0
    ccw_pts = 0.0
    for fi in sample_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frm = cap.read()
        if not ok or frm is None:
            continue

        up_small = cv2.resize(frm, (360, 640))
        ccw_small = cv2.resize(cv2.rotate(frm, cv2.ROTATE_90_COUNTERCLOCKWISE), (640, 360))

        # 1) Upright frontal faces (if CascadeClassifier available)
        if face_cascade is not None:
            g_up = cv2.cvtColor(up_small, cv2.COLOR_BGR2GRAY)
            g_ccw = cv2.cvtColor(ccw_small, cv2.COLOR_BGR2GRAY)
            f_up = face_cascade.detectMultiScale(g_up, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
            f_ccw = face_cascade.detectMultiScale(g_ccw, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
            upright_pts += 2.0 * len(f_up)
            ccw_pts += 2.0 * len(f_ccw)

        # 2) Horizontal CJK subtitle lines in lower half of frame
        up_sub_crop = up_small[int(640 * 0.45):int(640 * 0.96), :]
        ccw_sub_crop = ccw_small[int(360 * 0.45):int(360 * 0.96), :]
        upright_pts += 1.0 * _count_horizontal_cjk(ocr_engine, up_sub_crop)
        ccw_pts += 1.0 * _count_horizontal_cjk(ocr_engine, ccw_sub_crop)

    cap.release()
    # Default safely to upright portrait unless CCW-90 overwhelmingly wins!
    return (ccw_pts >= 6.0) and (ccw_pts > max(1.0, upright_pts) * 3.0)
