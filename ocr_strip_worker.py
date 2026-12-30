"""
Fast GPU DirectML RapidOCR Worker v5 (Zero torch import -> zero OpenMP deadlock).
Supports:
1. `--pipe <video_mp4> <vid_w> <y_min> <y_max> <fps> <out_json>`:
   Streams 4.0 fps (0.25s) BGR24 subtitle strips directly from FFmpeg stdout pipe in-memory
   (zero JPEG disk I/O!), skips blank & duplicate frames via stroke-mask IoU, and extracts
   exact per-frame Chinese text + tight [x1, y1, x2, y2] bounding boxes.
2. Legacy folder mode `<frames_dir> <fps> <out_json> [y_offset]` for auto-probe frames.
"""
import os
import re
import sys
import json
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


def extract_sub_stroke_mask(bgr: np.ndarray, k5: np.ndarray, k3: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bright = (gray >= 198).astype(np.uint8)
    dark = (gray <= 92).astype(np.uint8)
    dark_dilated = cv2.dilate(dark, k5, iterations=1)
    stroke = cv2.bitwise_and(bright, dark_dilated)
    return cv2.dilate(stroke, k3, iterations=1)


_TITLE_CARD_RE = re.compile(
    r"(公司|集团|广告公|公关|传媒|总裁|董事长|总经理|特助|首席|执行官|秘[书書]|经理|主管|职[员具]|人物简介|剧情纯属虚构|纯属虚构|树立正确|未完待续|本剧纯属|如有雷同|敬请期待|下集预告|全剧终|剧终)"
)


def parse_ocr_frame(ocr: RapidOCR, img: np.ndarray, y_offset: int) -> tuple[str, list[int] | None]:
    h_img, w_img = img.shape[:2]
    res, _ = ocr(img)
    valid_items = []
    if res:
        for box, txt, score in res:
            sc = float(score)
            if sc >= 0.52:
                clean_zh = "".join(re.findall(r'[\u4e00-\u9fff0-9，。！？、；：“”‘’]+', txt or "")).strip()
                if len(re.findall(r'[\u4e00-\u9fff]', clean_zh)) >= 1:
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) + y_offset for p in box]
                    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                    valid_items.append((x1, y1, x2, y2, sc, clean_zh))

    if not valid_items:
        return "", None

    valid_items.sort(key=lambda it: 0.5 * (it[1] + it[3]))
    lines = []
    for it in valid_items:
        cy = 0.5 * (it[1] + it[3])
        lh = max(8.0, it[3] - it[1])
        if not lines or abs(cy - lines[-1]["cy"]) > max(32.0, min(58.0, lh * 1.15)):
            lines.append({"cy": cy, "items": [it]})
        else:
            lines[-1]["items"].append(it)
            lines[-1]["cy"] = float(np.mean([0.5 * (x[1] + x[3]) for x in lines[-1]["items"]]))

    cand_lines = []
    for ln in lines:
        ln_items = sorted(ln["items"], key=lambda it: it[0])
        lx1 = min(x[0] for x in ln_items)
        ly1 = min(x[1] for x in ln_items)
        lx2 = max(x[2] for x in ln_items)
        ly2 = max(x[3] for x in ln_items)
        line_cx = 0.5 * (lx1 + lx2)
        if abs(line_cx - 0.5 * w_img) <= w_img * 0.16:
            line_txt = "".join(x[5] for x in ln_items if x[4] >= 0.56)
            if line_txt:
                cand_lines.append((lx1, ly1, lx2, ly2, ly2 - ly1, line_txt))

    if not cand_lines:
        return "", None

    # Filter out small on-screen character nameplate / job-title banners (e.g. "沈宜兰 心广生公司职员")
    if len(cand_lines) >= 2:
        max_lh = max(cl[4] for cl in cand_lines)
        filtered = [
            cl for cl in cand_lines
            if not (cl[4] < max_lh * 0.68 and (_TITLE_CARD_RE.search(cl[5]) or len(cl[5]) <= 12))
        ]
        if filtered:
            cand_lines = filtered
    cand_lines = [cl for cl in cand_lines if not _TITLE_CARD_RE.search(cl[5]) or len(cl[5]) >= 14]
    if not cand_lines:
        return "", None

    kept_boxes = [[cl[0], cl[1], cl[2], cl[3]] for cl in cand_lines]
    kept_texts = [cl[5] for cl in cand_lines]

    text_out = " ".join(kept_texts).strip()
    bbox_out = [
        int(round(min(b[0] for b in kept_boxes))),
        int(round(min(b[1] for b in kept_boxes))),
        int(round(max(b[2] for b in kept_boxes))),
        int(round(max(b[3] for b in kept_boxes))),
    ]
    return text_out, bbox_out


def run_pipe_mode(
    video_mp4: str,
    vid_w: int,
    y_min: int,
    y_max: int,
    fps_sample: float,
    out_json: str,
    use_cpu_parallel: bool = False,
):
    t0 = time.time()
    crop_top = max(0, (int(y_min) // 2) * 2)
    band_h = max(4, ((int(y_max) - crop_top) // 2) * 2)
    w_even = (int(vid_w) // 2) * 2

    hwaccel = "none" if use_cpu_parallel else "auto"
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        *(["-threads", "4"] if use_cpu_parallel else ["-hwaccel", hwaccel]),
        "-i", video_mp4,
        "-vf", f"fps={fps_sample:g},crop={w_even}:{band_h}:0:{crop_top}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frame_bytes = w_even * band_h * 3

    k5 = np.ones((5, 5), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    x_lo, x_hi = int(w_even * 0.10), int(w_even * 0.90)

    if use_cpu_parallel:
        n_workers = min(3, max(1, (os.cpu_count() or 8) // 4))
        threads_per_worker = max(2, min(4, (os.cpu_count() or 8) // n_workers))
        ocr_pool = [
            RapidOCR(
                det_limit_side_len=640,
                det_limit_type="max",
                use_cls=False,
                det_use_dml=False,
                rec_use_dml=False,
                intra_op_num_threads=threads_per_worker,
                inter_op_num_threads=1,
            )
            for _ in range(n_workers)
        ]

        # Stream-submit consecutive duplicate stroke-mask runs to CPU workers immediately (zero RAM buildup!)
        raw_frames = []
        pending_futs = []
        cur_run_indices = []
        cur_best_nz = -1
        cur_best_img = None
        prev_mask = None
        skipped_blank = 0
        reused_dup = 0
        run_counter = 0
        idx = 0

        def _eval_run(r_idx, frame_idxs, best_img):
            worker_ocr = ocr_pool[r_idx % n_workers]
            txt, box = parse_ocr_frame(worker_ocr, best_img, crop_top)
            return frame_idxs, txt, box

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            def _flush_run():
                nonlocal cur_run_indices, cur_best_nz, cur_best_img, run_counter
                if cur_run_indices and cur_best_img is not None:
                    pending_futs.append(ex.submit(_eval_run, run_counter, list(cur_run_indices), cur_best_img))
                    run_counter += 1
                cur_run_indices = []
                cur_best_nz = -1
                cur_best_img = None

            try:
                while True:
                    buf = proc.stdout.read(frame_bytes)
                    if len(buf) < frame_bytes:
                        break
                    t_sec = round(idx / fps_sample, 3)
                    raw_frames.append({"t": t_sec, "text": "", "bbox": None})
                    img = np.frombuffer(buf, dtype=np.uint8).reshape((band_h, w_even, 3))
                    mask = extract_sub_stroke_mask(img[:, x_lo:x_hi], k5, k3)
                    nz = int(np.count_nonzero(mask))

                    if nz < 45:
                        _flush_run()
                        skipped_blank += 1
                        prev_mask = None
                        idx += 1
                        continue

                    if prev_mask is not None and cur_run_indices:
                        inter = int(np.count_nonzero(cv2.bitwise_and(mask, prev_mask)))
                        union = int(np.count_nonzero(cv2.bitwise_or(mask, prev_mask)))
                        if union > 0 and (inter / union) >= 0.84:
                            reused_dup += 1
                            cur_run_indices.append(idx)
                            if nz > cur_best_nz:
                                cur_best_nz = nz
                                cur_best_img = img.copy()
                            prev_mask = mask
                            idx += 1
                            continue

                    _flush_run()
                    cur_run_indices = [idx]
                    cur_best_nz = nz
                    cur_best_img = img.copy()
                    prev_mask = mask
                    idx += 1
                _flush_run()
            finally:
                if proc.stdout:
                    proc.stdout.close()
                proc.wait()

            for fut in pending_futs:
                frame_idxs, txt, box = fut.result()
                for fi in frame_idxs:
                    raw_frames[fi]["text"] = txt
                    raw_frames[fi]["bbox"] = box

        ocr_calls = run_counter
        print(
            f"  [CPU-Parallel Pipe OCR] Done {idx} frames @ {fps_sample:g}fps in {time.time()-t0:.1f}s "
            f"(workers={n_workers}x{threads_per_worker}T | OCR={ocr_calls}, dup_skip={reused_dup}, blank_skip={skipped_blank})",
            flush=True,
        )
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(raw_frames, f, ensure_ascii=False)
        return

    ocr = RapidOCR(det_limit_side_len=640, det_limit_type="max", use_cls=False, det_use_dml=True, rec_use_dml=True)
    raw_frames = []
    prev_mask = None
    prev_text = ""
    prev_bbox = None
    ocr_calls = 0
    skipped_blank = 0
    reused_dup = 0
    idx = 0

    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            t_sec = round(idx / fps_sample, 3)
            idx += 1
            img = np.frombuffer(buf, dtype=np.uint8).reshape((band_h, w_even, 3))
            mask = extract_sub_stroke_mask(img[:, x_lo:x_hi], k5, k3)
            nz = int(np.count_nonzero(mask))

            if nz < 45:
                skipped_blank += 1
                prev_mask = mask
                prev_text = ""
                prev_bbox = None
                raw_frames.append({"t": t_sec, "text": "", "bbox": None})
                continue

            if prev_mask is not None and prev_text:
                inter = int(np.count_nonzero(cv2.bitwise_and(mask, prev_mask)))
                union = int(np.count_nonzero(cv2.bitwise_or(mask, prev_mask)))
                if union > 0 and (inter / union) >= 0.85:
                    reused_dup += 1
                    raw_frames.append({"t": t_sec, "text": prev_text, "bbox": prev_bbox})
                    continue

            ocr_calls += 1
            text_out, bbox_out = parse_ocr_frame(ocr, np.ascontiguousarray(img), crop_top)
            prev_mask = mask
            prev_text = text_out
            prev_bbox = bbox_out
            raw_frames.append({"t": t_sec, "text": text_out, "bbox": bbox_out})

            if idx % 240 == 0:
                print(
                    f"  [GPU Pipe OCR] {idx} frames ({time.time()-t0:.1f}s | "
                    f"OCR={ocr_calls}, dup_skip={reused_dup}, blank_skip={skipped_blank})",
                    flush=True,
                )
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()

    print(
        f"  [GPU Pipe OCR] Done {idx} frames @ {fps_sample:g}fps in {time.time()-t0:.1f}s "
        f"(OCR={ocr_calls}, dup_skip={reused_dup}, blank_skip={skipped_blank})",
        flush=True,
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(raw_frames, f, ensure_ascii=False)


def run_folder_mode(frames_dir: str, fps_sample: float, out_json: str, y_offset: int):
    ocr = RapidOCR(det_limit_side_len=640, det_limit_type="max", use_cls=False, det_use_dml=True, rec_use_dml=True)
    jpgs = sorted(os.path.join(frames_dir, f) for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    raw_frames = []
    for idx, path in enumerate(jpgs):
        t_sec = round(idx / fps_sample, 3)
        img = cv2.imread(path)
        if img is None:
            raw_frames.append({"t": t_sec, "text": "", "bbox": None})
            continue
        text_out, bbox_out = parse_ocr_frame(ocr, img, y_offset)
        raw_frames.append({"t": t_sec, "text": text_out, "bbox": bbox_out})
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(raw_frames, f, ensure_ascii=False)


def run_probe_mode(video_mp4: str, vid_h: int, total_dur: float, out_json: str):
    """Fast in-memory 12-frame PyAV subtitle Y-band probe (zero JPEG disk I/O)."""
    import av
    y_search_top = int(vid_h * 0.50)
    y_search_h = int(vid_h * 0.38)
    ocr = RapidOCR(det_limit_side_len=640, det_limit_type="max", use_cls=False, det_use_dml=True, rec_use_dml=True)
    container = av.open(video_mp4)
    vstream = container.streams.video[0]
    vstream.thread_type = "AUTO"
    rows = []
    times = np.linspace(max(0.5, total_dur * 0.04), max(1.0, total_dur * 0.94), 12)
    tb = float(vstream.time_base)
    for idx, t_s in enumerate(times):
        pts_target = int(t_s / tb) if tb > 0 else 0
        try:
            container.seek(max(0, pts_target), stream=vstream, any_frame=False, backward=True)
            for frm in container.decode(video=0):
                t_f = float(frm.pts * tb) if frm.pts is not None else t_s
                if t_f + 0.05 >= t_s or idx == 0:
                    img = frm.to_ndarray(format="bgr24")[y_search_top : y_search_top + y_search_h, :]
                    txt, bx = parse_ocr_frame(ocr, img, y_search_top)
                    rows.append({"t": round(float(t_s), 2), "text": txt, "bbox": bx})
                    break
        except Exception:
            rows.append({"t": round(float(t_s), 2), "text": "", "bbox": None})
    container.close()
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)


def main():
    if sys.argv[1] == "--probe":
        video_mp4 = sys.argv[2]
        vid_h = int(sys.argv[3])
        total_dur = float(sys.argv[4])
        out_json = sys.argv[5]
        run_probe_mode(video_mp4, vid_h, total_dur, out_json)
    elif sys.argv[1] in ("--pipe", "--pipe-cpu"):
        use_cpu = (sys.argv[1] == "--pipe-cpu")
        video_mp4 = sys.argv[2]
        vid_w = int(sys.argv[3])
        y_min = int(sys.argv[4])
        y_max = int(sys.argv[5])
        fps_sample = float(sys.argv[6])
        out_json = sys.argv[7]
        run_pipe_mode(video_mp4, vid_w, y_min, y_max, fps_sample, out_json, use_cpu_parallel=use_cpu)
    else:
        frames_dir = sys.argv[1]
        fps_sample = float(sys.argv[2])
        out_json = sys.argv[3]
        y_offset = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        run_folder_mode(frames_dir, fps_sample, out_json, y_offset)


if __name__ == "__main__":
    main()
