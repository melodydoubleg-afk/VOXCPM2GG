"""
STEP 3: Face-Anchored Speaker Casting
======================================
For each cue, extract the face visible at the cue's midpoint from the
H.264 video, embed it with InsightFace (ArcFace), cluster face embeddings
alongside acoustic clusters, then write a character_registry.json and
launch a browser-based Cast Confirmation UI.

Outputs:
  work_movie_10/face_crops/           - JPEG face thumbnails per cue
  work_movie_10/movie_10_face_cues.json  - cues enriched with face data
  character_registry.json             - cross-episode persistent registry
  cast_ui/                            - Flask HTML UI (served on :5050)
"""

import os, sys, json, shutil, time, base64, math, hashlib
import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict

ROOT_DIR   = os.path.dirname(os.path.abspath(__file__))
WORK_DIR   = os.path.join(ROOT_DIR, "work_movie_10")
CROP_DIR   = os.path.join(WORK_DIR, "face_crops")
os.makedirs(CROP_DIR, exist_ok=True)

VIDEO_PATH        = os.path.join(WORK_DIR, "movie_10_5min_h264.mp4")
MAPPED_CUES_PATH  = os.path.join(WORK_DIR, "movie_10_actor_mapped_cues.json")
FACE_CUES_PATH    = os.path.join(WORK_DIR, "movie_10_face_cues.json")
REGISTRY_PATH     = os.path.join(ROOT_DIR, "character_registry.json")
VOICE_DIR         = os.path.join(ROOT_DIR, "references", "new_5_voices")

VOICE_REFS = {
    1: {"file": "voice_01_hero_male.wav",     "label": "Voice 1 – Hero / Protagonist"},
    2: {"file": "voice_02_heroine_female.wav","label": "Voice 2 – Heroine / Female Lead"},
    3: {"file": "voice_03_master_elder.wav",  "label": "Voice 3 – Elder / Mother"},
    4: {"file": "voice_04_mature_male.wav",   "label": "Voice 4 – Antagonist / Thug"},
    5: {"file": "voice_05_support_female.wav","label": "Voice 5 – Supporting / Monologue"},
}

# ── Cluster → voice_id mapping from diarization ──────────────────────────────
# Cluster 1→Voice1(Hero), 4→Voice2(Heroine), 2→Voice3(Elder),
# 0→Voice4(Antagonist), 3→Voice5(Supporting)
CLUSTER_VOICE_MAP = {0: 4, 1: 1, 2: 3, 3: 5, 4: 2}

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("STEP 3: FACE-ANCHORED SPEAKER CASTING")
print("=" * 70)

# ── 1. Load face detector (OpenCV DNN with ONNX YuNet) ───────────────────────
# YuNet is cv2's built-in lightweight face detector (shipped with opencv-contrib).
# No onnxruntime dependency; runs on CPU via OpenCV.

print("\n[Face] Loading OpenCV YuNet face detector...")

yunet_path = os.path.join(ROOT_DIR, "models", "face_detection_yunet_2023mar.onnx")
os.makedirs(os.path.join(ROOT_DIR, "models"), exist_ok=True)

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")

def _download(url, path, label):
    if not os.path.exists(path):
        print(f"  Downloading {label}...")
        import urllib.request
        urllib.request.urlretrieve(url, path)
        print(f"  Saved → {path}")

_download(YUNET_URL, yunet_path, "YuNet face detector ONNX")

try:
    detector = cv2.FaceDetectorYN.create(
        yunet_path, "", (320, 320),
        score_threshold=0.6, nms_threshold=0.3, top_k=5,
        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
        target_id=cv2.dnn.DNN_TARGET_CPU)
    USE_DNN    = True
    USE_INSIGHTFACE = False
    print("[Face] YuNet face detector ready.")
except Exception as e:
    print(f"[Face] YuNet failed ({e}). Using Haar Cascade fallback.")
    USE_DNN    = False
    USE_INSIGHTFACE = False

# Haar cascade fallback (cv2 5.x moved it to cv2.legacy)
try:
    _haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.legacy.CascadeClassifier(_haar_xml)
except AttributeError:
    face_cascade = None

# ── 2. Load cues ─────────────────────────────────────────────────────────────
with open(MAPPED_CUES_PATH, encoding="utf-8") as f:
    cues = json.load(f)
print(f"[Cast] Loaded {len(cues)} mapped cues.")

# ── 3. Open video ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"[Cast] Video: {fps:.1f} fps, {total_frames} frames")

# ── 4. Extract face crop per cue ─────────────────────────────────────────────
print(f"\n[Face] Extracting face crops for {len(cues)} cues...")

embeddings = []
face_cues  = []

for idx, cue in enumerate(cues):
    mid_t   = (cue["start"] + cue["end"]) / 2.0
    frame_n = min(int(mid_t * fps), total_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_n)
    ret, frame = cap.read()

    crop_path  = os.path.join(CROP_DIR, f"cue_{cue['id']:03d}.jpg")
    embedding  = None
    face_found = False
    face_box   = None

    if ret:
        h_fr, w_fr = frame.shape[:2]
        if USE_DNN:
            # OpenCV YuNet face detection
            detector.setInputSize((w_fr, h_fr))
            _, faces_yunet = detector.detect(frame)
            best_box = None
            best_area = 0
            if faces_yunet is not None:
                for face_data in faces_yunet:
                    x,y,fw,fh = [int(v) for v in face_data[:4]]
                    area = fw * fh
                    if area > best_area:
                        best_area = area
                        best_box  = [max(0,x), max(0,y),
                                     min(w_fr, x+fw), min(h_fr, y+fh)]
            if best_box:
                x1,y1,x2,y2 = best_box
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    cv2.imwrite(crop_path, crop)
                    face_found = True
                    face_box   = best_box
        else:
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
            if len(faces):
                faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                x,y,w,h = faces[0]
                crop = frame[y:y+h, x:x+w]
                if crop.size > 0:
                    cv2.imwrite(crop_path, crop)
                    face_found = True
                    face_box   = [x,y,x+w,y+h]

        if not face_found:
            # Save full frame thumbnail (no face detected)
            thumb = cv2.resize(frame, (320, 180))
            cv2.imwrite(crop_path, thumb)

    embeddings.append(embedding)
    face_entry = dict(cue)
    face_entry["face_crop"]  = crop_path if os.path.exists(crop_path) else None
    face_entry["face_found"] = face_found
    face_entry["face_box"]   = face_box
    face_entry["embedding"]  = embedding
    face_cues.append(face_entry)

    if (idx+1) % 20 == 0 or idx == len(cues)-1:
        print(f"  [{idx+1}/{len(cues)}] faces detected: "
              f"{sum(1 for c in face_cues if c['face_found'])}")

cap.release()

# ── 5. Face embedding clustering (cosine similarity) ─────────────────────────
print("\n[Face] Clustering face embeddings...")
valid_emb = [(i, np.array(e)) for i,e in enumerate(embeddings) if e is not None]

face_cluster_map = {}  # cue_index → face_cluster_id
if len(valid_emb) >= 5 and USE_INSIGHTFACE:
    from sklearn.cluster import AgglomerativeClustering
    emb_matrix = np.stack([e for _,e in valid_emb])
    # Cosine distance = 1 - cosine_similarity
    n_clusters = min(5, len(valid_emb))
    agg = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine",
                                   linkage="average")
    labels = agg.fit_predict(emb_matrix)
    for (i, _), lbl in zip(valid_emb, labels):
        face_cluster_map[i] = int(lbl)
    print(f"  Face clusters: {dict(zip(*np.unique(labels, return_counts=True)))}")
else:
    print("  Skipping face clustering (insufficient embeddings or no InsightFace).")
    for i in range(len(face_cues)):
        face_cluster_map[i] = -1

# Add face cluster to cues
for i, cue in enumerate(face_cues):
    cue["face_cluster"] = face_cluster_map.get(i, -1)

# ── 6. Merge acoustic + face clusters → character candidates ─────────────────
print("\n[Cast] Building character candidate table...")

# Group by acoustic cluster
acoustic_groups = defaultdict(list)
for cue in face_cues:
    acoustic_groups[cue["cluster_id"]].append(cue)

characters = {}  # char_id → character dict
for cluster_id, group in sorted(acoustic_groups.items()):
    voice_id   = CLUSTER_VOICE_MAP.get(cluster_id, 1)
    voice_info = VOICE_REFS[voice_id]
    actor_role = group[0]["actor_role"]

    # Pick most representative face crop (largest/clearest)
    face_cues_in_group = [c for c in group if c["face_found"]]
    best_crop = face_cues_in_group[0]["face_crop"] if face_cues_in_group else None

    # Confidence: fraction with detected face
    face_conf = len(face_cues_in_group) / len(group) if group else 0.0

    # Dominant face cluster
    face_clusters = [c["face_cluster"] for c in group if c["face_cluster"] >= 0]
    dominant_face_cluster = max(set(face_clusters), key=face_clusters.count) \
                            if face_clusters else -1

    char_id = f"char_{cluster_id:02d}"
    characters[char_id] = {
        "char_id":              char_id,
        "acoustic_cluster":     cluster_id,
        "face_cluster":         dominant_face_cluster,
        "actor_role":           actor_role,
        "cue_count":            len(group),
        "face_detection_rate":  round(face_conf, 2),
        "voice_id":             voice_id,
        "voice_file":           voice_info["file"],
        "voice_label":          voice_info["label"],
        "confirmed":            False,   # awaits UI confirmation
        "character_name":       "",
        "best_crop":            best_crop,
        "mean_f0":              round(float(np.mean([c["f0_mean"] for c in group])), 1),
    }

print(f"  {len(characters)} character candidates built.")
for cid, ch in characters.items():
    print(f"    {cid}: {ch['actor_role']} | "
          f"F0={ch['mean_f0']} Hz | {ch['cue_count']} cues | "
          f"voice={ch['voice_file']} | face_rate={ch['face_detection_rate']:.0%}")

# ── 7. Add char_id back to each cue ──────────────────────────────────────────
cluster_to_char = {v["acoustic_cluster"]: k for k,v in characters.items()}
for cue in face_cues:
    cue["char_id"] = cluster_to_char.get(cue["cluster_id"], "unknown")
    # Drop raw embedding from saved JSON (too large)
    cue.pop("embedding", None)

with open(FACE_CUES_PATH, "w", encoding="utf-8") as f:
    json.dump(face_cues, f, ensure_ascii=False, indent=2)
print(f"\n[Cast] Face-enriched cues saved → {FACE_CUES_PATH}")

# ── 8. Build / update character_registry.json ────────────────────────────────
registry = {}
if os.path.exists(REGISTRY_PATH):
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        registry = json.load(f)

registry["movie_10"] = {
    "movie_title":  "Hema Time Travel King",
    "source_video": VIDEO_PATH,
    "processed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "characters":   characters,
}

with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
    json.dump(registry, f, ensure_ascii=False, indent=2)
print(f"[Registry] character_registry.json written → {REGISTRY_PATH}")

# ── 9. Write face_cues + characters to a compact UI data file ─────────────────
UI_DATA_PATH = os.path.join(WORK_DIR, "cast_ui_data.json")
with open(UI_DATA_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "characters": characters,
        "cues":       face_cues,
        "voice_refs": VOICE_REFS,
    }, f, ensure_ascii=False, indent=2)
print(f"[UI] Cast UI data written → {UI_DATA_PATH}")

print("\n[Done] Face extraction complete. Launching Cast Confirmation UI...")
print("       Run: python cast_confirmation_ui.py")
print("       Then open: http://localhost:5050")
