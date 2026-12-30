# -*- coding: utf-8 -*-
"""
Khmer Dub Pro v20.2 — Fast, Clean-Audio, Single-Pass Dubbing Launcher
======================================================================
Keeps locked v19.0-LOCKED core files (khmer_dub_pro_cli.py, avsd_movie_diarizer.py,
voxcpm2_turbo.py, etc.) 100% untouched.

Upgrades applied in v20.2:
  1. Clean Audio Start/End:
     - Sanitizes all non-override studio reference WAVs (DC removal, 18ms cosine
       fades, 120ms clean silence pad) into references/_sanitized_v20/.
     - Trims AudioVAE edge buzz + DC offset + 18ms raised-cosine edge fades
       BEFORE RMS gain amplification (prevents 3.2x boost of tail hiss).
     - Pads 30ms silence around RubberBand input with window=standard.
     - Strips stage-4 aecho reverb ring by default (--keep-reverb to restore).
  2. Speed Upgrades:
     - Tighter max_khmer_chars() budget calibration (--budget-scale 0.84) so
       ~85-90% of Pass-0 translations fit without Pass 1-3 re-voicing.
     - Upgrades VoxCPM2TurboEngine max_cache_len 640 -> 1024 to prevent
       1-by-1 CUDAGraph fallback on longer Pass-0 cues.
     - Single-pass Stage 5 NVENC: combines subtitle blur, Khmer subs, logo,
       channel name, watermark, copyright bar, and --rotate 90|180|270 into
       ONE GPU encode pass instead of 2-3 separate re-encodes.
  3. Clean Workspace & Multi-Part Support:
     - --split-parts 1800 runs full movies in clean 30-min parts in one command.
     - --cleanup-temp removes heavy intermediate Demucs/clip/chunk/orphan files
       after export succeeds.
"""

import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import sosfiltfilt

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import khmer_dub_pro_cli as k
import voxcpm2_turbo

# Roles already sliced dynamically inside khmer_dub_pro_cli.stage4 (_CLEAN_REF_OVERRIDES)
_STAGE4_OVERRIDDEN_ROLES = {"DRAMA_FEMALE", "PRO_DRAMA_FEMALE", "ELDER_MALE", "HERO_MALE"}

REMOVED_STUDIO_VOICES = {
    "MATURE_MOTHER_FEMALE",
    "DRAMA_FEMALE",
    "SWEET_YOUNG_FEMALE",
    "YOUNG_HERO_MALE",
    "BESTFRIEND_MALE",
    "USER_NOBLE_MALE",
    "VILLAIN_MALE",
}

SELECTED_PACK_VOICE_SPECS = [
    # Female (4 from selected_voices_pack)
    ("PACK_S5_GRACEFUL", "voxcpm2:female_lead_S5", "FEMALE"),
    ("PACK_F5_ACTION", "voxcpm2:female_lead_F5", "FEMALE"),
    ("PACK_F1_SENIOR", "voxcpm2:F1_heroine", "FEMALE"),
    ("PACK_F2_GENTLE", "voxcpm2:F2_sweet", "FEMALE"),
    # Male (5 from selected_voices_pack)
    ("PACK_M1_CINEMATIC", "voxcpm2:male_lead_M1", "MALE"),
    ("PACK_M4_WHISPER", "voxcpm2:M4_horror", "MALE"),
    ("PACK_M5_ACTION", "voxcpm2:M5_confident", "MALE"),
    ("PACK_M7_ANTIHERO", "voxcpm2:M7_antihero", "MALE"),
    ("PACK_M8_YOUTHFUL", "voxcpm2:M8_youthful", "MALE"),
]

CUSTOM_CAST_POOL = {
    "FEMALE": [
        "HEROINE_FEMALE",
        "PRO_DRAMA_FEMALE",
        "LIVELY_FEMALE",
        "GENTLE_LADY_FEMALE",
        "PACK_S5_GRACEFUL",
        "PACK_F5_ACTION",
        "PACK_F1_SENIOR",
        "PACK_F2_GENTLE",
    ],
    "MALE": [
        "CEO_MALE",
        "ELDER_MALE",
        "HERO_MALE",
        "USER_DRAMA_MALE",
        "PACK_M1_CINEMATIC",
        "PACK_M4_WHISPER",
        "PACK_M5_ACTION",
        "PACK_M7_ANTIHERO",
        "PACK_M8_YOUTHFUL",
    ],
}

VOICE_ROLE_LABELS = {
    "HEROINE_FEMALE": "HEROINE FEMALE (Female Lead)",
    "PRO_DRAMA_FEMALE": "PRO DRAMA FEMALE (2nd Female Lead)",
    "LIVELY_FEMALE": "LIVELY FEMALE (Age 20-28)",
    "GENTLE_LADY_FEMALE": "GENTLE LADY FEMALE (Age 30-50)",
    "PACK_S5_GRACEFUL": "PACK S5 GRACEFUL (Co-Lead 25-30)",
    "PACK_F5_ACTION": "PACK F5 ACTION (Action Female)",
    "PACK_F1_SENIOR": "PACK F1 SENIOR (Senior Woman 50-65)",
    "PACK_F2_GENTLE": "PACK F2 GENTLE (Mature Woman 40-50)",
    "CEO_MALE": "CEO MALE (Male Lead)",
    "ELDER_MALE": "ELDER MALE (2nd Male Lead)",
    "HERO_MALE": "HERO MALE (Age 25-30)",
    "USER_DRAMA_MALE": "USER DRAMA MALE (Supporting Male)",
    "PACK_M1_CINEMATIC": "PACK M1 CINEMATIC (Deep Male Lead)",
    "PACK_M4_WHISPER": "PACK M4 WHISPER (Thriller / Whisper)",
    "PACK_M5_ACTION": "PACK M5 ACTION (Confident Early 30s)",
    "PACK_M7_ANTIHERO": "PACK M7 ANTIHERO (Brooding Early 30s)",
    "PACK_M8_YOUTHFUL": "PACK M8 YOUTHFUL (Modern Early 20s)",
}


def _register_selected_pack_voices() -> int:
    """Register the 9 user-selected voices from references/selected_voices_pack/ into k.SAVED_VOICES."""
    pack_dir = os.path.join(ROOT_DIR, "references", "selected_voices_pack")
    san_dir = os.path.join(pack_dir, "_sanitized_v20")
    manifest_path = os.path.join(pack_dir, "selected_voices_manifest.json")
    if not os.path.isfile(manifest_path):
        return 0
    try:
        manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    except Exception:
        return 0
    by_id = {m.get("id"): m for m in manifest if isinstance(m, dict)}
    added = 0
    for role_key, pack_id, gender in SELECTED_PACK_VOICE_SPECS:
        m = by_id.get(pack_id)
        if not m:
            continue
        raw_p = os.path.join(pack_dir, m.get("relative_file", "").replace("/", os.sep))
        stem = os.path.splitext(os.path.basename(raw_p))[0]
        san_p = os.path.join(san_dir, f"{stem}_v20clean.wav")
        use_p = san_p if os.path.isfile(san_p) else raw_p
        if not os.path.isfile(use_p):
            continue
        ah = k._sha256_audio_file(use_p)
        entry = {
            "file": os.path.basename(use_p),
            "path": use_p,
            "gender": gender,
            "role": role_key,
            "desc": m.get("description", ""),
            "duration_sec": float(m.get("duration_sec", 6.0) or 6.0),
            "khmer_verbatim": m.get("ref_text", ""),
            "verified": True,
            "audio_sha256": ah,
        }
        k.SAVED_VOICES[role_key] = entry
        k.ALL_PROMPTS_BY_FILE[entry["file"]] = entry
        if gender == "MALE":
            k.MALE_ROLES.add(role_key)
        else:
            k.FEMALE_ROLES.add(role_key)
        added += 1
    # Keep k.CAST_POOL synced to the exact 17-voice (8F / 9M) roster
    for g in ("FEMALE", "MALE"):
        k.CAST_POOL[g] = [r for r in CUSTOM_CAST_POOL[g] if r in k.SAVED_VOICES and r not in REMOVED_STUDIO_VOICES]
    return added


_register_selected_pack_voices()


def _sanitize_all_voice_refs(tts_steps: int = 10) -> None:
    """Sanitize studio reference WAVs (DC removal + edge fade + 120ms silence pad) once into references/_sanitized_v20/."""
    san_dir = os.path.join(ROOT_DIR, "references", "_sanitized_v20")
    os.makedirs(san_dir, exist_ok=True)
    updated = 0
    for role, v_info in list(k.SAVED_VOICES.items()):
        if role in _STAGE4_OVERRIDDEN_ROLES:
            if tts_steps != 8:
                base_h = v_info.get("audio_sha256", "")
                v_info["audio_sha256"] = hashlib.sha256(f"{base_h}|s{tts_steps}".encode("utf-8")).hexdigest()[:16]
            continue
        src_path = v_info.get("path", "")
        if not src_path or not os.path.exists(src_path):
            continue
        san_path = os.path.join(san_dir, f"{role}_v20clean.wav")
        if not os.path.exists(san_path):
            rw, rsr = sf.read(src_path, dtype="float32")
            rm = rw.mean(axis=1) if rw.ndim > 1 else rw.copy()
            rm = rm - float(np.mean(rm))
            pk = float(np.max(np.abs(rm))) if len(rm) else 0.0
            if pk > 1e-5:
                nz = np.flatnonzero(np.abs(rm) > max(0.0015, pk * 0.015))
                if len(nz):
                    s0 = max(0, int(nz[0]) - int(0.04 * rsr))
                    e0 = min(len(rm), int(nz[-1]) + int(0.06 * rsr))
                    rm = rm[s0:e0].copy()
            fade_n = min(int(0.018 * rsr), len(rm) // 6)
            if fade_n > 4:
                tc = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
                fin = 0.5 * (1.0 - np.cos(tc))
                rm[:fade_n] *= fin
                rm[-fade_n:] *= fin[::-1]
            pad = np.zeros(int(0.12 * rsr), dtype=np.float32)
            sf.write(san_path, np.concatenate([pad, rm, pad]), rsr)
        v_info["path"] = san_path
        raw_sha = k._sha256_audio_file(san_path)
        v_info["audio_sha256"] = hashlib.sha256(f"{raw_sha}|s{tts_steps}".encode("utf-8")).hexdigest()[:16]
        updated += 1
    if updated:
        k.ALL_PROMPTS_BY_FILE = {v["file"]: v for v in k.SAVED_VOICES.values()}


def _v20_fast_in_memory_master(wav: np.ndarray) -> np.ndarray:
    """Clean DC + highpass + edge VAE-buzz trim + 18ms cosine fades BEFORE RMS leveling."""
    x = np.asarray(wav, dtype=np.float64).copy()
    sr = 48000
    if len(x) == 0:
        return x.astype(np.float32)

    x -= float(np.mean(x))
    if len(x) > 512:
        x = sosfiltfilt(k._HP_SOS, x)

    # Trim AudioVAE edge buzz before RMS gain amplifies quiet artifacts
    win = max(1, int(0.02 * sr))
    n_w = len(x) // win
    if n_w >= 2:
        rms_w = np.sqrt(np.mean(x[: n_w * win].reshape(n_w, win) ** 2, axis=1))
        pk_rms = float(np.max(rms_w))
        act = np.flatnonzero(rms_w > max(0.0020, pk_rms * 0.022))
        if len(act):
            s_i = max(0, int(act[0]) * win - int(0.035 * sr))
            e_i = min(len(x), (int(act[-1]) + 1) * win + int(0.055 * sr))
            x = x[s_i:e_i].copy()

    edge_f = min(int(0.016 * sr), len(x) // 4)
    if edge_f > 4:
        tc = np.linspace(0.0, np.pi, edge_f, dtype=np.float64)
        fin = 0.5 * (1.0 - np.cos(tc))
        x[:edge_f] *= fin
        x[-edge_f:] *= fin[::-1]

    abs_x = np.abs(x)
    active = x[abs_x > max(0.004, float(np.max(abs_x)) * 0.06)]
    rms = float(np.sqrt(np.mean(active ** 2))) if len(active) > 400 else float(np.sqrt(np.mean(x ** 2)))
    if rms > 1e-5:
        target_rms = 0.145
        gain = np.clip(target_rms / rms, 0.35, 2.5)
        x = x * gain
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.84:
        x = np.tanh(x / peak * 1.15) / np.tanh(1.15) * 0.84
    return x.astype(np.float32)


def _v20_trim_tts_silence(arr: np.ndarray, sr: int = 48000, thr: float = 0.0025) -> np.ndarray:
    """Gentler edge trimming (0.025*pk_rms, 55ms lead / 85ms tail) + smooth cosine edge fades."""
    mono = arr.mean(axis=1) if arr.ndim > 1 else arr
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    else:
        arr = arr.copy()

    win_edge = max(1, int(0.02 * sr))
    n_edge = len(mono) // win_edge
    if n_edge >= 2:
        rms_edge = np.sqrt(np.mean(mono[: n_edge * win_edge].reshape(n_edge, win_edge) ** 2, axis=1))
        pk_rms = float(np.max(rms_edge))
        thr_rms = max(thr, pk_rms * 0.025)
        act_edge = np.flatnonzero(rms_edge > thr_rms)
        if len(act_edge) == 0:
            return arr[: int(0.05 * sr)]
        s_i = max(0, int(act_edge[0]) * win_edge - int(0.035 * sr))
        e_i = min(len(arr), (int(act_edge[-1]) + 1) * win_edge + int(0.055 * sr))
        trimmed = arr[s_i:e_i].copy()
    else:
        dyn_thr = max(thr, float(np.max(np.abs(mono))) * 0.015) if len(mono) else thr
        nz = np.flatnonzero(np.abs(mono) > dyn_thr)
        if len(nz) == 0:
            return arr[: int(0.05 * sr)]
        pad_s = int(0.035 * sr)
        pad_e = int(0.055 * sr)
        trimmed = arr[max(0, int(nz[0]) - pad_s) : min(len(arr), int(nz[-1]) + pad_e)].copy()

    m_tr = trimmed.mean(axis=1)
    win = max(1, int(0.015 * sr))
    n_w = len(m_tr) // win
    if n_w >= 14:
        rms_w = np.sqrt(np.mean(m_tr[: n_w * win].reshape(n_w, win) ** 2, axis=1))
        sil_thr = max(0.0022, float(np.percentile(rms_w, 85)) * 0.03)
        is_sil = rms_w < sil_thr
        chunks = []
        i_w = 0
        min_gap_w = 8
        keep_side = 1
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

    edge_f = min(int(0.016 * sr), len(trimmed) // 4)
    if edge_f > 4:
        t_curve = np.linspace(0.0, np.pi, edge_f, dtype=np.float32)[:, None]
        fade_in = 0.5 * (1.0 - np.cos(t_curve))
        trimmed[:edge_f] *= fade_in
        trimmed[-edge_f:] *= fade_in[::-1]

    return trimmed


def _load_v20_font(font_size: int):
    for fpath in (
        r"C:\Windows\Fonts\leelauib.ttf",
        r"C:\Windows\Fonts\leelawui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    ):
        if os.path.exists(fpath):
            try:
                return ImageFont.truetype(fpath, font_size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_top_right_badge_png(
    logo_path: str,
    channel_name: str,
    out_png: str,
    vid_w: int,
    logo_scale: float = 0.17,
) -> str:
    """Combine circular logo + centered channel name underneath into one transparent RGBA badge."""
    logo_size = max(110, int(round(vid_w * logo_scale)))
    logo_im = Image.open(logo_path).convert("RGBA").resize((logo_size, logo_size), Image.Resampling.LANCZOS)

    if not channel_name:
        logo_im.save(out_png)
        return out_png

    font_sz = max(20, int(round(vid_w * 0.024)))
    font = _load_v20_font(font_sz)
    tmp_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bbox = tmp_draw.textbbox((0, 0), channel_name, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    pad_x = 16
    pad_y = 6
    pill_w = tw + pad_x * 2
    pill_h = th + pad_y * 2
    gap = 8

    badge_w = max(logo_size, pill_w) + 8
    badge_h = logo_size + gap + pill_h + 6
    badge = Image.new("RGBA", (badge_w, badge_h), (0, 0, 0, 0))

    logo_x = (badge_w - logo_size) // 2
    badge.paste(logo_im, (logo_x, 0), logo_im)

    draw = ImageDraw.Draw(badge)
    pill_x0 = (badge_w - pill_w) // 2
    pill_y0 = logo_size + gap
    pill_x1 = pill_x0 + pill_w
    pill_y1 = pill_y0 + pill_h
    draw.rounded_rectangle(
        (pill_x0, pill_y0, pill_x1, pill_y1),
        radius=pill_h // 2,
        fill=(10, 14, 18, 175),
        outline=(255, 220, 130, 200),
        width=2,
    )
    tx = (badge_w - tw) // 2 - bbox[0]
    ty = pill_y0 + (pill_h - th) // 2 - bbox[1]
    draw.text((tx, ty), channel_name, font=font, fill=(255, 245, 220, 250))

    badge.save(out_png)
    return out_png


def _build_diag_watermark_png(
    text: str,
    out_png: str,
    vid_w: int,
    vid_h: int,
    alpha: int = 14,
    style: str = "minimal",
) -> str:
    """Generate a subtle semi-transparent watermark PNG ('diag', 'float', or 'minimal')."""
    alpha = max(6, min(180, int(alpha)))
    if style == "float":
        font_size = max(40, int(vid_w * 0.056))
        font = _load_v20_font(font_size)
        tmp_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        bbox = tmp_draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        box_w, box_h = tw + 80, th + 60
        layer = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.text((40 - bbox[0], 30 - bbox[1]), text, font=font, fill=(255, 255, 255, alpha))
        rotated = layer.rotate(20, expand=True, resample=Image.Resampling.BICUBIC)
        rotated.save(out_png)
        return out_png

    canvas = Image.new("RGBA", (vid_w, vid_h), (0, 0, 0, 0))
    txt_layer = Image.new("RGBA", (vid_w * 2, vid_h * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(txt_layer)
    font_size = max(34, int(vid_w * 0.048))
    font = _load_v20_font(font_size)

    if style == "minimal":
        draw.text((int(vid_w * 0.60), int(vid_h * 0.65)), text, font=font, fill=(255, 255, 255, alpha))
        draw.text((int(vid_w * 0.95), int(vid_h * 1.18)), text, font=font, fill=(255, 255, 255, alpha))
    else:
        step_x = max(420, int(vid_w * 0.58))
        step_y = max(300, int(vid_h * 0.25))
        for y in range(0, vid_h * 2, step_y):
            for x in range(0, vid_w * 2, step_x):
                draw.text((x, y), text, font=font, fill=(255, 255, 255, alpha))

    rotated = txt_layer.rotate(28, resample=Image.Resampling.BICUBIC)
    cx, cy = rotated.width // 2, rotated.height // 2
    crop_box = (cx - vid_w // 2, cy - vid_h // 2, cx + vid_w // 2, cy + vid_h // 2)
    canvas.paste(rotated.crop(crop_box), (0, 0))
    canvas.save(out_png)
    return out_png


def _prepare_stage5_branding_assets(
    work_dir: str,
    vid_w: int,
    vid_h: int,
    logo_path: str = "",
    logo_scale: float = 0.17,
    channel_name: str = "",
    watermark_text: str = "",
    watermark_alpha: int = 14,
    watermark_style: str = "minimal",
    copyright_text: str = "",
    rotate_deg: int = 0,
    brand: str = "none",
) -> dict:
    """Build branding assets once so Stage 5 injects them in a single NVENC pass."""
    if brand == "promelody":
        bdir = os.path.join(ROOT_DIR, "branding_assets", "promelody")
        wm_src = os.path.join(bdir, "promelody_watermark_diag.png")
        halo_src = os.path.join(bdir, "promelody_halo_296.png")
        badge_src = os.path.join(bdir, "promelody_badge_static_264x348.png")
        ass_path = os.path.join(work_dir, "_v20_copyright.ass")
        bar_line = copyright_text or r"{\c&H002E32E6&}🔔{\c&H00FFFFFF&} ចុច Subscribe & កណ្ដឹង • រក្សាសិទ្ធិគ្រប់យ៉ាង © Pro Melody"
        with open(ass_path, "w", encoding="utf-8") as f:
            f.write(
                "[Script Info]\nScriptType: v4.00+\n"
                "PlayResX: 1080\nPlayResY: 1920\n\n"
                "[V4+ Styles]\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
                "Style: BrandBar,Leelawadee UI,34,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,1.8,1.0,2,36,36,42,1\n\n"
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                f"Dialogue: 0,0:00:00.00,9:59:59.00,BrandBar,,0,0,0,,{bar_line}\n"
            )
        return {
            "active": True,
            "brand": "promelody",
            "rotate_deg": rotate_deg,
            "wm_png": wm_src,
            "halo_png": halo_src,
            "badge_png": badge_src,
            "ass_path": ass_path,
        }

    out_w, out_h = (vid_h, vid_w) if rotate_deg in (90, 270) else (vid_w, vid_h)
    assets = {"active": False, "rotate_deg": rotate_deg, "wm_png": "", "badge_png": "", "ass_path": ""}
    if watermark_text:
        wm_png = os.path.join(work_dir, "_v20_wm.png")
        _build_diag_watermark_png(watermark_text, wm_png, out_w, out_h, alpha=watermark_alpha, style=watermark_style)
        assets["wm_png"] = wm_png
        assets["watermark_style"] = watermark_style
        assets["active"] = True
    if logo_path and os.path.exists(logo_path):
        badge_png = os.path.join(work_dir, "_v20_badge.png")
        _build_top_right_badge_png(logo_path, channel_name, badge_png, min(out_w, out_h), logo_scale=logo_scale)
        assets["badge_png"] = badge_png
        assets["pad_x"] = max(24, int(round(min(out_w, out_h) * 0.03)))
        assets["pad_y"] = max(22, int(round(min(out_w, out_h) * 0.025)))
        assets["active"] = True
    if copyright_text:
        ass_path = os.path.join(work_dir, "_v20_copyright.ass")
        font_sz = max(22, int(round(min(out_w, out_h) * 0.028)))
        margin_v = max(20, int(round(out_h * 0.022)))
        bar_h = font_sz + margin_v * 2
        bar_y = out_h - bar_h
        with open(ass_path, "w", encoding="utf-8") as f:
            f.write(
                "[Script Info]\nScriptType: v4.00+\n"
                f"PlayResX: {out_w}\nPlayResY: {out_h}\n\n"
                "[V4+ Styles]\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
                f"Style: CopyBar,Leelawadee UI,{font_sz},&H00E8F5FF,&H000000FF,&H00000000,&H90000000,1,0,0,0,100,100,0,0,1,1.6,0.8,2,24,24,{margin_v},1\n\n"
                "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                f"Dialogue: 0,0:00:00.00,9:59:59.00,CopyBar,,0,0,0,,{copyright_text}\n"
            )
        assets["ass_path"] = ass_path
        assets["bar_y"] = bar_y
        assets["bar_h"] = bar_h
        assets["vid_w"] = out_w
        assets["active"] = True
    if rotate_deg in (90, 180, 270):
        assets["active"] = True
    return assets


_STAGE5_INJECT_LOCK = threading.Lock()


def _inject_singlepass_filter(filter_file: str, cwd: str, assets: dict) -> None:
    """Append watermark, animated badge, copyright bar, and rotation right inside Stage 5 filter_complex."""
    if not assets or not assets.get("active"):
        return
    with _STAGE5_INJECT_LOCK:
        _inject_singlepass_filter_unlocked(filter_file, cwd, assets)


def _inject_singlepass_filter_unlocked(filter_file: str, cwd: str, assets: dict) -> None:
    fpath = filter_file if os.path.isabs(filter_file) else os.path.join(cwd, filter_file)
    if not os.path.exists(fpath):
        return
    raw = open(fpath, "r", encoding="utf-8").read().strip()
    if not raw.endswith("[vout]"):
        return

    base = raw[: -len("[vout]")].rstrip(",")
    rot = assets.get("rotate_deg", 0)
    if assets.get("brand") == "promelody":
        local_wm = "_v20_wm.png"
        local_halo = "_v20_halo.png"
        local_badge = "_v20_badge.png"
        local_ass = "_v20_copyright.ass"
        for src_k, dst_fn in (("wm_png", local_wm), ("halo_png", local_halo), ("badge_png", local_badge), ("ass_path", local_ass)):
            src_p = assets.get(src_k, "")
            dst_p = os.path.join(cwd, dst_fn)
            if src_p and os.path.exists(src_p) and not os.path.exists(dst_p):
                shutil.copy2(src_p, dst_p)
        rot_tail = ""
        if rot == 270:
            rot_tail = ",transpose=2,setsar=1"
        elif rot == 90:
            rot_tail = ",transpose=1,setsar=1"
        elif rot == 180:
            rot_tail = ",hflip,vflip,setsar=1"
        fc_parts = [
            f"movie={local_halo},loop=-1:size=1:start=0,setpts=N/30/TB,format=rgba,rotate='t*0.65':ow=296:oh=296:fillcolor=none[halo_rot]",
            f"movie={local_wm}[wm0]",
            f"movie={local_badge}[bg0]",
            f"{base},scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2[v_up]",
            "[v_up][wm0]overlay=x='(W-w)/2+110*sin(t*0.28)':y='1040+45*cos(t*0.38)':eof_action=repeat[v_wm]",
            "[v_wm][halo_rot]overlay=x='746+14*sin(t*0.7)':y='40+12*cos(t*0.9)':shortest=1[v_h]",
            "[v_h][bg0]overlay=x='762+14*sin(t*0.7)':y='56+12*cos(t*0.9)':eof_action=repeat,"
            "drawbox=x=0:y=1792:w=1080:h=128:color=0x0A0A0C@0.92:t=fill,"
            "drawbox=x=0:y=1792:w=1080:h=3:color=0xE6322E@0.95:t=fill,"
            f"ass={local_ass}{rot_tail}[vout]",
        ]
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(";".join(fc_parts) + "\n")
        return

    cur = "[v_pre_brand]"
    parts = [f"{base}{cur}"]
    idx = 0

    if rot == 270:
        parts[0] = f"{base},transpose=2,setsar=1{cur}"
    elif rot == 90:
        parts[0] = f"{base},transpose=1,setsar=1{cur}"
    elif rot == 180:
        parts[0] = f"{base},hflip,vflip,setsar=1{cur}"

    if assets.get("wm_png"):
        local_wm = "_v20_wm.png"
        dst_wm = os.path.join(cwd, local_wm)
        if os.path.abspath(assets["wm_png"]) != os.path.abspath(dst_wm):
            shutil.copy2(assets["wm_png"], dst_wm)
        idx += 1
        wm_lbl = f"[wm{idx}]"
        nxt = f"[vb{idx}]"
        parts.append(f"movie={local_wm}{wm_lbl}")
        if assets.get("watermark_style") == "float":
            parts.append(
                f"{cur}{wm_lbl}overlay=x='(W-w)/2+90*sin(t*0.35)':y='H*0.52+45*cos(t*0.45)':eof_action=repeat{nxt}"
            )
        else:
            parts.append(f"{cur}{wm_lbl}overlay=0:0:eof_action=repeat{nxt}")
        cur = nxt

    if assets.get("badge_png"):
        local_bg = "_v20_badge.png"
        dst_bg = os.path.join(cwd, local_bg)
        if os.path.abspath(assets["badge_png"]) != os.path.abspath(dst_bg):
            shutil.copy2(assets["badge_png"], dst_bg)
        idx += 1
        bg_lbl = f"[bg{idx}]"
        nxt = f"[vb{idx}]"
        px, py = assets["pad_x"], assets["pad_y"]
        parts.append(f"movie={local_bg}{bg_lbl}")
        parts.append(
            f"{cur}{bg_lbl}overlay=x='W-w-{px}+6*cos(t*0.9)':y='{py}+8*sin(t*1.6)':eof_action=repeat{nxt}"
        )
        cur = nxt

    post = []
    if assets.get("ass_path"):
        local_ass = "_v20_copyright.ass"
        dst_ass = os.path.join(cwd, local_ass)
        if os.path.abspath(assets["ass_path"]) != os.path.abspath(dst_ass):
            shutil.copy2(assets["ass_path"], dst_ass)
        post.append(f"drawbox=x=0:y={assets['bar_y']}:w={assets['vid_w']}:h={assets['bar_h']}:color=0x0A0C10@0.62:t=fill")
        post.append(f"ass={local_ass}")

    if post:
        parts.append(f"{cur}" + ",".join(post) + "[vout]")
    else:
        parts[-1] = parts[-1][: -len(cur)] + "[vout]"

    with open(fpath, "w", encoding="utf-8") as f:
        f.write(";".join(parts) + "\n")


_ACTIVE_STAGE5_ASSETS: dict = {}


def _install_v20_subprocess_hooks(keep_reverb: bool = False) -> None:
    """
    Hooks subprocess.run for:
      1. 30ms silence-padded RubberBand with window=standard (clean audio edges).
      2. Clean final mix without 16ms aecho edge ringing (unless --keep-reverb).
      3. Single-pass Stage 5 injection of branding + rotation inside chunk/main filter scripts.
    """
    orig_run = subprocess.run

    @functools.wraps(orig_run)
    def _v20_run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and len(cmd) >= 4 and os.path.basename(str(cmd[0])).lower().startswith("ffmpeg"):
            cmd_list = list(cmd)
            # 1. RubberBand edge-safe time stretching
            if "-af" in cmd_list and kwargs.get("input") is not None:
                af_idx = cmd_list.index("-af")
                if af_idx + 1 < len(cmd_list) and "rubberband=tempo=" in str(cmd_list[af_idx + 1]):
                    af_str = str(cmd_list[af_idx + 1]).replace("window=short", "window=standard")
                    cmd_list[af_idx + 1] = af_str
                    m_tempo = re.search(r"tempo=([0-9.]+)", af_str)
                    tempo = float(m_tempo.group(1)) if m_tempo else 1.0
                    sr = 48000
                    if "-ar" in cmd_list:
                        try:
                            sr = int(cmd_list[cmd_list.index("-ar") + 1])
                        except Exception:
                            sr = 48000
                    arr = np.frombuffer(kwargs["input"], dtype="<f4").reshape(-1, 2)
                    pad_in = int(0.030 * sr)
                    zeros = np.zeros((pad_in, 2), dtype="<f4")
                    padded = np.vstack([zeros, arr, zeros])
                    new_kwargs = dict(kwargs)
                    new_kwargs["input"] = padded.tobytes()
                    res = orig_run(cmd_list, *args, **new_kwargs)
                    if res.stdout:
                        out_arr = np.frombuffer(res.stdout, dtype="<f4").reshape(-1, 2).copy()
                        pad_out = int(round(pad_in / max(1.0, tempo)))
                        if len(out_arr) > 2 * pad_out + int(0.02 * sr):
                            out_arr = out_arr[pad_out : len(out_arr) - pad_out]
                        res = subprocess.CompletedProcess(
                            res.args, res.returncode, stdout=out_arr.astype("<f4").tobytes(), stderr=res.stderr
                        )
                    return res

            # 2. Clean final mix without 16ms echo ring
            if not keep_reverb and "-filter_complex" in cmd_list:
                fc_idx = cmd_list.index("-filter_complex")
                if fc_idx + 1 < len(cmd_list) and "aecho=0.92:0.92:16:0.07," in str(cmd_list[fc_idx + 1]):
                    cmd_list[fc_idx + 1] = str(cmd_list[fc_idx + 1]).replace("aecho=0.92:0.92:16:0.07,", "")
                    return orig_run(cmd_list, *args, **kwargs)

            # 3. Single-pass Stage 5 branding + rotation
            if _ACTIVE_STAGE5_ASSETS.get("active") and "-/filter_complex" in cmd_list:
                fc_idx = cmd_list.index("-/filter_complex")
                if fc_idx + 1 < len(cmd_list):
                    cwd = kwargs.get("cwd") or os.getcwd()
                    _inject_singlepass_filter(str(cmd_list[fc_idx + 1]), cwd, _ACTIVE_STAGE5_ASSETS)
                    try:
                        return orig_run(cmd_list, *args, **kwargs)
                    except subprocess.CalledProcessError:
                        time.sleep(1.5)
                        return orig_run(cmd_list, *args, **kwargs)

        return orig_run(cmd, *args, **kwargs)

    subprocess.run = _v20_run


def _cleanup_work_intermediates(work_dir: str, cues: list) -> None:
    """Safely remove heavy intermediate files (Demucs, clip copy, chunks, orphaned WAVs) after success."""
    freed = 0
    for item in os.listdir(work_dir):
        p = os.path.join(work_dir, item)
        if item.startswith("clip_studio") and item.endswith(".mp4") and os.path.isfile(p):
            freed += os.path.getsize(p)
            os.remove(p)
        elif item in ("vocals_16k_mono.wav", "pro_v5_voices_48k.wav", "pro_v5_master_48k.wav") and os.path.isfile(p):
            freed += os.path.getsize(p)
            os.remove(p)
        elif (item.startswith("demucs_fast") or item == "stage5_chunks") and os.path.isdir(p):
            for r, _, fs in os.walk(p):
                for fn in fs:
                    try:
                        freed += os.path.getsize(os.path.join(r, fn))
                    except Exception:
                        pass
            shutil.rmtree(p, ignore_errors=True)

    tts_dir = os.path.join(work_dir, "voxcpm2_pro_v5_cache")
    if os.path.isdir(tts_dir):
        active_wavs = {os.path.abspath(c["tts_wav"]) for c in (cues or []) if c.get("tts_wav")}
        for fn in os.listdir(tts_dir):
            fp = os.path.abspath(os.path.join(tts_dir, fn))
            if fp not in active_wavs and os.path.isfile(fp):
                freed += os.path.getsize(fp)
                os.remove(fp)

    print(f"  [v20 Cleanup] Removed {freed / (1024 * 1024):.1f} MB of intermediate files.", flush=True)


_GENERIC_CHAR_PAT = re.compile(
    r"^(?:char[_\s]*\d*|speaker[_\s]*\d*|extra[_\s]*[mf]?\d*|路人|宾客|旁观者|食客|男宾|女宾|男客|女客|"
    r"同事|八卦同事|朋友|闺蜜|同学|服务员|保镖|路人保镖|保安|下人|仆人|侍女|女佣|丫鬟|小二|管家|"
    r"医生|护士|警察|记者|主持人|群众|众人|画外音|旁白|助手|助理|岛民|老岛民|名媛|法务代表|客户代表|"
    r"项目经理|策划总监|会议嘉宾|合作方老总|老前辈|应酬宾客|半盏代表|神秘人|路人女|路人甲|路人乙)"
)


def _is_generic_char_name(name: str) -> bool:
    nm = re.sub(r"[\s_\-\.·]+", "", str(name or "")).strip().lower()
    nm = re.sub(r"\(.*?\)|（.*?）", "", nm).strip()
    if not nm or len(nm) <= 1:
        return True
    return bool(_GENERIC_CHAR_PAT.match(nm))


def _norm_specific_name(name: str) -> str:
    nm = re.sub(r"[\s_\-\.·]+", "", str(name or "")).strip()
    nm = re.sub(r"\(.*?\)|（.*?）", "", nm).strip()
    return nm


def _unify_named_characters(cues: list) -> int:
    """Canonicalize display names per character_id first, then merge distinct CHAR_xxx IDs that share the same non-generic name."""
    # Step 1: Canonicalize display character_name per character_id FIRST so 1-2 mislabeled Stage 2b turns never hijack an on-camera face to another actor
    cid_disp_map = {}
    for c in cues:
        cid = c.get("character_id", "")
        dn = str(c.get("character_name", "")).strip()
        if cid and dn:
            w = float(c.get("duration", 0.5) or 0.5) * (2.0 if c.get("lrasd_confirmed") else 1.0)
            cid_disp_map.setdefault(cid, {})[dn] = cid_disp_map.get(cid, {}).get(dn, 0.0) + w
    for c in cues:
        cid = c.get("character_id", "")
        if cid in cid_disp_map:
            best_dn = max(cid_disp_map[cid].items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
            if c.get("character_name") != best_dn:
                c["character_name"] = best_dn

    # Step 2: Merge distinct CHAR_xxx IDs whose canonical character_name is identical and non-generic
    by_name = {}
    for c in cues:
        nm = _norm_specific_name(c.get("character_name", ""))
        if not _is_generic_char_name(nm):
            by_name.setdefault(nm, []).append(c)

    merged = 0
    for nm, group in by_name.items():
        cids = {c.get("character_id", "") for c in group if c.get("character_id")}
        if len(cids) <= 1:
            continue
        cid_scores = {}
        male_weight = 0.0
        fem_weight = 0.0
        for c in group:
            cid = c.get("character_id", "")
            dur = max(0.2, float(c.get("duration", c["end"] - c["start"])))
            cid_scores[cid] = cid_scores.get(cid, 0.0) + dur
            g = str(c.get("locked_gender", c.get("avsd_gender", ""))).upper()
            pm = float(c.get("p_male_raw", 0.5) or 0.5)
            if g == "MALE" or pm >= 0.65:
                male_weight += dur
            elif g == "FEMALE" or pm <= 0.35:
                fem_weight += dur
        canon_cid = max(cid_scores.items(), key=lambda kv: kv[1])[0]
        canon_gender = "MALE" if male_weight > fem_weight else "FEMALE"
        disp_counts = {}
        for c in group:
            dn = str(c.get("character_name", "")).strip() or nm
            disp_counts[dn] = disp_counts.get(dn, 0) + 1
        canon_disp = max(disp_counts.items(), key=lambda kv: (kv[1], -len(kv[0])))[0]
        for c in group:
            if c.get("character_id") != canon_cid or str(c.get("locked_gender", "")).upper() != canon_gender or c.get("character_name") != canon_disp:
                c["character_id"] = canon_cid
                c["character_name"] = canon_disp
                c["locked_gender"] = canon_gender
                c["avsd_gender"] = canon_gender
                c["unified_split_alias"] = True
                if c.get("uncertain"):
                    c["uncertain"] = False
                    c["uncertainty_reason"] = ""
                merged += 1
    if merged:
        print(f"  [v20.3 Who-Fix] Unified {merged} cue(s) sharing duplicate character names to canonical IDs.", flush=True)
    return merged


def _repair_short_uncertain_cues(cues: list) -> int:
    """Repair <0.75s off-camera uncertain cues by inheriting verified adjacent speaker when compatible."""
    fixed = 0
    for i, c in enumerate(cues):
        if not c.get("uncertain") or c.get("confirmed_by_user") or c.get("lrasd_confirmed"):
            continue
        dur = float(c.get("duration", c["end"] - c["start"]))
        if dur >= 0.75:
            continue
        si = int(c.get("funasr_sent_idx", -1))
        pm = float(c.get("p_male_raw", 0.5) or 0.5)
        vsec = float(c.get("voiced_sec", 0.0) or 0.0)
        best_nb = None
        for j in (i - 1, i + 1):
            if 0 <= j < len(cues):
                nb = cues[j]
                if nb.get("uncertain"):
                    continue
                gap = abs(c["start"] - nb["end"]) if j < i else abs(nb["start"] - c["end"])
                same_sent = (si >= 0 and int(nb.get("funasr_sent_idx", -2)) == si)
                nb_g = str(nb.get("locked_gender", "FEMALE")).upper()
                g_compat = (vsec < 0.45) or (0.20 <= pm <= 0.80) or (nb_g == "MALE" and pm >= 0.5) or (nb_g == "FEMALE" and pm <= 0.5)
                if (same_sent or gap <= 0.85) and g_compat:
                    best_nb = nb
                    break
        if best_nb is not None:
            for key in ("character_id", "character_name", "locked_gender", "avsd_gender"):
                if key in best_nb:
                    c[key] = best_nb[key]
            c["unified_split_alias"] = True
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            fixed += 1
    if fixed:
        print(f"  [v20.3 Who-Fix] Repaired {fixed} short (<0.75s) uncertain turn(s) via local speaker context.", flush=True)
    return fixed


def _consolidate_minor_extras(cues: list, work_dir: str = "") -> int:
    """Fold minor scene-splinter extras into matching in-scene speakers first, then group true extras per pool limits."""
    pool_limits = {"FEMALE": 5, "MALE": 6}
    # Load per-turn CampPlus voice embeddings if available to prevent dumping same-actor splinters into CHAR_EXTRA_*
    def _safe_cos(a, b):
        if a is None or b is None or getattr(a, "shape", None) != getattr(b, "shape", None):
            return None
        return float(np.dot(a, b))

    def _voice_cos(sinf_d, minf_d):
        vc_t = _safe_cos(sinf_d.get("voice_turn"), minf_d.get("voice_turn"))
        if vc_t is not None:
            return vc_t
        return _safe_cos(sinf_d.get("voice_meta"), minf_d.get("voice_meta"))

    turn_embs = {}
    if work_dir:
        npz_files = sorted(Path(work_dir).glob("stage2_campp_embs_*.npz"))
        if npz_files:
            try:
                npz = np.load(npz_files[-1], allow_pickle=True)
                for idx_v, emb_v in zip(npz["idxs"], npz["embs"]):
                    arr = np.asarray(emb_v, dtype=np.float32)
                    nrm = float(np.linalg.norm(arr))
                    if nrm > 1e-6:
                        turn_embs[int(idx_v)] = arr / nrm
            except Exception:
                pass

    def _uvec(clist_u):
        vs = [turn_embs[int(x["id"])] for x in clist_u if x.get("id") is not None and int(x["id"]) in turn_embs]
        if not vs:
            return None
        s = sum(vs)
        nrm = float(np.linalg.norm(s))
        return (s / nrm) if nrm > 1e-6 else None

    # Compute majority gender per character_id first so a single mis-gendered Stage 2b cue never splits an existing actor into an extra
    cid_all = {}
    for c in cues:
        cid = c.get("character_id", "")
        if cid:
            cid_all.setdefault(cid, []).append(c)
    cid_maj_g = {}
    for cid, clist in cid_all.items():
        m_cnt = sum(1 for x in clist if str(x.get("locked_gender", "FEMALE")).upper() == "MALE")
        cid_maj_g[cid] = "MALE" if m_cnt * 2 >= len(clist) else "FEMALE"

    collapsed = 0
    for gender, limit in pool_limits.items():
        by_cid = {cid: clist for cid, clist in cid_all.items() if cid_maj_g.get(cid) == gender}
        if len(by_cid) <= limit:
            continue
        candidates = []
        majors = []
        for cid, clist in by_cid.items():
            nm = clist[0].get("character_name", "")
            on_cam = sum(1 for x in clist if x.get("lrasd_confirmed"))
            if (len(clist) <= 3 and _is_generic_char_name(nm)) or (len(clist) <= 2 and on_cam <= 1):
                candidates.append((len(clist), on_cam, cid, clist))
            if len(clist) >= 3:
                d_cnt = {}
                for x in clist:
                    if x.get("avsd_diar_spk"):
                        d_cnt[x["avsd_diar_spk"]] = d_cnt.get(x["avsd_diar_spk"], 0) + 1
                dom_d = max(d_cnt.items(), key=lambda kv: kv[1])[0] if d_cnt else ""
                majors.append((cid, clist, dom_d, _uvec(clist)))
        candidates.sort(key=lambda x: (x[0], x[1]))
        excess = len(by_cid) - limit
        if excess <= 0 or len(candidates) <= 1:
            continue

        remaining = []
        for _, _, old_cid, clist in candidates:
            s_d = {}
            for x in clist:
                if x.get("avsd_diar_spk"):
                    s_d[x["avsd_diar_spk"]] = s_d.get(x["avsd_diar_spk"], 0) + 1
            dom_s = max(s_d.items(), key=lambda kv: kv[1])[0] if s_d else ""
            sv = _uvec(clist)
            s_times = [(float(x["start"]), float(x["end"])) for x in clist]
            best_m, best_vc = None, 0.0
            for m_cid, m_list, dom_m, mv in majors:
                if m_cid == old_cid or not dom_s or dom_s != dom_m:
                    continue
                min_gap = min((min(abs(a1 - b2), abs(b1 - a2)) for a1, a2 in s_times for b1, b2 in [(float(y["start"]), float(y["end"])) for y in m_list]), default=999.0)
                if min_gap > 20.0:
                    continue
                vc = float(np.dot(sv, mv)) if (sv is not None and mv is not None and sv.shape == mv.shape) else 0.60
                if vc >= 0.52 and vc > best_vc:
                    best_vc, best_m = vc, (m_cid, m_list[0].get("character_name", m_cid))
            if best_m is not None and len(by_cid) > limit:
                tgt_cid, tgt_nm = best_m
                for c in clist:
                    c["character_id"] = tgt_cid
                    c["character_name"] = tgt_nm
                    c["unified_split_alias"] = True
                    if c.get("uncertain"):
                        c["uncertain"] = False
                        c["uncertainty_reason"] = ""
                    collapsed += 1
                by_cid.pop(old_cid, None)
            else:
                remaining.append((old_cid, clist))

        excess_rem = len(by_cid) - limit
        if excess_rem <= 0 or len(remaining) <= 1:
            continue
        buckets = [f"CHAR_EXTRA_{gender[0]}1", f"CHAR_EXTRA_{gender[0]}2"]
        to_collapse = remaining[: min(len(remaining), excess_rem + 2)]
        for idx_e, (old_cid, clist) in enumerate(to_collapse):
            target_cid = buckets[idx_e % len(buckets)]
            for c in clist:
                c["character_id"] = target_cid
                c["character_name"] = f"Extra_{gender[0]}{(idx_e % len(buckets)) + 1}"
                c["unified_split_alias"] = True
                if "shortage" in str(c.get("uncertainty_reason", "")).lower():
                    c["uncertain"] = False
                    c["uncertainty_reason"] = ""
                collapsed += 1
    if collapsed:
        print(f"  [v20.3 Who-Fix] Consolidated {collapsed} minor extra turn(s) to prevent lead voice collisions.", flush=True)
    return collapsed


def _v20_enforce_face_owner_unity(cues: list) -> int:
    """v20.10: Strict 1-face -> 1-character unity for LRASD-confirmed faces.
    Prevents Stage 2b LLM overrides from splitting one actor's confirmed face across two different voices.
    """
    face_votes = {}
    cid_info = {}
    for c in cues:
        cid = c.get("character_id", "")
        if cid:
            ent = cid_info.setdefault(cid, {"names": {}, "genders": []})
            nm = str(c.get("character_name", "")).strip()
            if nm:
                ent["names"][nm] = ent["names"].get(nm, 0) + 1
            lg = str(c.get("locked_gender", "")).upper()
            if lg in ("MALE", "FEMALE"):
                ent["genders"].append(lg)
        fid = c.get("lrasd_face_id")
        if c.get("lrasd_confirmed") and fid and cid:
            sc = max(0.2, float(c.get("avsd_lrasd_score", 0.5) or 0.5))
            v = face_votes.setdefault(fid, {})
            cnt, tot_sc = v.get(cid, (0, 0.0))
            v[cid] = (cnt + 1, tot_sc + sc)

    face_owner = {}
    for fid, votes in face_votes.items():
        if len(votes) <= 1:
            continue
        owner = max(votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]
        face_owner[fid] = owner

    fixed = 0
    for c in cues:
        fid = c.get("lrasd_face_id")
        if not (c.get("lrasd_confirmed") and fid in face_owner):
            continue
        owner = face_owner[fid]
        if c.get("character_id") != owner:
            c["character_id"] = owner
            oinf = cid_info.get(owner, {})
            if oinf.get("names"):
                c["character_name"] = max(oinf["names"], key=oinf["names"].get)
            gs = oinf.get("genders", [])
            if gs:
                c["locked_gender"] = "MALE" if gs.count("MALE") >= gs.count("FEMALE") else "FEMALE"
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            fixed += 1
    if fixed:
        print(f"  [v20.10 Face-Unity] Unified {fixed} LRASD-confirmed cue(s) back to canonical face owner (same_face_mv -> 0).", flush=True)
    return fixed


_MALE_KINSHIP_KW = ("外公", "爷爷", "爸", "父", "舅", "叔", "伯", "哥", "弟", "少爷", "先生", "公公", "老公", "男孩", "大爷", "男")
_FEMALE_KINSHIP_KW = ("外婆", "奶奶", "妈", "母", "姨", "姑", "姐", "妹", "小姐", "夫人", "太太", "老婆", "女孩", "大妈", "婆婆", "嫂", "女")


def _v20_kinship_gender_guard(cues: list) -> int:
    """v20.10: Enforce unambiguous Chinese kinship/title gender so e.g. Grandpa/Uncle never get female voices."""
    by_cid = {}
    for c in cues:
        cid = c.get("character_id", "")
        if cid:
            by_cid.setdefault(cid, []).append(c)
    fixed = 0
    for cid, clist in by_cid.items():
        names = [str(c.get("character_name", "")).strip() for c in clist if c.get("character_name")]
        if not names:
            continue
        maj_name = max(set(names), key=names.count)
        is_m = any(w in maj_name for w in _MALE_KINSHIP_KW)
        is_f = any(w in maj_name for w in _FEMALE_KINSHIP_KW)
        # Respect strong opposite acoustic consensus (e.g., female narrator speaking a cue mislabeled with a male kinship name)
        ac_pms = [float(c.get("p_male_raw", c.get("p_male", 0.5)) or 0.5) for c in clist]
        mean_pm = sum(ac_pms) / max(1, len(ac_pms))
        if is_m and not is_f and mean_pm >= 0.30:
            for c in clist:
                if str(c.get("locked_gender", "")).upper() != "MALE":
                    c["locked_gender"] = "MALE"
                    fixed += 1
        elif is_f and not is_m and mean_pm <= 0.70:
            for c in clist:
                if str(c.get("locked_gender", "")).upper() != "FEMALE":
                    c["locked_gender"] = "FEMALE"
                    fixed += 1
    if fixed:
        print(f"  [v20.10 Kinship-Gender] Fixed {fixed} cue(s) whose Chinese kinship/title conflicted with voice gender.", flush=True)
    return fixed


def _v20_fold_tiny_phantoms(cues: list) -> int:
    """v20.10: Eliminate 1-2 cue phantom/generic characters and cap background extras to 1 Male + 1 Female bucket."""
    by_cid = {}
    for c in cues:
        cid = c.get("character_id", "")
        if cid:
            by_cid.setdefault(cid, []).append(c)

    major_by_name = {}
    for cid, clist in by_cid.items():
        if len(clist) >= 3:
            nm = str(clist[0].get("character_name", "")).strip()
            g = str(clist[0].get("locked_gender", "FEMALE")).upper()
            if nm:
                major_by_name[(nm, g)] = cid

    folded = 0
    generic_pat = re.compile(r"^(Extra_|路人|嘉宾|随从|群演|保安|侍卫|婢女|丫鬟|画外音|旁白|通话|助理|员工)", re.I)
    for cid, clist in list(by_cid.items()):
        if len(clist) > 3:
            continue
        nm = str(clist[0].get("character_name", "")).strip()
        g = str(clist[0].get("locked_gender", "FEMALE")).upper()

        target_cid = ""
        for (mnm, mg), mcid in major_by_name.items():
            if mg == g and mcid != cid and len(mnm) >= 2 and (mnm in nm or nm in mnm):
                target_cid = mcid
                break
        if not target_cid and len(clist) <= 2:
            sv = str(clist[0].get("solo_vis_cid", "") or "")
            if sv and sv in by_cid and len(by_cid[sv]) >= 3:
                sg = str(by_cid[sv][0].get("locked_gender", "")).upper()
                if sg == g:
                    target_cid = sv
        if target_cid:
            tnm = str(by_cid[target_cid][0].get("character_name", target_cid))
            for c in clist:
                c["character_id"] = target_cid
                c["character_name"] = tnm
                folded += 1
            by_cid[target_cid].extend(clist)
            by_cid.pop(cid, None)
            continue

        if cid.startswith("CHAR_EXTRA_") or cid.startswith("CHAR_FACE_") or (len(clist) <= 2 and generic_pat.search(nm)):
            bucket = f"CHAR_EXTRA_{g[0]}1"
            if cid != bucket:
                for c in clist:
                    c["character_id"] = bucket
                    c["character_name"] = f"Extra_{g[0]}1"
                    folded += 1
    if folded:
        print(f"  [v20.10 Phantom-Fold] Folded {folded} phantom/extra cue(s) into canonical characters or 1M/1F extra buckets.", flush=True)
    return folded


def _merge_split_speaker_clauses(cues: list) -> int:
    """Merge consecutive same-speaker, same-voice split clauses into natural spoken turns."""
    if len(cues) < 2:
        return 0
    term_punct = ("。", "！", "？", "!", "?")
    merged_list = [cues[0]]
    n_merged = 0
    for cur in cues[1:]:
        prev = merged_list[-1]
        gap = float(cur["start"]) - float(prev["end"])
        same_spk = (
            prev.get("character_id") == cur.get("character_id")
            and prev.get("voice_file") == cur.get("voice_file")
        )
        same_sent = (
            int(prev.get("funasr_sent_idx", -1)) >= 0
            and int(prev.get("funasr_sent_idx", -1)) == int(cur.get("funasr_sent_idx", -2))
        )
        prev_zh = str(prev.get("chinese", "")).strip()
        cur_zh = str(cur.get("chinese", "")).strip()
        incomplete_prev = bool(prev_zh) and not prev_zh.endswith(term_punct)
        comb_dur = float(cur["end"]) - float(prev["start"])
        comb_zh_len = len(re.sub(r"\s+", "", prev_zh + cur_zh))
        max_gap = 0.42 if same_sent else 0.28
        pm_p = float(prev.get("p_male_raw", 0.5) or 0.5)
        pm_c = float(cur.get("p_male_raw", 0.5) or 0.5)
        same_ac_gender = abs(pm_p - pm_c) < 0.45
        fid_p = prev.get("lrasd_face_id") if prev.get("lrasd_confirmed") else None
        fid_c = cur.get("lrasd_face_id") if cur.get("lrasd_confirmed") else None
        diff_conf_face = bool(fid_p and fid_c and fid_p != fid_c)
        # v20.11: Never merge across terminal punctuation, opposite acoustic gender, or different confirmed faces!
        if same_spk and same_ac_gender and not diff_conf_face and 0.0 <= gap <= max_gap and incomplete_prev and comb_dur <= 4.8 and comb_zh_len <= 32:
            prev["end"] = cur["end"]
            prev["duration"] = round(float(prev["end"]) - float(prev["start"]), 3)
            prev["sub_end"] = max(float(prev.get("sub_end", prev["end"])), float(cur.get("sub_end", cur["end"])))
            prev["chinese"] = (prev_zh.rstrip("，, ") + "，" + cur_zh.lstrip("，, ")).strip("， ")
            if cur.get("funasr_text"):
                prev["funasr_text"] = (str(prev.get("funasr_text", "")).strip() + " " + str(cur["funasr_text"]).strip()).strip()
            n_merged += 1
        else:
            merged_list.append(cur)
    if n_merged:
        cues[:] = merged_list
        print(f"  [v20.3 When-Fix] Merged {n_merged} same-speaker split clause(s) into smoother turns.", flush=True)
    return n_merged


def _enforce_age_and_role_safe_voices(cues: list, work_dir: str = "") -> None:
    """
    Enforce user-configured studio voice pool & age/role casting rules:
      Removed voices: MATURE_MOTHER_FEMALE, DRAMA_FEMALE, YOUNG_HERO_MALE, BESTFRIEND_MALE.
      Female: Lead=HEROINE_FEMALE, 2nd Lead=PRO_DRAMA_FEMALE, 20-28=LIVELY_FEMALE, 30-50=GENTLE_LADY_FEMALE.
      Male:   Lead=ELDER_MALE, 2nd Lead=CEO_MALE, 25-30=HERO_MALE, 28-40=USER_NOBLE_MALE, 40-50=VILLAIN_MALE.
      Manual locks in cast_confirmations.json are never modified.
    """
    if not cues:
        return

    locked_cids = set()
    if work_dir:
        try:
            from precision_turn_builder import load_confirmations_lockfile
            lock_data = load_confirmations_lockfile(work_dir)
            locked_cids = set((lock_data.get("character_voices") or {}).keys())
        except Exception:
            pass
    for c in cues:
        cid = str(c.get("character_id", ""))
        if cid.startswith("CHAR_VOICE_") or c.get("confirmed_by_user"):
            if cid:
                locked_cids.add(cid)

    def _apply_role(cid_target: str, role_id: str) -> None:
        v_meta = k.SAVED_VOICES.get(role_id)
        if not v_meta:
            return
        for c in cues:
            if c.get("character_id") == cid_target:
                c["voice_id"] = role_id
                c["actor_role"] = role_id
                c["locked_gender"] = v_meta["gender"]
                c["voice_file"] = v_meta["file"]
                c["voice_ref_hash"] = v_meta.get("audio_sha256", "")
                if isinstance(c.get("selected_voice"), dict):
                    c["selected_voice"].update({
                        "voice_id": role_id,
                        "voice_file": v_meta["file"],
                        "voice_path": v_meta["path"],
                        "voice_ref_hash": v_meta.get("audio_sha256", ""),
                        "voice_gender": v_meta["gender"],
                    })

    char_info = {}
    for c in cues:
        cid = c.get("character_id", "")
        if not cid:
            continue
        ent = char_info.setdefault(cid, {
            "name": str(c.get("character_name", cid)),
            "gender": str(c.get("locked_gender", "FEMALE")).upper(),
            "role": c.get("actor_role", ""),
            "est_age": int(round(float(c.get("avsd_est_age", c.get("est_age", 28)) or 28))),
            "dur": 0.0,
            "n": 0,
        })
        ent["n"] += 1
        ent["dur"] += max(0.2, float(c.get("duration", 1.0) or 1.0))

    changed = False
    for gender in ("FEMALE", "MALE"):
        pool = [r for r in CUSTOM_CAST_POOL[gender] if r in k.SAVED_VOICES and r not in REMOVED_STUDIO_VOICES]
        if not pool:
            continue
        g_cids = [cid for cid, inf in char_info.items() if inf["gender"] == gender]
        if not g_cids:
            continue

        used_roles = set()
        for cid in g_cids:
            if cid in locked_cids and char_info[cid]["role"] in k.SAVED_VOICES:
                used_roles.add(char_info[cid]["role"])

        non_locked = [cid for cid in g_cids if cid not in locked_cids]
        non_locked.sort(key=lambda cid: (not _is_generic_char_name(char_info[cid]["name"]), char_info[cid]["dur"], char_info[cid]["n"]), reverse=True)

        lead_role = "HEROINE_FEMALE" if gender == "FEMALE" else "CEO_MALE"
        second_role = "PRO_DRAMA_FEMALE" if gender == "FEMALE" else "ELDER_MALE"

        for idx_rank, cid in enumerate(non_locked):
            inf = char_info[cid]
            nm = inf["name"].lower()
            age = inf["est_age"]
            avail = [r for r in pool if r not in used_roles]

            if idx_rank == 0 and lead_role in avail:
                chosen = lead_role
            elif idx_rank == 1 and second_role in avail:
                chosen = second_role
            else:
                if gender == "FEMALE":
                    is_senior_f = (age >= 45) or any(w in nm for w in ("婆", "奶", "母", "妈", "姨", "grandma", "mother", "mom", "aunt"))
                    is_older_f = (age >= 30) or any(w in nm for w in ("嫂", "姐", "总", "boss"))
                    if is_senior_f:
                        pref = ("PACK_F1_SENIOR", "GENTLE_LADY_FEMALE", "PACK_F2_GENTLE", "PACK_F5_ACTION", "LIVELY_FEMALE", "PACK_S5_GRACEFUL", "PRO_DRAMA_FEMALE", "HEROINE_FEMALE")
                    elif is_older_f:
                        pref = ("GENTLE_LADY_FEMALE", "PACK_F2_GENTLE", "PACK_F5_ACTION", "PACK_S5_GRACEFUL", "LIVELY_FEMALE", "PACK_F1_SENIOR", "PRO_DRAMA_FEMALE", "HEROINE_FEMALE")
                    else:
                        pref = ("LIVELY_FEMALE", "PACK_S5_GRACEFUL", "PACK_F5_ACTION", "GENTLE_LADY_FEMALE", "PACK_F2_GENTLE", "PACK_F1_SENIOR", "PRO_DRAMA_FEMALE", "HEROINE_FEMALE")
                else:
                    is_older_m = (age >= 40) or any(w in nm for w in ("父", "爸", "爷", "叔", "伯", "老", "反派", "坏", "father", "dad", "grandpa", "elder", "villain"))
                    is_mid_m = (29 <= age < 40) or any(w in nm for w in ("总", "经", "理", "秘", "助", "boss", "manager", "noble"))
                    if is_older_m:
                        pref = ("PACK_M1_CINEMATIC", "PACK_M7_ANTIHERO", "USER_DRAMA_MALE", "PACK_M5_ACTION", "PACK_M4_WHISPER", "HERO_MALE", "PACK_M8_YOUTHFUL", "ELDER_MALE", "CEO_MALE")
                    elif is_mid_m:
                        pref = ("PACK_M5_ACTION", "PACK_M7_ANTIHERO", "PACK_M1_CINEMATIC", "HERO_MALE", "USER_DRAMA_MALE", "PACK_M8_YOUTHFUL", "PACK_M4_WHISPER", "ELDER_MALE", "CEO_MALE")
                    else:
                        pref = ("HERO_MALE", "PACK_M8_YOUTHFUL", "PACK_M5_ACTION", "USER_DRAMA_MALE", "PACK_M7_ANTIHERO", "PACK_M1_CINEMATIC", "PACK_M4_WHISPER", "ELDER_MALE", "CEO_MALE")

                chosen = next((r for r in pref if r in avail), None)
                if not chosen:
                    # Fallback when >5 distinct speakers of this gender exist
                    sup = [r for r in pref if r in pool and r not in (lead_role, second_role)] or pool
                    chosen = sup[idx_rank % len(sup)]

            if chosen and chosen != inf["role"]:
                old_r = inf["role"]
                _apply_role(cid, chosen)
                inf["role"] = chosen
                changed = True
                print(f"  [v20.4 Age/Role Cast] '{inf['name']}' (age~{age}, {gender}): {old_r} -> {chosen}.", flush=True)
            if chosen:
                used_roles.add(chosen)

    if changed and work_dir:
        vm_path = os.path.join(work_dir, "voice_map.json")
        vm_out = {}
        if os.path.exists(vm_path):
            try:
                vm_out = json.load(open(vm_path, "r", encoding="utf-8"))
            except Exception:
                vm_out = {}
        for cid, inf in char_info.items():
            if inf["role"] in k.SAVED_VOICES:
                vm_out[cid] = k.SAVED_VOICES[inf["role"]]["file"]
        with open(vm_path, "w", encoding="utf-8") as vmf:
            json.dump(vm_out, vmf, indent=2, ensure_ascii=False)


def _v20_filter_non_speech_cues(cues: list) -> list:
    """Drop non-speech BGM/song-lyric phantom OCR cues (e.g. rms < 0.02 & peak < 0.12 with zero FunASR overlap)."""
    if not cues:
        return cues
    kept = []
    dropped = 0
    for c in cues:
        if c.get("confirmed_by_user"):
            kept.append(c)
            continue
        fiou = float(c.get("funasr_iou", 0.0) or 0.0)
        rms = float(c.get("vocal_rms", 0.0) or 0.0)
        pk = float(c.get("vocal_peak", 0.0) or 0.0)
        vsec = float(c.get("voiced_sec", 0.0) or 0.0)
        zh = re.sub(r"\s+", "", str(c.get("chinese", "")))
        if fiou <= 0.0 and rms < 0.022 and pk < 0.12 and vsec < 0.35:
            dropped += 1
            continue
        if kept and fiou <= 0.0 and rms < 0.045:
            prev = kept[-1]
            pzh = re.sub(r"\s+", "", str(prev.get("chinese", "")))
            gap = float(c["start"]) - float(prev["end"])
            if zh and zh == pzh and gap <= 1.2:
                dropped += 1
                continue
        kept.append(c)
    if dropped:
        print(f"  [v20.5 When-Fix] Dropped {dropped} non-speech BGM/phantom OCR cue(s).", flush=True)
    return kept


def _v20_biometric_consolidate_actors(cues: list, work_dir: str) -> int:
    """
    Merge over-split same-actor clusters using saved AVSD ArcFace + CAM++ centroids:
      - Hard Face-Mismatch Veto: if BOTH clusters have on-camera face centroids and face_cos < 0.34, NEVER merge.
      - Strong Same-Face Merge: face_cos >= 0.62 (with voice_cos is None or >= 0.30).
      - Same-Scene Profile/Hood Merge: within +/-35s scene and face_cos >= 0.48 (voice_cos is None or >= 0.28).
      - Low-Cam Voice Merge: <=4 turns & <=2 on-cam & voice_cos >= 0.66 & (face_cos is None or face_cos >= 0.34).
    """
    if not cues or not work_dir:
        return 0
    avsd_files = sorted(Path(work_dir).glob("avsd_v16/avsd_result_v25_*.json"))
    if not avsd_files:
        return 0
    try:
        av_dat = json.load(open(avsd_files[-1], "r", encoding="utf-8"))
    except Exception:
        return 0

    actors_meta = {a["character_id"]: a for a in av_dat.get("actors", []) if a.get("character_id")}
    cannot_link = set()
    for p in av_dat.get("cannot_link_chars", []):
        if isinstance(p, (list, tuple)) and len(p) == 2:
            cannot_link.add((p[0], p[1]))
            cannot_link.add((p[1], p[0]))

    def _unit(v):
        if v is None or len(v) == 0:
            return None
        arr = np.asarray(v, dtype=np.float32)
        nrm = float(np.linalg.norm(arr))
        return (arr / nrm) if nrm > 1e-6 else None

    def _safe_cos(a, b):
        if a is None or b is None or getattr(a, "shape", None) != getattr(b, "shape", None):
            return None
        return float(np.dot(a, b))

    def _voice_cos(sinf_d, minf_d):
        vc_t = _safe_cos(sinf_d.get("voice_turn"), minf_d.get("voice_turn"))
        if vc_t is not None:
            return vc_t
        return _safe_cos(sinf_d.get("voice_meta"), minf_d.get("voice_meta"))

    turn_embs = {}
    npz_files = sorted(Path(work_dir).glob("stage2_campp_embs_*.npz")) if work_dir else []
    if npz_files:
        try:
            npz = np.load(npz_files[-1], allow_pickle=True)
            for idx_v, emb_v in zip(npz["idxs"], npz["embs"]):
                uv = _unit(emb_v)
                if uv is not None:
                    turn_embs[int(idx_v)] = uv
        except Exception:
            pass

    # Map strong on-camera face sightings per time for co-occurring interlocutor conflict checks
    face_sightings = {}
    for t in av_dat.get("turns", []):
        tm = 0.5 * (float(t.get("start", 0.0)) + float(t.get("end", 0.0)))
        for vt in (t.get("visible_tracks") or []):
            fid = vt.get("face_id")
            if fid and float(vt.get("av_score", -5.0)) >= 1.35:
                face_sightings.setdefault(fid, []).append(tm)

    total_merged = 0
    for _pass in range(5):
        by_cid = {}
        for c in cues:
            by_cid.setdefault(c.get("character_id", ""), []).append(c)

        cid_cent = {}
        for cid, clist in by_cid.items():
            if not cid or any(x.get("confirmed_by_user") for x in clist):
                continue
            g_maj = "MALE" if sum(1 for x in clist if str(x.get("locked_gender", "")).upper() == "MALE") * 2 >= len(clist) else "FEMALE"
            on_cam = sum(1 for x in clist if x.get("lrasd_confirmed"))
            av_cids = [cid] if cid in actors_meta else []
            for x in clist:
                ac = x.get("avsd_actor_id")
                if ac in actors_meta and ac not in av_cids:
                    av_cids.append(ac)
            vt_vecs = [turn_embs[int(x["id"])] for x in clist if x.get("id") is not None and int(x["id"]) in turn_embs]
            vm_vecs = [_unit(actors_meta[a].get("voice_centroid")) for a in av_cids if a in actors_meta]
            f_vecs = [_unit(actors_meta[a].get("face_centroid")) for a in av_cids if a in actors_meta and int(actors_meta[a].get("on_camera_turns", 0)) >= 1]
            vt_vecs = [v for v in vt_vecs if v is not None]
            vm_vecs = [v for v in vm_vecs if v is not None]
            f_vecs = [v for v in f_vecs if v is not None]
            diar_cnts = {}
            for x in clist:
                dk = x.get("avsd_diar_spk")
                if dk:
                    diar_cnts[dk] = diar_cnts.get(dk, 0) + 1
            dom_diar = max(diar_cnts.items(), key=lambda kv: kv[1])[0] if diar_cnts else ""
            nm_cnts = {}
            for x in clist:
                nm_x = str(x.get("character_name", "")).strip()
                if nm_x:
                    nm_cnts[nm_x] = nm_cnts.get(nm_x, 0) + 1
            dom_name = max(nm_cnts.items(), key=lambda kv: kv[1])[0] if nm_cnts else cid
            cid_cent[cid] = {
                "n": len(clist),
                "on_cam": on_cam,
                "gender": g_maj,
                "name": dom_name,
                "voice_turn": _unit(sum(vt_vecs)) if vt_vecs else None,
                "voice_meta": _unit(sum(vm_vecs)) if vm_vecs else None,
                "face": _unit(sum(f_vecs)) if f_vecs else None,
                "av_cids": set(av_cids),
                "times": [0.5 * (float(x["start"]) + float(x["end"])) for x in clist],
                "diars": set(diar_cnts.keys()),
                "dom_diar": dom_diar,
                "faces": {x.get("lrasd_face_id") for x in clist if x.get("lrasd_confirmed") and x.get("lrasd_face_id")},
                "all_faces": {x.get("lrasd_face_id") for x in clist if x.get("lrasd_face_id")},
            }

        cids_desc = sorted(cid_cent.keys(), key=lambda x: (-cid_cent[x]["n"], -cid_cent[x]["on_cam"]))
        merge_map = {}
        absorbed = set()

        # Pass A: Rescue hooded/occluded face clusters (CHAR_FACE_*) by picking the BEST voice+dom_diar match (never greedy first-match!)
        for sc in [k_c for k_c in cids_desc if k_c.startswith("CHAR_FACE_")]:
            sinf = cid_cent[sc]
            s_tmin, s_tmax = min(sinf["times"]), max(sinf["times"])
            best_sc, best_mc = -999.0, None
            for mc in cids_desc:
                if mc == sc or mc.startswith("CHAR_FACE_"):
                    continue
                minf = cid_cent[mc]
                if sinf["gender"] != minf["gender"] or minf["on_cam"] < 1:
                    continue
                if any((a1, a2) in cannot_link for a1 in sinf["av_cids"] for a2 in minf["av_cids"]):
                    continue
                vc = _voice_cos(sinf, minf)
                fc = _safe_cos(sinf["face"], minf["face"])
                if fc is not None and fc < 0.34:
                    continue
                min_gap = min((abs(t1 - t2) for t1 in sinf["times"] for t2 in minf["times"]), default=999.0)
                if min_gap > 20.0:
                    continue
                if vc is not None and vc < 0.60:
                    continue
                # Penalize if mc's distinct on-camera face actively lip-syncs inside sc's alternating shot span
                interlocutor_conflict = False
                for mf in (minf["faces"] - sinf["faces"]):
                    for ts_f in face_sightings.get(mf, []):
                        if (s_tmin - 1.5) <= ts_f <= (s_tmax + 1.5):
                            interlocutor_conflict = True
                            break
                    if interlocutor_conflict:
                        break
                same_dom = bool(sinf["dom_diar"] and sinf["dom_diar"] == minf["dom_diar"])
                if not same_dom and (vc is None or vc < 0.72):
                    continue
                cand_score = (vc if vc is not None else 0.55) + (0.20 if same_dom else 0.0) - (0.60 if interlocutor_conflict else 0.0)
                if cand_score > best_sc:
                    best_sc, best_mc = cand_score, mc
            if best_mc is not None and best_sc >= 0.60:
                merge_map[sc] = best_mc
                absorbed.add(sc)

        # Pass B: General biometric consolidation across remaining actor clusters
        for i, mc in enumerate(cids_desc):
            if mc in absorbed:
                continue
            minf = cid_cent[mc]
            for sc in cids_desc[i + 1:]:
                if sc in absorbed or sc in merge_map or sc.startswith("CHAR_FACE_"):
                    continue
                sinf = cid_cent[sc]
                if sinf["gender"] != minf["gender"]:
                    continue
                if any((a1, a2) in cannot_link for a1 in sinf["av_cids"] for a2 in minf["av_cids"]):
                    continue
                vc = _voice_cos(sinf, minf)
                fc = _safe_cos(sinf["face"], minf["face"])

                has_distinct_conf_face = bool(sinf["faces"] - minf["faces"])
                shared_face_id = (
                    (bool(sinf["faces"] & minf["faces"]) and not (has_distinct_conf_face and fc is not None and fc < 0.40))
                    or (sinf["n"] <= 2 and not has_distinct_conf_face and bool(sinf["all_faces"] & minf["faces"]) and (vc is None or vc >= 0.45))
                )
                min_gap = min((abs(t1 - t2) for t1 in sinf["times"] for t2 in minf["times"]), default=999.0)
                s_tmin, s_tmax = min(sinf["times"]), max(sinf["times"])
                interlocutor_conflict = False
                for mf in (minf["faces"] - sinf["faces"]):
                    for ts_f in face_sightings.get(mf, []):
                        if (s_tmin - 1.5) <= ts_f <= (s_tmax + 1.5):
                            interlocutor_conflict = True
                            break
                    if interlocutor_conflict:
                        break
                if interlocutor_conflict and (fc is None or fc < 0.58):
                    continue
                same_exchange_minor = (
                    sinf["n"] <= 2
                    and min_gap <= 5.0
                    and bool(sinf["dom_diar"] and sinf["dom_diar"] == minf["dom_diar"])
                    and vc is not None and vc >= 0.52
                    and (fc is None or fc >= 0.18)
                    and not interlocutor_conflict
                )

                # Strict face-mismatch veto: NEVER merge two clearly different on-camera faces unless they share the exact face track or same-exchange voice!
                if not shared_face_id and not same_exchange_minor and fc is not None and fc < 0.34:
                    continue

                same_scene = any(abs(t1 - t2) <= 35.0 for t1 in sinf["times"] for t2 in minf["times"])
                same_face = (fc is not None and fc >= 0.62 and (vc is None or vc >= 0.30))
                same_scene_face = (same_scene and fc is not None and fc >= 0.48 and (vc is None or vc >= 0.28))
                same_voice_lowcam = (sinf["n"] <= 4 and sinf["on_cam"] <= 2 and vc is not None and vc >= 0.66 and (fc is None or fc >= 0.34))
                dual_match = (fc is not None and fc >= 0.50 and vc is not None and vc >= 0.45)
                if shared_face_id or same_exchange_minor or same_face or same_scene_face or same_voice_lowcam or dual_match:
                    merge_map[sc] = mc
                    absorbed.add(sc)

        if not merge_map:
            break
        n_pass = 0
        for c in cues:
            cid = c.get("character_id", "")
            if cid in merge_map:
                dst = merge_map[cid]
                c["character_id"] = dst
                c["character_name"] = cid_cent[dst]["name"]
                c["unified_split_alias"] = True
                c["split_speakers_needed"] = False
                if c.get("uncertain"):
                    c["uncertain"] = False
                    c["uncertainty_reason"] = ""
                n_pass += 1
        total_merged += n_pass
        print(f"  [v20.6 Bio-Merge] Pass {_pass + 1}: consolidated {len(merge_map)} actor(s) ({n_pass} turns): {merge_map}", flush=True)
    return total_merged


def _v20_sentence_diar_and_address_repair(cues: list, work_dir: str = "") -> None:
    """
    Post-fusion WHEN + WHO precision pass:
      1. Same-FunASR-sentence & continuation-particle lock (never split one spoken sentence across two speakers).
      2. Self-address guard (never let a CEO/Lead address themselves by their own title like '周总'/'厉先生').
      3. Scene-Local (+/-25s) DiariZen dominant cluster resolution (never resolves M1 across different scenes!).
    """
    if not cues:
        return
    term_punct = ("。", "！", "？", "!", "?")
    cont_particles = ("也", "地", "的", "得", "了", "吗", "呢", "吧", "啊", "而且", "但是", "所以", "然后", "不过")

    def _safe_cos(a, b):
        if a is None or b is None or getattr(a, "shape", None) != getattr(b, "shape", None):
            return None
        return float(np.dot(a, b))

    def _voice_cos(sinf_d, minf_d):
        vc_t = _safe_cos(sinf_d.get("voice_turn"), minf_d.get("voice_turn"))
        if vc_t is not None:
            return vc_t
        return _safe_cos(sinf_d.get("voice_meta"), minf_d.get("voice_meta"))

    turn_embs = {}
    if work_dir:
        npz_files = sorted(Path(work_dir).glob("stage2_campp_embs_*.npz"))
        if npz_files:
            try:
                npz = np.load(npz_files[-1], allow_pickle=True)
                for idx_v, emb_v in zip(npz["idxs"], npz["embs"]):
                    arr = np.asarray(emb_v, dtype=np.float32)
                    nrm = float(np.linalg.norm(arr))
                    if nrm > 1e-6:
                        turn_embs[int(idx_v)] = arr / nrm
            except Exception:
                pass
    cid_counts = {}
    for c_cnt in cues:
        ck = c_cnt.get("character_id", "")
        if ck:
            cid_counts[ck] = cid_counts.get(ck, 0) + 1

    # 1. Same-FunASR-sentence + continuation-particle + contiguous unpunctuated clause unity lock
    sent_fixes = 0
    for i in range(1, len(cues)):
        prev, cur = cues[i - 1], cues[i]
        if cur.get("confirmed_by_user") or prev.get("confirmed_by_user"):
            continue
        if prev.get("character_id") == cur.get("character_id"):
            continue
        gap = float(cur["start"]) - float(prev["end"])
        si_p = int(prev.get("funasr_sent_idx", -1))
        si_c = int(cur.get("funasr_sent_idx", -2))
        same_sent = (
            si_p >= 0 and si_p == si_c
            and (
                gap <= 0.35
                or (
                    gap <= 0.85
                    and not (prev.get("lrasd_confirmed") and cur.get("lrasd_confirmed"))
                    and bool(prev.get("avsd_diar_spk") and prev.get("avsd_diar_spk") == cur.get("avsd_diar_spk"))
                )
            )
        )
        cur_zh = str(cur.get("chinese", "")).strip()
        prev_zh = str(prev.get("chinese", "")).strip()
        is_cont_particle = bool(cur_zh) and cur_zh.startswith(cont_particles) and gap <= 0.40 and not prev_zh.endswith(term_punct)
        pm_p = float(prev.get("p_male_raw", 0.5) or 0.5)
        pm_c = float(cur.get("p_male_raw", 0.5) or 0.5)
        v_p = float(prev.get("voiced_sec", 0.0) or 0.0)
        v_c = float(cur.get("voiced_sec", 0.0) or 0.0)
        same_g = (str(prev.get("locked_gender", "")).upper() == str(cur.get("locked_gender", "")).upper())
        ep = turn_embs.get(int(prev.get("id", -1)))
        ec = turn_embs.get(int(cur.get("id", -1)))
        vc_pair = float(np.dot(ep, ec)) if (ep is not None and ec is not None and ep.shape == ec.shape) else None
        diff_conf_faces = bool(
            prev.get("lrasd_confirmed") and cur.get("lrasd_confirmed")
            and prev.get("lrasd_face_id") and cur.get("lrasd_face_id")
            and prev.get("lrasd_face_id") != cur.get("lrasd_face_id")
        )
        is_unpunct_clause = (
            0.0 <= gap <= 0.48
            and bool(prev_zh) and not prev_zh.endswith(term_punct)
            and same_g
            and bool(prev.get("avsd_diar_spk") and prev.get("avsd_diar_spk") == cur.get("avsd_diar_spk"))
            and not diff_conf_faces
            and (vc_pair is not None and vc_pair >= 0.62)
        )
        if not (same_sent or is_cont_particle or is_unpunct_clause):
            continue

        # Never let a <0.45s reaction shot drag a >=0.80s clear opposite-gender speaker across genders!
        opp_long_vs_micro = (not same_g and min(v_p, v_c) < 0.45 and max(v_p, v_c) >= 0.80 and abs(pm_p - pm_c) >= 0.70)
        compat_ac = same_g or (not opp_long_vs_micro and (min(v_p, v_c) < 0.45 or abs(pm_p - pm_c) < 0.40))
        if not compat_ac:
            continue

        both_strong_lrasd = (
            prev.get("lrasd_confirmed") and cur.get("lrasd_confirmed")
            and float(prev.get("avsd_lrasd_score", 0.0) or 0.0) >= 0.75
            and float(cur.get("avsd_lrasd_score", 0.0) or 0.0) >= 0.75
            and prev_zh.endswith(term_punct)
        )
        if both_strong_lrasd:
            continue

        sc_p = (2.0 if prev.get("lrasd_confirmed") else 0.0) + float(prev.get("avsd_lrasd_score", 0.0) or 0.0) * 0.2 + min(1.0, cid_counts.get(prev.get("character_id", ""), 0) * 0.05) + v_p
        sc_c = (2.0 if cur.get("lrasd_confirmed") else 0.0) + float(cur.get("avsd_lrasd_score", 0.0) or 0.0) * 0.2 + min(1.0, cid_counts.get(cur.get("character_id", ""), 0) * 0.05) + v_c
        anchor, follower = (prev, cur) if sc_p >= sc_c else (cur, prev)
        follower["character_id"] = anchor["character_id"]
        if anchor.get("character_name"):
            follower["character_name"] = anchor["character_name"]
        follower["locked_gender"] = anchor.get("locked_gender", follower.get("locked_gender"))
        follower["avsd_gender"] = anchor.get("avsd_gender", follower.get("avsd_gender"))
        follower["unified_split_alias"] = True
        follower["uncertain"] = False
        follower["uncertainty_reason"] = ""
        sent_fixes += 1

    # 2. v20.11 Direct-address self-call, parent-vocative & 1st-person self-intro guard
    addr_fixes = 0
    # Map clean Chinese name -> (cid, gender, raw_name) for 1st-person self-intro matching ('我班盛为...')
    zh_name_to_cid = {}
    for _c in cues:
        _cid = _c.get("character_id", "")
        _raw_nm = str(_c.get("character_name", "")).strip()
        _zh_nm = re.sub(r"\([^)]*\)|（[^）]*）", "", _raw_nm).strip()
        if _cid and len(_zh_nm) >= 2 and _zh_nm not in zh_name_to_cid:
            zh_name_to_cid[_zh_nm] = (_cid, str(_c.get("locked_gender", "FEMALE")).upper(), _raw_nm)

    for i, c in enumerate(cues):
        if c.get("confirmed_by_user"):
            continue
        zh_raw = str(c.get("chinese", "")).strip()
        zh_c = re.sub(r"[，,。？！?!\s]+", "", zh_raw)
        raw_nm = str(c.get("character_name", "")).strip()
        zh_nm = re.sub(r"\([^)]*\)|（[^）]*）", "", raw_nm).strip()
        nm_c = _norm_specific_name(zh_nm)
        if not zh_c:
            continue

        # 2a. Explicit 1st-person self-naming ('我<NAME>...') locks to that named character
        self_intro_hit = False
        for _knm, (_kcid, _kg, _kraw) in zh_name_to_cid.items():
            if len(_knm) >= 2 and f"我{_knm}" in zh_c and _kcid != c.get("character_id"):
                c["character_id"] = _kcid
                c["character_name"] = _kraw
                c["locked_gender"] = _kg
                c["lrasd_confirmed"] = False
                c["unified_split_alias"] = True
                c["uncertain"] = False
                c["uncertainty_reason"] = ""
                addr_fixes += 1
                self_intro_hit = True
                break
        if self_intro_hit:
            continue

        # 2b. Self-vocative ('班般，你...') or Parent-title self-address (Father saying '爸你认真的？')
        lr_sc = float(c.get("avsd_lrasd_score", 0.0) or 0.0)
        is_short_self_call = (not c.get("lrasd_confirmed")) and float(c.get("duration", 0.0) or 0.0) <= 1.25 and bool(nm_c) and len(zh_c) <= 5 and (
            (zh_c == nm_c) or (len(nm_c) >= 2 and (zh_c == nm_c[0] + "总" or zh_c == nm_c[0] + "先生" or zh_c == nm_c[0] + "小姐"))
        )
        is_vocative_self = (not c.get("lrasd_confirmed") or lr_sc < 0.85) and bool(zh_nm) and len(zh_nm) >= 2 and (
            zh_raw.startswith(zh_nm + "，") or zh_raw.startswith(zh_nm + ",")
        )
        is_parent_self = lr_sc < 1.20 and (
            (("父" in zh_nm or "爸" in zh_nm) and zh_raw.startswith("爸"))
            or (("母" in zh_nm or "妈" in zh_nm) and zh_raw.startswith("妈"))
        )
        if not (is_short_self_call or is_vocative_self or is_parent_self):
            continue

        g_c = str(c.get("locked_gender", "FEMALE")).upper()
        t_cur = float(c.get("start", 0.0))
        best_nb = None
        best_dt = 18.0
        for j, nb in enumerate(cues):
            if j == i or nb.get("character_id") == c.get("character_id"):
                continue
            if str(nb.get("locked_gender", "")).upper() != g_c:
                continue
            dt = abs(float(nb.get("start", 0.0)) - t_cur)
            if dt < best_dt:
                best_dt = dt
                best_nb = nb
        if best_nb is not None:
            c["character_id"] = best_nb["character_id"]
            if best_nb.get("character_name"):
                c["character_name"] = best_nb["character_name"]
            c["lrasd_confirmed"] = False
            c["unified_split_alias"] = True
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            addr_fixes += 1

    # 3. Scene-Local (+/-25s) DiariZen dominant-speaker resolution for uncertain OR absentee off-camera turns
    diar_fixes = 0
    for i, c in enumerate(cues):
        if c.get("lrasd_confirmed") or c.get("confirmed_by_user") or c.get("unified_split_alias"):
            continue
        rsn = str(c.get("uncertainty_reason", ""))
        is_unc_margin = bool(c.get("uncertain")) and ("margin" in rsn.lower() or "short/low-energy" in rsn.lower())
        d = c.get("avsd_diar_spk")
        g = str(c.get("locked_gender", "")).upper()
        t_mid = 0.5 * (float(c["start"]) + float(c["end"]))
        if not d or g not in ("MALE", "FEMALE"):
            continue
        local_cnts = {}
        local_oncam = set()
        local_present_35s = set()
        for nb in cues:
            nt = 0.5 * (float(nb["start"]) + float(nb["end"]))
            if abs(nt - t_mid) > 35.0:
                continue
            nb_cid = nb.get("character_id")
            if nb.get("lrasd_confirmed") and nb_cid:
                local_present_35s.add(nb_cid)
            if abs(nt - t_mid) <= 25.0:
                if nb.get("lrasd_confirmed") and nb_cid:
                    local_oncam.add(nb_cid)
                if (
                    nb.get("avsd_diar_spk") == d
                    and str(nb.get("locked_gender", "")).upper() == g
                    and not nb.get("uncertain")
                    and nb_cid
                ):
                    local_cnts[nb_cid] = local_cnts.get(nb_cid, 0) + 1
        cur_absent_offcam = (c.get("character_id") not in local_present_35s)
        if not is_unc_margin and not cur_absent_offcam:
            continue
        if local_cnts:
            tot_l = sum(local_cnts.values())
            top_cid, top_n = max(local_cnts.items(), key=lambda kv: kv[1])
            req_ratio = 0.70 if is_unc_margin else 0.78
            if top_cid != c.get("character_id") and top_n >= 2 and (top_n / max(1, tot_l)) >= req_ratio and (top_cid in local_oncam or top_n >= 3):
                c["character_id"] = top_cid
                c["unified_split_alias"] = True
                c["uncertain"] = False
                c["uncertainty_reason"] = ""
                diar_fixes += 1

    if any((sent_fixes, addr_fixes, diar_fixes)):
        print(
            f"  [v20.6 Precision Who/When] sent_unity={sent_fixes} | self_addr={addr_fixes} | local_diar_resolved={diar_fixes}",
            flush=True,
        )


def _v20_repair_stage1d_speakers(cues: list, work_dir: str) -> None:
    """
    v20.6 Speaker Detection Repairs (works on both fresh & cached AVSD/Stage2b results):
      0. Hooded-face gender correction + un-gated high-confidence LR-ASD lip-sync lock (av_score >= 1.15).
      1. Multi-face lip-sync margin override (av_score >= 0.22 & margin >= 0.67 vs shut listeners).
      2. Solo on-screen compatible face lock on off-camera Q&A replies.
      3. Off-camera scene-cut continuity (prevents old-scene speakers hijacking off-cam lines).
      4. Phone-call off-camera speaker isolation.
    """
    avsd_files = sorted(Path(work_dir).glob("avsd_v16/avsd_result_v25_*.json")) if work_dir else []
    vis_files = sorted(Path(work_dir).glob("avsd_v16/avsd_visual_lrasd_*.json")) if work_dir else []
    turns_by_id = {}
    for fp in (vis_files[-1:] if vis_files else []) + (avsd_files[-1:] if avsd_files else []):
        try:
            av_dat = json.load(open(fp, "r", encoding="utf-8"))
            for t in (av_dat.get("turns", av_dat) if isinstance(av_dat, dict) else av_dat):
                if isinstance(t, dict) and "id" in t:
                    turns_by_id.setdefault(int(t["id"]), {}).update(t)
        except Exception:
            pass

    # Map each face_id -> primary character_id AND detect hooded/occluded faces whose true voice gender flips InsightFace
    face_votes = {}
    face_gender_votes = {}
    cid_name_votes = {}
    for c in cues:
        cid = c.get("character_id")
        if cid and c.get("character_name"):
            nm = str(c["character_name"]).strip()
            if nm:
                cid_name_votes.setdefault(cid, {})[nm] = cid_name_votes.get(cid, {}).get(nm, 0) + (2 if c.get("lrasd_confirmed") else 1)
        if c.get("lrasd_confirmed") and c.get("lrasd_face_id") and cid:
            fid = c["lrasd_face_id"]
            face_votes.setdefault(fid, {})[cid] = face_votes.get(fid, {}).get(cid, 0) + 1
        t_av = turns_by_id.get(int(c["id"]))
        vis_tracks = (t_av.get("visible_tracks") or []) if t_av else []
        if vis_tracks and float(c.get("voiced_sec", 0.0) or 0.0) >= 0.45:
            vs = sorted(vis_tracks, key=lambda x: float(x.get("av_score", -5.0)), reverse=True)
            b_sc = float(vs[0].get("av_score", -5.0))
            s_sc = float(vs[1].get("av_score", -5.0)) if len(vs) > 1 else -5.0
            if b_sc >= 1.10 and (len(vs) == 1 or (b_sc - s_sc) >= 0.75):
                pm = float(c.get("p_male_raw", 0.5) or 0.5)
                if pm >= 0.88 or pm <= 0.12:
                    face_gender_votes.setdefault(vs[0].get("face_id"), []).append("MALE" if pm >= 0.88 else "FEMALE")

    cid_names = {cid: max(nv.items(), key=lambda kv: kv[1])[0] for cid, nv in cid_name_votes.items() if nv}

    face_true_gender = {}
    for fid, gs in face_gender_votes.items():
        if fid and ((len(gs) >= 2 and len(set(gs)) == 1) or len(gs) >= 3):
            m_cnt = sum(1 for g in gs if g == "MALE")
            if m_cnt == len(gs) or m_cnt == 0:
                face_true_gender[fid] = gs[0]

    face_to_cid = {fid: max(cnts.items(), key=lambda kv: kv[1])[0] for fid, cnts in face_votes.items()}

    # 0. Strong Lip-Sync Override (rescues hooded/occluded misgendered faces like FACE_10 AND short wav2vec2 jitters at av>=1.15)
    hood_lip_fixes = 0
    for c in cues:
        if c.get("confirmed_by_user"):
            continue
        t_av = turns_by_id.get(int(c["id"]))
        if not t_av:
            continue
        vis = [vt for vt in (t_av.get("visible_tracks") or []) if int(vt.get("n_frames", 0)) >= 8]
        if not vis:
            continue
        vs = sorted(vis, key=lambda x: float(x.get("av_score", -5.0)), reverse=True)
        best = vs[0]
        b_sc = float(best.get("av_score", -5.0))
        s_sc = float(vs[1].get("av_score", -5.0)) if len(vs) > 1 else -5.0
        fid_b = best.get("face_id")
        if not fid_b:
            continue

        # Strong physical lip-sync win across gender filters
        if b_sc >= 1.15 and (len(vs) == 1 or (b_sc - s_sc) >= 0.85):
            # Target gender: true acoustic face gender > InsightFace vis_gender
            true_g = face_true_gender.get(fid_b) or ("MALE" if best.get("vis_gender") == "M" else ("FEMALE" if best.get("vis_gender") == "F" else c.get("locked_gender", "FEMALE")))
            target_cid = face_to_cid.get(fid_b) or f"CHAR_FACE_{fid_b}"
            need_override = (
                (not c.get("lrasd_confirmed"))
                or (c.get("lrasd_face_id") != fid_b and float(c.get("avsd_lrasd_score", 0.0) or 0.0) < b_sc)
                or (c.get("character_id") != target_cid)
                or (str(c.get("locked_gender", "")).upper() != true_g)
            )
            if need_override:
                # Only cross gender if this face's true gender matches OR segment is short/occluded
                cur_g = str(c.get("locked_gender", "")).upper()
                if cur_g == true_g or float(c.get("voiced_sec", 0.0) or 0.0) < 1.15 or fid_b in face_true_gender:
                    c["character_id"] = target_cid
                    if target_cid in cid_names:
                        c["character_name"] = cid_names[target_cid]
                    c["locked_gender"] = true_g
                    c["avsd_gender"] = true_g
                    c["lrasd_confirmed"] = True
                    c["lrasd_face_id"] = fid_b
                    c["avsd_lrasd_score"] = b_sc
                    c["unified_split_alias"] = True
                    c["uncertain"] = False
                    c["uncertainty_reason"] = ""
                    hood_lip_fixes += 1

    # 1. Multi-face lip-sync margin override
    lip_fixes = 0
    for c in cues:
        if c.get("lrasd_confirmed") or c.get("confirmed_by_user"):
            continue
        t_av = turns_by_id.get(int(c["id"]))
        if not t_av:
            continue
        g_c = str(c.get("locked_gender", c.get("avsd_gender", ""))).upper()
        vis = [
            vt for vt in (t_av.get("visible_tracks") or [])
            if (g_c not in ("MALE", "FEMALE")) or (vt.get("vis_gender") == g_c[0])
        ]
        if not vis:
            continue
        vis_sorted = sorted(vis, key=lambda x: float(x.get("av_score", -5.0)), reverse=True)
        best = vis_sorted[0]
        sec_sc = float(vis_sorted[1].get("av_score", -5.0)) if len(vis_sorted) > 1 else -5.0
        best_sc = float(best.get("av_score", -5.0))
        fid_b = best.get("face_id")
        if best_sc >= 0.22 and (len(vis_sorted) == 1 or (sec_sc <= -0.45 and (best_sc - sec_sc) >= 0.67)) and fid_b in face_to_cid:
            new_cid = face_to_cid[fid_b]
            c["character_id"] = new_cid
            c["lrasd_confirmed"] = True
            c["lrasd_face_id"] = fid_b
            c["avsd_lrasd_score"] = best_sc
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            lip_fixes += 1

    # 1b. Keep same-FunASR-sentence unconfirmed continuations locked to an immediately preceding lip-confirmed speaker
    for i in range(1, len(cues)):
        c = cues[i]
        prev = cues[i - 1]
        si_c = int(c.get("funasr_sent_idx", -1))
        si_p = int(prev.get("funasr_sent_idx", -2))
        gap = float(c["start"]) - float(prev["end"])
        prev_zh = str(prev.get("chinese", "")).strip()
        if (
            not c.get("lrasd_confirmed")
            and not c.get("confirmed_by_user")
            and prev.get("lrasd_confirmed")
            and si_c >= 0 and si_c == si_p
            and gap <= 0.25
            and str(c.get("locked_gender", "")).upper() == str(prev.get("locked_gender", "")).upper()
            and not prev_zh.endswith(("。", "！", "？", "!", "?"))
            and c.get("character_id") != prev.get("character_id")
        ):
            c["character_id"] = prev["character_id"]
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            lip_fixes += 1

    # 2. v20.9 Acoustic-Gender + Solo-Visual Override & Weak Voice-Prototype Solo-Face Lock
    cid_gender_map = {}
    for _c in cues:
        _cid = _c.get("character_id", "")
        _lg = str(_c.get("locked_gender", "")).upper()
        if _cid and _lg in ("MALE", "FEMALE"):
            cid_gender_map.setdefault(_cid, []).append(_lg)
    cid_maj_gender = {
        _cid: ("MALE" if gs.count("MALE") >= gs.count("FEMALE") else "FEMALE")
        for _cid, gs in cid_gender_map.items()
    }

    solo_fixes = 0
    gender_ov_fixes = 0
    for i in range(len(cues)):
        c = cues[i]
        is_weak_proto = str(c.get("avsd_source", "")) == "VOICE_PROTOTYPE_MATCH" and float(c.get("avsd_lrasd_score", 0.0) or 0.0) < 1.35
        if c.get("confirmed_by_user") or (c.get("lrasd_confirmed") and not is_weak_proto):
            continue
        cur_cid = c.get("character_id", "")
        cur_g = cid_maj_gender.get(cur_cid, str(c.get("locked_gender", "FEMALE")).upper())
        pm = float(c.get("p_male_raw", c.get("p_male", 0.5)) or 0.5)
        pf = float(c.get("p_female_raw", c.get("p_female", 0.5)) or 0.5)
        solo_cid = c.get("solo_vis_cid", "")
        t_av = turns_by_id.get(int(c["id"]))
        vis_tracks = (t_av.get("visible_tracks") or []) if t_av else []
        vis_cids = {face_to_cid.get(vt.get("face_id")) for vt in vis_tracks if vt.get("face_id") in face_to_cid}
        solo_av = max((float(vt.get("av_score", -5.0)) for vt in vis_tracks if face_to_cid.get(vt.get("face_id")) == solo_cid), default=-5.0)
        solo_g = cid_maj_gender.get(solo_cid, "")

        # 2a. v20.10 Strong opposite-gender acoustic override (guarantees 0 non-LRASD opposite-gender mismatches)
        opp_gender = "FEMALE" if (cur_g == "MALE" and pf >= 0.75) else ("MALE" if (cur_g == "FEMALE" and pm >= 0.75) else "")
        if opp_gender:
            target_cid = ""
            if solo_cid and solo_g == opp_gender:
                target_cid = solo_cid
            elif i > 0:
                prev_c = cues[i - 1]
                prev_cid = prev_c.get("character_id", "")
                gap_p = float(c.get("start", 0.0)) - float(prev_c.get("end", 0.0))
                if prev_cid and cid_maj_gender.get(prev_cid) == opp_gender and gap_p <= 1.2:
                    target_cid = prev_cid
            if not target_cid:
                # Fallback: nearest active speaker of true acoustic gender within +/-20s, else lead of opp_gender
                t_cur = float(c.get("start", 0.0))
                best_dt = 20.0
                for j_nb, nb in enumerate(cues):
                    nb_cid = nb.get("character_id", "")
                    if not nb_cid or cid_maj_gender.get(nb_cid) != opp_gender or j_nb == i:
                        continue
                    dt = abs(float(nb.get("start", 0.0)) - t_cur)
                    if dt < best_dt:
                        best_dt = dt
                        target_cid = nb_cid
                if not target_cid:
                    opp_counts = {}
                    for nb in cues:
                        nb_cid = nb.get("character_id", "")
                        if nb_cid and cid_maj_gender.get(nb_cid) == opp_gender:
                            opp_counts[nb_cid] = opp_counts.get(nb_cid, 0) + 1
                    if opp_counts:
                        target_cid = max(opp_counts, key=opp_counts.get)
            if target_cid and target_cid != cur_cid:
                c["character_id"] = target_cid
                c["locked_gender"] = opp_gender
                c["lrasd_confirmed"] = False
                c["uncertain"] = False
                c["uncertainty_reason"] = ""
                gender_ov_fixes += 1
                continue

        # 2b. Weak VOICE_PROTOTYPE_MATCH overridden by compatible solo on-screen face
        if not solo_cid or cur_cid == solo_cid:
            continue
        ac_matches_solo = (solo_g == "MALE" and pm >= 0.65) or (solo_g == "FEMALE" and pf >= 0.65)
        is_q_reply = False
        if i > 0:
            prev = cues[i - 1]
            prev_zh = str(prev.get("chinese", "")).strip()
            cur_zh = str(c.get("chinese", "")).strip()
            is_q_reply = (prev.get("character_id") == cur_cid and prev_zh.endswith(("？", "?"))) or (
                prev_zh.endswith(("？", "?")) and cur_zh.startswith(("我", "没有", "嗯", "好", "对", "不", "是", "谢", "不是"))
            )
        is_weak_proto = str(c.get("avsd_source", "")) == "VOICE_PROTOTYPE_MATCH"
        if cur_cid not in vis_cids and (
            (solo_av > -0.35 and is_q_reply)
            or (is_weak_proto and ac_matches_solo and solo_av > -1.40)
        ):
            c["character_id"] = solo_cid
            if solo_g in ("MALE", "FEMALE"):
                c["locked_gender"] = solo_g
            c["uncertain"] = False
            c["uncertainty_reason"] = ""
            solo_fixes += 1

    # 3. Off-camera scene-cut continuity (when vis==[] and assigned cid is not present in +/-8s, keep adjacent on-scene speaker)
    cid_vis_times = {}
    for c in cues:
        t_av = turns_by_id.get(int(c["id"]))
        vis_tracks = (t_av.get("visible_tracks") or []) if t_av else []
        t_mid = 0.5 * (float(c["start"]) + float(c["end"]))
        for vt in vis_tracks:
            cf = face_to_cid.get(vt.get("face_id"))
            if cf:
                cid_vis_times.setdefault(cf, []).append(t_mid)
        if c.get("lrasd_confirmed") and c.get("character_id"):
            cid_vis_times.setdefault(c["character_id"], []).append(t_mid)

    scene_fixes = 0
    for i, c in enumerate(cues):
        if c.get("lrasd_confirmed") or c.get("confirmed_by_user") or c.get("unified_split_alias"):
            continue
        t_av = turns_by_id.get(int(c["id"]))
        vis_tracks = (t_av.get("visible_tracks") or []) if t_av else []
        if vis_tracks:
            continue
        cid_cur = c.get("character_id", "")
        g_cur = str(c.get("locked_gender", "FEMALE")).upper()
        t_mid = 0.5 * (float(c["start"]) + float(c["end"]))
        cur_on_scene = any(abs(t_mid - ts) <= 14.0 for ts in cid_vis_times.get(cid_cur, []))
        if cur_on_scene:
            continue
        for j in (i - 1, i + 1):
            if 0 <= j < len(cues):
                nb = cues[j]
                gap = (c["start"] - nb["end"]) if j < i else (nb["start"] - c["end"])
                nb_cid = nb.get("character_id", "")
                nb_g = str(nb.get("locked_gender", "FEMALE")).upper()
                nb_on_scene = any(abs(t_mid - ts) <= 12.0 for ts in cid_vis_times.get(nb_cid, []))
                prev_q = str(nb.get("chinese", "")).strip().endswith(("？", "?")) if j < i else False
                if nb_cid != cid_cur and nb_g == g_cur and gap <= 2.2 and nb_on_scene and not prev_q:
                    c["character_id"] = nb_cid
                    if nb.get("character_name"):
                        c["character_name"] = nb["character_name"]
                    c["unified_split_alias"] = True
                    c["uncertain"] = False
                    c["uncertainty_reason"] = ""
                    scene_fixes += 1
                    break

    # 4. Phone-call off-camera speaker isolation
    phone_fixes = 0
    phone_idx = 0
    i = 0
    while i < len(cues):
        c = cues[i]
        zh = str(c.get("chinese", "")).strip()
        m_call = re.search(r"喂[，,\s]*([\u4e00-\u9fff]{2,4})?吗", zh)
        if m_call:
            phone_idx += 1
            callee_name = (m_call.group(1) or "").strip()
            caller_g = str(c.get("locked_gender", "FEMALE")).upper()
            opp_g = "MALE" if caller_g == "FEMALE" else "FEMALE"
            phone_cid = f"CHAR_PHONE_{phone_idx:02d}"
            t_end_win = float(c["start"]) + 24.0
            assigned_here = 0
            for j in range(i + 1, len(cues)):
                cj = cues[j]
                if float(cj["start"]) > t_end_win:
                    break
                cj_g = str(cj.get("locked_gender", "FEMALE")).upper()
                if cj.get("lrasd_confirmed") and cj_g == opp_g:
                    break  # An actual on-camera opposite-gender face appeared -> phone call ended
                if not cj.get("lrasd_confirmed") and cj_g == opp_g:
                    cj["character_id"] = phone_cid
                    if callee_name:
                        cj["character_name"] = callee_name
                        cj["phone_callee_name"] = callee_name
                    cj["uncertain"] = False
                    cj["uncertainty_reason"] = ""
                    assigned_here += 1
                    phone_fixes += 1
                if "挂了" in str(cj.get("chinese", "")) or "发定位" in str(cj.get("chinese", "")):
                    if cj_g == opp_g:
                        break
            i += max(1, assigned_here)
        else:
            i += 1

    if any((hood_lip_fixes, lip_fixes, solo_fixes, scene_fixes, phone_fixes)):
        print(
            f"  [v20.6 Speaker Fix] hood_lip={hood_lip_fixes} | lip_margin={lip_fixes} | solo_qa={solo_fixes} | scene_cont={scene_fixes} | phone_iso={phone_fixes}",
            flush=True,
        )
    _v20_biometric_consolidate_actors(cues, work_dir)
    _v20_sentence_diar_and_address_repair(cues, work_dir)


_ORIG_COLLOQUIALIZE = k.colloquialize_khmer_spoken

_V20_EXTRA_SPOKEN_REPLACEMENTS = (
    ("ហេតុអ្វីបានជាមែន", "ម៉េចហ្នឹង"),
    ("ពិតមែនឬ", "មែនហ្អី"),
    ("ពិតប្រាកដមែន", "មែនតើ"),
    ("បែបនោះមែនឬ", "ឡើងចឹងហ្អី"),
    ("អ្នកចង់ធ្វើអ្វី", "ចង់ធ្វើស្អីហ្នឹង"),
    ("តើមានរឿងអ្វី", "មានរឿងអីហ្នឹង"),
    ("មានរឿងអ្វី", "មានរឿងអីហ្នឹង"),
    ("ធ្វើអ្វីហ្នឹង", "ធ្វើស្អីហ្នឹង"),
    ("និយាយអ្វី", "និយាយស្អី"),
    ("អ្វីទៅ", "ស្អីគេហ្នឹង"),
    ("នរណាគេ", "អ្នកណាគេ"),
    ("នរណា", "អ្នកណា"),
    ("ឆ្កួតណាស់", "ឡប់មែន"),
    ("ឆ្កួតមែនទែន", "ឡប់មែនអាឡប់"),
    ("មិនសមហេតុផលសោះ", "បែកមែនហ្នឹង"),
    ("និយាយផ្តេសផ្តាស", "និយាយរវើរវាយមែន"),
    ("គួរឱ្យធុញណាស់", "គួរឱ្យធុញមែន"),
    ("ជ្រុលហួសហេតុ", "ជ្រុលពេកហើយ"),
    ("ហួសចិត្តណាស់", "យ៉ាប់មែន"),
    ("ពិតជាសាហាវណាស់", "សាហាវមែនហ្មង"),
    ("ពិតជាអស្ចារ្យណាស់", "ឡូយមែនហ្មង"),
    ("មិនអាចទ្រាំបានទេ", "ទ្រាំអត់បានទេ"),
    ("គ្មានប្រយោជន៍ទេ", "អត់បានការទេ"),
    ("គ្មានប្រយោជន៍", "អត់បានការ"),
    ("នឹកស្មានមិនដល់", "ស្មានមិនដល់ហ្មង"),
    ("មិនគួរឱ្យជឿសោះ", "ស្មានមិនដល់ហ្មង"),
    ("ចប់សព្វគ្រប់ហើយ", "ចប់បាត់ហើយ"),
    ("កុំព្រួយបារម្ភ", "កុំភ័យអី"),
    ("យ៉ាងដូច្នេះឯង", "បែបហ្នឹងឯង"),
    ("មិនដឹងទេ", "អត់ដឹងទេ"),
    ("មិនខ្វល់ទេ", "អត់ខ្វល់ទេ"),
    ("មិនមែនទេ", "អត់ទេ"),
    ("មិនអាចទៅរួចទេ", "អត់កើតទេ"),
    ("ត្រឹមត្រូវហើយ", "មែនហ្នឹងហើយ"),
)


def _v20_colloquialize_khmer_spoken(text: str, speech_style: str = "day2day", gender: str = "FEMALE") -> str:
    t = _ORIG_COLLOQUIALIZE(text, speech_style=speech_style, gender=gender)
    if not t:
        return t
    for src, dst in _V20_EXTRA_SPOKEN_REPLACEMENTS:
        t = t.replace(src, dst)
    return re.sub(r"\s+", " ", t).strip()


def rewrite_cues_day2day_khmer(cues: list, work_dir: str = "") -> dict:
    """Rewrite stiff/literal Khmer lines into authentic everyday Cambodian spoken speech (day-to-day slang/idioms)."""
    if not cues:
        return {}

    cache_path = os.path.join(work_dir, "v20_day2day_cache.json") if work_dir else ""
    sig_items = [{"id": int(c["id"]), "zh": c.get("chinese", ""), "km": c.get("khmer_spoken", "")} for c in cues]
    sig_hash = hashlib.md5(json.dumps(sig_items, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    if cache_path and os.path.isfile(cache_path):
        try:
            cached = json.load(open(cache_path, "r", encoding="utf-8"))
            if cached.get("sig") == sig_hash and isinstance(cached.get("updates"), dict):
                return {int(cid): val for cid, val in cached["updates"].items()}
        except Exception:
            pass

    updates = {}
    batch_sz = 18
    for b0 in range(0, len(cues), batch_sz):
        batch = cues[b0 : b0 + batch_sz]
        rows = []
        for c in batch:
            dur = max(0.6, float(c.get("avail_sec") or c.get("duration") or (float(c.get("end", 1.0)) - float(c.get("start", 0.0))) or 1.5))
            role = c.get("actor_role") or c.get("voice_id") or ""
            mc = int(k.max_khmer_chars(dur, role))
            rows.append({
                "id": int(c["id"]),
                "speaker": c.get("character_name", ""),
                "gender": str(c.get("locked_gender") or c.get("gender") or "FEMALE").upper(),
                "chinese": c.get("chinese", ""),
                "current_khmer": c.get("khmer_spoken", ""),
                "max_chars": mc,
            })

        prompt = (
            "Rewrite these Khmer drama lines into 100% AUTHENTIC EVERYDAY SPOKEN CAMBODIAN (ភាសាខ្មែរនិយាយប្រចាំថ្ងៃពិតៗ) — "
            "natural Phnom Penh street/daily conversation instead of stiff textbook or literal translation!\n\n"
            "NATURAL DAY-TO-DAY KHMER STYLE GUIDE:\n"
            "1. Use real casual daily Khmer reactions matched to emotion & speaker:\n"
            "   - Angry / mocking / annoyed ('are you crazy?', 'nonsense', 'fed up'): `ឡប់មែនអាឡប់`, `ឡប់មែន`, `បែកមែន`, `ឆ្កួតមែន`, `យ៉ាប់មែន`, `រវើរវាយមែន`, `ខួរមានបញ្ហាហ្អី`, `ជ្រុលពេកហើយ!`, `គួរឱ្យធុញមែន!`, `ធុញមែនហ្អា!`, `សាហាវមែនហ្មង`, `កុំចេះដឹងពេក!`, `ទ្រាំអត់បានទេ!`, `ស្មានថាអញខ្លាចហ្អី?`, `មាត់ដូចចាបចឹង!`, `អត់បានការទេ!`\n"
            "   - Shock / disbelief / panic ('what?!', 'really?', 'oh no!'): `ចុម!`, `ស្អីគេហ្នឹង?`, `មែនហ្អី?`, `មែនតើ!`, `ឡើងចឹងហ្អី?`, `យី!`, `អូយ៉ូយ!`, `ងាប់ហើយ!`, `ចប់បាត់ហើយ!`, `ម៉ែអើយ!`, `ស្មានមិនដល់ហ្មង!`, `និយាយលេងឬមែនទែនហ្នឹង?`\n"
            "   - Daily conversational flow & reassurance: `អត់` (not `ពុំ`/`មិន`), `ម៉េច` (not `ហេតុអ្វី`), `ចឹង`/`អញ្ចឹង` (not `ដូច្នេះ`), `ហ្មង` (not `តែម្ដង`), `ស្អី` (not `អ្វី`), `អាណាគេ`/`អ្នកណាគេ` (not `នរណា`), `ខ្វល់ស្អី`, `ហ៊ានម៉្លេះ`, `ឡូយមែនហ្មង`, `កុំភ័យអី`, `បែបហ្នឹងឯង`, `ប្រហែលចឹងហើយ`, `រួចរាល់អស់ហើយហ្អី?`.\n"
            "2. STRICT KHMER REGISTER & PRONOUN RULES (CRITICAL — native Cambodian hierarchy):\n"
            "   - `ខ្ញុំ` vs `អញ`: ALWAYS use `ខ្ញុំ` (never misspelled `ញុម`/`ញ៉ុំ` or `អាញ់`) as the default 'I' for narration, self-introduction, polite/neutral dialogue, family talk, and young female leads. ONLY use `អញ` when a character is genuinely furious, cursing, bullying, or translating arrogant Chinese `老子`/`我呸` — NEVER in calm narration, friendly banter, or polite scenes!\n"
            "   - `ញ៉ាំ` vs `ស៊ី` ('to eat'): ALWAYS use `ញ៉ាំ` (e.g. `ញ៉ាំបាយ`, `អត់ញ៉ាំ`) for normal, polite, young, female, peer, or family-dinner speech! ONLY use `ស៊ី` when an older/angry speaker is scolding a younger person, a villain/bully is being rude, or inside fixed compounds (`រកស៊ី`, `ស៊ីឈ្នួល`, `ស៊ីសង`). NEVER mix polite `ខ្ញុំ` with rough `ស៊ី` (e.g. NEVER write `ខ្ញុំអត់ស៊ី` — write `ខ្ញុំអត់ញ៉ាំ`)!\n"
            "   - Gender & hierarchy particles: respectful `ប៉ា/ម៉ាក់/កូន/តា/លោកប្រុស/បាទ` (MALE only) / `ចាស៎` (FEMALE only) when speaking to elders/parents/bosses; natural `បង/អូន/ឯង` with peers/lovers.\n"
            "3. Preserve exact meaning of `chinese`, stay <= `max_chars` Khmer characters (no spaces counted), and output 100% pure Khmer script ONLY (ZERO English, Chinese, Thai, or '...').\n\n"
            f"INPUT CUES:\n{json.dumps(rows, ensure_ascii=False)}\n\n"
            "Return ONLY a JSON array of objects: [{\"id\": 0, \"khmer_spoken\": \"...\"}]"
        )
        try:
            parsed = k.call_gemini_json(prompt, temperature=0.35, max_retries=4, timeout=20, thinking_budget=0)
            if isinstance(parsed, dict):
                for v in parsed.values():
                    if isinstance(v, list):
                        parsed = v
                        break
            by_id = {int(c["id"]): c for c in batch}
            for item in (parsed or []):
                if not isinstance(item, dict) or "id" not in item:
                    continue
                try:
                    cid = int(item["id"])
                except Exception:
                    continue
                if cid not in by_id:
                    continue
                c_orig = by_id[cid]
                raw_km = str(item.get("khmer_spoken", "") or "").strip()
                clean_km = _v20_colloquialize_khmer_spoken(raw_km, "day2day", str(c_orig.get("locked_gender", "FEMALE")).upper())
                if clean_km and k._is_valid_khmer_for_zh(c_orig.get("chinese", ""), clean_km):
                    updates[cid] = clean_km
        except Exception as exc:
            print(f"  [v20.4 Day2Day] Batch warning: {exc}", flush=True)

    if cache_path and updates:
        try:
            with open(cache_path, "w", encoding="utf-8") as cf:
                json.dump({"sig": sig_hash, "updates": {str(cid): v for cid, v in updates.items()}}, cf, ensure_ascii=False, indent=2)
        except Exception:
            pass
    return updates


def _apply_v20_overrides(
    budget_scale: float,
    borrow_sec: float,
    lead_sec: float,
    nvenc_workers: int,
    chunk_sec: float,
    max_cache_len: int,
    tts_steps: int,
    keep_reverb: bool,
    cleanup_temp: bool,
    cast_bible_path: str = "",
    logo_path: str = "",
    logo_scale: float = 0.17,
    channel_name: str = "",
    watermark_text: str = "",
    watermark_alpha: int = 14,
    watermark_style: str = "minimal",
    copyright_text: str = "",
    rotate_deg: int = 0,
    brand: str = "none",
) -> None:
    # Run lock check against untouched original locked WAVs first, then swap in sanitized references
    orig_verify_lock = k.verify_or_restore_pipeline_lock

    @functools.wraps(orig_verify_lock)
    def _v20_verify_lock(restore=False, quiet=False):
        ok = orig_verify_lock(restore=restore, quiet=quiet)
        if not restore:
            _sanitize_all_voice_refs(tts_steps=tts_steps)
        return ok

    k.verify_or_restore_pipeline_lock = _v20_verify_lock
    k.colloquialize_khmer_spoken = _v20_colloquialize_khmer_spoken
    for _g in ("FEMALE", "MALE"):
        k.CAST_POOL[_g] = [r for r in CUSTOM_CAST_POOL[_g] if r in k.SAVED_VOICES and r not in REMOVED_STUDIO_VOICES]
    k.MAX_SILENCE_BORROW = borrow_sec
    k.LEAD_MAX = lead_sec
    k.trim_tts_silence = _v20_trim_tts_silence
    k.fast_in_memory_master = _v20_fast_in_memory_master

    # Adaptive trailing silence borrowing: allow up to 1.15s (<=65% of real gap) so short exclamations don't rush/clip!
    def _v20_smart_silence_borrow(cue_end: float, next_limit: float) -> float:
        real_gap = max(0.0, next_limit - cue_end)
        return min(1.15, max(k.MAX_SILENCE_BORROW, real_gap * 0.65))

    k._smart_silence_borrow = _v20_smart_silence_borrow

    # Guard against runaway AudioVAE tail on 1-syllable interjections (e.g. '嗯'/'អុឺ')
    orig_plan = k.plan_non_overlapping_placements

    @functools.wraps(orig_plan)
    def _v20_plan(cues, total_dur, sr=48000):
        placements, overflows = orig_plan(cues, total_dur, sr=sr)
        for p in placements:
            c = p["cue"]
            n_ch = k.khmer_char_len(c.get("khmer_spoken", ""))
            if n_ch <= 4 and p.get("truncated_ms", 0) > 60:
                # Re-trim stricter on 1-syllable interjections where VoxCPM2 held a quiet trailing hum
                tr = p["trimmed"]
                mono = tr.mean(axis=1) if tr.ndim > 1 else tr
                win = max(1, int(0.015 * sr))
                nw = len(mono) // win
                if nw >= 4:
                    rms_w = np.sqrt(np.mean(mono[: nw * win].reshape(nw, win) ** 2, axis=1))
                    pk = float(np.max(rms_w))
                    act = np.flatnonzero(rms_w > max(0.008, pk * 0.14))
                    if len(act):
                        s_i = max(0, int(act[0]) * win - int(0.020 * sr))
                        e_i = min(len(tr), (int(act[-1]) + 1) * win + int(0.030 * sr))
                        new_tr = tr[s_i:e_i].copy()
                        if len(new_tr) >= int(0.18 * sr) and len(new_tr) < len(tr):
                            ef = min(int(0.014 * sr), len(new_tr) // 4)
                            if ef > 3:
                                tc = np.linspace(0.0, np.pi, ef, dtype=np.float32)[:, None]
                                fin = 0.5 * (1.0 - np.cos(tc))
                                new_tr[:ef] *= fin
                                new_tr[-ef:] *= fin[::-1]
                            p["trimmed"] = new_tr
                            new_dur = len(new_tr) / float(p["rate"])
                            avail = p["avail"]
                            raw_sp = max(1.0, new_dur / avail)
                            eff_cap = 1.46
                            app_sp = min(eff_cap, raw_sp)
                            trunc_ms = max(0, int(round((new_dur / app_sp - avail) * 1000.0)))
                            p["applied_speed"] = app_sp
                            p["truncated_ms"] = trunc_ms
                            p["timing_flagged"] = (trunc_ms > 80) or (raw_sp > eff_cap) or (abs(p.get("drift_ms", 0)) > 250)
                            if not p["timing_flagged"]:
                                p["timing_issue"] = ""
                                if trunc_ms <= 25:
                                    overflows = [ov for ov in overflows if ov.get("id") != c["id"]]
        return placements, overflows

    k.plan_non_overlapping_placements = _v20_plan

    # Hook Stage 1d AVSD output right before Stage 2b runs
    orig_stage1d = k.stage1d_avsd_character_align

    @functools.wraps(orig_stage1d)
    def _v20_stage1d(clip_mp4, vocals_16k, cues, work_dir):
        cues = orig_stage1d(clip_mp4, vocals_16k, cues, work_dir)
        _v20_repair_stage1d_speakers(cues, work_dir)
        return cues

    k.stage1d_avsd_character_align = _v20_stage1d

    # Hook Stage 2c for Who & When quality fixes + cross-part Cast Bible continuity
    orig_stage2c = k.stage2c_one_voice_per_character

    @functools.wraps(orig_stage2c)
    def _v20_stage2c(cues, work_dir=""):
        cues = _v20_filter_non_speech_cues(cues)
        for c in cues:
            if c.get("phone_callee_name"):
                c["character_name"] = c["phone_callee_name"]
        _v20_repair_stage1d_speakers(cues, work_dir)
        _unify_named_characters(cues)
        _v20_kinship_gender_guard(cues)
        _v20_enforce_face_owner_unity(cues)
        _repair_short_uncertain_cues(cues)
        _consolidate_minor_extras(cues, work_dir=work_dir)
        _v20_fold_tiny_phantoms(cues)
        _unify_named_characters(cues)
        _v20_enforce_face_owner_unity(cues)

        # Pre-seed voice_map.json from shared movie Cast Bible for consistent names across parts
        bible_data = {}
        if cast_bible_path and os.path.exists(cast_bible_path):
            try:
                bible_data = json.load(open(cast_bible_path, "r", encoding="utf-8"))
            except Exception:
                bible_data = {}
        if bible_data and work_dir:
            vm_path = os.path.join(work_dir, "voice_map.json")
            vm_cur = {}
            if os.path.exists(vm_path):
                try:
                    vm_cur = json.load(open(vm_path, "r", encoding="utf-8"))
                except Exception:
                    vm_cur = {}
            seeded = 0
            for c in cues:
                cid = c.get("character_id", "")
                nm = _norm_specific_name(c.get("character_name", ""))
                if cid and cid not in vm_cur and nm in bible_data:
                    entry = bible_data[nm]
                    if str(entry.get("gender", "")).upper() == str(c.get("locked_gender", "")).upper():
                        vm_cur[cid] = entry["voice_file"]
                        seeded += 1
            if seeded:
                with open(vm_path, "w", encoding="utf-8") as vmf:
                    json.dump(vm_cur, vmf, indent=2, ensure_ascii=False)
                print(f"  [v20.3 Cast Bible] Seeded {seeded} character voice(s) from {os.path.basename(cast_bible_path)}.", flush=True)

        if work_dir:
            vm_path = os.path.join(work_dir, "voice_map.json")
            if os.path.exists(vm_path):
                try:
                    removed_files = {k.SAVED_VOICES[r]["file"] for r in REMOVED_STUDIO_VOICES if r in k.SAVED_VOICES}
                    vm_old = json.load(open(vm_path, "r", encoding="utf-8"))
                    if isinstance(vm_old, dict):
                        vm_clean = {cid_k: vf for cid_k, vf in vm_old.items() if vf not in removed_files}
                        if len(vm_clean) != len(vm_old):
                            with open(vm_path, "w", encoding="utf-8") as vmf:
                                json.dump(vm_clean, vmf, indent=2, ensure_ascii=False)
                except Exception:
                    pass

        cues = orig_stage2c(cues, work_dir=work_dir)
        # Clear false Stage 2c split-speaker alerts when acoustic gender + dominant diar_spk or unified_split_alias agree
        cid_diar_dom = {}
        _dc_tmp = {}
        for c in cues:
            if c.get("character_id") and c.get("avsd_diar_spk") and not c.get("split_speakers_needed"):
                _dc_tmp.setdefault(c["character_id"], {})[c["avsd_diar_spk"]] = _dc_tmp.get(c["character_id"], {}).get(c["avsd_diar_spk"], 0) + 1
        for cid_k, dcnts in _dc_tmp.items():
            cid_diar_dom[cid_k] = max(dcnts.items(), key=lambda kv: kv[1])[0]
        for c in cues:
            if c.get("split_speakers_needed"):
                rsn_s = str(c.get("uncertainty_reason", "")).lower()
                strong_lrasd_override = bool(c.get("lrasd_confirmed") and float(c.get("avsd_lrasd_score", 0.0) or 0.0) >= 1.80)
                same_dom_diar = bool(c.get("avsd_diar_spk") and c.get("avsd_diar_spk") == cid_diar_dom.get(c.get("character_id")))
                if ("opposite acoustic gender" not in rsn_s and (c.get("unified_split_alias") or same_dom_diar)) or strong_lrasd_override:
                    c["split_speakers_needed"] = False
                    c["uncertain"] = False
                    c["uncertainty_reason"] = ""
        _enforce_age_and_role_safe_voices(cues, work_dir=work_dir)

        if cast_bible_path:
            # Persist named characters with >=2 turns into the shared Cast Bible
            counts = {}
            for c in cues:
                nm = _norm_specific_name(c.get("character_name", ""))
                if not _is_generic_char_name(nm) and c.get("voice_file"):
                    counts.setdefault(nm, [0, c["voice_file"], c.get("locked_gender", "FEMALE")])[0] += 1
            updated_b = 0
            for nm, (cnt, vf, g) in counts.items():
                if cnt >= 2 and nm not in bible_data:
                    bible_data[nm] = {"voice_file": vf, "gender": g}
                    updated_b += 1
            if updated_b:
                os.makedirs(os.path.dirname(os.path.abspath(cast_bible_path)), exist_ok=True)
                with open(cast_bible_path, "w", encoding="utf-8") as bf:
                    json.dump(bible_data, bf, indent=2, ensure_ascii=False)

        _merge_split_speaker_clauses(cues)
        return cues

    k.stage2c_one_voice_per_character = _v20_stage2c

    orig_stage3 = k.stage3_translate_parallel

    @functools.wraps(orig_stage3)
    def _v20_stage3(cues, work_dir, total_dur, speech_style="day2day"):
        try:
            cues = orig_stage3(cues, work_dir, total_dur=total_dur, speech_style=speech_style)
        except RuntimeError as rt_err:
            if "ZERO-FALLBACK TRANSLATION GATE BLOCKED" not in str(rt_err):
                raise
            # Recover any dropped cue(s) cleanly from previous translated checkpoints or Gemini 2.5 rescue
            print("  [v20.5 Stage 3 Rescue] Recovering blocked cue(s) with gemini-2.5-flash...", flush=True)
            prev_by_zh = {}
            if work_dir and os.path.isdir(work_dir):
                for fp in sorted(Path(work_dir).glob("pro_v16_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                    try:
                        dat = json.load(open(fp, "r", encoding="utf-8"))
                        rows = dat if isinstance(dat, list) else (dat.get("cues") or [])
                        for r in rows:
                            zk = k.clean_zh_key(str(r.get("chinese", "")))
                            km = str(r.get("khmer_spoken", "")).strip()
                            if zk and km and zk not in prev_by_zh and k._is_valid_khmer_for_zh(r.get("chinese", ""), km):
                                prev_by_zh[zk] = km
                    except Exception:
                        pass
            ckpt_files = sorted(Path(work_dir).glob("pro_v16_tr_ckpt_*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if work_dir else []
            ckpt_path = str(ckpt_files[0]) if ckpt_files else ""
            ckpt_data = {}
            if ckpt_path:
                try:
                    raw_ck = json.load(open(ckpt_path, "r", encoding="utf-8"))
                    if isinstance(raw_ck, dict):
                        ckpt_data = raw_ck
                except Exception:
                    ckpt_data = {}
            zh_by_id = {int(c["id"]): c.get("chinese", "") for c in cues}
            ckpt_ids = {
                int(k_id) for k_id, v in ckpt_data.items()
                if isinstance(v, dict) and str(k_id).isdigit() and k._is_valid_khmer_for_zh(zh_by_id.get(int(k_id), ""), v.get("khmer_spoken", ""))
            }
            for c in cues:
                cid = int(c["id"])
                if cid in ckpt_ids:
                    continue
                zk = k.clean_zh_key(c.get("chinese", ""))
                km_res = prev_by_zh.get(zk, "")
                if not km_res:
                    r_prompt = (
                        f"Translate this Chinese drama line into natural everyday spoken Khmer script (\\u1780-\\u17FF ONLY, NEVER bare 'ចាស'/'បាទ').\n"
                        f"Speaker: {c.get('character_name', '')} ({c.get('locked_gender', 'FEMALE')}) | Chinese: {c.get('chinese', '')}\n"
                        f"Return ONLY JSON: {{\"id\": {cid}, \"khmer_spoken\": \"...\"}}"
                    )
                    try:
                        ans = k.call_gemini_json(r_prompt, temperature=0.25, max_retries=4, timeout=20, thinking_budget=0, models_override=["gemini-2.5-flash", "gemini-3.5-flash-lite"])
                        if isinstance(ans, dict):
                            km_res = _v20_colloquialize_khmer_spoken(str(ans.get("khmer_spoken", "")), "day2day", str(c.get("locked_gender", "FEMALE")).upper())
                    except Exception:
                        pass
                if km_res and k._is_valid_khmer_for_zh(c.get("chinese", ""), km_res):
                    ckpt_data[str(cid)] = {"id": cid, "khmer_spoken": km_res, "khmer_sub": km_res}
            if ckpt_path and ckpt_data:
                with open(ckpt_path, "w", encoding="utf-8") as cf:
                    json.dump(ckpt_data, cf, indent=2, ensure_ascii=False)
            cues = orig_stage3(cues, work_dir, total_dur=total_dur, speech_style=speech_style)

        d2d = rewrite_cues_day2day_khmer(cues, work_dir=work_dir)
        if d2d:
            applied = 0
            for c in cues:
                cid = int(c.get("id", -1))
                if cid in d2d and d2d[cid] != c.get("khmer_spoken", ""):
                    c["khmer_spoken"] = d2d[cid]
                    c["khmer_sub"] = d2d[cid]
                    applied += 1
            if applied:
                print(f"  [v20.4 Day2Day] Naturalized {applied}/{len(cues)} cues into everyday spoken Cambodian.", flush=True)
        return cues

    k.stage3_translate_parallel = _v20_stage3

    # Tighten Pass-0 Khmer char budget (khmer_dub_pro_cli.max_khmer_chars actually drives Stage 3!)
    orig_max_chars = k.max_khmer_chars

    @functools.wraps(orig_max_chars)
    def _v20_max_khmer_chars(seconds: float, role: str = "") -> int:
        base_s, sec_per_syl = k._VOICE_RATE_TABLE.get(role, (0.24, 0.078))
        eff_sec = max(0.14, float(seconds) * budget_scale - base_s)
        max_syl = eff_sec / max(0.055, sec_per_syl)
        return max(3, int(round(max_syl * 1.12)))

    k.max_khmer_chars = _v20_max_khmer_chars

    orig_turbo_init = voxcpm2_turbo.VoxCPM2TurboEngine.__init__
    orig_turbo_gen = voxcpm2_turbo.VoxCPM2TurboEngine.generate_batch_mixed

    @functools.wraps(orig_turbo_init)
    def _v20_turbo_init(self, *args, **kwargs):
        if kwargs.get("max_cache_len", 640) < max_cache_len:
            kwargs["max_cache_len"] = max_cache_len
        if tts_steps > 0:
            kwargs["inference_timesteps"] = tts_steps
        return orig_turbo_init(self, *args, **kwargs)

    @functools.wraps(orig_turbo_gen)
    def _v20_turbo_gen(self, *args, **kwargs):
        if tts_steps > 0 and "inference_timesteps" in kwargs:
            kwargs["inference_timesteps"] = tts_steps
        return orig_turbo_gen(self, *args, **kwargs)

    voxcpm2_turbo.VoxCPM2TurboEngine.__init__ = _v20_turbo_init
    voxcpm2_turbo.VoxCPM2TurboEngine.generate_batch_mixed = _v20_turbo_gen

    orig_render_chunked = k._render_stage5_chunked

    @functools.wraps(orig_render_chunked)
    def _v20_render_stage5_chunked(*args, **kwargs):
        eff_workers = min(nvenc_workers, 2) if _ACTIVE_STAGE5_ASSETS.get("active") else nvenc_workers
        kwargs["max_workers"] = min(int(kwargs.get("max_workers", eff_workers)), eff_workers)
        kwargs.setdefault("chunk_target_sec", chunk_sec)
        return orig_render_chunked(*args, **kwargs)

    k._render_stage5_chunked = _v20_render_stage5_chunked

    orig_stage4 = k.stage4_voxcpm2_rewrite_and_safe_master

    @functools.wraps(orig_stage4)
    def _v20_stage4(cues, bgm_wav, work_dir, total_dur, speech_style="natural"):
        if work_dir:
            try:
                from precision_turn_builder import load_confirmations_lockfile
                turn_ov = (load_confirmations_lockfile(work_dir).get("turn_overrides") or {})
                applied_km = 0
                for c in cues:
                    ov = turn_ov.get(c.get("turn_id", "")) or turn_ov.get(str(c.get("id", "")))
                    if isinstance(ov, dict) and str(ov.get("khmer_spoken", "")).strip():
                        new_km = str(ov["khmer_spoken"]).strip()
                        if new_km != str(c.get("khmer_spoken", "")).strip():
                            c["khmer_spoken"] = new_km
                            c["khmer_sub"] = new_km
                            applied_km += 1
                if applied_km:
                    print(f"  [Cue Studio Lock] Applied {applied_km} user-edited Khmer text override(s) from cast_confirmations.json.", flush=True)
            except Exception:
                pass
        return orig_stage4(cues, bgm_wav, work_dir, total_dur, speech_style=speech_style)

    k.stage4_voxcpm2_rewrite_and_safe_master = _v20_stage4

    orig_stage5 = k.stage5_render_compact_blur_video

    @functools.wraps(orig_stage5)
    def _v20_stage5(clip_mp4, master_wav, cues, blur_boxes, out_mp4, work_dir, vid_w=1080, vid_h=1920, burn_khmer_subs=False):
        global _ACTIVE_STAGE5_ASSETS
        assets = _prepare_stage5_branding_assets(
            work_dir=work_dir,
            vid_w=vid_w,
            vid_h=vid_h,
            logo_path=logo_path,
            logo_scale=logo_scale,
            channel_name=channel_name,
            watermark_text=watermark_text,
            watermark_alpha=watermark_alpha,
            watermark_style=watermark_style,
            copyright_text=copyright_text,
            rotate_deg=rotate_deg,
            brand=brand,
        )
        # Invalidate cached Stage 5 chunks if branding/rotation signature changed
        if assets.get("active"):
            sig_obj = {
                "brand": brand,
                "logo": os.path.abspath(logo_path) if logo_path else "",
                "logo_scale": logo_scale,
                "channel_name": channel_name,
                "watermark_text": watermark_text,
                "watermark_alpha": watermark_alpha,
                "watermark_style": watermark_style,
                "copyright_text": copyright_text,
                "rotate_deg": rotate_deg,
            }
            sig_h = hashlib.md5(json.dumps(sig_obj, sort_keys=True).encode("utf-8")).hexdigest()
            sig_path = os.path.join(work_dir, "v20_stage5_brand_sig.txt")
            prev_h = open(sig_path, "r", encoding="utf-8").read().strip() if os.path.exists(sig_path) else ""
            if prev_h != sig_h:
                shutil.rmtree(os.path.join(work_dir, "stage5_chunks"), ignore_errors=True)
                with open(sig_path, "w", encoding="utf-8") as sf_sig:
                    sf_sig.write(sig_h)

        render_out_mp4 = out_mp4
        if os.path.exists(out_mp4):
            try:
                with open(out_mp4, "r+b"):
                    pass
            except PermissionError:
                p_out = Path(out_mp4)
                for suf_idx in range(1, 20):
                    cand = p_out.with_name(f"{p_out.stem}_v20{'' if suf_idx == 1 else '_' + str(suf_idx)}{p_out.suffix}")
                    if not cand.exists():
                        render_out_mp4 = str(cand)
                        break
                    try:
                        with open(cand, "r+b"):
                            render_out_mp4 = str(cand)
                            break
                    except PermissionError:
                        continue
                print(
                    f"  [v20 Stage 5] Output {os.path.basename(out_mp4)} is locked by another process; rendering safely to {os.path.basename(render_out_mp4)}.",
                    flush=True,
                )

        _ACTIVE_STAGE5_ASSETS = assets
        try:
            res = orig_stage5(
                clip_mp4, master_wav, cues, blur_boxes, render_out_mp4,
                work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=burn_khmer_subs,
            )
            if render_out_mp4 != out_mp4 and os.path.exists(render_out_mp4):
                try:
                    os.replace(render_out_mp4, out_mp4)
                    res = out_mp4
                except PermissionError:
                    res = render_out_mp4
        finally:
            _ACTIVE_STAGE5_ASSETS = {}

        if assets.get("active"):
            print(
                f"  [v20 Single-Pass Stage 5] Rendered blur + branding (style={watermark_style}, alpha={watermark_alpha}, rotate={rotate_deg}°) in 1 encode.",
                flush=True,
            )
        if cleanup_temp:
            _cleanup_work_intermediates(work_dir, cues)
        return res

    k.stage5_render_compact_blur_video = _v20_stage5
    _install_v20_subprocess_hooks(keep_reverb=keep_reverb)

    # Hook AVSD fresh fusion + multi-face lip-margin confirmation
    try:
        import avsd_movie_diarizer as _avsd_mod
        _orig_lrasd_conf = _avsd_mod._apply_gender_safe_lrasd_confirmation

        @functools.wraps(_orig_lrasd_conf)
        def _v20_lrasd_conf(turns):
            _orig_lrasd_conf(turns)
            for t in turns:
                if t.get("lrasd_confirmed"):
                    continue
                ac_g = _avsd_mod._turn_acoustic_gender(t)
                vis = [
                    vt for vt in (t.get("visible_tracks") or [])
                    if (ac_g == "U" or vt.get("vis_gender") == ac_g) and int(vt.get("n_frames", 0)) >= 5
                ]
                if len(vis) >= 2:
                    best = vis[0]
                    sec_sc = float(vis[1].get("av_score", -5.0))
                    bsc = float(best.get("av_score", -5.0))
                    if bsc >= 0.22 and sec_sc <= -0.45 and (bsc - sec_sc) >= 0.67 and float(best.get("max_det", 0.0)) >= 0.75:
                        t["lrasd_face_id"] = best["face_id"]
                        t["lrasd_score"] = round(bsc, 3)
                        t["lrasd_margin"] = round(bsc - sec_sc, 3)
                        t["lrasd_confirmed"] = True

        _avsd_mod._apply_gender_safe_lrasd_confirmation = _v20_lrasd_conf
        _orig_fusion = _avsd_mod.run_cross_modal_fusion_stage

        @functools.wraps(_orig_fusion)
        def _v20_fusion(vocals_16k_wav, turns, face_clusters, work_dir):
            _audio, _ = sf.read(vocals_16k_wav, dtype="float32")
            if _audio.ndim > 1:
                _audio = _audio.mean(axis=1)
            _valid_idxs = set()
            for _i, _t in enumerate(turns):
                _ch = _audio[max(0, int(float(_t["start"]) * 16000)) : min(len(_audio), int(float(_t["end"]) * 16000))]
                _pk = float(np.max(np.abs(_ch))) if len(_ch) else 0.0
                if len(_ch) >= 1600 and _pk >= 0.006:
                    _valid_idxs.add(_i)

            _orig_np_load = np.load

            def _filtered_np_load(file, *a, **kw):
                res = _orig_np_load(file, *a, **kw)
                if isinstance(file, (str, os.PathLike)) and "stage2_campp_embs_" in os.path.basename(str(file)):
                    try:
                        idxs = res["idxs"].tolist()
                        embs = res["embs"]
                        keep = [j for j, idx_v in enumerate(idxs) if int(idx_v) in _valid_idxs]
                        if len(keep) < len(idxs):
                            return {
                                "idxs": np.array([idxs[j] for j in keep], dtype=res["idxs"].dtype),
                                "embs": embs[keep],
                            }
                    except Exception:
                        pass
                return res

            np.load = _filtered_np_load
            try:
                return _orig_fusion(vocals_16k_wav, turns, face_clusters, work_dir)
            finally:
                np.load = _orig_np_load

        _avsd_mod.run_cross_modal_fusion_stage = _v20_fusion
    except Exception:
        pass

    # Guard against Stage 2c validation crash when one FunASR sentence splits same-gender without LR-ASD
    _orig_validate = k.validate_voice_consistency

    @functools.wraps(_orig_validate)
    def _v20_validate_voice_consistency(cues):
        try:
            return _orig_validate(cues)
        except ValueError as ve:
            if "Same funasr_sent_idx has multiple voices" not in str(ve):
                raise
            by_sent = {}
            for c in cues:
                si = int(c.get("funasr_sent_idx", -1))
                if si >= 0:
                    by_sent.setdefault(si, []).append(c)
            fixed = 0
            for si, scues in by_sent.items():
                vfs = {c.get("voice_file", "") for c in scues}
                if len(vfs) <= 1:
                    continue
                genders = {c.get("locked_gender", "") for c in scues if c.get("locked_gender")}
                conf_faces = {c.get("lrasd_face_id") for c in scues if c.get("lrasd_confirmed") and c.get("lrasd_face_id")}
                has_user = any(c.get("confirmed_by_user") for c in scues)
                if not (len(genders) > 1 or len(conf_faces) >= 2 or (len(conf_faces) >= 1 and len(scues) >= 2) or has_user):
                    anchor = scues[0]
                    for c in scues[1:]:
                        for key in ("character_id", "character_name", "actor_role", "voice_file", "voice_ref_hash"):
                            if key in anchor:
                                c[key] = anchor[key]
                        fixed += 1
            print(f"  [v20 Stage 2c Guard] Unified {fixed} split-sentence cue(s) to anchor character.", flush=True)
            return _orig_validate(cues)

    k.validate_voice_consistency = _v20_validate_voice_consistency


def _probe_duration(movie_path: str) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", movie_path],
        text=True,
    ).strip()
    return float(out)


def _strip_arg_flag(args_list: list, flag: str) -> list:
    out = []
    skip_next = False
    for a in args_list:
        if skip_next:
            skip_next = False
            continue
        if a == flag:
            skip_next = True
            continue
        if a.startswith(flag + "="):
            continue
        out.append(a)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--budget-scale", type=float, default=0.84)
    parser.add_argument("--borrow-sec", type=float, default=0.22)
    parser.add_argument("--lead-sec", type=float, default=0.14)
    parser.add_argument("--nvenc-workers", type=int, default=4)
    parser.add_argument("--chunk-sec", type=float, default=180.0)
    parser.add_argument("--max-cache-len", type=int, default=1024)
    parser.add_argument("--tts-steps", type=int, default=10)
    parser.add_argument("--cast-bible", type=str, default="")
    parser.add_argument("--keep-reverb", action="store_true")
    parser.add_argument("--cleanup-temp", action="store_true")
    parser.add_argument("--split-parts", type=float, default=0.0, help="Split full movie into N-second parts (e.g. 1800) in one run")
    parser.add_argument("--logo", type=str, default="")
    parser.add_argument("--logo-scale", type=float, default=0.17)
    parser.add_argument("--channel-name", type=str, default="")
    parser.add_argument("--watermark-text", type=str, default="")
    parser.add_argument("--watermark-alpha", type=int, default=14)
    parser.add_argument("--watermark-style", type=str, default="minimal", choices=["diag", "float", "minimal"])
    parser.add_argument("--copyright-text", type=str, default="")
    parser.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    parser.add_argument("--brand", type=str, default="none", choices=["none", "promelody"])
    v20_args, remaining = parser.parse_known_args()

    bible_path = v20_args.cast_bible
    if not bible_path and v20_args.split_parts > 0:
        mp = argparse.ArgumentParser(add_help=False)
        mp.add_argument("--movie", type=str, default="")
        m_ns, _ = mp.parse_known_args(remaining)
        if m_ns.movie:
            bible_path = os.path.join(ROOT_DIR, f"cast_bible_{Path(m_ns.movie).stem}.json")

    _apply_v20_overrides(
        budget_scale=v20_args.budget_scale,
        borrow_sec=v20_args.borrow_sec,
        lead_sec=v20_args.lead_sec,
        nvenc_workers=v20_args.nvenc_workers,
        chunk_sec=v20_args.chunk_sec,
        max_cache_len=v20_args.max_cache_len,
        tts_steps=v20_args.tts_steps,
        keep_reverb=v20_args.keep_reverb,
        cleanup_temp=v20_args.cleanup_temp,
        cast_bible_path=bible_path,
        logo_path=v20_args.logo,
        logo_scale=v20_args.logo_scale,
        channel_name=v20_args.channel_name,
        watermark_text=v20_args.watermark_text,
        watermark_alpha=v20_args.watermark_alpha,
        watermark_style=v20_args.watermark_style,
        copyright_text=v20_args.copyright_text,
        rotate_deg=v20_args.rotate,
        brand=v20_args.brand,
    )

    print(
        f"[v20.3 Upgrade] budget_scale={v20_args.budget_scale} | borrow={k.MAX_SILENCE_BORROW}s (max=1.15s) | "
        f"lead={k.LEAD_MAX}s | tts_steps={v20_args.tts_steps} | max_cache_len={v20_args.max_cache_len} | "
        f"nvenc_workers={v20_args.nvenc_workers} | rotate={v20_args.rotate}° | cleanup={v20_args.cleanup_temp}",
        flush=True,
    )

    if v20_args.split_parts > 0:
        mp = argparse.ArgumentParser(add_help=False)
        mp.add_argument("--movie", type=str, default="")
        m_ns, _ = mp.parse_known_args(remaining)
        if not m_ns.movie or not os.path.exists(m_ns.movie):
            raise FileNotFoundError(f"--split-parts requires a valid --movie path: {m_ns.movie}")
        total_dur = _probe_duration(m_ns.movie)
        part_sec = float(v20_args.split_parts)
        starts = []
        cur = 0.0
        while cur < total_dur - 1.0:
            starts.append(cur)
            cur += part_sec
        base_rem = _strip_arg_flag(_strip_arg_flag(remaining, "--start"), "--duration")
        print(f"[v20.3 Split-Parts] Movie={total_dur:.1f}s -> {len(starts)} part(s) of {part_sec:.0f}s", flush=True)
        for idx_p, st in enumerate(starts, 1):
            print(f"\n=== [v20.3 Part {idx_p}/{len(starts)}] start={st:.0f}s duration={part_sec:.0f}s ===", flush=True)
            sys.argv = [sys.argv[0]] + base_rem + ["--start", str(int(st)), "--duration", str(int(part_sec))]
            k.main()
            try:
                import gc, torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return

    sys.argv = [sys.argv[0]] + remaining
    k.main()


def sanitize_reference_wav_v20(src_wav_path: str, out_wav_path: str, target_rms_db: float = -20.0) -> str:
    """v20.9 General reference voice sanitizer:
    - 80Hz high-pass rumble removal + DC offset removal
    - Trims dead silence, applies 15ms cosine fade-in/out (fixes 0ms abrupt start/end clicks)
    - Adds clean 120ms digital-zero padding at start & end so VoxCPM2 never clips/hallucinates breath clicks
    - Normalizes RMS to -20.0 dBFS with -2.0 dBFS peak ceiling for uniform voice loudness across all packs.
    """
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(src_wav_path), always_2d=True)
    mono = data.mean(axis=1).astype(np.float64)
    if len(mono) < 64:
        os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)
        sf.write(str(out_wav_path), mono.astype(np.float32), sr)
        return str(out_wav_path)

    # 1. Remove DC offset + simple 1st-order 80Hz high-pass filter
    mono = mono - float(np.mean(mono))
    rc = 1.0 / (2.0 * np.pi * 80.0)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    hp = np.empty_like(mono)
    hp[0] = mono[0]
    for idx in range(1, len(mono)):
        hp[idx] = alpha * (hp[idx - 1] + mono[idx] - mono[idx - 1])
    mono = hp

    # 2. Trim dead silence beyond 20ms margin around active speech
    hop = max(1, int(sr * 0.01))
    n_f = len(mono) // hop
    if n_f > 4:
        frm = np.array([np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2)) for i in range(n_f)])
        act = np.where(frm > 0.008)[0]
        if len(act) > 0:
            s_idx = max(0, (int(act[0]) - 2) * hop)
            e_idx = min(len(mono), (int(act[-1]) + 4) * hop)
            mono = mono[s_idx:e_idx]

    # 3. 15ms cosine anti-click fade-in and fade-out
    fade_n = min(int(sr * 0.015), max(1, len(mono) // 8))
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n)))
        mono[:fade_n] *= ramp
        mono[-fade_n:] *= ramp[::-1]

    # 4. Loudness normalize to target_rms_db (-20 dBFS) with -2.0 dBFS peak ceiling
    rms = float(np.sqrt(np.mean(mono ** 2))) + 1e-9
    target_rms = 10.0 ** (target_rms_db / 20.0)
    gain = target_rms / rms
    peak_after = float(np.max(np.abs(mono))) * gain
    peak_cap = 10.0 ** (-2.0 / 20.0)
    if peak_after > peak_cap:
        gain *= peak_cap / peak_after
    mono = np.clip(mono * gain, -0.98, 0.98)

    # 5. Add 120ms clean zero padding at start & end
    pad = np.zeros(int(sr * 0.12), dtype=np.float64)
    clean = np.concatenate([pad, mono, pad]).astype(np.float32)

    os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)
    sf.write(str(out_wav_path), clean, sr, subtype="PCM_16")
    return str(out_wav_path)


def trim_tts_hallucination_tails_v20(cues: list) -> int:
    """v20.9 VoxCPM2 short-cue hallucination/babble-tail cleaner:
    Detects short Khmer cues (<=14 Khmer chars) whose synthesized WAV is abnormally slow (<6.2 ch/s, dur>0.90s)
    and trims any post-gap secondary hallucination burst (silence gap >= 140ms after first speech island)
    with a clean 25ms cosine fade-out.
    """
    import numpy as np
    import soundfile as sf

    trimmed_n = 0
    for c in cues:
        wp = str(c.get("tts_wav", "") or "")
        if not wp or not os.path.isfile(wp):
            continue
        km = str(c.get("khmer_spoken", "") or "")
        kh_ch = len(re.findall(r"[\u1780-\u17ff]", km))
        if kh_ch == 0 or kh_ch > 14:
            continue
        try:
            data, sr = sf.read(wp, always_2d=True)
        except Exception:
            continue
        mono = data.mean(axis=1).astype(np.float64)
        dur = len(mono) / float(sr)
        if dur <= 0.90 or (kh_ch / max(0.2, dur)) >= 6.2:
            continue

        hop = max(1, int(sr * 0.01))
        n_f = len(mono) // hop
        if n_f < 25:
            continue
        frm = np.array([np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2)) for i in range(n_f)])
        thresh = max(0.012, float(np.max(frm)) * 0.08)
        active = frm > thresh

        # Find contiguous speech islands
        islands = []
        in_isl = False
        s0 = 0
        for fi, val in enumerate(active):
            if val and not in_isl:
                in_isl = True
                s0 = fi
            elif not val and in_isl:
                in_isl = False
                islands.append((s0, fi))
        if in_isl:
            islands.append((s0, n_f))

        # Keep first main island (plus any micro-gap < 140ms), cut trailing hallucination burst after >=140ms gap!
        if len(islands) >= 2:
            cut_frame = islands[0][1]
            for j in range(1, len(islands)):
                gap_frames = islands[j][0] - islands[j - 1][1]
                # Require at least ~0.25s of real speech before cutting trailing babble
                if gap_frames >= 14 and (cut_frame - islands[0][0]) >= 22:
                    break
                cut_frame = islands[j][1]
            keep_end = min(len(mono), (cut_frame + 6) * hop)
            if keep_end < int(len(mono) * 0.85) and keep_end > int(sr * 0.28):
                out_arr = data[:keep_end].copy()
                fade_n = min(int(sr * 0.025), len(out_arr) // 4)
                if fade_n > 1:
                    ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n)))[:, None]
                    out_arr[-fade_n:] *= ramp
                sf.write(wp, out_arr, sr)
                trimmed_n += 1
    if trimmed_n:
        print(f"  [v20.9 TTS Tail-Cleaner] Trimmed hallucination/babble tail on {trimmed_n} short cue(s).", flush=True)
    return trimmed_n


if __name__ == "__main__":
    main()
