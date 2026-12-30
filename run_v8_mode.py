# -*- coding: utf-8 -*-
"""
Standalone v8.0-style + 270-degree Rotation Launcher (does NOT modify v18.5-LOCKED).

Reproduces the v8.0 configuration:
  - 5 classic voices from references/four_voices_manifest.json
    (CEO_MALE, USER_DRAMA_MALE, USER_NOBLE_MALE, HEROINE_FEMALE, LIVELY_FEMALE)
  - --no-avsd (preserve_turns=False + 6x6 video sheets in Stage 2b)
  - Cinema Gold Khmer subtitles burned on (burn_khmer_subs=True)
  - Configurable video rotation (default: 270 deg / transpose=2)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import khmer_dub_pro_cli as k


def _apply_classic_5_voices():
    classic_manifest = os.path.join(ROOT_DIR, "references", "four_voices_manifest.json")
    with open(classic_manifest, "r", encoding="utf-8") as mf:
        classic_list = json.load(mf)

    classic_voices = {}
    classic_hashes = {}
    for item in classic_list:
        p = item.get("path", "")
        ah = k._sha256_audio_file(p)
        if ah and ah not in classic_hashes:
            ent = dict(item)
            ent["audio_sha256"] = ah
            classic_voices[item["role"]] = ent
            classic_hashes[ah] = item["role"]

    k.SAVED_VOICES = classic_voices
    k.MALE_ROLES = {r for r, v in classic_voices.items() if v["gender"] == "MALE"}
    k.FEMALE_ROLES = {r for r, v in classic_voices.items() if v["gender"] == "FEMALE"}
    k.ALL_PROMPTS_BY_FILE = {v["file"]: v for v in classic_voices.values()}
    k.CAST_POOL = {
        "FEMALE": [r for r in ("HEROINE_FEMALE", "LIVELY_FEMALE") if r in classic_voices],
        "MALE": [r for r in ("CEO_MALE", "USER_DRAMA_MALE", "USER_NOBLE_MALE") if r in classic_voices],
    }


def _patch_rotation(rotate_mode: str):
    if rotate_mode == "auto":
        return
    orig_detect = k.detect_video_orientation

    def _forced_orient(video_path: str):
        base = orig_detect(video_path)
        rw, rh = base["raw_w"], base["raw_h"]
        if rotate_mode == "270":
            base.update({
                "ffmpeg_vf": "transpose=2",
                "need_transpose_ccw": True,
                "out_w": rh,
                "out_h": rw,
                "reason": "forced_rotate_270",
            })
        elif rotate_mode == "90":
            base.update({
                "ffmpeg_vf": "transpose=1",
                "need_transpose_ccw": False,
                "out_w": rh,
                "out_h": rw,
                "reason": "forced_rotate_90",
            })
        elif rotate_mode == "180":
            base.update({
                "ffmpeg_vf": "transpose=2,transpose=2",
                "need_transpose_ccw": False,
                "out_w": rw,
                "out_h": rh,
                "reason": "forced_rotate_180",
            })
        elif rotate_mode == "0":
            base.update({
                "ffmpeg_vf": "",
                "need_transpose_ccw": False,
                "out_w": rw,
                "out_h": rh,
                "reason": "forced_rotate_0",
            })
        return base

    k.detect_video_orientation = _forced_orient


def _patch_v8_validation():
    """Allow Stage 2b script-reasoned same-sentence speaker turns when AVSD/LR-ASD is disabled."""
    def _v8_validate(cues):
        voices_by_char = {}
        for c in cues:
            voices_by_char.setdefault(c.get("character_id", ""), set()).add(c.get("voice_file", ""))
        bad_chars = {cid: sorted(vfs) for cid, vfs in voices_by_char.items() if len(vfs) > 1}
        if bad_chars:
            raise ValueError(f"[Stage 2c VALIDATION FAILED] character_id mapped to multiple voices: {bad_chars}")
        print(f"  [Stage 2c v8-MODE VALIDATION PASSED] 0 multi-voice characters across {len(cues)} cues.", flush=True)

    k.validate_voice_consistency = _v8_validate


def _patch_v8_rewrite_resilience():
    """Throttle and guard Gemini overflow shortening so long 2h+ movies never stall on HTTP 429."""
    orig_rw = k.rewrite_overflow_lines_gemini

    def _safe_rw(cues, overflows, strictness=0.90, speech_style="genz"):
        # Only rewrite lines that genuinely exceed RubberBand's 1.34x safe speed cap on long movies
        if len(overflows) > 200:
            hard_ov = [ov for ov in overflows if float(ov.get("needed_speed", ov.get("ratio", 1.5))) > 1.34]
            if hard_ov:
                print(f"  [v8-MODE Rewrite Guard] Filtered {len(overflows)} overflows -> {len(hard_ov)} lines >1.34x (RubberBand handles <=1.34x).", flush=True)
                overflows = hard_ov
        if len(overflows) <= 80:
            try:
                return orig_rw(cues, overflows, strictness=strictness, speech_style=speech_style)
            except Exception as e:
                print(f"  [v8-MODE Rewrite Guard] Skipped shorten batch ({len(overflows)} cues) due to API limit: {e}", flush=True)
                return []
        changed_all = []
        for i in range(0, len(overflows), 80):
            sub = overflows[i : i + 80]
            try:
                changed_all.extend(orig_rw(cues, sub, strictness=strictness, speech_style=speech_style))
            except Exception as e:
                print(f"  [v8-MODE Rewrite Guard] API quota exhausted at sub-batch {i//80 + 1}; letting RubberBand handle remaining overflows: {e}", flush=True)
                break
            time.sleep(1.0)
        return changed_all

    k.rewrite_overflow_lines_gemini = _safe_rw


def _patch_gemini_models():
    """Route Gemini calls to the 5 live-verified 200-OK Flash models."""
    _healthy_models = [
        "gemini-3.5-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
    ]
    orig_call = k.call_gemini_json

    def _fast_call(prompt, images_b64=None, temperature=0.25, max_retries=14, timeout=45, key_offset=0, thinking_budget=0, models_override=None):
        if images_b64 is None:
            models_override = list(_healthy_models)
        # Keep generous retries for Stage 3 translation; fast-fail only during Stage 4 shorten passes
        is_shorten = "TOO LONG" in prompt or "LINES TO SHORTEN" in prompt
        return orig_call(
            prompt,
            images_b64=images_b64,
            temperature=temperature,
            max_retries=3 if is_shorten else min(int(max_retries), 10),
            timeout=15 if is_shorten else min(int(timeout), 30),
            key_offset=key_offset,
            thinking_budget=thinking_budget,
            models_override=models_override,
        )

    k.call_gemini_json = _fast_call


def _patch_v8_acoustic_gender_guard():
    """Post-Stage-2c guard: never let a strong neural male/female voice (p>=0.80) speak with the opposite gender's voice."""
    orig_2c = k.stage2c_one_voice_per_character

    def _guarded_2c(cues, work_dir=""):
        out = orig_2c(cues, work_dir=work_dir)
        orig_cid = [c.get("character_id", "") for c in out]
        flipped = [None] * len(out)

        male_role = "USER_DRAMA_MALE" if "USER_DRAMA_MALE" in k.SAVED_VOICES else k.CAST_POOL["MALE"][-1]
        fem_role = "LIVELY_FEMALE" if "LIVELY_FEMALE" in k.SAVED_VOICES else k.CAST_POOL["FEMALE"][-1]

        def _assign_guard(c, tg):
            role = male_role if tg == "MALE" else fem_role
            c["locked_gender"] = tg
            c["actor_role"] = role
            c["voice_id"] = role
            c["voice_file"] = k.SAVED_VOICES[role]["file"]
            c["character_id"] = f"CHAR_{tg}_ACOUSTIC"
            c["character_name"] = f"{tg.title()} Speaker"

        for idx, c in enumerate(out):
            pm = float(c.get("p_male", 0.0) or 0.0)
            pf = float(c.get("p_female", 0.0) or 0.0)
            lg = str(c.get("locked_gender", "")).upper()
            if pm >= 0.80 and lg == "FEMALE":
                _assign_guard(c, "MALE")
                flipped[idx] = "MALE"
            elif pf >= 0.80 and lg == "MALE":
                _assign_guard(c, "FEMALE")
                flipped[idx] = "FEMALE"

        # Smooth short uncertain cues sandwiched inside a flipped burst of the same character
        n_smooth = 0
        for idx, c in enumerate(out):
            if flipped[idx] is not None:
                continue
            pm = float(c.get("p_male", 0.5) or 0.5)
            if 0.18 < pm < 0.82 and idx > 0:
                prev_c = out[idx - 1]
                if (c["start"] - prev_c["end"]) <= 2.5 and orig_cid[idx] == orig_cid[idx - 1] and flipped[idx - 1] is not None:
                    nxt_ok = (idx + 1 >= len(out)) or (out[idx + 1]["start"] - c["end"] > 3.0) or (
                        str(out[idx + 1].get("locked_gender", "")).upper() == flipped[idx - 1]
                    )
                    if nxt_ok:
                        _assign_guard(c, flipped[idx - 1])
                        flipped[idx] = flipped[idx - 1]
                        n_smooth += 1

        m_fix = sum(1 for x in flipped if x == "MALE")
        f_fix = sum(1 for x in flipped if x == "FEMALE")
        if m_fix or f_fix:
            print(f"  [Acoustic Gender Guard] Fixed {m_fix} male-in-female & {f_fix} female-in-male cues (burst-smoothed={n_smooth}).", flush=True)
        return out

    k.stage2c_one_voice_per_character = _guarded_2c


BRAND_ASSETS_DIR = os.path.join(ROOT_DIR, "branding_assets")

# Extensible brand registry — each channel has its own distinct font size, color, bar style, and animation
BRAND_CONFIGS = {
    "promelody": {
        "display_name": "Pro Melody",
        "layout": "promelody_halo",
        "halo_png": os.path.join(BRAND_ASSETS_DIR, "promelody", "promelody_halo_296.png"),
        "badge_png": os.path.join(BRAND_ASSETS_DIR, "promelody", "promelody_badge_static_264x348.png"),
        "watermark_png": os.path.join(BRAND_ASSETS_DIR, "promelody", "promelody_watermark_diag.png"),
        "bar_color": "0x0A0A0C@0.92",
        "accent_color": "0xE6322E@0.95",
        "font_name": "Leelawadee UI",
        "font_size": 34,
        "primary_color": "&H0000D7FF",
        "margin_v": 42,
        "bar_text": "© Pro Melody • Translate & Dubbing\\Nរក្សាសិទ្ធិ បកប្រែ និង បញ្ចូលសំឡេងជាភាសាខ្មែរ",
    },
    "aetherwalk": {
        "display_name": "AetherWalk Media",
        "layout": "aetherwalk_frosted",
        "logo_inner_png": os.path.join(BRAND_ASSETS_DIR, "aetherwalk", "aetherwalk_badge_static_264x348.png"),
        "halo_png": os.path.join(BRAND_ASSETS_DIR, "aetherwalk", "aetherwalk_halo_296.png"),
        "badge_png": os.path.join(BRAND_ASSETS_DIR, "aetherwalk", "aetherwalk_badge_static_264x348.png"),
        "watermark_png": os.path.join(BRAND_ASSETS_DIR, "aetherwalk", "aetherwalk_watermark_diag.png"),
        "bar_color": "0x06101C@0.78",
        "accent_color": "0x48B9FF@0.95",
        "font_name": "Leelawadee UI",
        "font_size": 38,
        "primary_color": "&H00FFE6B3",
        "margin_v": 38,
        "bar_text": "🔔 Subscribe AetherWalk Media • រក្សាសិទ្ធិ បកប្រែ & បញ្ចូលសំឡេងខ្មែរ",
    },
    "kroeung": {
        "display_name": "Kroeung",
        "layout": "kroeung_pulse",
        "halo_png": os.path.join(BRAND_ASSETS_DIR, "kroeung", "kroeung_halo_296.png"),
        "badge_png": os.path.join(BRAND_ASSETS_DIR, "kroeung", "kroeung_badge_static_264x348.png"),
        "watermark_png": os.path.join(BRAND_ASSETS_DIR, "kroeung", "kroeung_watermark_diag.png"),
        "bar_color": "0x0C1A12@0.88",
        "accent_color": "0x2ECC71@0.95",
        "font_name": "Leelawadee UI",
        "font_size": 30,
        "primary_color": "&H0098FF98",
        "margin_v": 52,
        "bar_text": "© Kroeung Official | Translate & Dubbing\\Nបកប្រែ និង បញ្ចូលសំឡេងភាសាខ្មែរ",
    },
}


def _apply_brand_overlay(
    raw_stage5_mp4: str,
    final_mp4: str,
    work_dir: str,
    brand_key: str,
    rotate_mode: str,
    total_dur: float,
):
    cfg = BRAND_CONFIGS[brand_key]
    ass_name = f"brand_{brand_key}.ass"
    ass_path = os.path.join(work_dir, ass_name)
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            "PlayResX: 1080\n"
            "PlayResY: 1920\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: BrandBar,{cfg['font_name']},{cfg['font_size']},{cfg['primary_color']},&H000000FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,1.8,1.0,2,36,36,{cfg['margin_v']},1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            f"Dialogue: 0,0:00:00.00,9:59:59.00,BrandBar,,0,0,0,,{cfg['bar_text']}\n"
        )

    rot_filter = ",transpose=2,setsar=1" if rotate_mode == "270" else ""
    layout = cfg.get("layout", "promelody_halo")

    if layout == "aetherwalk_frosted":
        # Frosted blur bottom bar + opposite counter-clockwise spinning halo (t*-0.45) + cyan-gold look
        fc = (
            "[2:v]format=rgba,rotate='-t*0.45':ow=296:oh=296:fillcolor=none[halo_rot];"
            "[0:v]scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2,split=2[v_up][v_bot_c];"
            "[v_bot_c]crop=1080:126:0:1794,scale=270:32:flags=fast_bilinear,boxblur=4:2,scale=1080:126:flags=fast_bilinear,eq=brightness=-0.24[b_bot];"
            "[v_up][b_bot]overlay=0:1794:shortest=1[v_frosted];"
            "[v_frosted][1:v]overlay=x='(W-w)/2-100*sin(t*0.24)':y='1020+40*sin(t*0.32)':shortest=1[v_wm];"
            "[v_wm][halo_rot]overlay=x='746+10*cos(t*0.6)':y='36+10*sin(t*0.8)':shortest=1[v_h];"
            "[v_h][3:v]overlay=x='762+10*cos(t*0.6)':y='52+10*sin(t*0.8)':shortest=1,"
            f"drawbox=x=0:y=1794:w=1080:h=2:color={cfg['accent_color']}:t=fill,"
            f"ass={ass_name}{rot_filter}[vout]"
        )
    elif layout == "kroeung_pulse":
        # Top-left breathing/static badge (no spin) + floating rounded-margin bar + diagonal drift
        fc = (
            "[0:v]scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2[v_up];"
            "[v_up][1:v]overlay=x='(W-w)/2+120*cos(t*0.22)':y='960+55*sin(t*0.30)':shortest=1[v_wm];"
            "[v_wm][2:v]overlay=x='32':y='34+6*sin(t*1.6)':shortest=1[v_h];"
            "[v_h][3:v]overlay=x='48':y='50+6*sin(t*1.6)':shortest=1,"
            f"drawbox=x=44:y=1776:w=992:h=112:color={cfg['bar_color']}:t=fill,"
            f"drawbox=x=44:y=1776:w=992:h=3:color={cfg['accent_color']}:t=fill,"
            f"ass={ass_name}{rot_filter}[vout]"
        )
    else:
        # Pro Melody ttskh002 exact layout (clockwise spinning halo t*0.65 + solid 128px dark bar + 3px red line)
        fc = (
            "[2:v]format=rgba,rotate='t*0.65':ow=296:oh=296:fillcolor=none[halo_rot];"
            "[0:v]scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2[v_up];"
            "[v_up][1:v]overlay=x='(W-w)/2+110*sin(t*0.28)':y='1040+45*cos(t*0.38)':shortest=1[v_wm];"
            "[v_wm][halo_rot]overlay=x='746+14*sin(t*0.7)':y='40+12*cos(t*0.9)':shortest=1[v_h];"
            "[v_h][3:v]overlay=x='762+14*sin(t*0.7)':y='56+12*cos(t*0.9)':shortest=1,"
            f"drawbox=x=0:y=1792:w=1080:h=128:color={cfg['bar_color']}:t=fill,"
            f"drawbox=x=0:y=1792:w=1080:h=3:color={cfg['accent_color']}:t=fill,"
            f"ass={ass_name}{rot_filter}[vout]"
        )
    t_loop = f"{total_dur + 2.0:.3f}"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", os.path.abspath(raw_stage5_mp4),
            "-loop", "1", "-t", t_loop, "-i", cfg["watermark_png"],
            "-loop", "1", "-t", t_loop, "-i", cfg["halo_png"],
            "-loop", "1", "-t", t_loop, "-i", cfg["badge_png"],
            "-filter_complex", fc,
            "-map", "[vout]", "-map", "0:a",
            "-c:v", "h264_nvenc", "-preset", "p4", "-b:v", "6500k",
            "-c:a", "copy",
            os.path.abspath(final_mp4),
        ],
        cwd=work_dir,
        check=True,
    )


def _run_chunked_demucs_fp16(clip_mp4: str, vocals_wav: str, bgm_wav: str, chunk_sec: int = 900, overlap_sec: int = 4) -> None:
    """Chunked FP16 CUDA HTDemucs so 2h+ full movies never OOM an 8 GB GPU."""
    import gc
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    t0 = time.time()
    print("[Stage 0 v8-MODE] Chunked FP16 CUDA HTDemucs Vocal Separation...", flush=True)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", clip_mp4, "-vn", "-f", "f32le", "-ar", "44100", "-ac", "2", "pipe:1"],
        capture_output=True, check=True,
    )
    wav_np = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).copy()
    sr = 44100
    n_total = len(wav_np)
    chunk_n = chunk_sec * sr
    ov_n = overlap_sec * sr

    if n_total <= 1500 * sr:
        k.run_fast_demucs_fp16(clip_mp4, vocals_wav, bgm_wav)
        return

    model = get_model("htdemucs").cuda().eval()
    voc_idx = model.sources.index("vocals")
    voc_full = np.zeros((n_total, 2), dtype=np.float32)

    start = 0
    idx = 0
    while start < n_total:
        end = min(n_total, start + chunk_n)
        c_start = max(0, start - ov_n)
        c_end = min(n_total, end + ov_n)
        sub = wav_np[c_start:c_end]
        wav_t = torch.from_numpy(sub.T).to(device="cuda", dtype=torch.float32)
        ref = wav_t.mean(0)
        mean = ref.mean()
        std = ref.std() + 1e-8
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = apply_model(model, ((wav_t - mean) / std)[None], shifts=0, split=True, overlap=0.10, progress=False)
        out = out.float() * std + mean
        voc_sub = out[0, voc_idx].cpu().numpy().T.astype(np.float32)
        keep_l = start - c_start
        keep_r = keep_l + (end - start)
        voc_full[start:end] = voc_sub[keep_l:keep_r]
        del wav_t, out, ref, voc_sub
        torch.cuda.empty_cache()
        idx += 1
        print(f"  [Demucs Chunk {idx}] {end/sr:.0f}s / {n_total/sr:.0f}s", flush=True)
        start = end

    del model
    gc.collect()
    torch.cuda.empty_cache()
    bgm_full = wav_np - voc_full
    sf.write(vocals_wav, voc_full, sr)
    sf.write(bgm_wav, bgm_full, sr)
    print(f"[Stage 0 v8-MODE] Separated {n_total/sr:.1f}s stereo track in {time.time()-t0:.1f}s.", flush=True)


def run_movie(
    movie_path: str,
    start_sec: float = 0.0,
    duration_sec: float = 180.0,
    rotate_mode: str = "270",
    burn_subs: bool = True,
    speech_style: str = "day2day",
    output_dir: str = k.OUTPUT_DIR,
    brand: str = "promelody",
):
    t_all = time.time()
    stem = Path(movie_path).stem
    if start_sec <= 0 and duration_sec <= 0:
        dur_tag = "_full"
    elif start_sec > 0 and duration_sec > 0:
        dur_tag = f"_{int(start_sec)}s_{int(start_sec + duration_sec)}s"
    elif start_sec > 0:
        dur_tag = f"_{int(start_sec)}s_end"
    else:
        dur_tag = f"_{int(duration_sec)}s"
    rot_tag = f"_rot{rotate_mode}" if rotate_mode != "auto" else ""

    work_dir = os.path.join(ROOT_DIR, f"work_v8_mode_{stem}{dur_tag}")
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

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

    sep_dir = os.path.join(work_dir, f"demucs_fast{dur_tag}")
    os.makedirs(sep_dir, exist_ok=True)
    vocals_wav = os.path.join(sep_dir, "vocals.wav")
    bgm_wav = os.path.join(sep_dir, "bgm.wav")
    if not (os.path.exists(vocals_wav) and os.path.exists(bgm_wav)):
        _run_chunked_demucs_fp16(clip_mp4, vocals_wav, bgm_wav)

    vocals_16k = k.ensure_vocals_16k(vocals_wav, work_dir)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration", "-of", "json", clip_mp4],
        capture_output=True, text=True, check=True,
    ).stdout)
    total_dur = float(probe["format"]["duration"])
    vid_w = int(probe["streams"][0]["width"])
    vid_h = int(probe["streams"][0]["height"])

    y_min, y_max = k.auto_probe_subtitle_band(clip_mp4, work_dir, total_dur, vid_h=vid_h)
    cues, blur_boxes = k.stage1_ocr_and_vad_timeline(
        clip_mp4, vocals_16k, work_dir, y_min, y_max, vid_w=vid_w, total_dur=total_dur, fps_sample=3.0
    )
    cues = k.stage1b_funasr_align(vocals_16k, cues, work_dir)
    cues = k.stage2_neural_gender_and_4actor_lock(vocals_16k, cues, work_dir, clip_mp4=clip_mp4, preserve_turns=False)
    cues = k.stage2b_multimodal_script_and_audio_lock(cues, work_dir, clip_mp4=clip_mp4)
    cues = k.stage3_translate_parallel(cues, work_dir, total_dur=total_dur, speech_style=speech_style)
    master_wav, qa_stats = k.stage4_voxcpm2_rewrite_and_safe_master(
        cues, bgm_wav, work_dir, total_dur, speech_style=speech_style
    )

    brand_tag = f"_{brand}" if brand != "none" else ""
    out_mp4 = os.path.join(output_dir, f"PRO_V8_0_SCRIPT_AVSD_{stem}{dur_tag}{rot_tag}{brand_tag}.mp4")
    out_rep = os.path.join(output_dir, f"PRO_V8_0_SCRIPT_AVSD_{stem}{dur_tag}{rot_tag}{brand_tag}_report.json")
    with open(out_rep, "w", encoding="utf-8") as rf:
        json.dump({"qa_stats": qa_stats, "cues": cues}, rf, ensure_ascii=False, indent=2)

    if brand != "none":
        stage5_tmp = os.path.join(work_dir, f"stage5_unbranded{dur_tag}.mp4")
        k.stage5_render_compact_blur_video(
            clip_mp4, master_wav, cues, blur_boxes, stage5_tmp,
            work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=burn_subs,
        )
        print(f"[Brand Overlay] Applying '{brand}' ttskh002 layout (rotate={rotate_mode})...", flush=True)
        _apply_brand_overlay(stage5_tmp, out_mp4, work_dir, brand, rotate_mode, total_dur)
    else:
        k.stage5_render_compact_blur_video(
            clip_mp4, master_wav, cues, blur_boxes, out_mp4,
            work_dir=work_dir, vid_w=vid_w, vid_h=vid_h, burn_khmer_subs=burn_subs,
        )
    elapsed = round(time.time() - t_all, 1)
    print(f"\n[v8.0-MODE DONE] {stem} in {elapsed}s -> {out_mp4}", flush=True)
    return out_mp4, out_rep, qa_stats


V8_LOCK_DIR = os.path.join(ROOT_DIR, "locked_pipeline_v8_mode")
V8_LOCK_MANIFEST = os.path.join(V8_LOCK_DIR, "LOCK_MANIFEST_V8.json")
V8_SNAPSHOT_DIR = os.path.join(V8_LOCK_DIR, "snapshot")


def _sha256_full(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def verify_v8_lock(quiet: bool = False) -> bool:
    if not os.path.exists(V8_LOCK_MANIFEST):
        if not quiet:
            print(f"[v8.0-MODE LOCK] Manifest missing: {V8_LOCK_MANIFEST}", flush=True)
        return False
    lock = json.load(open(V8_LOCK_MANIFEST, "r", encoding="utf-8"))
    mismatches = []
    for rel, exp in lock.get("code_files", {}).items():
        p = os.path.join(ROOT_DIR, rel)
        got = _sha256_full(p) if os.path.exists(p) else "MISSING"
        if got != exp:
            mismatches.append((rel, got[:12], exp[:12]))
    for fname, info in lock.get("voice_files", {}).items():
        p = os.path.join(ROOT_DIR, info["path"])
        exp = info["sha256"]
        got = _sha256_full(p) if os.path.exists(p) else "MISSING"
        if got != exp:
            mismatches.append((fname, got[:12], exp[:12]))
    if mismatches:
        print(f"[v8.0-MODE LOCK WARNING] {len(mismatches)} modified file(s) (run `--restore-locked` to revert): {mismatches}", flush=True)
        return False
    if not quiet:
        print(
            f"[Pipeline Lock {lock.get('version', 'v8.0-MODE-LOCKED')}] VERIFIED OK "
            f"({len(lock.get('code_files', {}))} modules + {len(lock.get('voice_files', {}))} voices match SHA-256 lock).",
            flush=True,
        )
    return True


def restore_v8_lock() -> None:
    if not os.path.exists(V8_LOCK_MANIFEST):
        raise FileNotFoundError(f"Lock manifest not found: {V8_LOCK_MANIFEST}")
    lock = json.load(open(V8_LOCK_MANIFEST, "r", encoding="utf-8"))
    restored = 0
    for rel in lock.get("code_files", {}):
        src = os.path.join(V8_SNAPSHOT_DIR, rel)
        dst = os.path.join(ROOT_DIR, rel)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    for fname, info in lock.get("voice_files", {}).items():
        src = os.path.join(V8_SNAPSHOT_DIR, "voices", fname)
        dst = os.path.join(ROOT_DIR, info["path"])
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            restored += 1
    print(f"[v8.0-MODE LOCK] Restored {restored} locked files from {V8_SNAPSHOT_DIR}.", flush=True)
    verify_v8_lock()


def main():
    ap = argparse.ArgumentParser(description="Standalone v8.0-style + 270-deg rotation launcher")
    ap.add_argument("--movie", action="append", help="Input movie path (repeatable)")
    ap.add_argument("--start", type=float, default=0.0, help="Start offset in seconds (default 0)")
    ap.add_argument("--duration", type=float, default=180.0, help="Duration in seconds (default 180)")
    ap.add_argument("--rotate", choices=["auto", "0", "90", "180", "270"], default="270", help="Video rotation (default 270)")
    ap.add_argument("--no-khmer-subs", action="store_true", help="Disable burned-in Cinema Gold Khmer subtitles")
    ap.add_argument("--speech-style", choices=["day2day", "genz", "standard"], default="day2day")
    ap.add_argument("--brand", choices=sorted(list(BRAND_CONFIGS.keys()) + ["none"]), default="promelody", help="Channel branding layout (default promelody)")
    ap.add_argument("--output-dir", default=k.OUTPUT_DIR)
    ap.add_argument("--verify-lock", action="store_true", help="Verify SHA-256 lock for v8.0-mode and exit")
    ap.add_argument("--restore-locked", action="store_true", help="Restore exact locked v8.0-mode snapshot files")
    args = ap.parse_args()

    if args.restore_locked:
        restore_v8_lock()
        return
    if args.verify_lock:
        sys.exit(0 if verify_v8_lock() else 1)
    if not args.movie:
        ap.error("--movie is required unless --verify-lock or --restore-locked is specified")

    verify_v8_lock()
    _apply_classic_5_voices()
    # When branding is enabled on rot270, keep Stage 5 upright (0) and rotate 270 after branding overlay
    _patch_rotation("0" if (args.brand != "none" and args.rotate == "270") else args.rotate)
    _patch_v8_validation()
    _patch_v8_rewrite_resilience()
    _patch_gemini_models()
    _patch_v8_acoustic_gender_guard()
    print(f"[v8.0-MODE] Voices={sorted(k.SAVED_VOICES.keys())} | Rotate={args.rotate} | Brand={args.brand} | Subs={not args.no_khmer_subs}", flush=True)

    for mp in args.movie:
        run_movie(
            mp,
            start_sec=args.start,
            duration_sec=args.duration,
            rotate_mode=args.rotate,
            burn_subs=not args.no_khmer_subs,
            speech_style=args.speech_style,
            output_dir=args.output_dir,
            brand=args.brand,
        )


if __name__ == "__main__":
    main()
