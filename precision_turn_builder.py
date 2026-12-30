"""
Precision Spoken-Turn Builder, Confirmation Lockfile Manager, and Audible Khmer QA Gate.
Pure terminal-first workflow (zero slow HTML/UI generation by default).
"""
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def _clean_zh(s: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff0-9]", s or ""))


def build_spoken_turns_and_blur_track(
    diarizen_turns: List[Dict[str, Any]],
    funasr_sents: List[Dict[str, Any]],
    ocr_grouped: List[Dict[str, Any]],
    y_16k: np.ndarray,
    total_dur: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    1. Keeps `blur_boxes` strictly on OCR visual subtitle display times & boxes.
    2. Builds accurate spoken turns:
       - When hardsubs exist (`len(ocr_grouped) >= 10`), anchors turns on verified OCR dialogue cues
         aligned to exact 10ms Mandarin speech onset/offset (`y_16k` + `FunASR` + `DiariZen`):
         * NEVER injects `htdemucs` background pop-song lyrics during silent montages!
         * NEVER drops brief real reactions (`嗯`, `啊`, `完了`)!
         * NEVER glues multi-speaker back-to-back dialogue (`Momo <-> Tong Jie`) into one 9s blob!
         * Splits a single subtitle card ONLY when DiariZen detects 2 distinct speakers inside it.
       - When raw/unsubbed (`len(ocr_grouped) < 10`), builds turns from `DiariZen` + `FunASR`.
    """
    # --- 1. Separate Dynamic Blur Track ---
    blur_boxes: List[Dict[str, Any]] = []
    n_g = len(ocr_grouped)
    for idx, g in enumerate(ocr_grouped):
        if g.get("bbox"):
            prev_e = ocr_grouped[idx - 1]["end"] if idx > 0 else 0.0
            next_s = ocr_grouped[idx + 1]["start"] if idx + 1 < n_g else min(total_dur, g["end"] + 0.5)
            b_s = max(prev_e, g["start"] - 0.16) if idx > 0 and (g["start"] - prev_e) < 0.16 else max(0.0, g["start"] - 0.16)
            b_e = min(next_s, g["end"] + 0.14) if (idx + 1 < n_g) and (next_s - g["end"]) < 0.14 else min(total_dur, g["end"] + 0.14)
            blur_boxes.append({"start": round(b_s, 3), "end": round(b_e, 3), "bbox": g["bbox"]})

    hop = 160  # 10ms @ 16kHz
    n_frames = max(1, len(y_16k) // hop)
    env_10ms = np.sqrt(np.mean(y_16k[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1))
    noise_floor = float(np.percentile(env_10ms, 18)) if len(env_10ms) > 20 else 0.002

    # --- 2A. Hardsubbed Drama Mode (`len(ocr_grouped) >= 10`) ---
    if len(ocr_grouped) >= 10:
        vad_mask = np.zeros(n_frames, dtype=bool)
        for s in funasr_sents:
            f_s = max(0, int((float(s["start"]) - 0.04) * 100.0))
            f_e = min(n_frames, int(math.ceil((float(s["end"]) + 0.04) * 100.0)))
            vad_mask[f_s:f_e] = True
        for dt in diarizen_turns:
            f_s = max(0, int((float(dt["start"]) - 0.03) * 100.0))
            f_e = min(n_frames, int(math.ceil((float(dt["end"]) + 0.03) * 100.0)))
            vad_mask[f_s:f_e] = True

        active_speech = vad_mask & (env_10ms >= max(0.0022, noise_floor * 1.6))

        # Non-crossing vocal-valley bounds between consecutive OCR cards
        split_bounds = [0.0] * (n_g + 1)
        split_bounds[0] = 0.0
        split_bounds[n_g] = total_dur
        for k in range(n_g - 1):
            e_prev = float(ocr_grouped[k]["end"])
            s_next = float(ocr_grouped[k + 1]["start"])
            if s_next - e_prev <= 0.36:
                win_s = max(float(ocr_grouped[k]["start"]) + 0.10, e_prev - 0.20)
                win_e = min(float(ocr_grouped[k + 1]["end"]) - 0.10, s_next + 0.20)
                if win_e > win_s + 0.03:
                    f_lo = max(0, int(win_s * 100))
                    f_hi = min(n_frames, int(win_e * 100) + 1)
                    if f_hi > f_lo:
                        valley_f = f_lo + int(np.argmin(env_10ms[f_lo:f_hi]))
                        split_bounds[k + 1] = round(valley_f * 0.01, 3)
                    else:
                        split_bounds[k + 1] = round(0.5 * (e_prev + s_next), 3)
                else:
                    split_bounds[k + 1] = round(0.5 * (e_prev + s_next), 3)
            else:
                split_bounds[k + 1] = round(0.5 * (e_prev + s_next), 3)

        raw_cues: List[Dict[str, Any]] = []
        for idx, g in enumerate(ocr_grouped):
            sub_s, sub_e = float(g["start"]), float(g["end"])
            lo_b = max(split_bounds[idx], sub_s - 0.22)
            hi_b = min(split_bounds[idx + 1], sub_e + 0.34)
            f_lo = max(0, int(round(lo_b * 100)))
            f_hi = min(n_frames, int(round(hi_b * 100)))
            if f_hi > f_lo:
                local_env = env_10ms[f_lo:f_hi]
                local_p85 = float(np.percentile(local_env, 85)) if len(local_env) else 0.0
                onset_thr = max(0.0045, noise_floor * 2.2, local_p85 * 0.08)
                act_idx = np.flatnonzero(active_speech[f_lo:f_hi] & (local_env >= onset_thr))
                if len(act_idx) < 5:
                    act_idx = np.flatnonzero(active_speech[f_lo:f_hi])
            else:
                act_idx = np.array([], dtype=int)

            if len(act_idx) >= 5:
                v_start = round((f_lo + int(act_idx[0])) * 0.01, 3)
                v_end = round((f_lo + int(act_idx[-1]) + 1) * 0.01, 3)
                # Snap to real 10ms consonant/vowel onset within [-0.22s, +0.34s] without pulling onto early breath/bleed!
                sp_start = v_start if (sub_s - 0.25 <= v_start <= sub_s + 0.38) else sub_s
                sp_end = v_end if (v_end > sp_start + 0.16 and abs(v_end - sub_e) <= 0.44) else max(sp_start + 0.22, sub_e)
                sp_end = min(sp_end, split_bounds[idx + 1] - 0.01)
                if sp_end <= sp_start + 0.15:
                    sp_start, sp_end = sub_s, max(sub_s + 0.20, sub_e)
            else:
                v_start, v_end = sub_s, sub_e
                sp_start, sp_end = sub_s, max(sub_s + 0.20, sub_e)

            # Check if DiariZen found 2 distinct sequential speakers inside a long (>=1.6s) multi-clause subtitle
            zh_txt = g["chinese"].strip()
            clauses = [cl.strip() for cl in re.split(r"[\s，。！？；,.!?;]+", zh_txt) if _clean_zh(cl)]
            overlapping_dt = [
                dt for dt in diarizen_turns
                if min(sp_end, float(dt["end"])) - max(sp_start, float(dt["start"])) >= 0.25
            ]
            distinct_spks = []
            for dt in overlapping_dt:
                if not distinct_spks or distinct_spks[-1]["diar_spk"] != str(dt["diar_spk"]):
                    distinct_spks.append(dt)

            if (sp_end - sp_start) >= 1.6 and len(distinct_spks) == 2 and len(clauses) >= 2:
                cut_t = round(max(sp_start + 0.30, min(sp_end - 0.30, float(distinct_spks[1]["start"]))), 3)
                mid_c = max(1, len(clauses) // 2)
                parts = [
                    (sp_start, cut_t, "，".join(clauses[:mid_c]), str(distinct_spks[0]["diar_spk"]), True),
                    (cut_t, sp_end, "，".join(clauses[mid_c:]), str(distinct_spks[1]["diar_spk"]), True),
                ]
            else:
                best_dt = max(
                    overlapping_dt,
                    key=lambda dt: min(sp_end, float(dt["end"])) - max(sp_start, float(dt["start"])),
                    default=None,
                )
                dspk = str(best_dt["diar_spk"]) if best_dt else ""
                parts = [(sp_start, sp_end, zh_txt, dspk, False)]

            for p_s, p_e, p_zh, p_dspk, is_split in parts:
                s_i = max(0, int(p_s * 16000))
                e_i = min(len(y_16k), int(p_e * 16000))
                seg = y_16k[s_i:e_i]
                rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
                pk = float(np.max(np.abs(seg))) if len(seg) else 0.0

                fasr_parts = []
                fasr_spk = -1
                fasr_sent_idx = -1
                best_fov = 0.0
                for s_idx_f, s in enumerate(funasr_sents):
                    ov = max(0.0, min(p_e, float(s["end"])) - max(p_s, float(s["start"])))
                    if ov >= 0.10:
                        if ov > best_fov:
                            best_fov = ov
                            fasr_spk = int(s.get("spk_id", -1))
                            fasr_sent_idx = s_idx_f
                        if s.get("text"):
                            fasr_parts.append(str(s["text"]).strip())

                # Drop non-speech Chinese drama disclaimer banners & episode end-cards (blur_boxes already saved above!)
                if re.search(r"(纯属虚构|树立正确|未完待续|本剧纯属|如有雷同|下集预告|全剧终|敬请期待)", p_zh):
                    continue
                # Drop silent screen-banner / character nameplate OCR noise (blur_boxes already saved above!)
                # e.g. 0.33s character card "沈宜茜心广生公国职是" with zero FunASR speech before the real subtitle!
                dur_p = p_e - p_s
                if rms < 0.0022 and pk < 0.014 and not fasr_parts and dur_p <= 0.85:
                    continue
                if dur_p <= 0.50 and not fasr_parts and (rms < 0.014 or len(_clean_zh(p_zh)) >= 6):
                    # Impossible to pronounce >=6 Hanzi cleanly in <=0.5s with zero FunASR match -> screen banner!
                    continue

                # If OCR accidentally fused a lower nameplate line ("今天公司聚餐 沈宜蓝心广生公司职具"), strip trailing clause if FunASR doesn't contain it
                if " " in p_zh and fasr_parts:
                    p_tokens = [tok.strip() for tok in p_zh.split(" ") if _clean_zh(tok)]
                    fasr_joined = _clean_zh("".join(fasr_parts))
                    if len(p_tokens) >= 2 and any(k in p_tokens[-1] for k in ("公司", "职", "总裁", "集团", "经理", "主席")):
                        kept_toks = [tok for tok in p_tokens[:-1] if _clean_zh(tok)]
                        if kept_toks and not any(ch in fasr_joined for ch in _clean_zh(p_tokens[-1])[-2:]):
                            p_zh = " ".join(kept_toks)

                raw_cues.append({
                    "start": round(p_s, 3),
                    "end": round(p_e, 3),
                    "duration": round(p_e - p_s, 3),
                    "clean_vocal_start": round(p_s, 3),
                    "clean_vocal_end": round(p_e, 3),
                    "sub_start": round(sub_s, 3),
                    "sub_end": round(sub_e, 3),
                    "chinese": p_zh,
                    "ocr_text": zh_txt,
                    "funasr_text": " ".join(fasr_parts).strip(),
                    "funasr_spk": fasr_spk,
                    "funasr_sent_idx": fasr_sent_idx,
                    "avsd_diar_spk": p_dspk,
                    "is_overlap": False,
                    "overlap_with": [],
                    "ocr_missed": False,
                    "split_from_shared_sub": is_split,
                    "joined_sub_fragments": False,
                    "bbox": g.get("bbox"),
                    "vocal_rms": round(rms, 5),
                    "vocal_peak": round(pk, 4),
                })

        def _spectral_centroid_hz(t_a: float, t_b: float) -> float:
            ia, ib = max(0, int(t_a * 16000)), min(len(y_16k), int(t_b * 16000))
            s = y_16k[ia:ib]
            if len(s) < 800 or float(np.max(np.abs(s))) < 0.008:
                return 0.0
            mag = np.abs(np.fft.rfft(s * np.hanning(len(s))))
            freqs = np.fft.rfftfreq(len(s), d=1.0 / 16000.0)
            band = (freqs >= 90.0) & (freqs <= 3200.0)
            m_sum = float(np.sum(mag[band]))
            return float(np.sum(freqs[band] * mag[band]) / m_sum) if m_sum > 1e-6 else 0.0

        _STANDALONE_REPLIES = {
            "不见", "准了", "本宫准了", "不准", "起来", "平身", "遵旨", "奴才遵旨", "奴婢遵旨",
            "臣遵旨", "领旨", "谢恩", "是", "好", "好的", "嗯", "啊", "哦", "放肆", "住口",
            "大胆", "滚", "进来", "宣", "退下", "慢着", "等等", "站住", "胡说", "闭嘴",
        }
        _VOCATIVE_STARTS = (
            "皇上", "陛下", "皇后", "娘娘", "太后", "王爷", "太子", "殿下", "将军", "大人",
            "小姐", "夫人", "老爷", "少爷", "二少", "总裁", "顾总", "沈总", "陆总", "霍总",
            "童姐", "医生", "大夫", "爸", "妈", "爷爷", "奶奶",
        )

        # Merge touching micro-subtitle fragments (e.g. 0.3s "当初" + "妾的姐姐..." + "有些") ONLY when:
        #   - Both belong to the exact same FunASR spoken sentence & DiariZen speaker,
        #   - Neither is a standalone reply ("不见", "准了", "嗯") or new vocative call ("皇上...", "娘娘..."),
        #   - Acoustic spectral centroid matches within <=16% (prevents gluing Eunuch + Emperor!).
        merged_cues: List[Dict[str, Any]] = []
        for c in raw_cues:
            if merged_cues:
                prev = merged_cues[-1]
                gap = float(c["start"]) - float(prev["end"])
                zh_prev = _clean_zh(prev["chinese"])
                zh_cur = _clean_zh(c["chinese"])
                is_turn_break = (
                    zh_cur in _STANDALONE_REPLIES
                    or zh_prev in _STANDALONE_REPLIES
                    or any(zh_cur.startswith(v) for v in _VOCATIVE_STARTS)
                )
                same_sent = (
                    prev.get("funasr_sent_idx", -1) >= 0
                    and prev.get("funasr_sent_idx") == c.get("funasr_sent_idx")
                )
                dspk_p, dspk_c = prev.get("avsd_diar_spk", ""), c.get("avsd_diar_spk", "")
                if dspk_p or dspk_c:
                    same_dspk = (dspk_p != "" and dspk_p == dspk_c)
                else:
                    same_dspk = (
                        prev.get("funasr_spk", -1) >= 0
                        and prev.get("funasr_spk") == c.get("funasr_spk")
                    )
                sc_a = _spectral_centroid_hz(float(prev["start"]), float(prev["end"]))
                sc_b = _spectral_centroid_hz(float(c["start"]), float(c["end"]))
                same_timbre = (sc_a <= 0.0 or sc_b <= 0.0) or (abs(sc_a - sc_b) / max(sc_a, sc_b) <= 0.16)
                has_micro = (
                    float(prev["duration"]) < 0.55
                    or float(c["duration"]) < 0.55
                    or len(zh_prev) <= 2
                    or len(zh_cur) <= 2
                )
                comb_dur = float(c["end"]) - float(prev["start"])
                if (
                    gap <= 0.14
                    and not is_turn_break
                    and same_sent
                    and same_dspk
                    and same_timbre
                    and has_micro
                    and comb_dur <= 3.20
                    and not c.get("split_from_shared_sub")
                ):
                    prev["end"] = c["end"]
                    prev["clean_vocal_end"] = c["clean_vocal_end"]
                    prev["sub_end"] = c["sub_end"]
                    prev["duration"] = round(float(prev["end"]) - float(prev["start"]), 3)
                    prev["chinese"] = f"{prev['chinese']}，{c['chinese']}"
                    prev["ocr_text"] = f"{prev['ocr_text']} {c['ocr_text']}".strip()
                    prev["joined_sub_fragments"] = True
                    prev["vocal_rms"] = round(max(float(prev["vocal_rms"]), float(c["vocal_rms"])), 5)
                    prev["vocal_peak"] = round(max(float(prev["vocal_peak"]), float(c["vocal_peak"])), 4)
                    continue
            merged_cues.append(c)

        for i, c in enumerate(merged_cues):
            c["id"] = i + 1
            c["turn_id"] = f"TURN_{i + 1:04d}"
            ov_ids = [
                j + 1 for j, o in enumerate(merged_cues)
                if i != j and (min(c["end"], o["end"]) - max(c["start"], o["start"])) > 0.08
            ]
            c["is_overlap"] = len(ov_ids) > 0
            c["overlap_with"] = ov_ids

        return merged_cues, blur_boxes

    # --- 2B. Raw / Unsubbed Video Fallback (`len(ocr_grouped) < 10`) ---
    base_turns: List[Dict[str, Any]] = []
    for dt in diarizen_turns:
        ts = max(0.0, float(dt["start"]))
        te = min(total_dur, float(dt["end"]))
        if te - ts >= 0.20 and ts < total_dur:
            base_turns.append({
                "start": round(ts, 3),
                "end": round(te, 3),
                "diar_spk": str(dt["diar_spk"]),
                "is_overlap": bool(dt.get("is_overlap", False)),
            })
    base_turns.sort(key=lambda x: (x["start"], x["end"]))

    cues: List[Dict[str, Any]] = []
    for t in base_turns:
        ts, te = t["start"], t["end"]
        s_i, e_i = max(0, int(ts * 16000)), min(len(y_16k), int(te * 16000))
        seg = y_16k[s_i:e_i]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        pk = float(np.max(np.abs(seg))) if len(seg) else 0.0
        fasr_parts = [
            str(s.get("text", "")).strip() for s in funasr_sents
            if max(0.0, min(te, float(s["end"])) - max(ts, float(s["start"]))) >= 0.12 and s.get("text")
        ]
        zh = " ".join(fasr_parts).strip()
        if not _clean_zh(zh):
            continue
        cues.append({
            "id": len(cues) + 1,
            "turn_id": f"TURN_{len(cues) + 1:04d}",
            "start": ts,
            "end": te,
            "duration": round(te - ts, 3),
            "clean_vocal_start": ts,
            "clean_vocal_end": te,
            "sub_start": ts,
            "sub_end": te,
            "chinese": zh,
            "ocr_text": "",
            "funasr_text": zh,
            "funasr_spk": -1,
            "avsd_diar_spk": t["diar_spk"],
            "is_overlap": t["is_overlap"],
            "overlap_with": [],
            "ocr_missed": True,
            "split_from_shared_sub": False,
            "joined_sub_fragments": False,
            "bbox": None,
            "vocal_rms": round(rms, 5),
            "vocal_peak": round(pk, 4),
        })
    return cues, blur_boxes


def load_confirmations_lockfile(work_dir: str) -> Dict[str, Any]:
    path = os.path.join(work_dir, "cast_confirmations.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "turn_overrides": {},
        "character_names": {},
        "character_voices": {},
        "character_genders": {},
    }


def save_confirmations_lockfile(work_dir: str, lock_data: Dict[str, Any]) -> str:
    path = os.path.join(work_dir, "cast_confirmations.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(lock_data, f, indent=2, ensure_ascii=False)
    return path


def measure_audible_khmer_bounds(wav: np.ndarray, sr: int = 48000) -> Tuple[float, float]:
    """
    Measures true audible Khmer onset and ending in seconds using 15ms smoothed RMS envelope.
    """
    if len(wav) == 0:
        return 0.0, 0.0
    mono = wav.mean(axis=1) if wav.ndim > 1 else wav
    win = max(1, int(0.015 * sr))
    n_w = len(mono) // win
    if n_w < 1:
        return 0.0, round(len(mono) / float(sr), 3)
    rms_w = np.sqrt(np.mean(mono[: n_w * win].reshape(n_w, win) ** 2, axis=1))
    peak_rms = float(np.max(rms_w))
    thr = max(0.0025, peak_rms * 0.04)
    act = np.flatnonzero(rms_w >= thr)
    if len(act) == 0:
        return 0.0, 0.0
    onset_s = round((int(act[0]) * win) / float(sr), 3)
    offset_s = round(min(len(mono), (int(act[-1]) + 1) * win) / float(sr), 3)
    return onset_s, offset_s


def export_casting_preview_and_review(
    cues: List[Dict[str, Any]],
    vocals_16k_wav: str,
    out_dir: str,
    stem: str,
    out_tag: str,
    qa_stats: Dict[str, Any],
) -> Tuple[str, str]:
    """
    Pure fast terminal + JSON casting summary (ZERO HTML/UI generation!).
    """
    by_char: Dict[str, List[Dict[str, Any]]] = {}
    for c in cues:
        cid = c.get("character_id", "CHAR_001")
        by_char.setdefault(cid, []).append(c)

    print("\n--- TERMINAL CAST SUMMARY (1 REPRESENTATIVE LINE PER CHARACTER) ---", flush=True)
    char_samples = []
    for cid, c_list in sorted(by_char.items()):
        c_sorted = sorted(c_list, key=lambda x: (not x.get("uncertain", False), float(x.get("duration", 0.0))), reverse=True)
        rep = c_sorted[0]
        sv = rep.get("selected_voice") or {}
        sc = rep.get("source_character") or {}
        row = {
            "character_id": cid,
            "display_name": sc.get("display_name", rep.get("character_name", cid)),
            "source_gender": sc.get("source_gender", rep.get("locked_gender", "")),
            "turn_count": len(c_list),
            "voice_id": sv.get("voice_id", rep.get("voice_id", rep.get("actor_role", ""))),
            "voice_file": sv.get("voice_file", rep.get("voice_file", "")),
            "voice_ref_hash": sv.get("voice_ref_hash", rep.get("voice_ref_hash", "")),
            "sample_turn": f"[{rep['start']:.2f}-{rep['end']:.2f}s] {rep.get('chinese','')} -> {rep.get('khmer_spoken','')}",
        }
        char_samples.append(row)
        print(
            f"  {cid:8s} | {row['display_name']:18s} ({row['source_gender']:6s}, {len(c_list):2d}t) -> "
            f"{row['voice_id']:20s} [{row['voice_file']}] | {row['sample_turn']}",
            flush=True,
        )

    preview_json = os.path.join(out_dir, f"casting_summary_{stem}{out_tag}.json")
    with open(preview_json, "w", encoding="utf-8") as f:
        json.dump({"qa_stats": qa_stats, "characters": char_samples}, f, indent=2, ensure_ascii=False)
    return preview_json, preview_json
