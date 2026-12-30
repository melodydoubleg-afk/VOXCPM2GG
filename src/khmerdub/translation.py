"""V22004 upgraded Khmer dubbing translation: v22.2 Day2Day natural style + Flash accuracy + locked movie glossary."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from turbo222_r2 import load, save

TRANSLATE_MODELS = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

# Khmer base consonants (\u1780-\u17A2) and independent vowels (\u17A3-\u17B3)
# Dependent vowels/signs (\u17B6-\u17D3) must never appear at the start of a word or right after another dependent vowel/space/punctuation
# (except valid stacking like coeng \u17D2 + consonant, or nikahit/reahmuk \u17C6/\u17C7 after a dependent vowel).
_ORPHAN_KHMER_VOWEL_RE = re.compile(r"(?:^|[\s,.;:!?។៕«»\"'()\-])[\u17B6-\u17D3]")
_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17FF]")
_NON_KHMER_SCRIPT_RE = re.compile(r"[\u4E00-\u9FFF\u0E00-\u0E7F\u0900-\u097F\u3040-\u30FF\uAC00-\uD7AF]")

_SHORT_EXCL_KM = {
    "滚": "ចេញទៅ!",
    "滾": "ចេញទៅ!",
    "滚开": "ចេញទៅឱ្យផុត!",
    "滾開": "ចេញទៅឱ្យផុត!",
    "闭嘴": "បិទមាត់ទៅ!",
    "閉嘴": "បិទមាត់ទៅ!",
    "哼": "ហ៊ឹស!",
}


def has_orphan_khmer_vowel(text: str) -> bool:
    """Detect broken Khmer typos like 'អ្នកណាាំង' or 'ាំង' where a dependent vowel has no base consonant."""
    if not text:
        return False
    if _ORPHAN_KHMER_VOWEL_RE.search(text):
        return True
    # Also catch dependent vowel directly following an independent/dependent vowel sequence such as 'ាាំ' (like 'អ្នកណាាំង' missing 'ប')
    if re.search(r"[\u17B6-\u17C5]\u17B6?\u17C6", text) and re.search(r"\u17B6\u17B6\u17C6|\u17B6\u17C6\u17B6", text):
        return True
    if re.search(r"[\u17B6-\u17C5][\u17B6-\u17C5]", text):
        # Certain two-part Khmer vowels use single codepoints (\u17BE, \u17BF, \u17C0, \u17C4, \u17C5);
        # two consecutive dependent vowels like ា + ា (e.g., អ្នកណាាំង -> ណ + ា + ា + ំ + ង) indicate a dropped consonant!
        return True
    return False


def is_clean_khmer_line(chinese: str, khmer: str) -> bool:
    s = (khmer or "").strip()
    if not s:
        return False
    if not _KHMER_CHAR_RE.search(s):
        return False
    if _NON_KHMER_SCRIPT_RE.search(s):
        return False
    if re.search(r"[A-Za-z]", s):
        return False
    if "..." in s or "…" in s:
        return False
    if has_orphan_khmer_vowel(s):
        return False
    return True


def _digest(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def build_movie_glossary(
    k: Any,
    cast: Dict[str, Any],
    cues: List[Dict[str, Any]],
    work: Path,
) -> Dict[str, str]:
    """Build and cache ONE consistent movie-wide Khmer glossary for all character names and titles."""
    roster_rows = []
    zh_names = []
    for r in (cast or {}).get("characters", []):
        name = str(r.get("canonical_name") or "").strip()
        if not name or not re.search(r"[\u4E00-\u9FFF]", name):
            continue
        if len(name) >= 2:
            zh_names.append(name)
        roster_rows.append(
            {
                "cid": r.get("cid", ""),
                "name": name,
                "gender": r.get("gender", ""),
                "rank": r.get("rank", ""),
                "role_note": str(r.get("role_note", ""))[:80],
            }
        )

    # Also detect recurring title/location compounds from cues (e.g. 城主府, 老城主)
    sample_lines = [
        {"speaker": c.get("character_name", ""), "zh": c.get("chinese", "")}
        for c in cues[:45]
    ]
    sig = _digest([roster_rows, [x["zh"] for x in sample_lines]])
    cache = work / f"glossary04_{sig}.json"
    if cache.exists():
        data = load(cache)
        if isinstance(data, dict) and data:
            return data

    if not roster_rows:
        return {}

    prompt = (
        "Create ONE consistent, natural Cambodian (Khmer) dubbing glossary for this Chinese drama.\n"
        "RULES:\n"
        "1. Map EVERY Chinese character name and recurring title to ONE natural Khmer dubbing spelling/title.\n"
        "2. Personal names: transliterate cleanly and naturally into Khmer (e.g., `云漾` -> `យុន យ៉ាង`). "
        "For affectionate `小X` nicknames (e.g., `小云漾`), use the natural name (`យុន យ៉ាង` or `សៀវ យុនយ៉ាង`) — "
        "NEVER translate `小` literally as `តូច` after the name!\n"
        "3. Titles/roles: choose ONE natural everyday Khmer drama title and stick to it everywhere "
        "(e.g., `城主` -> `លោកម្ចាស់` or `ចៅហ្វាយក្រុង` — pick the single best natural dubbing title, NOT two different ones; "
        "`管家` / `季管家` -> `លោកមេផ្ទះ` / `មេផ្ទះជី` or `លោកមេការជី` — natural Khmer, NEVER awkward made-up words!).\n"
        "4. Include the exact `name` key for EVERY character in the roster below, plus any key compound titles if present.\n"
        "5. 100% pure Khmer script values ONLY (no Latin, Chinese, Thai, or explanations).\n\n"
        f"ROSTER: {json.dumps(roster_rows, ensure_ascii=False)}\n"
        f"SAMPLE LINES: {json.dumps(sample_lines, ensure_ascii=False)}\n\n"
        'Return ONLY JSON: {"glossary": {"ChineseName": "KhmerSpelling"}}'
    )
    try:
        res = k.call_gemini_json(
            prompt,
            temperature=0.0,
            max_retries=4,
            timeout=90,
            models_override=TRANSLATE_MODELS,
        )
        raw_g = (res or {}).get("glossary") if isinstance(res, dict) else {}
        glossary = {
            str(zh).strip(): str(km).strip()
            for zh, km in (raw_g or {}).items()
            if isinstance(zh, str)
            and isinstance(km, str)
            and zh.strip()
            and is_clean_khmer_line(zh, km)
        }
        if glossary:
            save(cache, glossary)
            save(work / "glossary04.json", glossary)
            print(f"  [V22004 Glossary] Locked {len(glossary)} Khmer name/title entries.", flush=True)
            return glossary
    except Exception as exc:
        print(f"  [V22004 Glossary] Warning: {type(exc).__name__}: {exc}", flush=True)
    return {}


def _roster_summary(cast: Dict[str, Any], glossary: Dict[str, str]) -> List[Dict[str, Any]]:
    out = []
    for r in (cast or {}).get("characters", []):
        name = str(r.get("canonical_name") or "").strip()
        if not name:
            continue
        out.append(
            {
                "name": name,
                "khmer": glossary.get(name, ""),
                "gender": r.get("gender", ""),
                "rank": r.get("rank", ""),
                "note": str(r.get("role_note", ""))[:65],
            }
        )
    return out


def translate_cues_v22004(
    k: Any,
    cast: Dict[str, Any],
    cues: List[Dict[str, Any]],
    work_dir: str,
    total_dur: float,
    speech_style: str = "day2day",
) -> List[Dict[str, Any]]:
    """V22004 upgraded Stage 3 translation: v22.2 Day2Day natural spoken Cambodian + Flash accuracy + locked glossary."""
    import khmer_dub_pro_v20 as v20

    t0 = time.time()
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    for idx, c in enumerate(cues):
        c["avail_sec"] = k.compute_available_window(cues, idx, total_dur)

    glossary = build_movie_glossary(k, cast, cues, work)
    roster = _roster_summary(cast, glossary)

    tr_sig = _digest(
        [
            "v22004_tr_v1",
            speech_style,
            glossary,
            [(c["id"], c.get("character_name", ""), c.get("locked_gender", ""), c["chinese"]) for c in cues],
        ]
    )
    tr_cache = work / f"stage3_v22004_{tr_sig}.json"
    if tr_cache.exists():
        cached = load(tr_cache)
        if isinstance(cached, list) and len(cached) == len(cues) and all(
            is_clean_khmer_line(c["chinese"], x.get("khmer_spoken", ""))
            for c, x in zip(cues, cached)
        ):
            for c, x in zip(cues, cached):
                c["khmer_spoken"] = x["khmer_spoken"]
                c["khmer_sub"] = x.get("khmer_sub", x["khmer_spoken"])
                c["speech_style"] = speech_style
            print(f"  [V22004 Translate] Restored {len(cues)} verified cached lines.", flush=True)
            return cues

    print(
        f"\n[Stage 3 V22004] Natural v22.2-Style Day-to-Day Khmer Translation "
        f"({len(cues)} lines, model={TRANSLATE_MODELS[0]}, glossary={len(glossary)})...",
        flush=True,
    )

    by_id: Dict[int, Dict[str, str]] = {}
    batch_size = 30
    batches = []
    for b_idx, b_start in enumerate(range(0, len(cues), batch_size)):
        sub = cues[b_start : b_start + batch_size]
        prev_ctx = cues[max(0, b_start - 4) : b_start]
        next_ctx = cues[b_start + batch_size : b_start + batch_size + 2]
        batches.append((b_idx, sub, prev_ctx, next_ctx))

    def _translate_slice(
        sub_batch: List[Dict[str, Any]],
        prev_ctx: List[Dict[str, Any]],
        next_ctx: List[Dict[str, Any]],
        k_off: int,
        temp: float = 0.2,
        extra_note: str = "",
    ) -> Dict[int, Dict[str, str]]:
        minimal = [
            {
                "id": int(c["id"]),
                "speaker": c.get("character_name", c.get("actor_role", "")),
                "gender": str(c.get("locked_gender", "FEMALE")).upper(),
                "seconds": round(float(c["avail_sec"]), 2),
                "max_chars": int(k.max_khmer_chars(c["avail_sec"], c["actor_role"])),
                "chinese": c["chinese"],
            }
            for c in sub_batch
        ]
        prev_rows = [{"speaker": x.get("character_name", ""), "zh": x["chinese"]} for x in prev_ctx]
        next_rows = [{"speaker": x.get("character_name", ""), "zh": x["chinese"]} for x in next_ctx]

        prompt = (
            "You are an expert native Cambodian drama dubbing translator.\n"
            "Translate these Chinese drama lines into **100% AUTHENTIC EVERYDAY SPOKEN CAMBODIAN "
            "(ភាសាខ្មែរនិយាយប្រចាំថ្ងៃពិតៗ)** — the same natural, lively Phnom Penh daily conversational dubbing style as v22.2!\n\n"
            "LOCKED MOVIE CAST & KHMER GLOSSARY (MUST USE THESE EXACT SPELLINGS EVERYWHERE):\n"
            f"Roster: {json.dumps(roster, ensure_ascii=False)}\n"
            f"Glossary: {json.dumps(glossary, ensure_ascii=False)}\n\n"
            "CRITICAL ACCURACY & NATURAL DAY-TO-DAY KHMER RULES:\n"
            "1. TRUE MEANING FIRST — ZERO MISTRANSLATIONS, ZERO DROPPED NAMES:\n"
            "   - Translate Chinese idioms, sarcasm, and period-drama phrases by their TRUE meaning (e.g., `哑巴` = `គ` mute, NEVER `ថ្លង់` deaf; "
            "`饼`/`葱油饼` = `នំប៉័ង`/`នំចៀន`, NEVER `នំខេក` cake; `你没事吧` sarcastic = `ឯងឆ្កួតមែនហ្អី?`/`កើតអីហ្នឹង?`, NEVER `មានការអី`; "
            "`杀人如麻` = `សម្លាប់មនុស្សមិនញញើតដៃ`; `画大饼` = `សន្យាខ្យល់`).\n"
            "   - Keep EVERY character name/title mentioned in `chinese` using the exact Glossary spelling above! NEVER drop a name or leave a dangling `និង`.\n"
            "   - Preserve self-reference accurately: when a lord/boss says `本城主`/`本王`/`本座` about himself, translate in first-person (`ខ្ញុំ...` / `ខ្ញុំជាលោកម្ចាស់...`), NEVER as if talking about someone else.\n"
            "   - Preserve all negations (`不/没/别/莫`), questions, and numbers accurately.\n"
            "   - Read consecutive split cues together so they flow seamlessly as one natural spoken Khmer sentence.\n"
            "2. AUTHENTIC v22.2 EVERYDAY SPOKEN CAMBODIAN STYLE:\n"
            "   - Use natural daily spoken Khmer: `អត់` (not `ពុំ`), `ម៉េច` (not `ហេតុអ្វី`), `ចឹង`/`អញ្ចឹង` (not `ដូច្នេះ`), "
            "`ស្អី` (not `អ្វី`), `អ្នកណាគេ` (not `នរណា`), `មែនហ្អី?`, `មែនតើ!`, `ចុម!`, `ម៉ែអើយ!`, `ងាប់ហើយ!`, `កុំភ័យអី`.\n"
            "   - Do NOT spam `ហ្មង` on every line — use it naturally only for real emphasis.\n"
            "   - STRICT REGISTER: default `ខ្ញុំ` (NEVER `ញុម`/`ញ៉ុំ`), use `អញ` ONLY when genuinely furious/cursing/arrogant; "
            "default `ញ៉ាំ` for eating (use `ស៊ី` only when scolding/rude or in fixed compounds like `ស៊ីឈ្នួល`, `រកស៊ី`).\n"
            "   - Match speaker→listener hierarchy: respectful `បាទ` (MALE) / `ចាស៎` (FEMALE) for subordinates/elders; `ប៉ា/ម៉ាក់/កូន`, `បង/អូន/ឯង` naturally.\n"
            "   - NEVER use English loanwords (`អូខេ`, `បាយបាយ`) or SMS slang.\n"
            "3. TIMING & PURE KHMER SCRIPT:\n"
            "   - Keep `khmer_spoken` <= `max_chars` Khmer characters (excluding spaces) so the dub fits `seconds` naturally.\n"
            "   - 100% pure, valid Khmer Unicode script ONLY (no Latin, Chinese, Thai, Devanagari, `...`, or broken typos like missing base consonants e.g. `ាំង` instead of `បាំង`).\n"
            f"{extra_note}\n"
            f"Previous context: {json.dumps(prev_rows, ensure_ascii=False)}\n"
            f"Next context: {json.dumps(next_rows, ensure_ascii=False)}\n"
            f"CUES:\n{json.dumps(minimal, ensure_ascii=False)}\n\n"
            f'Return ONLY a JSON array of {len(sub_batch)} objects: '
            f'[{{"id": {minimal[0]["id"]}, "khmer_spoken": "...", "khmer_sub": "..."}}]'
        )
        parsed = k.call_gemini_json(
            prompt,
            temperature=temp,
            key_offset=k_off,
            max_retries=6,
            timeout=90,
            models_override=TRANSLATE_MODELS,
        )
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list):
                    parsed = v
                    break
        zh_by_id = {int(c["id"]): c["chinese"] for c in sub_batch}
        gender_by_id = {int(c["id"]): str(c.get("locked_gender", "FEMALE")).upper() for c in sub_batch}
        out: Dict[int, Dict[str, str]] = {}
        for x in (parsed or []):
            if not isinstance(x, dict) or "id" not in x:
                continue
            try:
                cid = int(x["id"])
            except Exception:
                continue
            if cid not in zh_by_id:
                continue
            sp = v20._v20_colloquialize_khmer_spoken(str(x.get("khmer_spoken") or "").strip(), speech_style, gender_by_id[cid])
            sb = v20._v20_colloquialize_khmer_spoken(str(x.get("khmer_sub") or sp).strip(), speech_style, gender_by_id[cid]) or sp
            if is_clean_khmer_line(zh_by_id[cid], sp) and k._is_valid_khmer_for_zh(zh_by_id[cid], sp):
                out[cid] = {"khmer_spoken": sp, "khmer_sub": sb}
        return out

    def _run_batch(item):
        b_idx, sub, prev_ctx, next_ctx = item
        t_b = time.time()
        out: Dict[int, Dict[str, str]] = {}
        try:
            out.update(_translate_slice(sub, prev_ctx, next_ctx, b_idx * 3 + 1))
        except Exception as exc:
            print(f"  [V22004 Translate] Batch {b_idx + 1} warning ({exc}); retrying sub-slices...", flush=True)
        for sz, shift in ((10, 2), (3, 5), (1, 9)):
            missing = [c for c in sub if int(c["id"]) not in out]
            if not missing:
                break
            for i in range(0, len(missing), sz):
                try:
                    out.update(_translate_slice(missing[i : i + sz], prev_ctx, next_ctx, b_idx * 3 + shift + i, temp=0.25))
                except Exception:
                    time.sleep(0.4)
        print(f"  [V22004 Translate] Batch {b_idx + 1} ({len(out)}/{len(sub)}) in {time.time() - t_b:.1f}s", flush=True)
        return out

    with ThreadPoolExecutor(max_workers=min(3, max(1, len(batches)))) as ex:
        for res in ex.map(_run_batch, batches):
            by_id.update(res)

    # Rescue any missing or malformed cue individually
    missing_all = [c for c in cues if int(c["id"]) not in by_id]
    for idx, mc in enumerate(missing_all):
        zh_s = re.sub(r"[，。！？!?、\s]+", "", str(mc.get("chinese", "")))
        for att, tmp in enumerate((0.25, 0.45, 0.6)):
            try:
                got = _translate_slice(
                    [mc], [], [], idx + att * 3 + 11, temp=tmp,
                    extra_note="\nRESCUE: Output 100% pure valid Khmer script ONLY (no broken vowels, no foreign script).",
                )
                if int(mc["id"]) in got:
                    by_id[int(mc["id"])] = got[int(mc["id"])]
                    break
            except Exception:
                time.sleep(0.5)
        if int(mc["id"]) not in by_id and zh_s in _SHORT_EXCL_KM:
            by_id[int(mc["id"])] = {"khmer_spoken": _SHORT_EXCL_KM[zh_s], "khmer_sub": _SHORT_EXCL_KM[zh_s]}

    # Pass 2: v22.2-Style Natural Day-to-Day Khmer QA & Polish on Flash (with locked glossary!)
    qa_batches = [(i, cues[s : s + 40]) for i, s in enumerate(range(0, len(cues), 40))]

    def _polish_batch(pair):
        b_idx, sub = pair
        rows = [
            {
                "id": int(c["id"]),
                "speaker": c.get("character_name", ""),
                "gender": str(c.get("locked_gender", "FEMALE")).upper(),
                "max_chars": int(k.max_khmer_chars(c["avail_sec"], c["actor_role"])),
                "zh": c["chinese"],
                "kh": by_id.get(int(c["id"]), {}).get("khmer_spoken", ""),
            }
            for c in sub
        ]
        qa_prompt = (
            "You are a senior native Cambodian Drama Dubbing Director performing a final Day-to-Day Khmer QA pass.\n"
            f"LOCKED GLOSSARY (MUST BE 100% CONSISTENT): {json.dumps(glossary, ensure_ascii=False)}\n"
            f"ROSTER: {json.dumps(roster, ensure_ascii=False)}\n\n"
            "Inspect EVERY line and FIX any line that has:\n"
            "1. Meaning errors, mistranslated idioms/sarcasm, wrong negation, or dropped character names/titles.\n"
            "2. Inconsistent name/title spelling that violates the LOCKED GLOSSARY above.\n"
            "3. Stiff/bookish phrasing — rewrite into natural, punchy v22.2 everyday spoken Cambodian "
            "(`អត់`, `ម៉េច`, `ចឹង`, `ស្អី`, `ចុម!`, `មែនហ្អី?`, `ម៉ែអើយ!`, strict `ខ្ញុំ`/`អញ` and `ញ៉ាំ`/`ស៊ី` register, no `ហ្មង` spam).\n"
            "4. Wrong speaker perspective (e.g., `本城主` spoken by the lord himself must be first-person).\n"
            "5. Broken Khmer spelling/typos or length > `max_chars`.\n"
            "Leave already-excellent lines unchanged.\n\n"
            f"LINES:\n{json.dumps(rows, ensure_ascii=False)}\n\n"
            'Return ONLY a JSON array of ONLY improved lines (or `[]` if all are great): '
            '[{"id": 12, "khmer_spoken": "...", "khmer_sub": "..."}]'
        )
        try:
            parsed = k.call_gemini_json(
                qa_prompt,
                temperature=0.15,
                key_offset=b_idx * 2 + 7,
                max_retries=4,
                timeout=90,
                models_override=TRANSLATE_MODELS,
            )
            if isinstance(parsed, dict):
                for v in parsed.values():
                    if isinstance(v, list):
                        parsed = v
                        break
            sub_by_id = {int(c["id"]): c for c in sub}
            updates: Dict[int, Dict[str, str]] = {}
            for fx in (parsed or []):
                if not isinstance(fx, dict) or "id" not in fx:
                    continue
                try:
                    cid = int(fx["id"])
                except Exception:
                    continue
                if cid not in sub_by_id:
                    continue
                c_orig = sub_by_id[cid]
                g = str(c_orig.get("locked_gender", "FEMALE")).upper()
                sp = v20._v20_colloquialize_khmer_spoken(str(fx.get("khmer_spoken") or "").strip(), speech_style, g)
                sb = v20._v20_colloquialize_khmer_spoken(str(fx.get("khmer_sub") or sp).strip(), speech_style, g) or sp
                if is_clean_khmer_line(c_orig["chinese"], sp) and k._is_valid_khmer_for_zh(c_orig["chinese"], sp):
                    updates[cid] = {"khmer_spoken": sp, "khmer_sub": sb}
            if updates:
                print(f"  [V22004 Khmer-QA] Polished {len(updates)} lines in batch {b_idx + 1}.", flush=True)
            return updates
        except Exception as exc:
            print(f"  [V22004 Khmer-QA] Skipped batch {b_idx + 1} ({type(exc).__name__})", flush=True)
            return {}

    with ThreadPoolExecutor(max_workers=min(3, max(1, len(qa_batches)))) as ex:
        for u in ex.map(_polish_batch, qa_batches):
            if u:
                by_id.update(u)

    missing_final = []
    for c in cues:
        cid = int(c["id"])
        m = by_id.get(cid, {})
        sp = (m.get("khmer_spoken") or "").strip()
        sb = (m.get("khmer_sub") or sp).strip()
        if not sp:
            missing_final.append((cid, c["chinese"]))
        c["khmer_spoken"] = sp
        c["khmer_sub"] = sb or sp
        c["speech_style"] = speech_style

    if missing_final:
        raise RuntimeError(f"V22004 translation missing {len(missing_final)} cue(s): {missing_final[:5]}")

    save(tr_cache, [{"id": c["id"], "khmer_spoken": c["khmer_spoken"], "khmer_sub": c["khmer_sub"]} for c in cues])
    print(f"  [V22004 Translate] Completed {len(cues)} cues in {time.time() - t0:.1f}s.", flush=True)
    return cues
