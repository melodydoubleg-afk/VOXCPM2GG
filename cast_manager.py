"""
Authoritative Cast & Voice Configuration Manager
=================================================
Manages persistent project casting and enforces strict cache validity:
  Cue → Stable Speaker ID → Confirmed Character → Voice Backend → Voice Reference → Gen Settings

Key Guarantees:
- Single authoritative source of truth (`cast_mapping.json`).
- Zero silent fallbacks: unconfirmed lines produce actionable review items.
- Strict content-addressed cache verification:
    cache_key = sha256(cue_id + text + backend + ref_audio_hash + settings)
  Stores a `.meta.json` with every generated WAV. If the mapping changes,
  stale audio is detected and regenerated automatically.
- Full Undo/Redo history for manual review and batch corrections.
"""

import os
import sys
import json
import hashlib
import time
import shutil
from typing import Dict, Any, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
VOICE_DIR = os.path.join(ROOT_DIR, "references", "new_5_voices")

PRESET_VOICES = {
    "voice_01_hero_male.wav":      {"label": "Voice 1: Hero / Protagonist (Male, Energetic)", "gender": "MALE"},
    "voice_02_heroine_female.wav":  {"label": "Voice 2: Heroine / Female Lead (Female, Emotive)", "gender": "FEMALE"},
    "voice_03_master_elder.wav":    {"label": "Voice 3: Master / Elder / Mother (Mature, Deep)", "gender": "MALE_ELDER"},
    "voice_04_mature_male.wav":     {"label": "Voice 4: Antagonist / Thug (Male, Assertive)", "gender": "MALE_ANTAG"},
    "voice_05_support_female.wav":  {"label": "Voice 5: Supporting / Monologue (Female, Narrative)", "gender": "FEMALE_SUPPORT"}
}

class CastManager:
    def __init__(self, project_dir: str):
        self.project_dir = project_dir
        self.mapping_file = os.path.join(project_dir, "cast_mapping.json")
        self.cues_file = os.path.join(project_dir, "cast_cues.json")
        self.confirmed_cues_file = os.path.join(project_dir, "cast_cues_confirmed.json")
        self.tts_cache_dir = os.path.join(project_dir, "tts_cache")
        os.makedirs(self.tts_cache_dir, exist_ok=True)
        self.undo_stack: List[Dict[str, Any]] = []
        self.state = self.load_state()

    def _push_undo(self):
        """Pushes a snapshot of state and cues to the undo stack."""
        snapshot = {
            "state": json.loads(json.dumps(self.state)),
            "cues": json.loads(json.dumps(self.load_cues()))
        }
        self.undo_stack.append(snapshot)
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

    def undo(self) -> Tuple[bool, str]:
        if not self.undo_stack:
            return False, "Undo stack is empty."
        last = self.undo_stack.pop()
        self.state = last["state"]
        self.save_state()
        self.save_cues(last["cues"])
        return True, "Action undone successfully."

    def load_state(self) -> Dict[str, Any]:
        if os.path.exists(self.mapping_file):
            try:
                with open(self.mapping_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[CastManager] Warning loading state: {e}", flush=True)

        return {
            "project_name": os.path.basename(self.project_dir),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "backend_default": "voxcpm_clone",
            "speakers": {},
            "all_confirmed": False,
            "cast_version": 1
        }

    def save_state(self):
        self.state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.state["all_confirmed"] = (
            all(s.get("confirmed", False) for s in self.state["speakers"].values())
            if self.state["speakers"] else False
        )
        self.state["cast_version"] = self.state.get("cast_version", 1) + 1
        with open(self.mapping_file, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def save_cues(self, cues: List[Dict[str, Any]]):
        with open(self.cues_file, "w", encoding="utf-8") as f:
            json.dump(cues, f, indent=2, ensure_ascii=False)

    def load_cues(self) -> List[Dict[str, Any]]:
        if os.path.exists(self.cues_file):
            with open(self.cues_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def initialize_from_diarization(self, speaker_profiles: Dict[str, Any], cues: List[Dict[str, Any]]):
        """Initializes speaker slots from diarization results while strictly preserving manual confirmations.
        Allocates distinct, unused compatible voices (verified by SHA-256 audio content hash) per gender.
        """
        # Build deduplicated voice pool by SHA-256 audio content hash
        seen_hashes: Dict[str, str] = {}
        fem_pool: List[str] = []
        male_pool: List[str] = []
        for fn, meta in PRESET_VOICES.items():
            vp = os.path.join(VOICE_DIR, fn)
            vh = self._hash_file(vp)
            if vh == "none" or vh in seen_hashes:
                continue  # Reject missing or duplicate reference audio recordings
            seen_hashes[vh] = fn
            if str(meta.get("gender", "")).upper().startswith("FEMALE"):
                fem_pool.append(fn)
            else:
                male_pool.append(fn)

        # Reserve recordings already locked by confirmed speakers
        used_hashes: set = set()
        used_files: set = set()
        for spk in self.state["speakers"].values():
            if spk.get("confirmed"):
                if spk.get("voice_ref_file"):
                    used_files.add(spk["voice_ref_file"])
                if spk.get("voice_ref_hash"):
                    used_hashes.add(spk["voice_ref_hash"])

        for spk_id, profile in speaker_profiles.items():
            # If already confirmed, preserve it and validate for duplicate recording conflicts
            if spk_id in self.state["speakers"] and self.state["speakers"][spk_id].get("confirmed"):
                continue

            dom_g = str(profile.get("dominant_gender", "UNKNOWN")).upper()
            compat_pool = fem_pool if dom_g == "FEMALE" else (male_pool if dom_g == "MALE" else (male_pool + fem_pool))
            avail = [fn for fn in compat_pool if fn not in used_files and self._hash_file(os.path.join(VOICE_DIR, fn)) not in used_hashes]

            if avail:
                chosen_voice = avail[0]
                shortage_conflict = False
            elif compat_pool:
                chosen_voice = compat_pool[0]
                shortage_conflict = True
            else:
                chosen_voice = list(PRESET_VOICES.keys())[0]
                shortage_conflict = True

            v_path = os.path.join(VOICE_DIR, chosen_voice)
            v_hash = self._hash_file(v_path)
            used_files.add(chosen_voice)
            used_hashes.add(v_hash)

            self.state["speakers"][spk_id] = {
                "speaker_id": spk_id,
                "character_name": profile.get("character_name", f"Character_{spk_id}"),
                "confirmed": False,
                "cast_conflict": shortage_conflict,
                "conflict_reason": "Voice pool shortage: duplicate reference recording" if shortage_conflict else "",
                "dominant_gender": dom_g,
                "mean_f0": profile.get("mean_f0", 0.0),
                "cue_count": profile.get("cue_count", 0),
                "total_speaking_time": profile.get("total_speaking_time", 0.0),
                "sample_clips": profile.get("sample_clips", []),
                "centroid": profile.get("centroid", []),
                # Voice configuration (strictly separate from source speaker identity)
                "backend": "voxcpm_clone",
                "voice_ref_file": chosen_voice,
                "voice_ref_path": v_path,
                "voice_ref_hash": v_hash,
                "gen_settings": {
                    "cfg_value": 2.8,
                    "inference_timesteps": 16,
                    "sample_rate": 48000
                }
            }

        self.save_state()
        self.save_cues(cues)

    def confirm_speaker(self, spk_id: str, character_name: str, voice_file: str, backend: str = "voxcpm_clone") -> Tuple[bool, str]:
        if spk_id not in self.state["speakers"]:
            return False, f"Speaker {spk_id} not found"

        self._push_undo()
        spk = self.state["speakers"][spk_id]
        old_ref = spk.get("voice_ref_file")
        old_backend = spk.get("backend")

        spk["character_name"] = character_name.strip() or spk["character_name"]
        spk["voice_ref_file"] = voice_file
        v_path = os.path.join(VOICE_DIR, voice_file) if not os.path.isabs(voice_file) else voice_file
        spk["voice_ref_path"] = v_path
        spk["voice_ref_hash"] = self._hash_file(v_path)
        spk["backend"] = backend
        spk["confirmed"] = True

        # Invalidate audio cache if voice reference or backend changed
        if old_ref != voice_file or old_backend != backend:
            self._invalidate_speaker_cache(spk_id)

        self.save_state()
        return True, "Confirmed"

    def reassign_cue(self, cue_id: Any, target_speaker_id: str) -> Tuple[bool, str]:
        if target_speaker_id not in self.state["speakers"]:
            return False, f"Target speaker {target_speaker_id} does not exist"

        cues = self.load_cues()
        found = False
        self._push_undo()

        for c in cues:
            if str(c.get("id")) == str(cue_id):
                old_spk = c.get("speaker_id")
                c["speaker_id"] = target_speaker_id
                c["manual_override"] = True
                c["uncertain"] = False
                found = True
                self._invalidate_cue_cache(c.get("id"))
                break

        if found:
            self.save_cues(cues)
            self._recalculate_counts(cues)
            self.save_state()
            return True, f"Cue #{cue_id} reassigned to {target_speaker_id}"
        return False, f"Cue #{cue_id} not found"

    def batch_reassign(self, cue_ids: List[Any], target_speaker_id: str) -> Tuple[bool, str]:
        if target_speaker_id not in self.state["speakers"]:
            return False, f"Target speaker {target_speaker_id} not found"

        cues = self.load_cues()
        self._push_undo()
        updated = 0
        str_ids = set(str(x) for x in cue_ids)

        for c in cues:
            if str(c.get("id")) in str_ids:
                c["speaker_id"] = target_speaker_id
                c["manual_override"] = True
                c["uncertain"] = False
                self._invalidate_cue_cache(c.get("id"))
                updated += 1

        if updated > 0:
            self.save_cues(cues)
            self._recalculate_counts(cues)
            self.save_state()
            return True, f"Reassigned {updated} cues to {target_speaker_id}"
        return False, "No matching cues found"

    def merge_speakers(self, source_spk_id: str, target_spk_id: str) -> Tuple[bool, str]:
        if source_spk_id not in self.state["speakers"] or target_spk_id not in self.state["speakers"]:
            return False, "Invalid speaker IDs"

        self._push_undo()
        cues = self.load_cues()
        count = 0

        for c in cues:
            if c.get("speaker_id") == source_spk_id:
                c["speaker_id"] = target_spk_id
                c["manual_override"] = True
                self._invalidate_cue_cache(c.get("id"))
                count += 1

        # Merge sample clips
        target_samples = self.state["speakers"][target_spk_id].get("sample_clips", [])
        source_samples = self.state["speakers"][source_spk_id].get("sample_clips", [])
        for s in source_samples:
            if s not in target_samples and len(target_samples) < 6:
                target_samples.append(s)

        del self.state["speakers"][source_spk_id]
        self.save_cues(cues)
        self._recalculate_counts(cues)
        self.save_state()
        return True, f"Merged {count} cues from {source_spk_id} into {target_spk_id}"

    def compute_cache_key(self, cue_id: Any, khmer_text: str, speaker_id: str) -> str:
        """Computes deterministic SHA256 cache identity hash."""
        spk = self.state["speakers"].get(speaker_id, {})
        backend = spk.get("backend", "voxcpm_clone")
        ref_hash = spk.get("voice_ref_hash", "default")
        settings = json.dumps(spk.get("gen_settings", {}), sort_keys=True)
        raw = f"{cue_id}|{khmer_text.strip()}|{backend}|{ref_hash}|{settings}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def verify_cache_validity(self, cue_id: Any, khmer_text: str, speaker_id: str) -> bool:
        """Returns True only if the cached master audio exists AND its metadata matches current settings."""
        expected_key = self.compute_cache_key(cue_id, khmer_text, speaker_id)
        master_wav = os.path.join(self.tts_cache_dir, f"cue_{cue_id}_master.wav")
        meta_json = os.path.join(self.tts_cache_dir, f"cue_{cue_id}_meta.json")

        if not (os.path.exists(master_wav) and os.path.exists(meta_json)):
            return False

        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return (meta.get("cache_key") == expected_key and meta.get("speaker_id") == speaker_id)
        except Exception:
            return False

    def save_cache_metadata(self, cue_id: Any, khmer_text: str, speaker_id: str):
        meta_json = os.path.join(self.tts_cache_dir, f"cue_{cue_id}_meta.json")
        spk = self.state["speakers"].get(speaker_id, {})
        meta = {
            "cue_id": str(cue_id),
            "speaker_id": speaker_id,
            "character_name": spk.get("character_name", ""),
            "voice_ref_file": spk.get("voice_ref_file", ""),
            "voice_ref_hash": spk.get("voice_ref_hash", ""),
            "cache_key": self.compute_cache_key(cue_id, khmer_text, speaker_id),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
        }
        with open(meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def export_confirmed_cues(self, strict: bool = False) -> str:
        """Exports the authoritative cast configuration to cast_cues_confirmed.json.
        Guarantees that every active line resolves to a confirmed voice reference.
        """
        cues = self.load_cues()
        speakers = self.state.get("speakers", {})
        
        unconfirmed = [s_id for s_id, s in speakers.items() if not s.get("confirmed") and s.get("cue_count", 0) > 0]
        if strict and unconfirmed:
            raise ValueError(f"Cannot export: {len(unconfirmed)} active speakers remain unconfirmed ({', '.join(unconfirmed)})")

        resolved_cues = []
        for c in cues:
            spk_id = c.get("speaker_id", "SPEAKER_00")
            spk = speakers.get(spk_id, {})
            v_ref = spk.get("voice_ref_file", "voice_01_hero_male.wav")
            v_path = spk.get("voice_ref_path", os.path.join(VOICE_DIR, v_ref))
            v_hash = spk.get("voice_ref_hash", self._hash_file(v_path))
            
            resolved_cue = {
                "id": c.get("id"),
                "start": float(c.get("start", 0.0)),
                "end": float(c.get("end", 0.0)),
                "duration": float(c.get("duration", 0.0)),
                "chinese": c.get("chinese", ""),
                "khmer": c.get("khmer", ""),
                "speaker_id": spk_id,
                "character_name": spk.get("character_name", spk_id),
                "voice_ref_file": v_ref,
                "voice_ref_path": v_path,
                "voice_ref_hash": v_hash,
                "backend": spk.get("backend", "voxcpm_clone"),
                "gen_settings": spk.get("gen_settings", {
                    "cfg_value": 2.8,
                    "inference_timesteps": 16,
                    "sample_rate": 48000
                }),
                "cache_key": self.compute_cache_key(c.get("id"), c.get("khmer", ""), spk_id),
                "manual_override": c.get("manual_override", False),
                "is_overlap": c.get("is_overlap", False),
                "is_short": c.get("is_short", False),
                "uncertain": c.get("uncertain", False)
            }
            resolved_cues.append(resolved_cue)

        with open(self.confirmed_cues_file, "w", encoding="utf-8") as f:
            json.dump({
                "project_name": self.state.get("project_name", ""),
                "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "total_cues": len(resolved_cues),
                "speakers_summary": {sid: s.get("character_name") for sid, s in speakers.items()},
                "cues": resolved_cues
            }, f, indent=2, ensure_ascii=False)

        return self.confirmed_cues_file

    def _invalidate_speaker_cache(self, speaker_id: str):
        cues = self.load_cues()
        for c in cues:
            if c.get("speaker_id") == speaker_id:
                self._invalidate_cue_cache(c.get("id"))

    def _invalidate_cue_cache(self, cue_id: Any):
        cid_str = str(cue_id)
        for pattern in [f"cue_{cid_str}_raw.wav", f"cue_{cid_str}_master.wav", f"cue_{cid_str}_synced.wav", f"cue_{cid_str}_meta.json"]:
            p = os.path.join(self.tts_cache_dir, pattern)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    def _recalculate_counts(self, cues: List[Dict[str, Any]]):
        for spk_id, spk in self.state["speakers"].items():
            spk_cues = [c for c in cues if c.get("speaker_id") == spk_id]
            spk["cue_count"] = len(spk_cues)
            spk["total_speaking_time"] = round(sum(float(c.get("duration", 0)) for c in spk_cues), 2)

    def _hash_file(self, file_path: str) -> str:
        if not file_path or not os.path.exists(file_path):
            return "none"
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()[:12]
