# 🎬 VoxCPM2 Professional Movie Dubbing Pipeline Specification
**Standard Operating Procedure (SOP) for Khmer Drama Movie Dubbing**

> [!IMPORTANT]
> **PERMANENT PRODUCTION STANDARD:**  
> This specification locks in the production-proven architecture established and refined on **Movie 17 (*Martial Wife Protects CEO*)** and validated across batch test films (Movies 18–22).  
> Audio-only transcriptions must NEVER be relied upon alone for dialogue extraction or timestamps. Subtitle timing must always be extracted directly from visual frames via OCR, cross-verified with Demucs separated vocal stems.

---

## 🏗️ 7-Stage End-to-End Architecture

```mermaid
flowchart TD
    A["Raw Movie Video (1080x1920 / 1920x1080)"] --> B["Stage 1: 0.25s RapidOCR Scan\n(Per-Movie Bounding Box + Blank Frame Tracking)"]
    A --> C["Stage 2: Demucs Stem Separation (CUDA)\n(htdemucs --two-stems=vocals)"]
    
    B --> D["Stage 1b: Frame Verification & Blank Tracking\n(Real Video Timestamps, Short Cue Verification)"]
    C --> E["Clean Vocal Stem\n(For Actor Voice Reference Extraction & Cross-Check)"]
    C --> F["Clean BGM & SFX Stem\n(-3.5 dB Instrumental Bed)"]
    
    D --> G["Stage 1c: Vocal Cross-Check\n(Flag Audio Speech w/o OCR & Low-Energy Cues)"]
    E --> G
    
    G --> H["Stage 3: Gemini 3.5 Flash Translation\n(Strict ID Parity, Spoken Khmer, Locked Source Timestamps)"]
    E --> I["Stage 4: Actor Voice Profile Extraction & Audit\n(Duration, RMS, SNR, Fallback Logging)"]
    
    H --> J["Stage 5: VoxCPM2-Khmer Synthesis (CUDA)\n(Voice-Cloned Dialogue)"]
    I --> J
    
    J --> K["Stage 6: Rubber Band R3 Time Fitting\n(<=1.45x limit, Gemini Shorten Retries, Overrun Checks)"]
    F --> L["Stage 7: Audio Mastering & Final Mix\n(Peak Check, Silence & Overlap Audit, NVENC Assembly)"]
    K --> L
    
    L --> M["Final Release Master Video & QA Audit Report"]
```

---

## 📋 The 7 Locked Production Stages

### Stage 1: Frame-by-Frame Subtitle OCR Extraction & Frame Verification (RapidOCR)
- **Problem Solved**: Audio-only AI transcribers suffer from severe timestamp drift (up to +35 seconds delay) and drop lines during music or action scenes.
- **Specification**:
  - Sample video at **0.25-second intervals** (4 fps) using exact video presentation timestamps (`pts_time`), not frame counts divided by nominal fps.
  - **Per-Movie Bounding Box**: Subtitle bands vary significantly by film:
    - Movie 17: `y=1170 to 1350`
    - Movie 18: `y=1180 to 1340`
    - Movie 19: `y=1060 to 1380` (handles high-positioned dialogue and speaker tags)
    - Movie 20: `y=1320 to 1450` (low-placed subtitle layout)
    - Movie 21 & 22: `y=1250 to 1370`
  - Filter for high-confidence Chinese characters (`score >= 0.55`).
  - **Blank Frame Tracking**: When identical subtitle text reappears after one or more blank frames (gap >= 0.35s), preserve them as distinct cues rather than merging across pauses.
  - **Short Cue Verification**: Brief subtitles (1 frame / 0.25s) are verified against adjacent frames (+/- 0.25s) with relaxed confidence (0.40) to distinguish genuine short interjections (e.g. "是", "快走") from transient OCR noise.
  - **Speaker Boundary Protection**: Cues are NEVER merged solely because temporal gap is small. Merging occurs only when subtitles belong to the same verified character turn and grammatical clause.
  - **Audio-Assisted Vocal Crosscheck**: Cross-reference visual OCR cues with Demucs vocal stem energy:
    - Flags `audio_speech_without_ocr`: Vocal passages with high speech energy that lack visual subtitles.
    - Flags `ocr_cue_with_low_vocal_energy`: Visual text present during silent or non-vocal scenes.

### Stage 2: AI Stem Separation (Demucs on CUDA)
- **Specification**:
  - Model: `htdemucs --two-stems=vocals -d cuda`.
  - Generates two isolated stems:
    1. `no_vocals.wav`: 100% clean background music, fighting sound effects (punches, kicks, impacts), and ambient Foley.
    2. `vocals.wav`: Isolated original actor speech track used for voice reference extraction and speech cross-validation.

### Stage 3: Conversational Khmer Adaptation (Gemini 3.5 Flash)
- **Specification**:
  - Model: `gemini-3.5-flash` with 8-Key auto-failover, load balancing, and secure credential management (`credentials.py`).
  - Phrasing standard: **Authentic Spoken Drama Khmer (ភាសានិយាយប្រចាំថ្ងៃ)**:
    - Drama pronouns: `ខ្ញុំ / បង / អូន / ឯង / ពួកឯង / ម៉ាក់ / ពុក`.
    - Spoken particles: `ហ្អេស?!`, `ទេ?!`, `តើ!`, `ណាស់!`, `ហ្នឹងហើយ!`.
    - Strict pure Khmer script (`\u1780-\u17ff`). Zero foreign alphabet or bracketed stage directions.
  - **Strict Validation Gate**:
    - Returned cue IDs must exactly match source cue IDs (no dropped lines, no duplicates).
    - Source start and end timestamps are locked in code; model-returned timestamps are discarded.
    - Pure Khmer text regex validation; failed translations are retried up to 3 times with exponential backoff and never cached as empty lists.

### Stage 4: Film-Direct Actor Voiceprint Extraction & Audit
- **Specification**:
  - Extract 4 to 8-second clean vocal segments from `vocals.wav`:
    - **Male Lead (CEO)**: Deep resonant masculine pitch (~110–130 Hz).
    - **Female Lead (Martial Wife / Heroine)**: Clear, expressive feminine pitch (~200–225 Hz).
  - **Quality Gates**:
    - Duration: 2.0s to 12.0s.
    - RMS energy: >= 0.015.
    - Estimated SNR: >= 10.0 dB.
  - If a movie-specific voice clip fails acoustic quality gates, fall back to high-grade pre-validated reference prints (`actor_ceo_male_ref.wav` / `actor_wife_female_ref.wav`) and explicitly log the fallback in the audit report.

### Stage 5: Neural Speech Synthesis (VoxCPM2-Khmer)
- **Specification**:
  - Model: `ravuthz/VoxCPM2-khmer` on RTX GPU with `load_denoiser=False` and `device="cuda"`.
  - Synthesize each line using the assigned actor reference print.
  - Parameters: CFG value `2.8`, Inference timesteps `16`.
  - Check synthesized audio validity: duration > 0.05s, valid float samples, no NaN/Inf.

### Stage 6: Speech Timing Fitting & Condensation (Rubber Band R3)
- **Specification**:
  - Available window: `target_dur_s = end_s - start_s`.
  - Measured synthesis duration: `raw_dur_s`.
  - Speed ratio: `ratio = raw_dur_s / target_dur_s`.
  - **Hard Intelligibility Cap (1.45×)**:
    - If `ratio <= 1.45`: Fit duration with Rubber Band R3:
      ```bash
      rubberband-r3 -3 -D <target_sec> --formant input.wav output_synced.wav
      ```
    - If `ratio > 1.45`: Automatically invoke Gemini to generate a more concise spoken Khmer rephrase while preserving core meaning, then re-synthesize (up to 2 retries).
    - If speech still exceeds 1.45× after retries: Clamp time compression at `1.45x` and flag the cue as a **timing overrun / unresolved fit** in the QA report rather than cutting off speech or silently bleeding into the next speaker's turn.
  - **Important Technical Limitation**: Subtitle timing matches the on-screen visual subtitle window. It does **not** guarantee exact frame-level mouth lip-sync (which requires facial visual phoneme tracking).

### Stage 7: Studio Audio Overlay & NVENC Video Assembly
- **Specification**:
  - Background stem (`no_vocals.wav`): set to `-3.5 dB` starting gain (adjusted as needed based on track energy).
  - Dialogue stem: normalized and placed at exact cue `start_s` timestamps.
  - Final mix checks:
    - Peak amplitude checked for digital clipping (True Peak < 0.98 / 0 dBFS).
    - Overlap check: Ensure adjacent dialogue cues do not unintentionally overlap (> 0.15s).
    - Silence check: Ensure unexpected prolonged silences (> 8.0s) during dialogue sections are flagged.
  - Video encoder: `h264_nvenc` (preset `p4`, cq `22`, 30 fps) at native movie resolution.
  - Output verified with `ffprobe` for stream integrity, readability, and duration accuracy (+/- 0.5s of target).

---

## 📊 Quality Verification Checklist

### Automated Pipeline Gates (Verified by Pipeline Engine)
- [ ] **Cue ID Parity**: 100% of extracted visual OCR cues have corresponding validated translations and synthesized speech.
- [ ] **Timestamp Locking**: All speech placements use visual OCR millisecond timestamps; no synthetic timestamp drift.
- [ ] **Intelligibility Speed Ceiling**: Rubber Band compression strictly capped at `<= 1.45x`; overruns flagged.
- [ ] **Audio Mix Safety**: True Peak <= -0.2 dBFS; zero digital hard-clipping.
- [ ] **Media Integrity**: Container duration matches target (within +/- 0.5s) and video stream is decodable.

### Human Listening & Visual Review Gates (Must Be Evaluated by Reviewer)
- [ ] **Visual Subtitle Alignment**: Check that speech begins naturally when actor begins speaking and on-screen subtitle appears.
- [ ] **Dialogue Completeness**: Review flagged audio passages (`audio_speech_without_ocr`) to confirm whether unsubtitled speech was present and whether it requires manual line insertion.
- [ ] **Actor Voice Authenticity**: Listen to voice timbre, emotion, and character-gender match across all scenes.
- [ ] **Soundtrack Balance**: Confirm that background music and sound effects (fights, door slams, ambiances) remain audible and dynamic behind the dialogue.
- [ ] **Khmer Drama Flow**: Confirm natural cadence, correct drama pronouns, and conversational particles in context.


## Movie 19 regression repair — review pending

The previous V2 samples are not accepted masters. Scene text and OCR jitter produced false dialogue, overlaps, and clipping. The controlled regression sample is source Movie 19 at 00:14.9–01:05; full-movie production remains on hold.

- Track subtitle observations across frames, respecting blanks; flag single-observation cues for review.
- Movie 19 uses its verified 1060–1380 region plus centered-box and minimum-height filtering. These geometry settings are movie-specific, not a general guarantee.
- Keep both subtitle positions. Visually review scene text, phone-message overlays, OCR variants, and speaker turns before synthesis.
- Supply translation duration budgets. Validate speaking-turn references before reuse; the earlier male reference was a title-card interval. The review scene uses separate male lead, older manager, female lead, and colleague references.
- Trim only edge silence. Reject unresolved duration overruns after bounded shortening attempts. Never treat a logged overlap as a passed check.
- Mix final stems in floating point and reduce gain if necessary to retain peak headroom before PCM export.
- Report the rendered wording, timing checks, and listening-review limitations.

Regression tests: `python -m unittest test_dialogue_quality`. The new review scene is separate from earlier samples.

### Antigravity handoff

The user stopped rendering and requested code-only completion. No final quality-approved render is claimed.

- Validate inputs without loading the speech model: `.\.venv\Scripts\python.exe render_review_scene.py`
- Run regression tests: `.\.venv\Scripts\python.exe -m unittest test_dialogue_quality`
- Explicitly generate the review sample: `.\.venv\Scripts\python.exe render_review_scene.py --render`
- Inputs and review notes: `10msample/movie19_review_v3/`. The 11 reviewed turns include the spoken phone-message reply 我不知道啊. Visual message filtering alone cannot establish that text is unspoken.
- Output: `10msample/movie19_review_v3/movie19_15s-65s_review_v3.mp4` (source starts at 14.9s).
- Failed timing checks write `scene_report.json` and block rendering. Do not bypass these checks or increase the 1.45x speed limit. Adjust the indicated wording or verify source boundaries, then retry.
- Cached speech is tied to cue content, selected voice-reference bytes, source-video bytes, and processing code. Only successful, readable audio is reused.
- Movie 19 subtitle geometry/style is calibrated for this source. Other movies still need their own review before full batch production. Brief ASR-only vocalizations and background-colleague identities remain listening-review items.
