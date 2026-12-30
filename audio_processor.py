"""
Lightweight Broadcast Audio Processor
=====================================
Clean, dedicated audio mastering and formant-preserving time stretching.
Removes single-pass loudnorm edge pumping and applies DC removal + smooth cosine fades.
"""

import os
import shutil
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

RUBBERBAND = shutil.which("rubberband-r3") or shutil.which("rubberband") or "rubberband"
_HP_80 = butter(2, 80.0, btype="highpass", fs=48000, output="sos")
_HP_100 = butter(2, 100.0, btype="highpass", fs=48000, output="sos")


def clean_speech_edges(wav: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Remove DC offset, trim low-level AudioVAE edge buzz, and apply 18ms raised-cosine fades."""
    x = np.asarray(wav, dtype=np.float64).squeeze().copy()
    if len(x) == 0:
        return x.astype(np.float32)

    x -= float(np.mean(x))
    win = max(1, int(0.02 * sr))
    n_w = len(x) // win
    if n_w >= 2:
        rms_w = np.sqrt(np.mean(x[: n_w * win].reshape(n_w, win) ** 2, axis=1))
        pk_rms = float(np.max(rms_w))
        act = np.flatnonzero(rms_w > max(0.0020, pk_rms * 0.022))
        if len(act):
            s_i = max(0, int(act[0]) * win - int(0.055 * sr))
            e_i = min(len(x), (int(act[-1]) + 1) * win + int(0.085 * sr))
            x = x[s_i:e_i].copy()

    edge_f = min(int(0.018 * sr), len(x) // 4)
    if edge_f > 4:
        tc = np.linspace(0.0, np.pi, edge_f, dtype=np.float64)
        fin = 0.5 * (1.0 - np.cos(tc))
        x[:edge_f] *= fin
        x[-edge_f:] *= fin[::-1]
    return x.astype(np.float32)


def master_dialogue_segment(raw_wav: str, mastered_wav: str, is_female: bool):
    """
    Applies clean highpass filtering, active-speech RMS leveling, and smooth edge fades
    without single-pass loudnorm edge pumping.
    """
    if is_female:
        # Pad 30ms silence around RubberBand pitch shift to prevent edge artifacts
        data, sr = sf.read(raw_wav, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        pad = np.zeros(int(0.03 * sr), dtype=np.float32)
        padded = np.concatenate([pad, data, pad])
        af = (
            "rubberband=pitch=1.03:formant=shifted:window=standard,"
            "highpass=f=100,"
            "equalizer=f=3200:t=q:w=1.2:g=2.2,"
            "equalizer=f=7500:t=q:w=1.0:g=1.8"
        )
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-af", af, "-ar", "48000", "-ac", "1", "-f", "f32le", "pipe:1"],
            input=padded.astype("<f4").tobytes(),
            capture_output=True,
            check=True,
        )
        x = np.frombuffer(res.stdout, dtype="<f4").copy()
        trim_pad = int(0.03 * 48000)
        if len(x) > 2 * trim_pad + 480:
            x = x[trim_pad : len(x) - trim_pad]
    else:
        data, sr = sf.read(raw_wav, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != 48000:
            res = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-ar", "48000", "-ac", "1", "-f", "f32le", "pipe:1"],
                input=data.astype("<f4").tobytes(),
                capture_output=True,
                check=True,
            )
            x = np.frombuffer(res.stdout, dtype="<f4").copy()
        else:
            x = data.copy()
        if len(x) > 512:
            x = sosfiltfilt(_HP_80, x.astype(np.float64)).astype(np.float32)

    x = clean_speech_edges(x, sr=48000).astype(np.float64)
    abs_x = np.abs(x)
    active = x[abs_x > max(0.004, float(np.max(abs_x)) * 0.06)] if len(x) else x
    rms = float(np.sqrt(np.mean(active ** 2))) if len(active) > 400 else (float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0)
    if rms > 1e-5:
        gain = float(np.clip(0.145 / rms, 0.35, 2.5))
        x = x * gain
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.84:
        x = np.tanh(x / peak * 1.15) / np.tanh(1.15) * 0.84

    sf.write(mastered_wav, x.astype(np.float32), 48000)


def stretch_audio_r3_duration(in_wav: str, out_wav: str, target_sec: float):
    """
    Time-stretches audio with Rubber Band R3 preserving formants.
    """
    cmd = [
        RUBBERBAND,
        "-3",
        "-D", f"{target_sec:.3f}",
        "--formant",
        in_wav,
        out_wav
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
