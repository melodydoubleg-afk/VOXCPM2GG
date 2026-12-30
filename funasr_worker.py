"""
FunASR Paraformer-ZH Sentence Info & Diarization Worker (v5.1)
Transcribes and segments spoken Mandarin into punctuated sentence cues with CAM++ speaker IDs.
"""

import sys
import os
import json
import argparse
import time
import pkgutil


def fast_import_funasr():
    """Skip scanning unused funasr models/datasets during package import (~48s -> ~4s)."""
    if "funasr" in sys.modules:
        return sys.modules["funasr"]
    orig_walk = pkgutil.walk_packages
    _keep = (
        "funasr.auto", "funasr.utils", "funasr.register", "funasr.frontends",
        "funasr.tokenizer", "funasr.models.paraformer", "funasr.models.bicif_paraformer",
        "funasr.models.sanm", "funasr.models.fsmn_vad_streaming", "funasr.models.ct_transformer",
        "funasr.models.campplus", "funasr.models.eres2net", "funasr.models.transformer",
        "funasr.models.conformer", "funasr.models.specaug", "funasr.models.encoder",
        "funasr.models.decoder", "funasr.models.ctc", "funasr.models.loss", "funasr.layers",
    )
    _skip = ("funasr.datasets", "funasr.bin", "funasr.train_utils", "funasr.schedulers")

    def _fast_walk(path=None, prefix="", onerror=None):
        for info in orig_walk(path, prefix, onerror):
            n = info.name
            if any(n == s or n.startswith(s + ".") for s in _skip):
                continue
            if n == "funasr.models" or n.startswith("funasr.models."):
                if any(n == k or n.startswith(k + ".") or k.startswith(n + ".") for k in _keep):
                    yield info
            else:
                yield info

    pkgutil.walk_packages = _fast_walk
    try:
        import funasr as _funasr_mod
        return _funasr_mod
    finally:
        pkgutil.walk_packages = orig_walk


def run_funasr(audio_path, out_json_path, batch_size_s=300):
    t0 = time.time()
    fast_import_funasr()
    from funasr import AutoModel
    vad_dir = os.path.join(os.path.expanduser("~"), r".cache\modelscope\models\iic--speech_fsmn_vad_zh-cn-16k-common-pytorch\snapshots\master")
    spk_dir = os.path.join(os.path.expanduser("~"), r".cache\modelscope\models\iic--speech_campplus_sv_zh-cn_16k-common\snapshots\master")
    local_para = os.path.join(os.path.expanduser("~"), r".cache\huggingface\hub\models--funasr--paraformer-zh\snapshots\d7811ee3ac581fbcfdeb37c98c6ba674028433dc")
    local_punc = os.path.join(os.path.expanduser("~"), r".cache\huggingface\hub\models--funasr--ct-punc\snapshots\d0e55e2b8722a78b63705ff443d09c4f86e5d750")
    para_src = local_para if os.path.isdir(local_para) else "funasr/paraformer-zh"
    punc_src = local_punc if os.path.isdir(local_punc) else "funasr/ct-punc"
    hub_kw = {} if (os.path.isdir(local_para) and os.path.isdir(local_punc)) else {"hub": "hf"}

    print(f"[FunASR] Initializing Paraformer-ZH + CT-Punc + FSMN-VAD + CAM++...", flush=True)
    # Guard FunASR ClusterBackend/UmapHdbscan against torch.Tensor input when VAD segments >= 2048 (full movies)
    try:
        import numpy as _np
        import torch as _torch
        from funasr.models.campplus import cluster_backend as _cb_mod

        if not getattr(_cb_mod, "_numpy_compat_patched", False):
            _orig_fwd = _cb_mod.ClusterBackend.forward
            _orig_umap = _cb_mod.UmapHdbscan.__call__

            def _to_np_f32(x):
                if _torch.is_tensor(x):
                    return x.detach().cpu().numpy().astype(_np.float32)
                return _np.asarray(x, dtype=_np.float32)

            def _safe_umap(self, X):
                lbls = _np.asarray(_orig_umap(self, _to_np_f32(X)))
                if len(lbls) and _np.any(lbls < 0):
                    lbls = _np.where(lbls < 0, 0, lbls)
                return lbls

            def _safe_fwd(self, X, **params):
                labels = _orig_fwd(self, _to_np_f32(X), **params)
                labels = _np.asarray(labels)
                if len(labels) and _np.any(labels < 0):
                    labels = _np.where(labels < 0, 0, labels)
                return labels

            _cb_mod.UmapHdbscan.__call__ = _safe_umap
            _cb_mod.ClusterBackend.forward = _safe_fwd
            _cb_mod._numpy_compat_patched = True
    except Exception as _patch_err:
        print(f"[FunASR] ClusterBackend compat patch warning: {_patch_err}", flush=True)

    model = AutoModel(
        model=para_src,
        vad_model=vad_dir,
        punc_model=punc_src,
        spk_model=spk_dir,
        device="cuda",
        disable_update=True,
        disable_pbar=True,
        **hub_kw,
    )
    print(f"[FunASR] Model loaded in {time.time()-t0:.2f}s", flush=True)

    t1 = time.time()
    res = model.generate(input=audio_path, batch_size_s=batch_size_s)
    raw_sents = res[0].get("sentence_info", [])
    print(f"[FunASR] Generated {len(raw_sents)} sentences in {time.time()-t1:.2f}s", flush=True)

    formatted_sents = []
    for idx, s in enumerate(raw_sents):
        ts_list = s.get("timestamp", [])
        if ts_list and len(ts_list) >= 2:
            # Split whenever there is a >350ms gap between characters inside one sentence
            text = str(s.get("text", "")).strip()
            # Map characters (ignoring punctuation) to timestamps
            import re
            clean_chars = [ch for ch in text if not re.match(r"[\s，。！？、；：""''（）《》…—,.!?;:\"'()\-]", ch)]
            if len(clean_chars) == len(ts_list):
                # Find gap indices where ts_list[i][0] - ts_list[i-1][1] >= 400 (400ms silence inside sentence!)
                sub_start_ms = float(ts_list[0][0])
                sub_chars = []
                char_idx = 0
                for ch in text:
                    is_punc = bool(re.match(r"[\s，。！？、；：""''（）《》…—,.!?;:\"'()\-]", ch))
                    if not is_punc and char_idx > 0:
                        gap_ms = float(ts_list[char_idx][0]) - float(ts_list[char_idx - 1][1])
                        dur_so_far_ms = float(ts_list[char_idx - 1][1]) - sub_start_ms
                        if gap_ms >= 380.0 and dur_so_far_ms >= 450.0 and len("".join(sub_chars).strip()) >= 1:
                            sub_end_ms = float(ts_list[char_idx - 1][1])
                            s_sec = round(sub_start_ms / 1000.0, 3)
                            e_sec = round(sub_end_ms / 1000.0, 3)
                            formatted_sents.append({
                                "id": len(formatted_sents) + 1,
                                "start": s_sec,
                                "end": e_sec,
                                "duration": round(e_sec - s_sec, 3),
                                "text": "".join(sub_chars).strip(),
                                "spk_id": int(s.get("spk", 0)) if s.get("spk") is not None else 0,
                            })
                            sub_start_ms = float(ts_list[char_idx][0])
                            sub_chars = []
                    sub_chars.append(ch)
                    if not is_punc:
                        char_idx += 1
                if "".join(sub_chars).strip():
                    sub_end_ms = float(ts_list[-1][1])
                    s_sec = round(sub_start_ms / 1000.0, 3)
                    e_sec = round(sub_end_ms / 1000.0, 3)
                    formatted_sents.append({
                        "id": len(formatted_sents) + 1,
                        "start": s_sec,
                        "end": e_sec,
                        "duration": round(e_sec - s_sec, 3),
                        "text": "".join(sub_chars).strip(),
                        "spk_id": int(s.get("spk", 0)) if s.get("spk") is not None else 0,
                    })
                continue

        start_sec = round(float(s["start"]) / 1000.0, 3)
        end_sec = round(float(s["end"]) / 1000.0, 3)
        text = str(s.get("text", "")).strip()
        spk = s.get("spk", 0)
        formatted_sents.append({
            "id": len(formatted_sents) + 1,
            "start": start_sec,
            "end": end_sec,
            "duration": round(end_sec - start_sec, 3),
            "text": text,
            "spk_id": int(spk) if spk is not None else 0
        })

    try:
        import torch as _t_cleanup
        del model
        if _t_cleanup.cuda.is_available():
            _t_cleanup.cuda.empty_cache()
    except Exception:
        pass

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(formatted_sents, f, ensure_ascii=False, indent=2)

    print(f"[FunASR] Saved {len(formatted_sents)} sentences to {out_json_path}")
    return formatted_sents


def main():
    parser = argparse.ArgumentParser(description="FunASR Paraformer-ZH Sentence Worker")
    parser.add_argument("--audio", required=True, help="Path to input 16k mono vocals.wav")
    parser.add_argument("--out", required=True, help="Path to output JSON")
    parser.add_argument("--batch_size_s", type=int, default=300, help="Batch size in seconds")
    args = parser.parse_args()

    run_funasr(args.audio, args.out, batch_size_s=args.batch_size_s)


if __name__ == "__main__":
    main()
