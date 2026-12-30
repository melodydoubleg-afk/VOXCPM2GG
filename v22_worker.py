"""Isolated local inference workers for v22."""
from pathlib import Path
import json
import sys
import numpy as np
import soundfile as sf


def acoustic(wav, cues, out):
    from funasr_worker import fast_import_funasr, run_funasr
    funasr = fast_import_funasr()
    # Preserve timestamps before the existing sentence formatter discards them.
    base = funasr.AutoModel

    class TimestampModel(base):
        def generate(self, *args, **kwargs):
            rows = super().generate(*args, **kwargs)
            sentences = rows[0]["sentence_info"]
            tokens = []
            for s in sentences:
                chars = [x for x in s["text"] if x.isalnum()]
                times = s.get("timestamp", [])
                if len(chars) == len(times):
                    tokens.extend([ch, int(a)/1000, int(b)/1000, int(s.get("spk", -1))]
                                  for ch, (a,b) in zip(chars, times))
            (out/"tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf8")
            return rows

    funasr.AutoModel = TimestampModel
    try:
        run_funasr(str(wav), str(out/"sentences.json"), batch_size_s=60)
    finally:
        funasr.AutoModel = base
    audio, rate = sf.read(wav, dtype="float32")
    assert rate == 16000 and audio.ndim == 1
    path = Path.home()/".cache/modelscope/models/iic--speech_campplus_sv_zh-cn_16k-common/snapshots/master"
    model = base(model=str(path), device="cuda", disable_update=True, disable_pbar=True)
    vectors = []
    for c in cues:
        x = audio[int(c["start"]*rate):int(c["end"]*rate)]
        if len(x) < 4000:
            vectors.append(np.zeros(192))
            continue
        v = model.generate(input=[x])[0]["spk_embedding"].detach().cpu().numpy().reshape(-1)
        vectors.append(v / max(np.linalg.norm(v), 1e-8))
    np.save(out/"voices.npy", np.stack(vectors))


if __name__ == "__main__":
    mode, clip, wav, out = sys.argv[1:]
    out = Path(out)
    cues = json.loads((out/"baseline.json").read_text(encoding="utf8"))["cues"]
    if mode == "audio":
        acoustic(wav, cues, out)
    else:
        from avsd_movie_diarizer import run_arcface_and_lrasd_stage
        run_arcface_and_lrasd_stage(clip, wav, cues, str(out))
