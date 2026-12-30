"""V22.2 isolated take generation. Requests explicitly list new takes, never old TTS paths."""
from pathlib import Path
from itertools import groupby
import json,sys
import numpy as np
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from collections import deque

def write_take(path,x):
    if not np.isfinite(x).all() or len(x)<2400:
        raise ValueError("Invalid take "+path)
    temp=Path(path).with_suffix(".pending.wav")
    sf.write(temp,x,48000,subtype="FLOAT")
    temp.replace(path)

def synthesize(request,solo=False):
    import torch
    from voxcpm import VoxCPM
    from voxcpm2_turbo import VoxCPM2TurboEngine
    torch.manual_seed(2240+int(solo))
    model=VoxCPM.from_pretrained("ravuthz/VoxCPM2-khmer",load_denoiser=False,optimize=False,local_files_only=True)
    steps=18 if solo else 14
    cfg=1.95 if solo else 2.05
    size=1 if solo else 4
    writes=deque()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as pool:
        if not solo:
            engine=VoxCPM2TurboEngine(model,batch_size=size,max_cache_len=1024,inference_timesteps=steps,cfg_value=cfg,use_cudagraphs=True)
        requests=sorted(request,key=lambda x:(x["ref"],len(x["text"])))
        count=0
        for ref,items in groupby(requests,key=lambda x:x["ref"]):
            cache=model.tts_model.build_prompt_cache(reference_wav_path=ref,trim_silence_vad=False)
            if not solo:
                engine.build_voice_prefix_kv(cache)
            batch=list(items)
            for j in range(0,len(batch),size):
                chunk=batch[j:j+size]
                kw=dict(inference_timesteps=steps,cfg_value=cfg,min_len=2,max_len=100,retry_badcase=True,retry_badcase_max_times=2,retry_badcase_ratio_threshold=6.)
                if solo:
                    waveforms=[model.tts_model.generate_with_prompt_cache(target_text=chunk[0]["text"],prompt_cache=cache,**kw)[0]]
                else:
                    waveforms=engine.generate_batch_mixed(items=[(x["text"],cache) for x in chunk],**kw)
                for item,t in zip(chunk,waveforms,strict=True):
                    x=t.detach().float().cpu().numpy().reshape(-1).copy()
                    writes.append(pool.submit(write_take,item["path"],x))
                    if len(writes)>=12:writes.popleft().result()
                count+=len(chunk)
                if count%20<4 or j+size>=len(batch):
                    print("Generated",count,"of",len(request),"single" if solo else "same voice",Path(ref).stem,flush=True)

        for write in writes:write.result()

if __name__=="__main__":
    synthesize(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")),"--solo" in sys.argv)


