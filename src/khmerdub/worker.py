"""V22004 isolated take generation. Requests explicitly list new takes, never old TTS paths."""
from pathlib import Path
from itertools import groupby
import json,sys
import numpy as np
import soundfile as sf

def synthesize(request,solo=False,model=None):
    import torch
    from voxcpm import VoxCPM
    from voxcpm2_turbo import VoxCPM2TurboEngine
    torch.manual_seed(225 if Path(request[0]['path']).name.endswith('_rescue.wav') else 222+int(solo))
    if model is None:model=VoxCPM.from_pretrained("ravuthz/VoxCPM2-khmer",load_denoiser=False,optimize=False,local_files_only=True)
    steps=18 if solo else 14
    cfg=1.95 if solo else 2.05
    size=1 if Path(request[0]['path']).name.endswith('_rescue.wav') else 4
    with torch.inference_mode():
        engine=VoxCPM2TurboEngine(model,batch_size=size,max_cache_len=1024,inference_timesteps=steps,cfg_value=cfg,use_cudagraphs=True)
        requests=sorted(request,key=lambda x:(x["ref"],len(x["text"])))
        count=0
        for ref,items in groupby(requests,key=lambda x:x["ref"]):
            cache=model.tts_model.build_prompt_cache(reference_wav_path=ref,trim_silence_vad=False)
            engine.build_voice_prefix_kv(cache)
            batch=list(items)
            for j in range(0,len(batch),size):
                chunk=batch[j:j+size]
                kw=dict(inference_timesteps=steps,cfg_value=cfg,min_len=2,max_len=100,retry_badcase=True,retry_badcase_max_times=2,retry_badcase_ratio_threshold=6.)
                # Only targeted rescue jobs use singleton inference.
                waveforms=engine.generate_batch_mixed(items=[(x["text"],cache) for x in chunk],**kw)
                for item,t in zip(chunk,waveforms):
                    x=t.detach().float().cpu().numpy().reshape(-1)
                    if not np.isfinite(x).all() or len(x)<2400:
                        raise ValueError("Invalid take "+item["path"])
                    sf.write(item["path"],x,48000,subtype="FLOAT")
                count+=len(chunk)
                if count%20<4 or j+size>=len(batch):
                    print("Generated",count,"of",len(request),"single" if size==1 else "same voice",Path(ref).stem,flush=True)


import subprocess,atexit,time
worker=None
def start():
    global worker
    if worker is None:
        worker=subprocess.Popen([sys.executable,'-B','-u','-m','src.khmerdub.worker'],cwd=Path(__file__).resolve().parents[2],stdin=subprocess.PIPE,text=True,encoding='utf8')
def generate(p,solo):
    start()
    done=p.with_suffix('.ready')
    done.unlink(missing_ok=True)
    worker.stdin.write(json.dumps([str(p),solo])+'\n')
    worker.stdin.flush()
    while not done.exists():
        if worker.poll() is not None:raise RuntimeError("TTS worker exited")
        time.sleep(.15)
def stop():
    global worker
    if worker:
        if worker.poll() is None:worker.stdin.close()
        worker.wait()
        worker=None
atexit.register(stop)
if __name__=='__main__':
    import torch
    from voxcpm import VoxCPM
    torch.manual_seed(222)
    model=VoxCPM.from_pretrained("ravuthz/VoxCPM2-khmer",load_denoiser=False,optimize=False,local_files_only=True)
    for line in sys.stdin.buffer:
        name,solo=json.loads(line)
        p=Path(name)
        synthesize(json.loads(p.read_text('utf8')),solo,model)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        p.with_suffix('.ready').touch()

