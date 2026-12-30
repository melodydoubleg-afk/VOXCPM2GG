from pathlib import Path
import sys
import json
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from funasr_worker import fast_import_funasr

def check(w):
    torch.set_num_threads(3)
    fast_import_funasr()
    from funasr import AutoModel
    m=AutoModel(model=str(Path.home()/".cache/modelscope/models/iic--speech_campplus_sv_zh-cn_16k-common/snapshots/master"),device="cpu",disable_update=True,disable_pbar=True)
    def vector(path):
        a,s=sf.read(path,dtype="float32")
        if a.ndim>1:a=a.mean(axis=1)
        a=resample_poly(a,16000,s)
        x=m.generate(input=[a])[0]["spk_embedding"].detach().cpu().numpy().ravel()
        return x/max(np.linalg.norm(x),1e-9)
    takes=json.loads((w/"chosen_v222.json").read_text(encoding="utf8"))
    refs={p:vector(p) for p in sorted({x["ref"] for x in takes})}
    embeddings=[vector(w/"audio_v222"/f'{t["id"]:04d}_placed.wav') for t in takes]
    out=[]
    for i,(t,v) in enumerate(zip(takes,embeddings)):
        scores={}
        for p,r in refs.items():
            peers=[x for j,x in enumerate(embeddings) if i!=j and takes[j]["ref"]==p and takes[j]["seconds"]>=.7]
            centroid=np.mean(peers,axis=0) if peers else r
            scores[p]=float(v@(centroid/max(np.linalg.norm(centroid),1e-9)))
        best=max(scores,key=scores.get)
        out.append(dict(id=t["id"],expected=Path(t["ref"]).stem,match=Path(best).stem,cosine=round(scores[t["ref"]],3),margin=round(scores[best]-scores[t["ref"]],3),ref_cos=round(float(v@refs[t["ref"]]),3)))
    (w/"voice_verification.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print("Outliers",[(c["id"],c["match"],c["margin"])for c in out if c["match"]!=c["expected"]])
if __name__=="__main__":check(Path(sys.argv[1]))
