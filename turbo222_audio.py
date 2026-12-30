"""V22.2 take bank and acoustic checks. No implicit imports of legacy TTS caches."""
from pathlib import Path
import json,sys,subprocess,hashlib,unicodedata,re,math
from collections import defaultdict,Counter
import numpy as np
import soundfile as sf
from scipy import signal
SR=48000
ROOT=Path(__file__).resolve().parent

def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8")

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def normalize(t):
    return re.sub(r"\s+"," ",unicodedata.normalize("NFC",t).replace("\u200b","").replace("\ufeff","")).strip()

def request(c,root,n,ref,solo=False):
    text=normalize(c["khmer_spoken"])
    if not text: raise ValueError("Missing script")
    h=hashlib.sha256(ref.read_bytes()+text.encode()+str((n,solo,222)).encode()).hexdigest()[:14]
    return dict(id=c["id"],text=text,ref=str(ref),path=str(root/f'{c["id"]:04d}_{n}_{h}.wav'),take=n,solo=solo)

def batch(jobs,root,tag,solo=False):
    if not jobs:return
    p=root/(tag+".json")
    # Request manifests include reference audio, text, take and generation mode.
    if p.exists() and read(p)==jobs and all(Path(j['path']).exists() and sf.info(j['path']).frames>=2400 for j in jobs):
        print('Verified completed take batch',tag,len(jobs),flush=True)
        return
    save(p,jobs)
    from turbo222_worker import generate
    generate(p,solo)

def prepare(lines,root,refs):
    root.mkdir(parents=True,exist_ok=True)
    jobs=[request(c,root,n,refs[c["actor_role"]]) for c in lines for n in range(3 if c["actor_role"]=="HEROINE_FEMALE" else 2)]
    batch(jobs,root,"initial")
    return jobs

if __name__=="__main__":
    project=Path(sys.argv[1])
    lines=read(project/"edit.json")["lines"]
    refs={c["actor_role"]:ROOT/"references/_sanitized_v20"/(c["actor_role"]+"_v20clean.wav") for c in lines}
    prepare(lines,project/"takes",refs)

def db(x):
    return 20*math.log10(max(float(x),1e-8))

def frames(x,n=480):
    return x[:len(x)//n*n].reshape(-1,n)

def rms(a,axis=None):
    return np.sqrt(np.mean(np.square(a),axis=axis)+1e-15)

def edges(x):
    # Preserve all internal audio, including breaths. Look for silence only outside the take.
    level=rms(frames(x),1)
    ix=np.flatnonzero(level>max(.00048,np.quantile(level,.95)*.008))
    if len(ix)==0: raise ValueError("No detectable speech")
    return max(0,(ix[0]-3)*480),min(len(x),(ix[-1]+6)*480)

def fade(x):
    x=x.copy()
    n=min(len(x)//4,384)
    win=np.sin(np.linspace(0,np.pi/2,n))**2
    x[:n]*=win
    x[-n:]*=win[::-1]
    return x

def clean(x):
    y=signal.sosfiltfilt(signal.butter(2,65,btype="highpass",fs=SR,output="sos"),x)
    a,b=edges(y)
    # A steady reference room floor can outlast the last syllable.
    # Keep a 90/120 ms safety band around stronger content and all internal gaps.
    energy=rms(frames(y),1)
    high=np.flatnonzero(energy>max(.002,np.quantile(energy,.96)*.043))
    if len(high):
        a=max(a,(int(high[0])-9)*480)
        b=min(b,(int(high[-1])+13)*480)
    y=y[a:b]
    level=rms(frames(y),1)
    active=level[level>max(.0005,np.max(level)*.055)]
    gain=min(6,.117/max(.001,rms(active)),.73/max(.001,np.max(abs(y))))
    return fade(y*gain).astype("float32")

def features(x):
    f=frames(x)
    level=rms(f,1)
    active=level>max(.0007,np.quantile(level,.98)*.045)
    voiced=level[active]
    if len(voiced)<2: raise ValueError("silent")
    gap=int(np.diff(np.flatnonzero(active)).max()-1)
    # Spectral self-similarity and normalized autocorrelation are warning signals, not an ASR verdict.
    a=frames(x[::3],640).astype('float64')
    window=np.hanning(640)
    spec=np.abs(np.fft.rfft(a*window))[:,:320]
    bands=np.log1p(spec.reshape(len(a),32,10).mean(axis=2)*10)
    centered=bands-bands.mean(axis=0)
    z=centered/np.maximum(1e-6,np.linalg.norm(centered,axis=1,keepdims=True))
    similarity_matrix=z@z.T
    repeat=max([0.]+[float(np.max(np.convolve(np.diag(similarity_matrix,k=i),np.ones(5)/5,'valid'))) for i in range(6,len(a)-5)])
    corr=np.fft.irfft(np.abs(np.fft.rfft(a*window,n=1280))**2)
    corr/=np.maximum(corr[:,0:1],1e-7)
    peaks=np.argmax(corr[:,40:214],axis=1)+40
    periodic=(corr[np.arange(len(a)),peaks]>.4)&(rms(a,1)>np.max(level)*.10)
    pitch=16000/peaks[periodic]
    jumps=int(np.sum(abs(np.diff(np.log2(pitch)))>.65))
    # A single-sample impulse differs from its immediate neighbours in opposite directions.
    delta=np.diff(x)
    imp=np.minimum(abs(delta[:-1]),abs(delta[1:]))*(delta[:-1]*delta[1:]<0)
    return dict(seconds=round(len(x)/SR,4),peak_db=round(db(np.max(abs(x))),2),
        active_db=round(db(rms(voiced)),2),clip_samples=int((abs(x)>=.999).sum()),
        gap_ms=10*gap,speech_ms=len(voiced)*10,attack=round(db(rms(x[:480])/max(level)),2),
        tail=round(db(rms(x[-480:])/max(level)),2),impulse=round(float(np.max(imp)),3),
        f0=round(float(np.median(pitch)),1) if len(pitch) else 0,pitch_jumps=jumps,
        repeat=round(repeat,3),timbre=bands[rms(a,1)>.12*max(level)].mean(axis=0).tolist())

def rate_take(row):
    raw,sr=sf.read(row["path"],dtype='float32')
    if sr!=SR: raise ValueError(sr)
    a,b=edges(raw)
    y=clean(raw)
    feat=features(y)
    feat.update(raw_s=len(raw)/SR,raw_peak_db=round(db(max(abs(raw))),2),
                raw_clips=int(np.sum(abs(raw)>=.999)),raw_tail_db=round(db(rms(raw[-480:])/max(.0001,rms(raw))),1),
                leading_ms=round(a/48),trailing_ms=round((len(raw)-b)/48))
    return dict(row,**feat)

def warnings(t):
    flags=[]
    if t["raw_clips"] or t["clip_samples"]: flags.append("clip")
    if t["raw_tail_db"]>-15 or t["tail"]>-18:flags.append("active_end")
    if t["attack"]>-12:flags.append("active_start")
    if t["gap_ms"]>max(240,t["seconds"]*180):flags.append("pause")
    if t["repeat"]>.82:flags.append("possible_repeat")
    if t["pitch_jumps"]>max(2,t["seconds"]*2):flags.append("pitch_jump")
    if t["impulse"]>.18:flags.append("impulse")
    if t["active_db"] < -25 or t["active_db"]>-12:flags.append("level")
    if t["speech_ms"]<max(110,22*len(t["text"].strip())):flags.append("short_speech")
    if t["seconds"]>max(1.12,len(t["text"])*.155):flags.append("long_take")
    return flags

_measurements={}
def analyze(jobs):
    from concurrent.futures import ThreadPoolExecutor
    def one(row):
        try:
            import copy
            p=Path(row["path"])
            key=(str(p.resolve()),hashlib.sha256(p.read_bytes()).digest(),row['text'],row['solo'])
            if key not in _measurements:_measurements[key]=rate_take(row)
            return copy.deepcopy(_measurements[key])
        except (ValueError,RuntimeError,IndexError):
            return None
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [r for r in pool.map(one,jobs) if r is not None]

def choose(lines,takes,total,overrides=None):
    refs=defaultdict(list)
    byid=defaultdict(list)
    for t in takes:
        refs[t["ref"]].append(t["timbre"])
        byid[t["id"]].append(t)
    chosen=[]
    for i,c in enumerate(lines):
        rows=byid[c["id"]]
        if not rows: raise ValueError(f"No valid take for {c['id']}")
        limit=min(total,lines[i+1]["start"] if i+1<len(lines) else total,c['end']+.68)-c["start"]
        limit=max(.25,limit-.018)
        for t in rows:
            f=warnings(t)
            center=np.median(refs[t["ref"]],axis=0)
            similarity=float(np.dot(center,t["timbre"])/(np.linalg.norm(center)*np.linalg.norm(t["timbre"])+1e-9))
            t["spectral_similarity"]=round(similarity,4)
            if similarity<.89: f.append("timbre_outlier")
            others=[x["seconds"] for x in rows if x["text"]==t["text"]]
            median=np.median(others)
            t["flags"]=f
            costs=dict(active_end=35,active_start=8,clip=30,level=5,possible_repeat=13,impulse=15,
                       pitch_jump=5,short_speech=15,pause=12,long_take=8,timbre_outlier=5)
            t["score"]=round(float(sum(costs[k] for k in f)+10*(1-similarity)+
                2.2*abs(math.log(t["seconds"]/median)) + 14*max(0,t["seconds"]-limit*1.025)
                + max(0,t['gap_ms']-100)*.012 + max(0,t["raw_tail_db"]+28)*.05),4)
            t["budget"]=round(limit,3)
        best=min(rows,key=lambda t:t["score"])
        if overrides and str(c['id']) in overrides:
            best=next(x for x in rows if Path(x['path']).name==overrides[str(c['id'])])
        chosen.append(best)
    return chosen

def plan(lines,best,total):
    """Minimize onset drift and compression with hard no-cropping and rate bounds."""
    from scipy.optimize import linprog
    n=len(lines)
    # Variables per cue: placement, early, late, ordinary shortening, extra shortening, large drift.
    cost=[];bounds=[];eq=[];target=[];ub=[];limit=[]
    for j,(c,t) in enumerate(zip(lines,best)):
        k=j*6
        d=t["seconds"]
        cap=d-d/1.10
        cost.extend([0,1.1,1,.75,3.5,9])
        bounds.extend([(0,None),(0,.14),(0,None),(0,cap),(0,d/1.10-d/1.15),(0,None)])
        a=np.zeros(6*n);a[k:k+3]=[1,1,-1]
        eq.append(a);target.append(c["start"]-t.get("onset",.026))
        a=np.zeros(6*n);a[k+2]=1;a[k+5]=-1;ub.append(a);limit.append(.15)
        a=np.zeros(6*n);a[k]=1;a[k+3:k+5]=-1
        if j<n-1:a[k+6]=-1
        ub.append(a);limit.append((0 if j<n-1 else total)-d-.022)
    sol=linprog(cost,A_eq=eq,b_eq=target,A_ub=ub,b_ub=limit,bounds=bounds,method="highs")
    if not sol.success:raise ValueError("Speech does not fit. Shorten the flagged lines before rendering.")
    return [(round(float(x[0]),5),min(1.15,round(float(t["seconds"]/(t["seconds"]-x[3]-x[4])),5))) for x,t in zip(sol.x.reshape(n,6),best)]

def fit(x,speed):
    if speed<1.002:return x
    # Pad before stretching so short final consonants cannot fall in a filter flush.
    padded=np.pad(x,(4800,7200))
    cmd=["ffmpeg","-v","error","-f","f32le","-ar","48000","-ac","1","-i","pipe:0",
         "-af",f"rubberband=tempo={speed}:pitch=1:formant=preserved:transients=mixed:window=standard",
         "-f","f32le","pipe:1"]
    # Legacy run() patch assumes interleaved stereo. Keep the mono stream isolated.
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
        data,err=proc.communicate(padded.astype("<f4").tobytes())
        if proc.returncode: raise RuntimeError(err.decode(errors="replace"))
    y=np.frombuffer(data,dtype="<f4")
    a,b=edges(y)
    return fade(y[a:b])

def load_takes(root):
    return [r for f in sorted(root.glob("*.json")) if f.name.startswith(("initial","retry","repair","shorter"))
            for r in read(f) if Path(r["path"]).exists()]

def score_project(project):
    lines=read(project/"edit.json")["lines"]
    root=project/"takes"
    takes=analyze(load_takes(root))
    overrides=read(project/"picks.json") if (project/"picks.json").exists() else {}
    best=choose(lines,takes,300,takes and overrides)
    placements=plan(lines,best,300)
    save(project/"analysis.json",takes)
    save(project/"best.json",best)
    for c,x,(start,speed) in zip(lines,best,placements):
        if x["flags"] or abs(start-c["start"])>.16 or speed>1.1:
            print(c["id"],x["text"],x["seconds"],round(x["budget"],2),x["flags"],round(start-c["start"],2),speed)
    print("Summary",len(takes),len(lines),Counter(flag for t in best for flag in t["flags"]))
    return lines,best,placements

def resample_bed(bgm):
    z,s=sf.read(bgm,dtype="float32",always_2d=True)
    if s!=SR:z=signal.resample_poly(z,SR,s,axis=0)
    if z.shape[1]==1:z=np.repeat(z,2,axis=1)
    return z

def mix(voices,bgm):
    from scipy.ndimage import gaussian_filter1d,maximum_filter1d
    bed=resample_bed(bgm)[:len(voices)]
    if len(bed)<len(voices):bed=np.pad(bed,((0,len(voices)-len(bed)),(0,0)))
    # Reduce isolated low-energy separator fizz during pauses without gating the dialogue.
    env=rms(frames(bed.mean(axis=1)),1)
    activity=maximum_filter1d(rms(frames(voices),1),size=14)
    gain=.52*np.clip(env/.018,.14,1.)*(1-.55*np.clip(activity/.042,0,1))
    gain=gaussian_filter1d(gain,5)
    bed*=np.interp(np.arange(len(voices)),np.arange(len(gain))*480+240,gain).astype("float32")[:,None]
    y=voices[:,None]+bed
    # Smooth linked limiter with headroom for reconstruction and AAC.
    peak=np.max(abs(y),axis=1)
    peaks=maximum_filter1d(np.max(frames(peak),axis=1),size=13)
    reduction=gaussian_filter1d(np.minimum(1,.71/np.maximum(peaks,.001)),2)
    y*=np.interp(np.arange(len(y)),np.arange(len(reduction))*480+240,reduction).astype('float32')[:,None]
    y*=min(1,.74/max(.001,np.max(abs(y))))
    return y,bed

def render(lines,selected,duration,bgm_wav,work_dir,ranges=None):
    import csv
    root=Path(work_dir)
    out=root/"audio_v222"
    out.mkdir(exist_ok=True)
    processed=[]
    for c,t in zip(lines,selected):
        raw,rate=sf.read(t["path"],dtype="float32")
        if rate!=SR or t["id"]!=c["id"]:raise ValueError("Mismatched take")
        trim=(ranges or {}).get(Path(t['path']).name)
        if trim:
            # A listening decision must identify the exact file and a silence
            # between speech and a separate unwanted false start.
            a,b=[int(round(t0*SR)) for t0 in trim]
            for edge in (a,b):
                if 0<edge<len(raw) and rms(raw[max(0,edge-480):edge+480])>max(.004,rms(raw)*.15):
                    raise ValueError(f"Unsafe edit on {c['id']} at {edge/SR}s")
            raw=raw[a:b]
        y=clean(raw)
        t["seconds"]=round(len(y)/SR,5)
        t["listening_range"]=trim
        active=rms(frames(y),1)
        t["onset"]=float(np.flatnonzero(active>max(.002,max(active)*.035))[0]*.01)
        processed.append(y)
    slots=plan(lines,selected,duration)
    voices=np.zeros(int(round(SR*duration)),dtype="float32")
    prior=0
    qc=[]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        fitted=list(pool.map(fit,processed,[s[1] for s in slots]))
    for c,t,y,(at,speed),z in zip(lines,selected,processed,slots,fitted):
        start=max(prior,round(at*SR))
        end=start+len(z)
        if end>len(voices):raise ValueError("Final speech exceeds the movie. Revoice it.")
        if rms(z)<.003:raise ValueError("Silent output")
        prior=end+round(.008*SR)
        voices[start:end]=z*(.78 if c.get("background") else 1.)
        # Only store an audit if all of the selected samples were placed.
        name=f'{c["id"]:04d}'
        sf.write(out/(name+"_clean.wav"),y,SR,subtype="PCM_24")
        sf.write(out/(name+"_placed.wav"),z,SR,subtype="PCM_24")
        level=rms(frames(z),1)
        active=np.flatnonzero(level>max(.002,max(level)*.035))
        a=start/SR+active[0]*.01
        b=start/SR+(active[-1]+1)*.01
        drift=round((a-c["start"])*1000)
        c.update(placed_slot_start=round(start/SR,4),placed_slot_end=round(end/SR,4),
                 placed_start=round(float(a),4),placed_end=round(float(b),4),drift_ms=int(drift),
                 applied_speed=speed,truncated_ms=0,timing_flagged=bool(abs(drift)>150),
                 timing_issue="onset drift" if abs(drift)>150 else "",tts_wav=str(out/(name+"_clean.wav")),
                 tts_raw=t["path"],tts_cache_key=Path(t["path"]).stem,khmer_spoken=t["text"],khmer_sub=t["text"])
        features_z=features(z)
        qc.append(dict(id=c["id"],source=c["start"],placed=c["placed_start"],end=c["placed_end"],
                       speaker=c["character_name"],voice=c["voice_id"],text=t["text"],take=t["take"],solo=t["solo"],
                       raw_s=round(t["raw_s"],3),clean_s=round(len(y)/SR,4),placed_s=round(len(z)/SR,4),
                       speed=speed,drift_ms=drift,raw_flags=" ".join(t["flags"]),raw_peak_db=t["raw_peak_db"],
                       raw_clips=t["raw_clips"],review_range=str(t["listening_range"] or ""),
                       **{k:v for k,v in features_z.items() if k not in ("seconds","timbre")},
                       spectral_similarity=t["spectral_similarity"],speaker_note=c.get("uncertainty_reason","")))
    master,bed=mix(voices,bgm_wav)
    sf.write(root/"pro_v5_voices_48k.wav",voices,SR,subtype="PCM_24")
    final=root/"pro_v5_master_48k.wav"
    sf.write(final,master,SR,subtype="PCM_24")
    for q,c in zip(qc,lines):
        a,b=round(c["placed_start"]*SR),round(c["placed_end"]*SR)
        q["dialogue_over_bed_db"]=round(db(rms(voices[a:b]))-db(rms(bed[a:b])),2)
        q["mix_peak_db"]=round(db(np.max(abs(master[a:b]))),2)
    with (root/"audio_checks.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=qc[0].keys())
        writer.writeheader();writer.writerows(qc)
    save(root/"placed_v222.json",lines)
    save(root/"chosen_v222.json",selected)
    timing=sum(c["timing_flagged"] for c in lines)
    flags=sum(bool(c.get('uncertain')) for c in lines)
    qa=dict(total_cues=len(lines),max_speed=max(t["speed"] for t in qc),
            mean_speed=round(float(np.mean([t["speed"] for t in qc])),4),remaining_above_1_20x=0,
            timing_flagged_turns=timing,uncertain_turns=flags,overlap_violations=0,silent_violations=0,
            cutoff_turns=0,missing_speech_turns=0,production_blocked=bool(timing or flags or any(t["raw_flags"] for t in qc)),
            tts_reused_from_previous_versions=0)
    print("V22.2 placement",qa,flush=True)
    return str(final),qa


def master(cues,bgm_wav,work_dir,total_dur,speech_style="day2day"):
    import os
    import khmer_dub_pro_cli as k
    from turbo222_retry import retry
    project=os.getenv("V222_PROJECT")
    root=Path(project) if project else Path(work_dir)/"generation"
    root.mkdir(exist_ok=True)
    bank=root/"takes"
    refs={c["actor_role"]:Path(k.SAVED_VOICES[c["actor_role"]]["path"]) for c in cues}
    if not project or not (bank/"initial.json").exists():
        prepare(cues,bank,refs)
        retry(cues,bank,total_dur)
    jobs=load_takes(bank)
    for t in jobs:
        if Path(t["path"]).resolve().parent!=bank.resolve():raise ValueError("External take")
        c=next(x for x in cues if x['id']==t['id'])
        if hashlib.sha256(Path(t["ref"]).read_bytes()).digest()!=hashlib.sha256(refs[c["actor_role"]].read_bytes()).digest():
            raise ValueError("Voice reference changed for "+c["actor_role"])
    candidates=analyze(jobs)
    if not project:
        # In unattended mode try a shorter rendering before borrowing time.
        first=choose(cues,candidates,total_dur)
        overflow=[dict(id=t["id"],actual=t["seconds"],avail=t["budget"]) for t in first if t["seconds"]>1.12*t["budget"]]
        if overflow:
            from copy import deepcopy
            rewritten=k.rewrite_overflow_lines_gemini(deepcopy(cues),overflow,strictness=.90,speech_style=speech_style)
            extra=[request(c,bank,n,refs[c["actor_role"]],True) for c in rewritten for n in (5,6)]
            batch(extra,bank,"shorter",True)
            candidates+=analyze(extra)
    from turbo222_worker import stop
    stop()
    picks=read(root/"picks.json") if (root/"picks.json").exists() else {}
    ranges=read(root/"ranges.json") if (root/"ranges.json").exists() else {}
    best=choose(cues,candidates,total_dur,picks)
    save(root/"analysis.json",candidates)
    if not project:
        try: plan(cues,best,total_dur)
        except ValueError:
            # Keep the hard speed limit. Select a shorter clean variant only where needed.
            for j,t in enumerate(best):
                options=[x for x in candidates if x['id']==t['id'] and x['seconds']<t['seconds'] and not set(x['flags']).difference(t['flags'])]
                if t['seconds']>t['budget'] and options:
                    best[j]=min(options,key=lambda x:(x['seconds'],x['score']))
            plan(cues,best,total_dur)
    return render(cues,best,total_dur,bgm_wav,work_dir,ranges)
