"""V22 speaker and timing stage. Run independently on an exported stage2c draft."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import numpy as np
import soundfile as sf


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def align(cues, tokens, audio, rate):
    """Local exact transcript matches, bounded by neighbours and real vocal energy."""
    n = len(audio)//160
    rms = np.sqrt(np.mean(audio[:160*n].reshape(n,160)**2, axis=1))
    used = set()
    for i, c in enumerate(cues):
        a,b = c["start"], c["end"]
        c["v22_original_times"] = [a,b]
        c["v22_alignment"] = "draft"
        if c.get("is_overlap"):
            c["v22_flags"].append("overlap")
            continue
        if c.get("confirmed_by_user"):
            continue
        if (i and cues[i-1]["end"]>a) or (i+1<len(cues) and cues[i+1]["start"]<b):
            c["v22_flags"].append("overlap")
            continue
        text = "".join(ch for ch in c["chinese"] if ch.isalnum())
        if len(text)<2:
            continue
        hits = []
        for j,(_,s,_,_) in enumerate(tokens):
            if abs(s-a)>.5 or j in used:
                continue
            seq = tokens[j:j+len(text)]
            if "".join(t[0] for t in seq)!=text or abs(seq[-1][2]-b)>.5:
                continue
            if any(k in used for k in range(j,j+len(seq))):
                continue
            hits.append((j,seq))
        if len(hits)!=1:
            continue
        j,seq = hits[0]
        used.update(range(j,j+len(seq)))
        if len({x[3] for x in seq})>1:
            c["v22_flags"].append("multiple_asr_speakers")
            c["split_speakers_needed"] = True
            continue
        s,e = seq[0][1],seq[-1][2]
        c["v22_token_times"] = [s,e]
        c["v22_alignment"] = "matched"
        lo = cues[i-1]["end"] if i else 0
        hi = cues[i+1]["start"] if i+1<len(cues) else len(audio)/rate
        # Only move to an energy transition corroborated by the ASR boundary.
        threshold = max(.007, .08*float(np.percentile(rms[int(100*a):max(int(100*a)+1,int(100*b))],95)))
        def boundary(old, target, onset):
            left = max(int(lo*100),round(target*100)-16,0)
            right = min(int(hi*100),round(target*100)+16,n)
            active = np.flatnonzero(rms[left:right]>threshold)
            if len(active)<3:
                return old
            edge = left + int(active[0] if onset else active[-1]+1)
            quiet = rms[max(0,edge-6):edge] if onset else rms[edge:edge+6]
            if len(quiet)<4 or np.mean(quiet>threshold)>.2:
                return old
            new = round(max(lo,min(hi,edge*.01+(-.03 if onset else .05))),3)
            if not .035<=abs(new-old)<=.35 or abs(new-target)>.18:
                return old
            # Never trim a voiced region just because the recognizer missed it.
            removed = rms[round(old*100):round(new*100)] if onset else rms[round(new*100):round(old*100)]
            return old if np.sum(removed>threshold)>2 else new
        start,end = boundary(a,s,True),boundary(b,e,False)
        if end-start>=.25 and (start,end)!=(a,b):
            c.update(start=start,end=end,duration=round(end-start,3),
                     clean_vocal_start=start,clean_vocal_end=end,v22_alignment="adjusted")
        if max(abs(s-c["start"]),abs(e-c["end"]))>.30:
            c["v22_flags"].append("timing_disagreement")


def resolve_drafts(cues, tracks, vectors):
    """Separate repeated face/voice collisions and fill anonymous subtitle gaps."""
    def anonymous(c):
        return c["character_id"].startswith("CHAR_EXTRA_") or c["character_name"].startswith("UNKNOWN")

    def transfer(i, j, why):
        c = cues[i]
        if c.get("confirmed_by_user") or c.get("is_overlap") or c["character_id"]==cues[j]["character_id"]:
            return
        for key in ("character_name","character_id","actor_role","voice_id","voice_file","locked_gender","llm_gender"):
            if key in cues[j]:
                c[key] = cues[j][key]
        c["v22_flags"].append(why)

    groups = defaultdict(lambda:defaultdict(list))
    for i,(c,tr) in enumerate(zip(cues,tracks)):
        c["v22_draft_speaker"] = c["character_name"]
        for key in ("lrasd_face_id","lrasd_score","lrasd_confirmed","lrasd_margin"):
            c[key] = tr.get(key)
        if c.get("v219_delivery_mode")=="ON_SCREEN" and tr.get("lrasd_confirmed") and not anonymous(c):
            groups[c["character_id"]][tr["lrasd_face_id"]].append(i)

    def dominant(ids):
        counts = Counter(cues[i].get("funasr_spk",-1) for i in ids)
        counts.pop(-1,None)
        if counts:
            s,n = counts.most_common(1)[0]
            if n>=3 and n>=.7*sum(counts.values()):
                return s

    for cid,by_face in groups.items():
        strong = [g for g in by_face.values() if len(g)>=4 and dominant(g) is not None]
        if len(strong)!=2:
            continue
        left,right = strong
        if dominant(left)==dominant(right) or np.mean(vectors[left]@vectors[right].T)>.36:
            continue
        # A local, already voiced anonymous anchor avoids inventing a cast name.
        def anchors(g):
            return [i for i,c in enumerate(cues) if c["character_name"].startswith("UNKNOWN")
                    and c["locked_gender"]==cues[g[0]]["locked_gender"]
                    and c.get("funasr_spk")==dominant(g)
                    and min(abs(c["start"]-cues[j]["start"]) for j in g)<8]
        if bool(anchors(left)) == bool(anchors(right)):
            for i in left+right:
                cues[i]["v22_flags"].append("unresolved_face_collision")
            continue
        if not anchors(left):
            left,right = right,left
        anchor = anchors(left)[0]
        for i,c in enumerate(cues):
            if c["character_id"]!=cid or c.get("confirmed_by_user"):
                continue
            nearby = min(abs(c["start"]-cues[j]["start"]) for j in left)
            score = lambda g: float(np.mean(sorted(vectors[g]@vectors[i])[-3:]))
            compatible = c.get("funasr_spk") in (-1,dominant(left))
            same_sentence = any(c.get("funasr_sent_idx",-1)>=0 and
                                c["funasr_sent_idx"]==cues[j].get("funasr_sent_idx") for j in left)
            if i in left or (nearby<5 and compatible and (same_sentence or score(left)>score(right)+.025)):
                transfer(i,anchor,"separated_face_voice_collision")
    for i,c in enumerate(cues):
        if not c["character_id"].startswith("CHAR_EXTRA_") or c.get("v219_delivery_mode"):
            continue
        nearby = [j for j,x in enumerate(cues) if not anonymous(x) and abs(x["start"]-c["start"])<=10
                  and not x["v22_flags"] and not x.get("is_overlap")]
        same = [j for j in nearby if cues[j]["locked_gender"]==c["locked_gender"]
                and c.get("funasr_sent_idx",-1)>=0 and c["funasr_sent_idx"]==cues[j].get("funasr_sent_idx")]
        if same and len({cues[j]["character_id"] for j in same})==1:
            transfer(i,same[0],"subtitle_sentence_continuation")
        elif nearby:
            best = max(nearby,key=lambda j: vectors[j]@vectors[i])
            if vectors[best]@vectors[i]>=.36 and (cues[best]["locked_gender"]==c["locked_gender"]
                    or (c.get("funasr_spk",-1)>=0 and cues[best].get("funasr_spk")==c["funasr_spk"])):
                transfer(i,best,"subtitle_local_voice_match")
        if anonymous(c):
            c["v22_flags"].append("unresolved_extra")



def fuse(cues, tracks, vectors, source):
    names = [c["character_name"] for c in cues]
    faces, speakers, refs = defaultdict(list),defaultdict(list),defaultdict(list)
    def face(i):
        tr = tracks[i]
        if cues[i].get("v219_delivery_mode")=="ON_SCREEN" and tr.get("lrasd_confirmed"):
            return tr["lrasd_face_id"]
    def spk(i):
        return cues[i].get("funasr_spk",-1)
    for i,c in enumerate(cues):
        if c.get("uncertain") or c.get("is_overlap") or c.get("v219_needs_human_review"):
            continue
        if face(i):
            faces[face(i)].append(i)
        if spk(i) not in (-1,None):
            speakers[spk(i)].append(i)
        if c["duration"]>=.75 and np.linalg.norm(vectors[i])>.9:
            refs[names[i]].append(i)
    def vote(ids,i):
        counts = Counter(names[k] for k in ids if k!=i)
        if counts:
            name,n = counts.most_common(1)[0]
            if n>=2 and n>=.8*sum(counts.values()):
                return name
    registry = {}
    for name,ids in refs.items():
        centroid = vectors[ids].mean(axis=0)
        registry[name] = dict(anchor_ids=[cues[k]["id"] for k in ids],
            centroid=(centroid/max(np.linalg.norm(centroid),1e-8)).round(6).tolist())
    for i,c in enumerate(cues):
        flags = c["v22_flags"]
        name = names[i]

        scores = {}
        for who,ids in refs.items():
            other = [k for k in ids if k!=i]
            if len(other)>=2:
                scores[who] = round(float(np.mean(sorted(vectors[other]@vectors[i])[-3:])),4)
        rank = sorted(scores,key=scores.get,reverse=True)
        voice = rank[0] if len(rank)>1 and scores[rank[0]]>=.39 and scores[rank[0]]-scores[rank[1]]>=.08 else None
        visual = vote(faces.get(face(i),[]),i)
        diar = vote(speakers.get(spk(i),[]),i)
        c["v22_evidence"] = dict(voice=voice,scores=scores,face=face(i),visual=visual,
            lrasd_score=tracks[i].get("lrasd_score"),diarization=diar)
        old = source.get(c.get("v219_utterance_id"))
        c["v22_source_speaker"] = old
        if old and old!=name and not old.startswith("UNKNOWN"):
            flags.append("audit_identity_changed")
        if c.get("uncertain") or c.get("v219_needs_human_review") or c.get("cast_conflict") or c.get("split_speakers_needed"):
            flags.append("upstream_review")
        if any(x and x!=name for x in (voice,visual,diar)):
            flags.append("speaker_disagreement")
        if not any((voice,visual,diar)) and not c.get("confirmed_by_user"):
            flags.append("weak_support")
        # Require voice and lip-synced face agreement and no contradicting channel for changes.
        if (c["character_id"].startswith("CHAR_EXTRA_") and not c.get("confirmed_by_user")
                and not c.get("is_overlap") and voice and scores[voice]>=.48 and voice!=name
                and visual in (None,voice) and cues[refs[voice][0]]["locked_gender"]==c["locked_gender"]):
            target = cues[refs[voice][0]]
            for key in ("character_name","character_id","actor_role","voice_id","voice_file","locked_gender","llm_gender"):
                if key in target:
                    c[key] = target[key]
            if "unresolved_extra" in flags:
                flags.remove("unresolved_extra")
            flags.append("subtitle_voice_prototype")
        elif (voice and voice!=name and voice == visual
            and all(x in (None,voice) for x in (visual,diar))
            and not c.get("confirmed_by_user") and not c.get("is_overlap")
            and not c.get("split_speakers_needed") and c["duration"]>=.55):
            target = cues[refs[voice][0]]
            for key in ("character_name","character_id","actor_role","voice_id","voice_file","locked_gender","llm_gender"):
                if key in target:
                    c[key] = target[key]
            flags.append("changed_by_consensus")
        pm = c.get("p_male_raw")
        if pm is not None and ((pm<.15 and c.get("locked_gender")=="MALE") or (pm>.85 and c.get("locked_gender")=="FEMALE")):
            flags.append("gender_disagreement")
        c.setdefault("uncertain", False)
        c.setdefault("uncertainty_reason", "")
    return registry


def run(clip,wav,cues,out,audit=None):
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    clip,wav = Path(clip),Path(wav)
    key = hashlib.sha256()
    for p in (clip,wav,Path(__file__).with_name("v22_worker.py")):
        with p.open("rb") as f:
            for block in iter(lambda:f.read(1048576),b""):
                key.update(block)
    key.update(json.dumps(cues,sort_keys=True).encode())
    stamp = out/"input.sha256"
    if (stamp.exists() and read(stamp)!=key.hexdigest()) or (not stamp.exists() and any(out.iterdir())):
        return run(clip,wav,cues,out/key.hexdigest()[:12],audit)
    stamp.write_text(key.hexdigest())
    save(out/"baseline.json",{"cues":cues})
    from concurrent.futures import ThreadPoolExecutor
    def collect(mode):
        subprocess.run([sys.executable,"-X","utf8",str(Path(__file__).with_name("v22_worker.py")),mode,str(clip),str(wav),str(out)],check=True)
    targets=[m for m,f in [("audio","voices.npy"),("video",f"avsd_visual_lrasd_v6_{len(cues)}.json")] if not (out/f).exists()]
    with ThreadPoolExecutor(2) as pool:
        checks=[pool.submit(collect,m) for m in targets]
        for m,f in zip(targets,checks):
            try: f.result()
            except subprocess.CalledProcessError:
                for task in checks:
                    if not task.done():task.exception()
                collect(m)
    tracks = json.loads(read(out/f"avsd_visual_lrasd_v6_{len(cues)}.json"))["turns"]
    v = np.load(out/"voices.npy")
    assert len(tracks)==len(cues)==len(v) and np.isfinite(v).all()
    assert all((x["start"],x["end"],x["chinese"])==(y["start"],y["end"],y["chinese"]) for x,y in zip(cues,tracks))
    for c in cues:
        c["v22_flags"] = []
    source = {u["utterance_id"]:u["speaker"] for u in (audit or {}).get("audited_utterances",[])}
    resolve_drafts(cues,tracks,v)
    registry = fuse(cues,tracks,v,source)
    audio,rate = sf.read(wav,dtype="float32")
    assert rate==16000 and audio.ndim==1
    align(cues,json.loads(read(out/"tokens.json")),audio,rate)
    for c in cues:
        if c["v22_flags"]:
            c["uncertain"] = True
            c["uncertainty_reason"] = " | ".join(dict.fromkeys(filter(None,[*c.get("uncertainty_reason","").split(" | "),*c["v22_flags"]])))
    voice_map = {}
    for c in cues:
        if voice_map.setdefault(c["character_id"], c["voice_file"]) != c["voice_file"]:
            raise ValueError("Speaker has multiple voices: "+c["character_id"])
    save(out/"voice_map.json",voice_map)
    summary = dict(cues=len(cues),visible_confirmations=sum(bool(t.get("lrasd_confirmed")) for t in tracks),
        speaker_changes=sum(c["character_name"]!=c["v22_draft_speaker"] for c in cues),
        timing=Counter(c["v22_alignment"] for c in cues),review=sum(bool(c["uncertain"]) for c in cues),
        reasons=Counter(f for c in cues for f in c["v22_flags"]))
    summary["verdict"] = "REVIEW" if summary["review"] else "NO_FLAGS"
    save(out/"registry.json",registry)
    save(out/"stage2c_v22.json",dict(summary=summary,cues=cues))
    with (out/"review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id","start","end","text","draft","speaker","voice","face vote","ASR vote","flags","original start","original end"])
        for c in cues:
            e = c["v22_evidence"]
            if c["uncertain"] or c["v22_alignment"]=="adjusted":
                writer.writerow([c["id"],c["start"],c["end"],c["chinese"],c["v22_draft_speaker"],c["character_name"],e["voice"],e["visual"],e["diarization"],c["uncertainty_reason"],*c["v22_original_times"]])
    print(out,summary)
    return cues


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    d = args.source
    audit = d/"v219_source_audit.json"
    run(next(d.glob("clip_v8_*.mp4")),d/"vocals_16k_mono.wav",
        json.loads(read(next(d.glob("stage2c_verified*.json"))))["cues"],args.output,
        json.loads(read(audit)) if audit.exists() else {})
