"""V22.1 identity reconciliation after the unchanged v22 feature extraction."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import numpy as np
import turbo222_evidence as base

FIELDS = ("character_id", "character_name", "voice_id", "voice_file", "actor_role", "locked_gender", "llm_gender")


def protected(c):
    return any(c.get(k) for k in ("confirmed_by_user","is_overlap","split_speakers_needed","cast_conflict","v219_needs_human_review"))


def extra(c):
    return c["character_id"].startswith("CHAR_EXTRA_")


def assign(c, target, reason):
    if protected(c):
        return
    for key in FIELDS:
        if key in target:
            c[key] = target[key]
    c["v221_resolution"] = reason


def reconcile(cues, draft, tracks, centers, vectors):
    """Keep the original votes immutable. Do not use the output of one repair as an anchor for another."""
    names = [c["character_name"] for c in cues]
    anchors = defaultdict(list)
    references = {}
    by_face = defaultdict(list)
    for i,c in enumerate(cues):
        c["v221_before"] = names[i]
        c["v221_previous_flags"] = list(c["v22_flags"])
        c["v221_resolution"] = ""
        if extra(draft[i]) or c.get("is_overlap") or c.get("split_speakers_needed"):
            continue
        references.setdefault(names[i], {k:c[k] for k in FIELDS if k in c})
        if c.get("lrasd_confirmed") and c.get("v219_delivery_mode")=="ON_SCREEN":
            face = c["lrasd_face_id"]
            by_face[face].append(i)
            anchors[names[i]].append((i,face))

    # A recurring speaking face may have two names on opposite sides of an audit chunk.
    # Require an independent acoustic match near the handoff and reject conflicting anchors.
    aliases = {}
    locked = {names[i] for i,c in enumerate(cues) if c.get("confirmed_by_user")}
    for face,ids in by_face.items():
        counts = Counter(names[i] for i in ids)
        if len(counts)!=2 or max(counts.values())<3:
            continue
        a,b = [n for n,_ in counts.most_common()]
        if locked.intersection((a,b)) or references[a]["locked_gender"] != references[b]["locked_gender"]:
            continue
        if any(n in aliases or n in aliases.values() for n in (a,b)):
            continue
        incompatible = any(n>=2 and float(centers[f]@centers[face])<.45
                           for name in (a,b) for f,n in Counter(f for _,f in anchors[name]).items())
        if incompatible:
            continue
        bridge = [i for i in ids if names[i]==b and not protected(cues[i])
                  and min(abs(cues[i]["start"]-cues[j]["start"]) for j in ids if names[j]==a)<12
                  and cues[i]["v22_evidence"]["scores"].get(a,0)>=.39
                  and cues[i]["v22_evidence"]["scores"].get(a,0)>=cues[i]["v22_evidence"]["scores"].get(b,0)+.06]
        if not bridge:
            continue
        # Keep a dialogue-attested personal name in preference to a generic role.
        mentioned = {n for n in (a,b) if len(n)>1 and any(n in x["chinese"] for x in cues)}
        winner = next(iter(mentioned)) if len(mentioned)==1 else a
        loser = b if winner==a else a
        aliases[loser] = winner
        for i,c in enumerate(cues):
            if names[i]==loser and not extra(draft[i]):
                assign(c,references[winner],f"shared speaking face {face} and voice match at cue {cues[bridge[0]]['id']}")

    def canon(n):
        return aliases.get(n,n)

    # Evaluate contiguous unmatched subtitles together. Never borrow an adjacent
    # voice across a gender change, a manual lock, or a long pause.
    holes = [i for i,x in enumerate(draft) if extra(x) and not protected(cues[i])]
    runs = []
    for i in holes:
        if (not runs or i!=runs[-1][-1]+1 or draft[i]["locked_gender"]!=draft[i-1]["locked_gender"]
                or cues[i]["start"]-cues[i-1]["end"]>1.2):
            runs.append([])
        runs[-1].append(i)
    for ids in runs:
        gender = draft[ids[0]]["locked_gender"]
        choices = {}
        for name,ref in references.items():
            if ref["locked_gender"]!=gender:
                continue
            nearby = [(j,f) for j,f in anchors[name] if abs(cues[j]["start"]-cues[ids[0]]["start"])<=24]
            spks = {cues[j].get("funasr_spk") for j,_ in nearby} - {-1,None}
            faces = [t["face_id"] for i in ids for t in tracks[i].get("visible_tracks",[]) if t.get("n_frames",0)>=5]
            stable = [f for f,n in Counter(face for _,face in anchors[name]).items() if n>=3]
            bank = stable + [f for _,f in nearby]
            sim = max((float(centers[f]@centers[g]) for f in bank for g in faces),default=0.)
            scores = [cues[i]["v22_evidence"]["scores"].get(name,0) for i in ids]
            audio = float(np.mean(scores))
            same = any(cues[i].get("funasr_spk") in spks for i in ids)
            # A reaction shot alone can never resolve a subtitle.
            if (sim>=.58 and (audio>=.39 or same)) or (audio>=.48 and all(cues[i]["v22_evidence"]["voice"]==name for i in ids)):
                value = audio+.35*sim+.12*same
                choices[canon(name)] = max(value,choices.get(canon(name),0))
        order = sorted(choices,key=choices.get,reverse=True)
        if order and (len(order)==1 or choices[order[0]]-choices[order[1]]>.08):
            for i in ids:
                assign(cues[i],references[order[0]],"subtitle group matched to local face and speaker or consistent voice prototypes")
        else:
            for i in ids:
                if cues[i]["locked_gender"]!=gender:
                    assign(cues[i],draft[i],"rejected conflicting local voice")
    # Recheck the decision after reconciliation. Audio votes are local because a
    # diarization ID can be reused in a different scene. Keep timing independent.
    for i,c in enumerate(cues):
        name = c["character_name"]
        e = c["v22_evidence"]
        spk = c.get("funasr_spk",-1)
        local = Counter(canon(names[j]) for j,q in enumerate(cues) if j!=i and not extra(draft[j])
                        and spk not in (-1,None) and q.get("funasr_spk")==spk and abs(q["start"]-c["start"])<=24)
        diar = None
        if local:
            top,n = local.most_common(1)[0]
            if n>=2 and n>=.8*sum(local.values()):
                diar = top
        voice,visual = canon(e["voice"]),canon(e["visual"])
        original = set(c["v22_flags"])
        issues = original.intersection({"upstream_review","multiple_asr_speakers","gender_disagreement","overlap"})
        if extra(c):
            issues.add("unresolved_extra")
        if original.intersection({"weak_support","speaker_disagreement","audit_identity_changed","unresolved_extra","subtitle_local_voice_match","subtitle_voice_prototype","changed_by_consensus"}) or c["v221_resolution"]:
            votes = [x for x in (voice,visual,diar) if x]
            strong = voice==visual==name
            if any(x!=name for x in votes) and not strong:
                issues.add("speaker_disagreement")
            if not votes and (not c["v221_resolution"] or extra(c) or "weak_support" in original and not extra(draft[i])):
                issues.add("weak_support")
            if "audit_identity_changed" in original and not strong and canon(c.get("v22_source_speaker"))!=name:
                issues.add("audit_identity_changed")
        c["v221_speaker_review"] = sorted(issues)
        c["v221_timing_review"] = sorted(original.intersection({"timing_disagreement"}))
        c["v221_local_diarization"] = diar
        c["uncertain"] = bool(issues or c["v221_timing_review"])
        c["uncertainty_reason"] = " | ".join(c["v221_speaker_review"]+c["v221_timing_review"])
    return aliases


def repair_joined_turns(cues, frames):
    """Recover a short continuation wrongly joined to the answering speaker."""
    for previous,current in zip(cues,cues[1:]):
        if not current.get("joined_sub_fragments") or protected(current) or protected(previous):
            continue
        if (current["character_id"]==previous["character_id"] or
                current.get("funasr_sent_idx",-1)<0 or
                current["funasr_sent_idx"]!=previous.get("funasr_sent_idx") or
                not previous.get("lrasd_confirmed") or
                not 0<=current["start"]-previous["end"]<=.55):
            continue
        parts=current.get("ocr_text","").split()
        if len(parts)!=2:
            continue
        prefix,reply=parts
        if (len(prefix)>3 or len(reply)<2 or previous["chinese"]+prefix not in current.get("funasr_text","")
                or current["chinese"].replace("，","")!=prefix+reply):
            continue
        rows=[r for r in frames if current["start"]-.15<=r["t"]<=current["end"]]
        head=[r["t"] for r in rows if r["text"]==prefix]
        tail=[r["t"] for r in rows if r["text"]==reply]
        if not head or len(tail)<2 or not 0<min(tail)-max(head)<=.45:
            continue
        boundary=round(min(tail)-.1,3)
        if not .18<=boundary-current["start"]<=.7 or current["end"]-boundary<.45:
            continue
        for c in (previous,current):
            c["v221_before_boundary"]={k:c[k] for k in ("chinese","start","end","ocr_text")}
            c["v221_boundary_note"]="short OCR continuation matched preceding ASR phrase before speaker change"
        previous["chinese"]+="，"+prefix
        previous["ocr_text"]+=" "+prefix
        previous["sub_end"]=previous["end"]=previous["clean_vocal_end"]=boundary
        current["chinese"]=current["ocr_text"]=reply
        current["joined_sub_fragments"]=False
        current["sub_start"]=min(tail)
        current["start"]=current["clean_vocal_start"]=boundary
        for c in (previous,current):
            c["duration"]=round(c["end"]-c["start"],3)



def run(clip,wav,cues,out,audit=None):
    out = Path(out)
    result = base.run(clip,wav,cues,out,audit)
    # v22 uses a fingerprint subdirectory if inputs change. Match the actual
    # inference output instead of reusing features by cue count.
    candidates = sorted(out.rglob("stage2c_v22.json"),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    cache = next(p.parent for p in candidates if json.loads(base.read(p))["cues"]==result)
    data = json.loads(base.read(cache/f"avsd_visual_lrasd_v6_{len(result)}.json"))
    draft = json.loads(base.read(cache/"baseline.json"))["cues"]
    centers = {f["face_id"]:np.asarray(f["centroid"]) for f in data["face_clusters"]}
    vectors = np.load(cache/"voices.npy")
    aliases = reconcile(result,draft,data["turns"],centers,vectors)
    frames = out.parent/"ocr_raw_frames_v6_5fps.json"
    if frames.is_file():
        repair_joined_turns(result,json.loads(base.read(frames)))
    voices, registry = {},{}
    for i,c in enumerate(result):
        if voices.setdefault(c["character_id"],c["voice_file"])!=c["voice_file"]:
            raise ValueError("Multiple voices per identity")
        registry.setdefault(c["character_name"],[]).append(i)
    if len(set(voices.values()))!=len(voices):
        raise ValueError("Two active characters share a voice")
    for name,ids in registry.items():
        v = vectors[ids].mean(axis=0)
        registry[name] = dict(cues=[result[i]["id"] for i in ids],centroid=(v/max(np.linalg.norm(v),1e-8)).round(6).tolist())
    summary = dict(cues=len(result),boundary_cues=[c["id"] for c in result if c.get("v221_boundary_note")],aliases=aliases,cast=Counter(c["character_name"] for c in result),
        changed=sum(c["v221_before"]!=c["character_name"] for c in result),
        speaker_review=sum(bool(c["v221_speaker_review"]) for c in result),
        timing_review=sum(bool(c["v221_timing_review"]) for c in result),
        total_review=sum(c["uncertain"] for c in result))
    for dest in (out,out.parent):
        base.save(dest/"voice_map.json",voices)
    base.save(out/"registry_v221.json",registry)
    base.save(out/"stage2c_v221.json",dict(summary=summary,cues=result))
    with (out/"review_v221.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["cue","seconds","dialogue","v22","v22.1","previous flags","evidence","remaining speaker review","timing review"])
        for c in result:
            if c["v221_previous_flags"] or c["v221_resolution"] or c["uncertain"]:
                wr.writerow([c["id"],c["start"],c["chinese"],c["v221_before"],c["character_name"],
                    ", ".join(c["v221_previous_flags"]),c.get("v221_boundary_note") or c["v221_resolution"],", ".join(c["v221_speaker_review"]),", ".join(c["v221_timing_review"])])
    print("V22.1 speaker review",summary,flush=True)
    return result
