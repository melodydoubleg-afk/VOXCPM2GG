"""Clip-specific editorial decisions are data, matched by hash. Other films use the normal pipeline."""
from pathlib import Path
import hashlib,os
from v222_audio import read,save,normalize

def load_edit(clip,automatic,work_dir):
    project=os.getenv("V222_PROJECT")
    if not project:
        return automatic
    doc=read(Path(project)/"edit.json")
    with open(clip,"rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    if sha!=doc["sha256"]:
        raise ValueError("Review file is for a different source")
    lines=doc["lines"]
    ids=set()
    cast={}
    for i,c in enumerate(lines):
        if c["id"] in ids or c["end"]<=c["start"] or (i and lines[i-1]["start"]>=c["start"]):
            raise ValueError("Invalid timeline")
        ids.add(c["id"])
        if cast.setdefault(c["character_id"],c["voice_file"])!=c["voice_file"]:
            raise ValueError("Inconsistent voice")
        near=max(automatic,key=lambda a:min(a['end'],c['end'])-max(a['start'],c['start']))
        overlap=min(near["end"],c["end"])-max(near["start"],c["start"])
        if near.get("confirmed_by_user") and overlap>.1 and near['character_id']!=c['character_id']:
            raise ValueError("Conflicting manual lock")
        if overlap>0:
            c["automatic_evidence"]={k:near.get(k) for k in ("id","start","end","character_name","v219_evidence","v22_evidence","funasr_spk","lrasd_face_id","v221_speaker_review","v221_timing_review")}
        # No speaker vote is counted for an uncovered interval.
        c.update(duration=round(c["end"]-c["start"],3),clean_vocal_start=c["start"],clean_vocal_end=c["end"],
                 sub_start=c["start"],sub_end=c["end"],khmer_sub=c["khmer_spoken"],turn_id="EDIT_%04d"%c["id"],
                 origin="editorial",uncertain=bool(c.get("review")),uncertainty_reason=c.get("review",""),
                 split_speakers_needed=False,cast_conflict=False,funasr_sent_idx=-1)
        c["khmer_spoken"]=normalize(c["khmer_spoken"])
    save(Path(work_dir)/"voice_map.json",cast)
    save(Path(work_dir)/"stage2c_v222.json",{"cues":lines})
    return lines
