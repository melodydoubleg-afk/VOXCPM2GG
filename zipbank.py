from pathlib import Path
import hashlib,json,soundfile as sf
folder=Path(__file__).resolve().parent/'MergedVoices'
manifest=(folder/'voices.json').read_bytes()
version=hashlib.sha256(manifest).hexdigest()[:12]
def voices():
    out={}
    for key,x in json.loads(manifest).items():
        f=folder/x['file']
        if hashlib.sha256(f.read_bytes()).hexdigest()!=x['sha256'] or sf.info(f).duration<1:raise ValueError(f.name)
        if not x['alternate']:out[key]=dict(file=f.name,path=str(f),gender=x['gender'])
    return out

def bind(rows,cast,voices,memory):
    roles={r['cid']:r for r in cast['characters']}
    names={a:r['cid'] for r in roles.values() for a in [r.get('canonical_name'),*(r.get('aliases') or [])] if a}
    by=dict(memory)
    preferred={'FEMALE_LEAD':'female_lead_S5','MALE_LEAD':'M4_','SECOND_MALE_LEAD':'M2_','SECOND_FEMALE_LEAD':'female_lead_S2'}
    for k,r in roles.items():
        pref=preferred.get(r.get('rank')) or {'CHAR_母親':'mom','CHAR_父親':'dad','CHAR_管家':'F2_'}.get(k)
        if pref and k not in by:
            v=next(v for v in voices if v.startswith(pref))
            if v not in by.values():by[k]=v
    for k,r in roles.items():
        prefix=preferred.get(r.get('rank'))
        if prefix in ('M4_','M2_') and not by.get(k,'').startswith(prefix):
            raise ValueError('Conflicting lead memory. Start a fresh ZIP project.')
    if len(set(by.values()))!=len(by) or not set(by.values())<=voices.keys():raise ValueError('Invalid ZIP memory')
    for c in rows:
        k=c['character_id']
        if k not in roles:k=names.get(c.get('character_name'),k)
        if k not in by:
            g=roles.get(k,{}).get('gender') or c['locked_gender']
            opts=[v for v in sorted(voices) if voices[v]['gender']==g and v not in by.values() and not v.startswith(('child','female_lead_S5','M4_','M2_'))]
            if not opts:raise ValueError('No available exclusive ZIP voice for '+k)
            by[k]=opts[0]
        v=by[k];r=voices[v]
        c.update(character_id=k,voice_id=v,actor_role=v,voice_file=r['file'],locked_gender=r['gender'],llm_gender=r['gender'])
    return by
