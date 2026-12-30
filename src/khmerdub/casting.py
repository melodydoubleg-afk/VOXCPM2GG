"""V22004 casting. User roles override filenames. Alternate takes share one voice family."""
from pathlib import Path
from collections import defaultdict
import hashlib,json,re,statistics
from turbo222_r2 import save,load,retag,verify
ROOT=Path(__file__).resolve().parents[2]
LEADS={'MALE_LEAD':'Male lead','FEMALE_LEAD':'Female lead','SECOND_MALE_LEAD':'Second male lead','SECOND_FEMALE_LEAD':'Second female lead'}
def family(v,meta):
    a=meta[v].get('alternate')
    if a:return a
    m=re.match(r'(?:female_lead_)?([FMS]\d+)_',v)
    return m.group(1) if m else v

def library():
    spec=load(ROOT/'config'/'selected_voices.json')
    src=ROOT/'config'/spec['source']
    if hashlib.sha256(src.read_bytes()).hexdigest()!=spec['source_sha256']:raise ValueError('Changed preference file')
    entries=load(src)['voices']
    meta=load(ROOT/'MergedVoices/voices.json')
    out={}
    for p in entries:
        v=p['voice'];m=meta[v];path=ROOT/'MergedVoices'/m['file']
        if v in out or p['gender']!=m['gender'] or hashlib.sha256(path.read_bytes()).hexdigest()!=m['sha256']:
            raise ValueError('Library mismatch '+v)
        out[v]=dict(file=m['file'],path=str(path),gender=m['gender'],role=p['role'],age=p['age'],family=family(v,meta))
    if list(out)!=spec['voice_ids'] or len(out)!=spec['voice_count']:raise ValueError('Selection mismatch')
    return out

def profile(role,lines):
    label=role.get('canonical_name','')
    note=role.get('role_note','')
    tier=role.get('age_tier')
    age={'YOUNG':25,'ADULT':38,'SENIOR':65,'CHILD':7}.get(tier,32)
    nums=[float(c['est_age']) for c in lines if isinstance(c.get('est_age'),(int,float)) and 2<=c['est_age']<=100]
    if nums and len(nums)>=3:age=round(.7*age+.3*statistics.median(nums))
    match=re.search(r'(\d{1,2})岁',note)
    if match:age=int(match[1])
    for pat,who,years in [('奶奶|祖母|外婆|老夫人|婆婆','Grandmother',70),('爷爷|爺爺|祖父|外公|老爷子','Grandfather',70),('妈妈|母亲|母親|媽媽|夫人','Mother',50),('爸爸|父亲|父親','Father figure',45),('小女孩|幼女','Young girl',7),('小男孩|幼子','Son',7),('阿姨|姑姑','Aunt',42),('叔叔|舅舅','Uncle',45),('总裁|董事长','CEO',30)]:
        if re.search(pat,label):return who,years
    if age<=12:return ('Son' if role.get('gender')=='MALE' else 'Young girl'),age
    return 'Supporting character',age

def bind(rows,cast,bank,memory,work):
    from scipy.optimize import linear_sum_assignment
    roles={r['cid']:r for r in cast['characters']}
    leads={rank:next(v for v,b in bank.items() if b['role']==role) for rank,role in LEADS.items()}
    reserved={bank[v]['family'] for v in leads.values()}
    groups=defaultdict(list)
    for c in rows:groups[c['character_id']].append(c)
    chosen=dict(memory);used={}
    def claim(cid,v):
        if used.setdefault(bank[v]['family'],cid)!=cid or chosen.setdefault(cid,v)!=v:
            raise ValueError('Duplicate family or changed assignment '+cid)
    for cid,v in memory.items():claim(cid,v)
    for cid,r in roles.items():
        if r.get('rank') in leads:claim(cid,leads[r['rank']])
    targets={}
    for cid,lines in groups.items():
        role=roles.get(cid,{})
        g=role.get('gender') or lines[0]['locked_gender']
        who,age=profile(role,lines)
        targets[cid]=(g,LEADS.get(role.get('rank'),who),age)
    for g in ['MALE','FEMALE']:
        ids=[cid for cid,(gender,_,_) in targets.items() if gender==g and cid not in chosen]
        if not ids:continue
        families=defaultdict(list)
        for v,b in bank.items():
            if b['gender']==g and b['family'] not in used and b['family'] not in reserved:
                families[b['family']].append(v)
        if len(ids)>len(families):raise ValueError(f'Insufficient distinct {g} voice families for {ids}')
        def cost(cid,v):
            _,who,age=targets[cid];b=bank[v]
            return abs((b['age'] or 7)-age)+(0 if who==b['role'] else 16)+(100 if (age<14)!=((b['age'] or 7)<14) else 0)
        options=[[min(vs,key=lambda v:cost(cid,v)) for vs in families.values()] for cid in ids]
        ii,jj=linear_sum_assignment([[cost(cid,v) for v in vs] for cid,vs in zip(ids,options)])
        for i,j in zip(ii,jj):claim(ids[i],options[i][j])
    for cid,lines in groups.items():
        v=chosen[cid]
        for c in lines:
            if bank[v]['gender']!=targets[cid][0] or c['locked_gender']!=bank[v]['gender']:
                c['speaker_flags']=list(set(c.get('speaker_flags',[])+['cast gender mismatch']))
            retag(c,v,bank)
    verify(rows,bank)
    save(Path(work)/'casting04.json',{cid:dict(voice=chosen[cid],target=target,role=bank[chosen[cid]]['role'],age=bank[chosen[cid]]['age'],family=bank[chosen[cid]]['family']) for cid,target in targets.items()})
    return chosen

def classify(c,conflicts):
    c['original_uncertainty']=c.get('uncertainty_reason','')
    flags=list(c.get('speaker_flags',[]))
    if c.get('uncertain'):
        flags.extend(z.strip() for z in c['original_uncertainty'].split('|') if z.strip() and 'timing' not in z)
        if not flags and not c.get('timing_flags') and 'timing' not in c['original_uncertainty']:flags.append('missing evidence')
    if c['id'] in conflicts:flags.append('acoustic conflict')
    if c.get('cast_conflict') or c.get('split_speakers_needed') or c.get('v219_needs_human_review'):flags.append('source conflict')
    if any(z in c['character_id'] for z in ('EXTRA','UNKNOWN')):flags.append('unidentified')
    ev=c.get('v22_evidence') or {}
    if any(ev.get(k) and ev[k]!=c['character_name'] for k in ['voice','visual']):flags.append('contradictory evidence')
    if c.get('v219_confidence',1) is not None and c.get('v219_confidence',1)<.75:flags.append('low confidence')
    c['speaker_flags']=sorted(set(flags))
    c['original_speaker_flags']=list(c['speaker_flags'])

def status(rows,work):
    for c in rows:
        c['uncertain']=bool(c['speaker_flags'])
        c['uncertainty_reason']=' | '.join(c['speaker_flags'])
    save(Path(work)/'identity_checks.json',[{k:c.get(k) for k in ('id','start','character_name','voice_id','original_speaker_flags','speaker_flags','timing_flags','review04','uncertain','source_ids')} for c in rows])

