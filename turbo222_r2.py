"""R2 pre-synthesis checks. Use source evidence only; never learn an identity from the dub."""
from pathlib import Path
from collections import defaultdict,Counter
import copy,json,re,hashlib
import numpy as np
import soundfile as sf
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),'utf8');tmp.replace(p)
def load(p):return json.loads(Path(p).read_text('utf-8-sig'))
def clean(s):return re.sub(r'\W','',s)
def locked(c):return any(c.get(k) for k in ('confirmed_by_user','is_overlap','split_speakers_needed','reviewed_from'))
def opposite(c):
    return float(c.get('p_female_raw' if c['locked_gender']=='MALE' else 'p_male_raw') or 0)
def retag(c,v,voices):
    r=voices[v]
    c.update(voice_id=v,actor_role=v,voice_file=r['file'],locked_gender=r['gender'],llm_gender=r['gender'])
def speakers(rows,voices,protected,memory,reserved=()):
    groups=defaultdict(list)
    for c in rows:groups[c['character_id']].append(c)
    used={c['voice_id'] for c in rows}|set(reserved)|set(memory.values())
    files={voices[v]['file'] for v in used if v in voices}
    for cid,group in groups.items():
        if cid in memory:
            for c in group:
                if c['voice_id']!=memory[cid]:
                    if locked(c) or cid in protected:raise ValueError('Conflicting verified voice '+cid)
                    c['r2_reason']='verified movie voice';retag(c,memory[cid],voices)
            continue
        if cid in protected or any(locked(c) for c in group) or cid.startswith(('CHAR_EXTRA','CHAR_UNKNOWN')):continue
        gender='FEMALE' if group[0]['locked_gender']=='MALE' else 'MALE'
        strong=[c for c in group if opposite(c)>=.8]
        visible=[c for c in group if (c.get('visual_confidence') or 0)>=.75]
        if len(strong)<4 or len(strong)<.8*len(group) or not visible or any(c.get('visual_gender')!=gender[0] for c in visible):continue
        pref='PACK_F2_GENTLE' if gender=='FEMALE' else 'PACK_M8_YOUTHFUL'
        options=[v for v,r in voices.items() if r['gender']==gender and v not in used and r['file'] not in files and Path(r['path']).is_file()]
        if not options:raise ValueError('No unreserved voice for '+cid)
        v=min(options,key=lambda v:(v!=pref,v))
        for c in group:
            c['r2_reason']=f'{len(strong)}/{len(group)} acoustic votes with visual support'
            retag(c,v,voices)
        used.add(v);files.add(voices[v]['file']);memory[cid]=v
    roster={c['character_name']:c.copy() for c in rows}
    def transfer(c,name,why):
        if locked(c) or name==c['character_name']:return
        target=roster[name]
        c.update(character_name=name,character_id=target['character_id'],r2_reason=why)
        retag(c,target['voice_id'],voices)
    # A short uninterrupted turn can start off screen before the active face appears.
    i=0
    while i<len(rows):
        j=i+1
        while j<len(rows) and rows[i].get('avsd_diar_spk') and rows[i]['avsd_diar_spk']==rows[j].get('avsd_diar_spk') and rows[j]['start']-rows[j-1]['end']<=.8 and rows[j]['end']-rows[i]['start']<=15:j+=1
        run=rows[i:j];i=j
        ev=[c.get('v22_evidence',{}) for c in run]
        faces=[e.get('visual') for e in ev if e.get('visual')]
        if len(faces)<2 or len(set(faces))!=1 or faces[0] not in roster:continue
        name=faces[0]
        if not any(e.get('voice')==name for e in ev) or any(e.get('voice') not in (None,name) for e in ev):continue
        if not any(opposite(c)>.9 for c in run) or any(locked(c) for c in run):continue
        if any((c.get('p_female_raw' if roster[name]['locked_gender']=='MALE' else 'p_male_raw') or 0)>.85 for c in run):continue
        for c in run:transfer(c,name,'continuous turn with repeated face and voice match')
    for i,c in enumerate(rows):
        if opposite(c)<.90 or locked(c):continue
        matches=[]
        for x in rows[max(0,i-3):i]+rows[i+1:i+4]:
            if x['locked_gender']==c['locked_gender'] or opposite(x)>.2 or abs(x['start']-c['start'])>9:continue
            if not c.get('avsd_diar_spk') or c['avsd_diar_spk']!=x.get('avsd_diar_spk'):continue
            n=x['character_name'];e=c.get('v22_evidence',{})
            if e.get('voice')==n or e.get('visual')==n or (c.get('visual_gender')==x['locked_gender'][0] and opposite(c)>.98):
                matches.append(n)
        if len(set(matches))==1:transfer(c,matches[0],'local speaker cluster plus independent voice or face evidence')
    return [c['id'] for c in rows if opposite(c)>=.8 and not locked(c)]
def activity(wav):
    y,sr=sf.read(wav,dtype='float32')
    assert sr==16000 and y.ndim==1
    return np.sqrt((y[:len(y)//160*160].reshape(-1,160)**2).mean(1))
def recover(rows,tokens,levels):
    # Require two exact consecutive ASR phrases from one speaker plus two distinct bursts.
    result=[];gaps=[]
    for idx,c in enumerate(rows):
        result.append(c);s=c['start'];e=c['end']
        hi=rows[idx+1]['start'] if idx+1<len(rows) else len(levels)/100
        if hi-s>.55:
            gap=[x for x in tokens if x[1]>e+.14 and x[1]<hi-.1 and x[1]<len(levels)/100]
            if len(gap)>=2 and np.count_nonzero(levels[round((e+.1)*100):round((hi-.06)*100)]>.02)>=12:
                gaps.append(dict(after=c['id'],start=gap[0][1],text=''.join(x[0] for x in gap)))
        phrase=clean(c.get('chinese',''));n=len(phrase)
        if not 1<=n<=6 or locked(c) or e-s<.55:continue
        local=[x for x in tokens if s-.11<=x[1]<min(e+.05,hi-.08)]
        if len(local)!=2*n or ''.join(x[0] for x in local)!=phrase*2 or len(set(x[3] for x in local))!=1:continue
        if n==1 and phrase in '哈呵嗯啊嘿':continue
        b=local[n][1]
        if b-s<.35 or b-local[n-1][1]<.32:continue
        l=round(s*100);m=round(b*100);r=round(min(e+.08,hi-.03)*100)
        y=levels[l:r]
        if not len(y):continue
        threshold=max(.009,float(y.max())*.07)
        first=np.flatnonzero(levels[l:m-9]>threshold)+l
        last=np.flatnonzero(levels[m-9:r]>threshold)+m-9
        if len(first)<10 or len(last)<10 or last[0]-first[-1]<16 or abs(last[0]-m)>10:continue
        other=copy.deepcopy(c)
        for row,x,z in [(c,s,float(first[-1]+4)/100),(other,float(last[0])/100,min(hi-.02,float(last[-1]+4)/100))]:
            row.update(start=x,end=z,clean_vocal_start=x,clean_vocal_end=z,sub_start=x,sub_end=z,duration=round(z-x,3),v22_token_times=[x,z],r2_split=c['id'])
        other.update(id=max(x['id'] for x in rows)+1+sum('r2_insert' in x for x in result),r2_insert=True,turn_id='R2_'+str(c['id']))
        result.append(other)
    return result,gaps
def verify(rows,voices):
    owners={};assigned={};ids=set()
    for c in rows:
        v=c['voice_id'];cid=c['character_id'];r=voices[v]
        if c['id'] in ids or c['end']<=c['start']:raise ValueError('Invalid cue '+str(c['id']))
        ids.add(c['id'])
        if owners.setdefault(r['file'],cid)!=cid or assigned.setdefault(cid,v)!=v:raise ValueError('Voice collision: '+cid)
        if c['actor_role']!=v or c['locked_gender']!=r['gender'] or c['voice_file']!=r['file']:raise ValueError('Voice metadata conflict '+cid)
def guard(rows,takes,voices):
    verify(rows,voices)
    if len(rows)!=len(takes):raise ValueError('Missing generated speech')
    for c,t in zip(rows,takes):
        if t['id']!=c['id'] or not t['text'].strip() or Path(t['ref']).resolve()!=Path(voices[c['voice_id']]['path']).resolve():raise ValueError('Unexpected take '+str(c['id']))
        if sf.info(t['path']).frames<2400:raise ValueError('Empty take')
def inspect(rows,wav,tokens,voices,cast,memory,report):
    protected={r['cid'] for r in cast['characters'] if r.get('rank') in cast.get('reserved_voices',{}) or 'LEAD' in r.get('rank','')}
    conflicts=speakers(rows,voices,protected,memory,[r.get('voice') for r in cast['characters']])
    rows,gaps=recover(rows,tokens,activity(wav))
    verify(rows,voices)
    save(report,dict(changes=[(c['id'],c['character_name'],c['r2_reason']) for c in rows if c.get('r2_reason')],restored=[c['start'] for c in rows if c.get('r2_insert')],conflicts=conflicts,possible_gaps=gaps))
    return rows
