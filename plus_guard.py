from collections import Counter,defaultdict
from pathlib import Path
import json,re
import v222_audio as au
def safety(rows,cast,work):
    byname={r['canonical_name']:r for r in cast['characters']}
    counts=Counter(x['character_id'] for x in rows)
    expected={'MALE_LEAD':'M4_','SECOND_MALE_LEAD':'M2_','FEMALE_LEAD':'female_lead_S5','SECOND_FEMALE_LEAD':'female_lead_S2'}
    mapv={};unused=[]
    for name,r in byname.items():
        if r['rank'] in expected and not counts[r['cid']]:
            unused.append(dict(name=name,reserved=expected[r['rank']],reason='No assigned dialogue. Check source before any reassignment.'))
    checks=[]; seen=defaultdict(Counter)
    for x in rows:
        if x.get('lrasd_confirmed') and x.get('lrasd_face_id') and 'UNKNOWN' not in x['character_id']:seen[x['lrasd_face_id']][x['character_id']]+=1
    for j,x in enumerate(rows):
        cid=x['character_id'];v=x['actor_role'];name=x['character_name']; f=x.get('lrasd_face_id')
        if mapv.setdefault(cid,v)!=v:raise ValueError('Voice switch '+cid)
        for r in cast['characters']:
            prefix=expected.get(r['rank'])
            if prefix and (cid==r['cid'])!=v.startswith(prefix):raise ValueError('Reserved voice conflict '+cid)
        evidence=x.get('v219_evidence','')
        face=False;reason=[]
        if f and seen[f] and x.get('lrasd_confirmed'):
            who,n=seen[f].most_common(1)[0]
            if n>=4 and n/sum(seen[f].values())>=.75:
                face=who==cid
                if not face:reason.append('face conflict '+who)
        ev=x.get('v22_evidence') or {}
        voice=ev.get('voice')==name
        if 'UNKNOWN' in cid or 'EXTRA' in cid:reason.append('unidentified')
        if not evidence:reason.append('missing source support')
        if j and x['start']-rows[j-1]['end']<.5 and x.get('chinese') and rows[j-1].get('chinese','').endswith(x['chinese']):reason.append('possible split echo')
        if any(t in (x.get('uncertainty_reason') or '') for t in ('gender_disagreement','speaker_disagreement','overlap','multiple_asr_speakers')):reason.append('conflicting evidence')
        if x.get('timing_flagged'):reason.append('placement')
        priority='review' if reason else 'corroborated' if (face or voice) and (x.get('v219_confidence') or 0)>=.9 else 'unverified'
        checks.append(dict(id=x['id'],time=x['start'],original_flag=x.get('uncertain'),original_reason=x.get('uncertainty_reason'),role=name,voice=v,status=priority,reasons=reason))
    if len(set(mapv.values()))!=len(mapv):raise ValueError('Shared voice')
    au.save(Path(work)/'identity_checks.json',dict(unused=unused,checks=checks))
    return checks

def select(lines,takes,total):
    # Preserve matching text, reference and every sample. Prefer clean options near the original onset.
    from scipy.optimize import linprog
    group=defaultdict(list)
    for t in takes:group[t['id']].append(t)
    picks=au.choose(lines,takes,total)
    for i,x in enumerate(lines):
        opts=group[x['id']]
        clean=[t for t in opts if not t['flags']]
        if clean:opts=clean
        group[x['id']]=opts
        picks[i]=min(opts,key=lambda t:t['score'])
    for _ in range(8):
        plan=au.plan(lines,picks,total);changed=False
        for i,(at,sp) in enumerate(plan):
            if at+picks[i].get('onset',.026)-lines[i]['start']<.115:continue
            options=[]
            for j in range(i-1,max(i-9,-1),-1):
                if plan[j][0]+picks[j]['seconds']/plan[j][1]<plan[j+1][0]-.06:break
                for z in group[lines[j]['id']]:
                    gain=picks[j]['seconds']-z['seconds']
                    if gain>.02 and len(z['flags'])<=len(picks[j]['flags']):options.append((gain/(1+max(0,z['score']-picks[j]['score'])),j,z))
            if options:
                _,j,z=max(options,key=lambda y:y[0]);picks[j]=z;changed=True
        if not changed:break
    return picks

def schedule_fitted(lines,takes,total,audio):
    """Schedule actual rendered samples. Any rate change starts from original clean speech."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    n=len(lines);sr=au.SR
    speeds=[r for _,r in au.plan(lines,takes,total)]
    z=[au.fit(y,s) for y,s in zip(audio,speeds)]
    for step in range(4):
        mat=lil_matrix((4*n,3*n));rhs=[];starts=[]
        for i,(x,y) in enumerate(zip(lines,z)):
            lvl=au.rms(au.frames(y),1);on=np.flatnonzero(lvl>max(.002,max(lvl)*.035))[0]*.01
            target=x['start']-on;starts.append(target)
            mat[4*i,i]=1
            if i<n-1:mat[4*i,i+1]=-1
            rhs.append((total if i==n-1 else 0)-len(y)/sr-.009)
            mat[4*i+1,i]=1;mat[4*i+1,i+n]=-1;rhs.append(target)
            mat[4*i+2,i]=-1;mat[4*i+2,i+n]=-1;rhs.append(-target)
            mat[4*i+3,i+n]=1;mat[4*i+3,i+2*n]=-1;rhs.append(.134)
        sol=linprog([0]*n+[1]*n+[45]*n,A_ub=mat.tocsr(),b_ub=rhs,bounds=(0,None),method='highs')
        if not sol.success:raise RuntimeError('Speech cannot fit safely')
        at=sol.x[:n];bad=np.flatnonzero(abs(at-starts)>.148)
        if not len(bad) or step==3:break
        changes=set()
        for i in bad:
            for j in range(i-1 if at[i]>starts[i] else i,max(-1,i-5),-1):
                if j+1<n and at[j]+len(z[j])/sr<at[j+1]-.04:break
                if speeds[j]<1.148:changes.add(j)
        if not changes:break
        for j in changes:
            speeds[j]=min(1.15,speeds[j]+.04)
            z[j]=au.fit(audio[j],speeds[j])
    return list(zip(at.tolist(),speeds)),z
