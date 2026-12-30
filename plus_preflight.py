"""Offline guard for completed Original Plus jobs. Reads local source audits only."""
import argparse,re
from plus_guard import *
from collections import defaultdict
def inspect_job(work,cast,out):
    out.mkdir(parents=True,exist_ok=True)
    orig=au.read(work/'placed_v222.json')
    used=au.read(work/'chosen_v222.json')
    assert len(orig)==len(used)
    src=defaultdict(list)
    for f in work.glob('win*/v219_source_audit.json'):
        for a in au.read(f)['audited_utterances']:
            if a.get('evidence'):src[a['evidence']].append(a)
    if not src:raise ValueError('Missing cached source audit. Cannot verify.')
    checks=safety(orig,cast,out)
    issues=[];redo=set()
    def clean(s):return re.sub(r'[^一-龥a-z0-9]','',s.lower()).replace('親','亲')
    for j,(x,t,r) in enumerate(zip(orig,used,checks,strict=True)):
        assert x['id']==t['id']
        z=src.get(x.get('v219_evidence'),[])
        reasons=list(r['reasons'])
        matches=[v for v in z if v['utterance_id']==x.get('v219_utterance_id')] or z
        if len(matches)==1:
            ref=matches[0]
            if clean(ref['speaker'])!=clean(x['character_name']):reasons.append('source speaker differs')
            draft=clean(''.join(y['chinese'] for y in orig[max(0,j-3):j+4]))
            raw=clean(ref['transcript'])
            if len(raw)>=4 and any(raw[k:k+4] not in draft for k in range(len(raw)-3)):reasons.append('check missing words')
        elif not matches:reasons.append('no matched source')
        if t['flags']:redo.add(x['id']); reasons+=t['flags']
        if x['timing_flagged']:
            redo.update(y['id'] for y in orig[max(0,j-2):j+1])
        if reasons or x.get('uncertain'):
            issues.append(dict(r,reasons=reasons,transcript=x['chinese'],source=[(v['speaker'],v['transcript']) for v in matches],drift_ms=x['drift_ms'],khmer=x['khmer_spoken']))
    result=dict(ready=not issues and not au.read(out/'identity_checks.json')['unused'],source_entries=sum(map(len,src.values())),retake_ids=sorted(redo),issues=issues)
    au.save(out/'preflight.json',result)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    w,=a.project.glob('work_v22_2_*')
    cast,=(a.project/'cast_locks').glob('cast_lock*.json')
    r=inspect_job(w,au.read(cast),a.output)
    print('Source entries',r['source_entries'],'Retake candidates',len(r['retake_ids']),'ready',r['ready'])
    raise SystemExit(0 if r['ready'] else 2)
