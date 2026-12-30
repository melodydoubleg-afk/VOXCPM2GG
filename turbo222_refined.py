"""Turbo post-pass. Window-scoped audit evidence, conservative timing and independent QC."""
from pathlib import Path
import collections,json,re
import numpy as np
def scoped(cues,work):
    groups=[]
    for p in sorted(Path(work).glob('win*/v219_source_audit.json')):
        turns=json.loads((p.parent/'spoken_turns_win.json').read_text(encoding='utf-8-sig'))['cues']
        start=max(0,turns[0]['start']-1.5)
        end=turns[-1]['end']+1.5
        rows=json.loads(p.read_text(encoding='utf-8-sig'))['audited_utterances']
        groups.append((p.parent.name,start,end,{r['utterance_id']:r for r in rows}))
    for c in cues:
        candidates=[]
        for window,start,end,items in groups:
            u=items.get(c.get('v219_utterance_id'))
            if not u or not start<=c['start']<=end:continue
            if c.get('v219_evidence') and c.get('v219_evidence')!=u.get('evidence'):continue
            if not c.get('v219_evidence') and abs(c['start']-start-u['global_start_sec'])>1:continue
            candidates.append((window,u))
        if len(candidates)==1:
            window,u=candidates[0]
            c['audit_window']=window
            c['scoped_id']=window+'/'+u['utterance_id']
            c['scoped_speaker']=u['speaker']
        else:c['scoped_speaker']=None
    return cues
def reassess(cues):
    for c in cues:
        issues=set(c['v221_speaker_review'])
        old=c.get('v22_source_speaker')
        name=c['character_name']
        src=c['scoped_speaker']
        if src==name and old!=src:
            issues.discard('audit_identity_changed')
        if c.get('speaker_edit'):
            # Keep an independent review queue for editorial changes even if evidence agrees.
            issues.add('verify_edit')
        if src and src!=name and not c.get('speaker_edit') and src!=old:
            if c['v22_evidence']['voice']!=name or c['v22_evidence']['visual']!=name:
                issues.add('scoped_disagreement')
        c['speaker_flags']=sorted(issues)
        c['timing_flags']=list(c['v221_timing_review'])
        c['uncertain']=bool(issues or c['timing_flags'])
        c['uncertainty_reason']=' | '.join(c['speaker_flags']+c['timing_flags'])
def timing(cues,wav):
    import soundfile as sf
    y,sr=sf.read(wav,dtype='float32')
    assert sr==16000 and y.ndim==1
    level=np.sqrt((y[:len(y)//160*160].reshape(-1,160)**2).mean(axis=1))
    for i,c in enumerate(cues):
        token=c.get('v22_token_times')
        if not token or not c['timing_flags'] or c.get('is_overlap') or c.get('split_speakers_needed'):continue
        start,end=c['start'],c['end']
        lo=cues[i-1]['end'] if i else 0
        hi=cues[i+1]['start'] if i+1<len(cues) else len(level)/100
        threshold=max(.006,.09*np.percentile(level[round(start*100):round(end*100)],95))
        for j,edge in enumerate((start,end)):
            x=token[j]
            if not .30<abs(edge-x)<=.51:continue
            # Expand only into verified vocal activity leading to or following a pause.
            if j and not end<x<hi-.03:continue
            if not j and not lo+.03<x<start:continue
            window=level[round(min(edge,x)*100):round(max(edge,x)*100)]
            active=np.flatnonzero(window>threshold)
            if len(active)<5 or max(np.diff(active))>6:continue
            if j:
                t=round(end+(active[-1]+1)*.01,3)
                quiet=level[round(t*100):round(t*100)+5]
                if t<hi-.04 and len(quiet)==5 and max(quiet)<threshold and active[0]<=4 and t-end<=.32:end=round(t+.03,3)
            else:
                t=round(x+active[0]*.01,3)
                quiet=level[round(t*100)-5:round(t*100)]
                if t>lo+.04 and len(quiet)==5 and max(quiet)<threshold and len(window)-active[-1]<=5 and start-t<=.32:start=round(t-.03,3)
        if (start,end)!=(c['start'],c['end']):
            c.update(start=start,end=end,clean_vocal_start=start,clean_vocal_end=end,duration=round(end-start,3),aligned_by='token and vocal activity')
            if 'timing_disagreement' in c['timing_flags'] and max(abs(start-token[0]),abs(end-token[1]))<=.3:c['timing_flags'].remove('timing_disagreement')
            c['uncertain']=bool(c['speaker_flags'] or c['timing_flags'])
            c['uncertainty_reason']=' | '.join(c['speaker_flags']+c['timing_flags'])
def plan(lines,best,total):
    # Same constraints as Turbo. Increase the penalty for large delays, keeping headroom for Rubber Band.
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    n=len(lines)
    eq=lil_matrix((n,6*n));ub=lil_matrix((2*n,6*n))
    targets=[];limits=[];bounds=[]
    for j,(c,t) in enumerate(zip(lines,best)):
        k=j*6;d=t['seconds'];cap=d-d/1.10
        bounds.extend([(0,None),(0,.135),(0,None),(0,cap),(0,d/1.10-d/1.15),(0,None)])
        eq[j,k:k+3]=[1,1,-1];targets.append(c['start']-t.get('onset',.026))
        ub[2*j,k+2]=1;ub[2*j,k+5]=-1;limits.append(.115)
        ub[2*j+1,k]=1;ub[2*j+1,k+3:k+5]=-1
        if j<n-1:ub[2*j+1,k+6]=-1
        limits.append((0 if j<n-1 else total)-d-.022)
    r=linprog([0,1.1,1,.75,3.5,26]*n,A_eq=eq.tocsr(),b_eq=targets,A_ub=ub.tocsr(),b_ub=limits,bounds=bounds,method='highs')
    if not r.success:raise ValueError(r.message)
    return [(round(float(x[0]),5),min(1.15,round(float(t['seconds']/(t['seconds']-x[3]-x[4])),5))) for x,t in zip(r.x.reshape(n,6),best)]

