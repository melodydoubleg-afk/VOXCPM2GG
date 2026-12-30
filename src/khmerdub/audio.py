from pathlib import Path
from copy import deepcopy
import time,re
import soundfile as sf
import turbo222_audio as a
from turbo222_r2 import guard,save,load
from turbo222_refined import plan
from fresh25_refine import precise
from plus_guard import select
from .review import protect
from . import worker

def retry_positions(cues,takes,total,planner):
    """Use extra space only to diagnose congestion. Rendering keeps the hard end."""
    try:
        return planner(cues,takes,total)
    except ValueError:
        extra=sum(t['seconds']+.1 for t in takes)
        positions=plan(cues,takes,total+extra)
        # Include the last crowded run when it spills beyond the clip.
        for i in reversed(range(len(positions))):
            start,speed=positions[i]
            end=start+takes[i]['seconds']/speed
            if end+.05<=total:break
            positions[i]=(max(start,cues[i]['start']+.2),speed)
            total=start
        return positions

def choose(rows,takes,duration):
    try:return select(rows,takes,duration)
    except ValueError:
        a.choose(rows,takes,duration)
        return [min((t for t in takes if t['id']==c['id']),key=lambda t:(bool(t['flags']),t['seconds'])) for c in rows]

def master(k,cast,bank,cues,bgm_wav,work_dir,total_dur,speech_style='day2day',previous=None):
    work=Path(work_dir)
    protect(k,cues,cast,work)
    save(work/'translated04.json',cues)
    root=work/'generation';folder=root/'takes';folder.mkdir(parents=True,exist_ok=True)
    metrics={}
    def req(c,n):
        j=a.request(c,folder,n,Path(bank[c['voice_id']]['path']),n>=3)
        if n>=7:j['path']=j['path'].replace('.wav','_rescue.wav')
        return j
    def run(jobs,tag):
        if not jobs:return []
        t=time.monotonic()
        manifest=folder/(tag+'.json')
        reuse=manifest.exists() and load(manifest)==jobs
        if reuse:
            try:reuse=all(sf.info(j['path']).frames>=2400 for j in jobs)
            except Exception:reuse=False
        pending=[] if reuse else jobs
        if not reuse:
            if previous:
                from .take_cache import restore
                pending=restore(jobs,previous/work.name/'generation'/'takes')
            if pending:
                request=folder/(tag+'_pending.json') if previous else manifest
                save(request,pending)
                worker.generate(request,pending[0]['solo'])
            if previous:save(manifest,jobs)
        scores=a.analyze(jobs)
        metrics[tag]=dict(count=len(jobs),valid=len(scores),seconds=round(time.monotonic()-t,2),cached=reuse,generated=len(pending))
        print('V22004',tag,metrics[tag],flush=True)
        save(work/'generation_metrics.json',metrics)
        return scores
    try:
        takes=run([req(c,n) for c in cues for n in range(3 if bank[c['voice_id']]['role']=='Female lead' else 2)],'initial')
        first=a.choose(cues,takes,total_dur)
        pos=retry_positions(cues,first,total_dur,plan)
        jobs=[];overflow=[]
        for c,t,(at,speed) in zip(cues,first,pos):
            if t['flags'] or speed>=1.12 or abs(at-c['start'])>=.14 or t['seconds']>t['budget']*1.14:
                jobs.extend([req(c,3),req(c,4)])
            if t['seconds']>1.12*t['budget'] and not c.get('translation_protected'):
                overflow.append(dict(id=c['id'],actual=t['seconds'],avail=t['budget']))
        rewritten=[]
        if overflow:
            try:rewritten=k.rewrite_overflow_lines_gemini(deepcopy(cues),overflow,strictness=.90,speech_style=speech_style)
            except Exception as e:print('Keeping original translation',type(e).__name__)
        by={c['id']:c for c in cues}
        for q in rewritten or []:
            c=by[q['id']];text=(q.get('khmer_spoken') or '').strip()
            if c.get('translation_protected') or not re.search('[ក-៿]',text) or len(text)>=len(c['khmer_spoken']):continue
            if c['khmer_spoken'].endswith(('?','!')):text=text.rstrip('។!?')+c['khmer_spoken'][-1]
            jobs.extend(req(dict(c,khmer_spoken=text),n) for n in (5,6))
        takes+=run(jobs,'retry')
        best=choose(cues,takes,total_dur)
        positions=retry_positions(cues,best,total_dur,precise)
        ids=set()
        for i,(c,t,(at,speed)) in enumerate(zip(cues,best,positions)):
            if t['flags']:ids.add(i)
            if abs(at+t.get('onset',.026)-c['start'])>.145:
                ids.add(i)
                for j in range(i-1,max(-1,i-3),-1):
                    if positions[j+1][0]-positions[j][0]-best[j]['seconds']/positions[j][1]>.10:break
                    ids.add(j)
        if ids:
            takes+=run([req(dict(cues[i],khmer_spoken=best[i]['text']),n) for i in sorted(ids) for n in (7,8)],'rescue')
            best=choose(cues,takes,total_dur)
    finally:worker.stop()
    save(root/'analysis.json',takes)
    guard(cues,best,bank)
    a.plan=precise
    result,qa=a.render(cues,best,total_dur,bgm_wav,work)
    if any(c['truncated_ms'] or c['placed_end']<=c['placed_start'] or c['applied_speed']>1.150001 for c in cues):raise ValueError('Invalid playback')
    qa.update(source_timing_reviews=sum(bool(c.get('timing_flags')) for c in cues),
              translation_reviews=sum(bool(c.get('translation_review')) for c in cues),
              acoustic_warnings=sum(bool(t['flags']) for t in best),
              source_count=sum(len(c['source_ids']) for c in cues))
    qa['production_blocked']=bool(qa['production_blocked'] or qa['translation_reviews'])
    save(work/'qa04.json',qa)
    return result,qa

