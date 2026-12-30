from r2_edit import *
from copy import deepcopy
from plus_guard import select
import numpy as np
def analyze():
    files=[d/(name+'.json') for name in ['round1','round2','round3','round4']]
    jobs=[j for f in files if f.exists() for j in read(f)]
    scored=read(d/'scores.json') if (d/'scores.json').exists() else []
    done={t['path'] for t in scored}
    missing=[j for j in jobs if j['path'] not in done]
    if missing:
        assert all(Path(j['path']).exists() for j in missing)
        scored+=au.analyze(missing);save(d/'scores.json',scored)
    return scored
def choose():
    import plus_guard
    scores=analyze()
    targets=set(j['id'] for j in scores)
    groups=defaultdict(list)
    for t in scores+deepcopy(prior):
        i=t['id']
        if Path(t['ref']).resolve()!=Path(ref(i)).resolve():continue
        permitted={au.normalize(by[i]['khmer_spoken'])}
        if i in optional:permitted.add(au.normalize(optional[i]))
        if i in (104,105,786):permitted.add(au.normalize(texts.get(i,'')))
        if t['text'] in permitted or (t['take']>=81 and t['text'].rstrip('!?។ ') in {s.rstrip('!?។ ') for s in permitted}):groups[i].append(t)
    assert set(groups)==set(by),set(by)-set(groups)
    # Compute reference similarity against the original full roster, not just flagged lines.
    au.choose(lines,[t for pool in groups.values() for t in pool],2400)
    for j,x in enumerate(lines):
        i=x['id'];pool=groups[i]
        for t in pool:
            if t['path']==orig[i]['path']:t.update(deepcopy(orig[i]))
        if i not in targets:continue
        # Always retain the old clean option when changing it would introduce a defect.
        cost=lambda t:sum(dict(clip=100,active_end=80,active_start=50,impulse=80,short_speech=50,level=40).get(f,10) for f in t['flags'])
        best=min(cost(t) for t in pool)
        group=[t for t in pool if cost(t)==best]
        groups[i]=group
    picks=[]
    for j,x in enumerate(lines):
        i=x['id'];opts=groups[i]
        gap=(lines[j+1]['start'] if j+1<len(lines) else 2400)-x['start']
        def loss(t):
            return t['score']+max(0,t['seconds']-gap*1.04)*19+(.8 if t['path']!=orig[i]['path'] else 0)
        picks.append(min(opts,key=loss))
    # Resolve the full congested run, on either side of a late or early start.
    for _ in range(10):
        plan=au.plan(lines,picks,2400)
        bad=[i for i,(s,_) in enumerate(plan) if abs(s+picks[i].get('onset',.026)-lines[i]['start'])>.118]
        changed=False
        for k in bad:
            a=b=k
            while a>0 and plan[a][0]-plan[a-1][0]-picks[a-1]['seconds']/plan[a-1][1]<.06:a-=1
            while b+1<len(lines) and plan[b+1][0]-plan[b][0]-picks[b]['seconds']/plan[b][1]<.06:b+=1
            options=[]
            for j in range(a,b):
                for t in groups[lines[j]['id']]:
                    gain=picks[j]['seconds']-t['seconds']
                    if gain>.025 and t['score']<=picks[j]['score']+6:options.append((gain/(1+max(0,t['score']-picks[j]['score'])),j,t))
            if options:
                _,j,t=max(options,key=lambda z:z[0]);picks[j]=t;changed=True
        if not changed:break
    save(d/'selected.json',picks)
    flagged=[t['id'] for t in picks if t['flags']]
    print('Flags',[(t['id'],t['flags']) for t in picks if t['flags']],'tight',[lines[j]['id'] for j in bad],flush=True)
    return flagged,bad,picks
def second():
    flags,bad,picks=choose()
    ids=set(flags)
    for k in bad:
        for j in range(max(0,k-2),min(len(lines)-1,k+2)):
            if picks[j]['seconds']>(lines[j+1]['start']-lines[j]['start'])*1.05:ids.add(lines[j]['id'])
    jobs=[]
    for i in sorted(ids):
        text=by[i]['khmer_spoken']
        alt=optional.get(i,text).rstrip('!?។ ')+'។'
        jobs+=jobs_for(i,text,5,71,ref(i))+jobs_for(i,alt,5,81,ref(i))
    if jobs:
        save(d/'round3.json',jobs)
        env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
        subprocess.run([sys.executable,'-B','-u',str(R/'plus_generate_r2.py'),str(d/'round3.json'),'--solo'],check=True,env=env)
        choose()
if __name__=='__main__':
    update()
    if 'score' in sys.argv:choose()
    else:second()
