from r2_last import *
import r2_render
import numpy as np
def active(t,s):
    raw,sr=au.sf.read(t['path'],dtype='float32')
    y=au.fit(au.clean(raw),s)
    level=au.rms(au.frames(y),1)
    a=np.flatnonzero(level>max(.002,max(level)*.035))[0]*.01
    return len(y)/sr-a,a
if __name__=='__main__':
    update()
    out=d/'pre_last.json'
    if not out.exists():save(out,read(d/'chosen_v222.json'))
    current=read(out)
    pool=au.analyze(read(d/'last.json'))
    save(d/'last_scores.json',pool)
    au.choose(lines,pool+read(out),2400)
    for j,(x,b) in enumerate(zip(lines,current,strict=True)):
        i=x['id']
        if i not in variants:continue
        opts=[t for t in pool if t['id']==i and not t['flags']]
        if i==786:opts=[t for t in opts if .65<t['seconds']<1.05]+[b]
        if i==787:opts=[t for t in opts if .24<t['seconds']<.67]+[b]
        if i==457:opts=[t for t in opts if 3.55<=t['seconds']<5.45]
        if i==734:opts=[t for t in opts if t['seconds']<1.6]
        # The source calls for three pleas. Keep the repeat warning visible.
        if i==608:opts=[t for t in pool if t['id']==608 and t['take']==170 and t['flags']==['possible_repeat']]
        if not opts:continue
        def cost(t):
            if i==786:return active(t,1.15)[0]+.004*t['score']
            if i==787:return active(t,1.)[1]+.002*t['score']
            return t['score']+max(0,t['seconds']-b['seconds'])*1.5
        current[j]=min(opts,key=cost)
        print(i,current[j]['text'],current[j]['seconds'],current[j]['flags'])
    save(d/'selected.json',current)
    r2_render.render()
