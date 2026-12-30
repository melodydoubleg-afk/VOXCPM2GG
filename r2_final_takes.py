from r2_polish import *
import r2_render as render
def finish():
    update()
    current=read(d/'chosen_v222.json')
    jobs=read(d/'polish.json')
    assert all(Path(j['path']).exists() for j in jobs)
    pool=au.analyze(jobs)
    save(d/'new_analysis.json',pool)
    scored=pool+read(d/'selected.json')
    au.choose(lines,scored,2400)
    for j,(x,b) in enumerate(zip(lines,current,strict=True)):
        i=x['id']
        if i not in fresh and i not in tight:continue
        opts=[t for t in pool if t['id']==i]
        if i in [51,54,138,142,144,466,608,734,826,786]:opts.append(b)
        gap=lines[j+1]['start']-x['start']
        def loss(t):
            hard=bool(set(t['flags'])-{'pitch_jump','possible_repeat','pause','long_take','timbre_outlier'})
            return (hard,len(t['flags']),t['score']+max(0,t['seconds']-gap*1.055)*(65 if i in tight else 15))
        current[j]=min(opts,key=loss)
        print(i,current[j]['text'],current[j]['seconds'],round(gap,2),current[j]['flags'])
    save(d/'selected.json',current)
if __name__=='__main__':
    finish()
    render.render()
