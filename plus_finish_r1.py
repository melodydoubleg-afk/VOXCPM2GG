from plus_r1 import *
from plus_guard import safety,select
import json,re
cast=read(next(P.glob('cast_locks/*.json')))
base=read(d/'cues.json')
by={x['id']:x for x in base}
extra={180:'ខ្ញុំរស់បានយូរ ច្រណែនឬ?',183:'តែនាងសល់តែប្រាំពីរថ្ងៃទេ!',184:'ស្អីគេ?',206:'បងមិនដឹងថាអូនជាស្រីទេឬ?',442:'បើចង់រាប់ខ្ញុំជាប្អូនស្រី',519:'អ៊ីចឹង',707:'ខ្ញុំនឹងដុតផ្ទះលោកឧត្តមសេនីយ៍ចោល!'}
for i,zh in {180:'怎么我命长羡慕了',183:'你啊就只能活七天咯',206:'你不知道我是女子啊',442:'那你要认我做妹妹的话',707:'我把将军府一把火烧了'}.items():by[i]['chinese']=zh
for i,model in [(184,185),(519,518)]:
    for key in ('character_id','character_name','voice_id','actor_role','voice_file'):by[i][key]=by[model][key]
for i,text in extra.items():by[i]['khmer_spoken']=text
by[183].update(start=427.65,end=429.97)
by[184].update(start=430.72,end=431.6)
for i in (203,475,708):by[i-1]['end']=by[i]['end'];del by[i]
rows=list(by.values())
for x in rows:x['duration']=round(x['end']-x['start'],4)
def more():
    jobs=[]
    for i in extra:
        x=by[i]
        for j in range(20,26):jobs.append(au.request(x,bank,j,Path(voices[x['actor_role']]['path'])))
    save(d/'extra.json',jobs)
    for name in ['pending','extra']:
        todo=[x for x in read(d/(name+'.json')) if not Path(x['path']).exists()]
        if todo:
            save(d/'todo.json',todo)
            subprocess.run([sys.executable,'-B','-u',str(R/'plus_generate.py'),str(d/'todo.json')],check=True)
def score():
    jobs=[x for name in ('pending','extra','round2') if (d/(name+'.json')).exists() for x in read(d/(name+'.json'))]
    scored=read(d/'scored.json') if (d/'scored.json').exists() else []
    known={x['path'] for x in scored}
    scored+=au.analyze([x for x in jobs if x['path'] not in known])
    save(d/'scored.json',scored)
    candidates=read(w/'generation/analysis.json')+scored
    keep=[]
    for t in candidates:
        x=by.get(t['id'])
        if not x or au.normalize(t['text'])!=au.normalize(x['khmer_spoken']) or Path(t['ref']).resolve()!=Path(voices[x['actor_role']]['path']).resolve():continue
        keep.append(t)
    picks=select(rows,keep,2400)
    save(d/'picks.json',picks)
    planned=au.plan(rows,picks,2400)
    bad=[x['id'] for x,z in zip(rows,picks) if z['flags']]
    late=[x['id'] for x,z,(s,_) in zip(rows,picks,planned) if s+z.get('onset',.026)-x['start']>.15]
    print('warnings',bad,'late',late,flush=True)
    if not (d/'round2.json').exists():
        jobs=[]
        for i in sorted(set(bad+[k-j for k in late for j in (1,2) if k-j in by])):
            x=by[i]
            for n in range(30,34):jobs.append(au.request(x,bank,n,Path(voices[x['actor_role']]['path'])))
        save(d/'round2.json',jobs)
    return picks
def stamp(s):
    n=round(100*s)
    return '%d:%02d:%02d.%02d'%(n//360000,n//6000%60,n//100%60,n%100)
def render():
    picks=read(d/'picks.json')
    assert len(picks)==len(rows)
    for x,t in zip(rows,picks):
        assert x['id']==t['id'] and au.normalize(t['text'])==au.normalize(x['khmer_spoken'])
    safety(rows,cast,d)
    from original_plus import patch
    from plus_guard import schedule_fitted
    au.schedule_fitted=schedule_fitted
    patch(au.render,[('slots=plan(lines,selected,duration)','slots,processed=schedule_fitted(lines,selected,duration,processed)'),('z=fit(y,speed)','z=y')])
    audio,qa=au.render(rows,picks,2400,next(w.rglob('bgm.wav')),d)
    qa['tts_reused_from_previous_versions']=sum(Path(t['path']).parent!=bank for t in picks)
    placed=read(d/'placed_v222.json')
    checks=safety(placed,cast,d)
    save(d/'result.json',dict(qa=qa,warnings=sum(bool(t['flags']) for t in picks),roles=Counter(x['actor_role'] for x in placed),mean_ms=sum(abs(x['drift_ms']) for x in placed)/len(rows),worst_ms=max(abs(x['drift_ms']) for x in placed),review=Counter(x['status'] for x in checks if x['original_flag'])))
    header=(w/'burn_pro_v5.ass').read_text('utf-8-sig').split('Dialogue:')[0]
    for x in placed:header+='Dialogue: 0,'+stamp(x['placed_start'])+','+stamp(x['placed_end'])+',Sub,,0,0,0,,'+x['khmer_spoken']+'\n'
    (d/'burn_pro_v5.ass').write_text(header,'utf8')
    (d/'filter.txt').write_bytes((w/'burn_filter_v5.txt').read_bytes())
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(w/'clip_v8_2400s.mp4'),'-i',str(audio),'-/filter_complex','filter.txt','-map','[vout]','-map','1:a:0','-c:v','h264_nvenc','-cq','16','-c:a','aac','-b:a','256k','-t','2400','-movflags','+faststart','General_R1.mp4'],cwd=d,check=True)
if __name__=='__main__':
    if 'render' in sys.argv:render()
    else:
        more();score()
        jobs=[j for j in read(d/'round2.json') if not Path(j['path']).exists()]
        if jobs:
            save(d/'todo2.json',jobs)
            subprocess.run([sys.executable,'-B','-u',str(R/'plus_generate.py'),str(d/'todo2.json')],check=True)
            score()
        render()
