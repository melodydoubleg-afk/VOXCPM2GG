from r2film import *
import turbo222_audio as audio
from fresh25_refine import precise
import soundfile as sf
p=part(1)
d=p/'doctor';d.mkdir(exist_ok=True)
r=report(1)
rows=r['cues'];ts=read(p/'chosen_v222.json')
new='SWEET_YOUNG_FEMALE'
ref=root/'references/_sanitized_v20'/(new+'_v20clean.wav')
assert ref.exists() and new not in read(full/'memory.json').values()
ids=[j for j,c in enumerate(rows) if c['character_id']=='CHAR_UNKNOWN_FEMALE_2']
assert len(ids)==3
jobs=[]
for j in ids:
    c=rows[j];c.update(voice_id=new,actor_role=new,voice_file=ref.name)
    jobs.extend(audio.request(c,d,n,ref) for n in range(6))
audio.batch(jobs,d,'initial')
from turbo222_worker import stop
stop()
pool=audio.analyze(jobs)
audio.choose(rows,[t.copy() for t in ts]+pool,sec(1))
for j in ids:
    opts=[x for x in pool if x['id']==rows[j]['id'] and not x['flags'] and x['seconds']<=x['budget']*1.13]
    print([(x['seconds'],x['budget'],x['flags']) for x in pool if x['id']==rows[j]['id']])
    assert opts
    ts[j]=min(opts,key=lambda x:x['score'])
def schedule(lines,best,total):
    slots=[(c['placed_slot_start'],c['applied_speed']) for c in lines]
    for j in ids:
        t=best[j];target=rows[j]['start']-t['onset']
        budget=rows[j+1]['placed_slot_start']-target-.06
        slots[j]=(target,min(1.15,max(1,t['seconds']/budget)))
    return slots
audio.plan=schedule
_,qa=audio.render(rows,ts,sec(1),source(1)/('demucs_fast'+tag(1))/'bgm.wav',d)
assert qa['timing_flagged_turns']<=r['qa_stats']['timing_flagged_turns']
save(d/'report.json',dict(cues=rows,qa_stats=qa,v219_final_qc_summary=None))
subprocess.run(['ffmpeg','-y','-v','error','-i',str(media(1)),'-i',str(d/'pro_v5_master_48k.wav'),'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k',str(d/'dub.mp4')],check=True)
for name in ['pro_v5_master_48k.wav','pro_v5_voices_48k.wav','report.json','placed_v222.json','chosen_v222.json','audio_checks.csv','dub.mp4']:
    shutil.copy2(p/name,d/('prior_'+name))
    (d/name).replace(p/name)
memory=read(full/'memory.json');memory['CHAR_UNKNOWN_FEMALE_2']=new;save(full/'memory.json',memory)
print('Doctor revoice complete')
