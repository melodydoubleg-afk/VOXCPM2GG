from original_plus import P,read,save,R
import zipbank,v222_audio as au,sys,subprocess,os
from pathlib import Path
from collections import Counter
w=next(P.glob('work*'))
d=P.parent/'OriginalPlus_R1'
d.mkdir(exist_ok=True)
bank=d/'takes';bank.mkdir(exist_ok=True)
voices=zipbank.voices()
src=read(w/'placed_v222.json'); prior=read(w/'chosen_v222.json')
assert len(src)==1050 and src[866]['start']==2005.48 and src[866]['chinese']==src[865]['chinese'] and src[870]['chinese']=='我是不是说错了什么'
edits={526:('逃跑的仆人','male_lead_M1_cinematic_narrator')}
for i in [572,573,574,575,594,595,596]:edits[i]=('管家','M5_confident_action')
for i in [609,610,611,*range(614,620)]:edits[i]=('UNKNOWN_MALE_2','P05')
fix={841:'គាត់និងមេម៉ាយស្អាត',842:'អាយុជាងសែសិបឆ្នាំ',843:'សន្យារៀបការនឹងគ្នា',844:'មិនទះថែមពីរដៃទៀតទេឬ?'}
def prepare():
    jobs=[];rows=[]
    for j,(x,t) in enumerate(zip(src,prior,strict=True)):
        i=x['id']
        if i==867:continue
        if i in edits:
            assert x['actor_role']=='P04'
            name,v=edits[i];x.update(character_name=name,character_id='CHAR_'+name,voice_id=v,actor_role=v,voice_file=voices[v]['file'])
        if i in fix:x['khmer_spoken']=fix[i]
        rows.append(x)
        count=5 if i in edits or i in fix else 3 if t['flags'] or any(y['timing_flagged'] for y in src[j:j+3]) else 0
        for n in range(10,10+count):
            job=au.request(x,bank,n,Path(voices[x['actor_role']]['path']))
            if not Path(job['path']).exists():jobs.append(job)
    save(d/'cues.json',rows)
    if jobs:
        save(d/'pending.json',jobs)
        subprocess.run([sys.executable,'-B','-u',str(R/'plus_generate.py'),str(d/'pending.json')],check=True)
if __name__=='__main__':prepare()
