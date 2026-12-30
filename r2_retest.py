from fresh25 import D,work,R
from turbo222_r2 import *
import turbo222_audio as audio
from fresh25_refine import precise
import time,subprocess,sys
w=work('refined')
out=D.parent/'TurboR2';out.mkdir(exist_ok=True)
old=D.parent/'Fresh25R1'
rows=load(old/'placed_v222.json')
prior={t['id']:t for t in load(old/'chosen_v222.json')}
cast=load(D/'refined/turbo222_cast/cast_lock_Chinese.json')
voices={c['voice_id']:dict(path=t['ref'],file=c['voice_file'],gender=c['locked_gender']) for c,t in zip(rows,prior.values())}
f=R/'references/_sanitized_v20/PACK_F2_GENTLE_v20clean.wav'
voices['PACK_F2_GENTLE']=dict(path=str(f),file=f.name,gender='FEMALE')
memory={}
initial=time.time()
rows=inspect(rows,w/'vocals_16k_mono.wav',load(w/'speaker_qc/tokens.json'),voices,cast,memory,out/'review.json')
report=load(out/'review.json')
print(memory,report['restored'],report['conflicts'],len(report['possible_gaps']))
print([(i,n) for i,n,r in report['changes'] if n!='管家'])
bank=out/'takes';bank.mkdir(exist_ok=True)
jobs=[];reuse=[]
for c in rows:
    if c.get('r2_reason') or c.get('r2_insert'):
        if c['chinese'].strip('，。') in ('庭深','南初'):c.update(khmer_spoken={'庭深':'ទីងសិន','南初':'ណាន់ឈូ'}[c['chinese'].strip('，。')])
        jobs.extend(audio.request(c,bank,j,Path(voices[c['voice_id']]['path'])) for j in range(4))
    else:reuse.append(prior[c['id']])
if __name__=='__main__' and 'run' in sys.argv:
    assert not report['conflicts']
    audio.batch(jobs,bank,'initial')
    from turbo222_worker import stop
    stop()
    q=next(c for c in rows if c['id']==312)
    assert q['chinese']=='你快管管南初吧'
    q['khmer_spoken']=q['khmer_sub']='ជួយប្រដៅណាន់ឈូផង!'
    jobs2=[audio.request(q,bank,n,Path(voices[q['voice_id']]['path'])) for n in range(5,9)]
    audio.batch(jobs2,bank,'shorter')
    stop()
    pool=audio.analyze([j for j in jobs if j['id']!=312]+jobs2)
    best=audio.choose(rows,pool+copy.deepcopy(reuse),1500)
    for i,(c,t) in enumerate(zip(rows,best)):
        if not c.get('r2_reason') and not c.get('r2_insert'):best[i]=prior[c['id']]
        elif t['flags']:print('Warning',c['id'],t['flags'])
    for i,t in enumerate(best):
        if t['id']==316:best[i]=next(r for r in pool if r['id']==316 and r['take']==0 and not r['flags'])
        if t['id']==311:
            assert Path(t['path']).name=='0311_3_4ab4986c578632.wav'
            y=sf.read(t['path'],dtype='float32')[0]
            assert np.max(abs(y[38400:40320]))<.01
            dest=bank/'checked311.wav'
            sf.write(dest,y[:39360],48000,subtype='FLOAT')
            t['path']=str(dest)
            t.update(audio.rate_take(t));t['flags']=audio.warnings(t)
    guard(rows,best,voices)
    audio.plan=precise
    _,qc=audio.render(rows,best,1500,w/'demucs_fast_1500s/bgm.wav',out)
    qc['tts_reused_from_previous_versions']=len(reuse)
    print('Late',[(c['id'],c['drift_ms']) for c in rows if c['timing_flagged']])
    save(out/'mix.json',qc)
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(D/'Chinese.mp4'),'-i',str(out/'pro_v5_master_48k.wav'),'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac','-b:a','192k','-movflags','+faststart',str(out/'R2.mp4')],check=True)
    print('Done',time.time()-initial)


