from r2_edit import *
from original_plus import patch
from plus_guard import schedule_fitted
import inspect
def stamp(s):
    n=round(100*s)
    return '%d:%02d:%02d.%02d'%(n//360000,n//6000%60,n//100%60,n%100)
from plus_r2_schedule import schedule
def render():
    update()
    picks=read(d/'selected.json')
    cast=read(next(p.glob('cast_locks/*.json')))
    for x,t in zip(lines,picks,strict=True):
        i=x['id']
        assert i==t['id'] and Path(t['ref']).resolve()==Path(ref(i)).resolve()
        assert not set(t['flags'])&{'clip','active_end','impulse','short_speech'}
        assert not (orig[i]['flags']==[] and t['flags'] and i not in scripts and i not in switch)
        x['khmer_spoken']=t['text']
    safety(lines,cast,d)
    au.r2_schedule=schedule
    patch(au.render,[('slots=plan(lines,selected,duration)','slots,processed=r2_schedule(lines,selected,duration,processed)'),('z=fit(y,speed)','z=y')])
    audio,qa=au.render(lines,picks,2400,next(w.rglob('bgm.wav')),d)
    qa['tts_reused_from_previous_versions']=sum(Path(t['path']).parent!=bank for t in picks)
    qa.update(peak_drift=max(abs(x['drift_ms']) for x in lines),mean_drift=sum(abs(x['drift_ms']) for x in lines)/len(lines),warnings=sum(bool(t['flags']) for t in picks))
    save(d/'qa.json',qa)
    safety(lines,cast,d)
    print('timing',[(x['id'],x['drift_ms']) for x in lines if x['timing_flagged']])
    header=(w/'burn_pro_v5.ass').read_text('utf-8-sig').split('Dialogue:')[0]
    for x in lines:header+='Dialogue: 0,'+stamp(x['placed_start'])+','+stamp(x['placed_end'])+',Sub,,0,0,0,,'+x['khmer_spoken']+'\n'
    (d/'burn_pro_v5.ass').write_text(header,'utf8')
    (d/'filter.txt').write_bytes((w/'burn_filter_v5.txt').read_bytes().replace(b'[0:v]',b'[0:v]fps=25:start_time=0,',1))
def mux():
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-i',str(root/'General.mp4'),'-i','pro_v5_master_48k.wav','-/filter_complex','filter.txt','-map','[vout]','-map','1:a:0','-c:v','h264_nvenc','-cq','16','-c:a','aac','-b:a','256k','-t','2400','-movflags','+faststart','General_R2.mp4'],cwd=d,check=True)
if __name__=='__main__':
    if 'mux' not in sys.argv:render()
    if 'audio' not in sys.argv:mux()


