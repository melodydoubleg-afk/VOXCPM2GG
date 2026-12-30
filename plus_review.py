from original_plus import P,read,save,summary
from pathlib import Path
from collections import Counter
import statistics,subprocess,re
def report():
    summary()
    metrics=read(P/'metrics.json')
    work=P/'work_v22_2_General_2400s'
    cues=read(work/'placed_v222.json')
    takes=read(work/'chosen_v222.json')
    assert len(cues)==len(takes)>0
    delta=[abs(x['drift_ms']) for x in cues]
    movie=next(P.glob('PRO*.mp4'))
    probe=subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',movie])
    duration=float(probe)
    assert abs(duration-2400)<0.5
    audio=subprocess.run(['ffmpeg','-nostdin','-v','info','-i',movie,'-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True)
    s=audio.stderr.decode('utf8','replace').split('Summary:')[-1]
    mapping=read(P/'voices.json')
    assert all(mapping[c['character_id']]==c['actor_role'] for c in cues)
    metrics.update(version='V22.2 Original Plus',duration=duration,drift_mean_ms=statistics.mean(delta),over150=sum(v>150 for v in delta),worst_ms=max(delta),warnings=sum(bool(x['flags']) for x in takes),overlap=sum(a['placed_slot_end']>b['placed_slot_start'] for a,b in zip(cues,cues[1:])),cutoffs=sum(bool(c['truncated_ms']) for c in cues),lufs=float(re.search(r'I:\s+([-\d.]+) LUFS',s)[1]),true_peak=float(re.search(r'Peak:\s+([-\d.]+) dBFS',s)[1]),voices=Counter(c['actor_role'] for c in cues))
    delay=P/'key_wait.json'
    metrics['active_seconds']=metrics['seconds']-(read(delay) if delay.exists() else 0)
    save(P/'review.json',metrics)
if __name__=='__main__':report()
