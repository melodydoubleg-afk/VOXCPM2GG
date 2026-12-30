from r2_base import *
import re,numpy as np
from scipy.signal import correlate
from zipbank import voices
v=voices();f=d/'General_R2.mp4'
x=read(d/'placed_v222.json');picked=read(d/'chosen_v222.json')
assert [i['id'] for i in x]==[i['id'] for i in lines]
assert all(b['placed_slot_start']>=a['placed_slot_end'] for a,b in zip(x,x[1:]))
assert all(b['placed_slot_end']<=2400 and b['truncated_ms']==0 and b['applied_speed']<=1.15 for b in x)
for c,t in zip(x,picked,strict=True):
    assert c['id']==t['id'] and c['khmer_spoken']==t['text'] and Path(t['ref']).samefile(v[c['actor_role']]['path'])
    assert (c['character_id']=='CHAR_轩辕鸣')==c['actor_role'].startswith('M4_')
    assert (c['character_id']=='CHAR_大皇子')==c['actor_role'].startswith('M2_')
    assert au.sf.info(c['tts_wav']).samplerate==48000
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=duration,nb_frames,codec_name,width,height,start_time','-of','json',f]))
print(probe,flush=True)
assert abs(float(probe['streams'][0]['duration'])-2400)<=.05
assert abs(float(probe['streams'][1]['duration'])-2400)<=.05
log=subprocess.run(['ffmpeg','-nostdin','-xerror','-v','info','-i',f,'-map','0:v','-map','0:a','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True).stderr.decode('utf-8','replace').split('Summary:')[-1]
out=read(d/'result.json')
out.update(probe=probe,decode='passed',loudness=float(re.search(r'I:\s+([-\d.]+) LUFS',log)[1]),true_peak=float(re.search(r'Peak:\s+([-\d.]+) dBFS',log)[1]),warnings_at=[(y['id'],y['start'],t['flags']) for y,t in zip(x,picked) if t['flags']],roles=Counter(i['actor_role'] for i in x))
save(d/'verified.json',out)
print(log)
