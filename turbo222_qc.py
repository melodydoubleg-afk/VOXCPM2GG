from pathlib import Path
from collections import Counter
import csv,json,subprocess
from difflib import SequenceMatcher
import numpy as np
from scipy.optimize import linear_sum_assignment
import soundfile as sf
out=Path('KhmerDub_Output/V222Turbo')
def read(p):return json.loads(p.read_text('utf-8-sig'))
a=read(next((out.parent/'V22.2').glob('*_report.json')))['cues']
w=next(Path('.').glob('work_t222_I Acted*300s'))
b=read(w/'placed_v222.json')
def similarity(x,y):
    L=max(x['start'],y['start']);R=min(x['end'],y['end'])
    if R<=L:return 0
    iou=(R-L)/(max(x['end'],y['end'])-min(x['start'],y['start']))
    return .6*iou+.4*SequenceMatcher(None,x['chinese'],y['chinese']).ratio()
scores=np.array([[similarity(x,y) for y in b] for x in a])
pairs=[(a[i],b[j]) for i,j in zip(*linear_sum_assignment(-scores)) if scores[i,j]>=.45]
rows=[dict(reference=x['id'],fresh=y['id'],start=x['placed_start'],source=x['chinese'],reference_role=x['character_name'],fresh_role=y['character_name'],reference_voice=x['voice_id'],fresh_voice=y['voice_id'],same_voice=x['voice_file']==y['voice_file'],onset_delta_ms=round(1000*(y['placed_start']-x['placed_start'])),reference_khmer=x['khmer_spoken'],fresh_khmer=y['khmer_spoken']) for x,y in pairs]
with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
by={}
for c in b:
    by.setdefault(c['character_id'],set()).add(c['voice_file'])
peak=max(float(np.max(np.abs(z))) for z in sf.blocks(w/'pro_v5_master_48k.wav',blocksize=48000))
summary=dict(reference=len(a),fresh=len(b),matched=len(pairs),same_voice=sum(r['same_voice'] for r in rows),same_translation=sum(r['reference_khmer']==r['fresh_khmer'] for r in rows),within_150ms_of_reference=sum(abs(r['onset_delta_ms'])<=150 for r in rows),multiple_voices=sum(len(v)>1 for v in by.values()),uncertain=sum(bool(c.get('uncertain')) for c in b),peak=peak,cut=sum(c['truncated_ms']>0 for c in b),overlap=sum(x['placed_slot_end']>y['placed_slot_start'] for x,y in zip(b,b[1:])),timing_flags=sum(c['timing_flagged'] for c in b))
print(summary)
(out/'fresh_metrics.json').write_text(json.dumps(summary,indent=2))

