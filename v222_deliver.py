from pathlib import Path
import csv,json,os,subprocess
from collections import Counter
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
w=next(Path('.').glob('work_v22_2_I Acted*300s'))
out=Path('KhmerDub_Output/V22.2')
names=['V21.9','V22','V22.1','V22.2']
vid=[next((Path.home()/'Videos/4K Video Downloader+/RealTalk').glob('PRO_V21_9*Acted*.mp4'))]+[next((out.parent/v).glob('*.mp4')) for v in names[1:]]
rep=[read(p.with_name(p.stem+'_report.json')) for p in vid]
C=[r['cues'] for r in rep]
import numpy as np,soundfile as sf
from urllib.parse import quote
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def index(items,k='id'):return {int(i[k]):i for i in items}
def write(name,data):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  t=csv.DictWriter(f,fieldnames=list(data[0]));t.writeheader();t.writerows(data)
before=index(rows(out.parent/'V22.1/Review-54.csv'),'Cue')
old=index(C[-2]);voices=index(read(w/'voice_verification.json'))
checks=index(rows(w/'audio_checks.csv'))
qc=[];review=[];risks=[]
for i in C[-1]:
 n=i['id'];a=checks[n];b=old.get(n,{});v=voices[n]
 r=dict(id=n,start=i['start'],end=i['end'],speaker=i['character_name'],issue=i.get('review') or i.get('uncertainty_reason') or '')
 if i['uncertain']:risks.append(r)
 q={**a,'Chinese':i['chinese'],'uncertain':i['uncertain'],'review':r['issue'],'voice_match':v['match'],'margin':v['margin'],'reference_cos':v['ref_cos'],'cut_ms':i['truncated_ms'],'raw_file':i['tts_raw'],'script_end':i['end'],'evidence':json.dumps(i.get('automatic_evidence',{}),ensure_ascii=False)}
 qc.append(q)
 if b.get('uncertain'):
  review.append({**before[n],**r,'previous_start':b['start'],'previous_end':b['end'],'previous_speed':b['applied_speed'],'new_speed':a['speed'],'placed':a['placed'],'placed_end':a['end'],'voice':a['voice'],'decision':'open' if i['uncertain'] else 'accepted after review','change':('recast' if i['voice_id']!=b['voice_id'] else 'retain voice')+(', revised wording' if i['khmer_spoken']!=b['khmer_spoken'] else '')+', regenerated','Khmer':a['text'],'evidence':q['evidence']})
assert len(review)==42
write('Review-42.csv',review);write('Cue-QC.csv',qc);write('Unresolved.csv',risks)
paths=[w/'clip_v8_300s.mp4']+vid
urls=[quote(os.path.relpath(p,out).replace(chr(92),'/')) for p in paths]
tracks=[[[i['start'] if not j else i['placed_start'],i['end'] if not j else i['placed_end'],str(i['id'])+' · '+i['character_name']+'   '+(i['khmer_spoken'] if j else i['chinese'])] for i in c] for j,c in enumerate([C[-1]]+C)]
data=json.dumps([urls,['Original']+names,tracks,[[[i['start'],str(i['id'])+'  '+i.get('speaker',i.get('character_name'))] for i in group] for group in [review,risks,[i for i in C[-1] if i['voice_id']=='HEROINE_FEMALE']]]],ensure_ascii=False).replace('</','<\\/')
html="""<!doctype html><meta charset=utf-8><title>Khmer • Scene comparison</title>
<style>body{background:#101923;color:#edf4f9;font:17px system-ui;margin:2% auto;width:94%;max-width:1150px}video{width:100%;height:58vh;background:black}button,select{font:inherit;padding:9px;border:none;border-radius:6px;margin:3px;background:#28394b;color:white}.on{background:#77ead0;color:#102630}p{color:#91acbf}h3{min-height:36px}</style>
<p>KHMER DUB　 /　 05 MIN　 ·　 Keys 1–5 switch at current time</p><div id="tabs"></div>
<video controls id="film"></video><h3 id="cue"></h3>
<select id="group"><option>42 previous flags</option><option>13 open issues</option><option>58 lead lines</option></select>
<select id="jump"></select><button id="go">Replay from −1 s</button><button id="slow">0.8× / 1×</button>
<script>const [urls,names,tracks,groups]=DATA;
let current=4,rate=1,pending=null;
function playAt(t,run){film.currentTime=t;film.playbackRate=rate;if(run)film.play().catch(()=>{})}
function swap(k){let [t,run]=pending||[film.currentTime,!film.paused];pending=[t,run];current=k;film.src=urls[k];film.onloadedmetadata=()=>{playAt(...pending);pending=null};[...tabs.children].forEach((b,i)=>b.className=i===k?'on':'')}
names.forEach((n,i)=>{let b=document.createElement('button');b.textContent=(i+1)+'  '+n;b.onclick=()=>swap(i);tabs.append(b)})
document.onkeydown=e=>{if(/^[1-5]$/.test(e.key))swap(+e.key-1)}
film.ontimeupdate=()=>{let t=film.currentTime;cue.textContent=names[current]+'  /  '+t.toFixed(2)+'s　'+tracks[current].filter(a=>a[0]<=t&&t<a[1]).map(a=>a[2]).join(' · ')}
group.onchange=()=>{jump.replaceChildren();groups[group.selectedIndex].forEach(([t,n])=>jump.add(new Option(t.toFixed(2)+'s   #'+n,t)))}
jump.onchange=go.onclick=()=>playAt(Math.max(0,+jump.value-1),true)
slow.onclick=()=>film.playbackRate=rate=rate===1?.8:1;group.onchange();swap(4)</script>""".replace('DATA',data)
(out/'Compare.html').write_text(html,encoding='utf8')
subprocess.run(['node','--check'],input=html.split('<script>')[1].split('</script>')[0].encode(),check=True)
def decode(p):
 return np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-vn','-ac','1','-ar','48000','-f','f32le','pipe:1']),dtype='<f4')
waves=[decode(p) for p in vid[-2:]]
for n,l,h in [(64,143.55,146.38),(72,164,169.65),(117,263.8,278)]:
 x,y=[s[round(l*48000):round(h*48000)] for s in waves]
 sf.write(out/f'Lead-{n}.wav',np.r_[x,np.zeros(28800),y],48000,subtype='PCM_24')
metrics=read(Path('v222_levels.json'))
for v,c,m in zip(names,C,metrics):
 print(v,len(set(i['character_name'] for i in c)),sum(abs(i['drift_ms'])<=150 for i in c),m['input_i'],m['input_tp'],sum(i['applied_speed']>1.1 for i in c))
print('qc',len(qc),len(review),len(risks),sum(int(q['clip_samples']) for q in qc))



