from pathlib import Path
import json,os,sys,csv
from urllib.parse import quote
os.chdir(Path(__file__).resolve().parent)
root=Path('KhmerDub_Output/V222Turbo')
ref=root.parent/'V22.2'
read=lambda f:json.loads(f.read_text('utf-8-sig'))
def item(title,file,rows,info):
    return [title,quote(os.path.relpath(file,root).replace('\\','/')),[[c.get('placed_start',c['start']),c.get('placed_end',c['end']),c.get('character_name',''),c.get('khmer_spoken',''),c.get('chinese',''),c['id']] for c in rows],info]
old=read(next(ref.glob('*_report.json')))['cues']
tracks=[item('Original',next(Path('.').glob('work_v22_2_I Acted*/clip_v8_300s.mp4')),[], 'Chinese source • 00:00–05:00'),
item('V22.2',next(ref.glob('*.mp4')),old,'Reference • reviewed Khmer script and selected takes'),
item('Turbo reviewed',root/'Reviewed.mp4',read(root/'reviewed/placed_v222.json'),'Rebuilt from approved takes • decoded audio matches V22.2')]
fresh=next(root.glob('Turbo_*_report.json'),None)
draft=next(root.glob('Turbo_*.mp4'),None)
if draft:
    rows=read(fresh)['cues'] if fresh else read(next(Path('.').glob('work_t222_I*/placed_v222.json')))
    tracks.append(item('Turbo fresh',draft,rows,'New analysis, translation and synthesis • automatic draft'))
differences=[]
if (root/'comparison.csv').exists() and draft:
    with (root/'comparison.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['same_voice']=='False':
                differences.append([max(0,float(row['start'])-.3),row['reference_role'],row['fresh_role']])
html="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Khmer Dub • V22.2 Turbo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1017;color:#ecf1fd;font:16px system-ui}main{width:min(1100px,96%);margin:auto;padding:18px 0}header,nav,footer{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;font-size:13px;letter-spacing:2px;color:#a9bfce}b{color:#65e2c1}h1{font-size:clamp(18px,3vw,26px);margin:12px 0}button,select{background:#182434;border:1px solid #304259;color:#e6eef9;padding:10px 14px;border-radius:9px;cursor:pointer;font:inherit}button:hover,select:hover{border-color:#65e2c1}button[aria-pressed=true]{background:#65e2c1;color:#081d19}kbd{font:700 13px monospace;padding-right:10px}video{width:100%;height:54vh;display:block;background:#030609;border-radius:12px;margin:12px 0}#note,footer{color:#a9bfce;font-size:14px}#sub{font:20px/1.8 'Khmer OS Siemreap',system-ui;min-height:2.3em}footer{margin-top:12px}#clock{font-variant-numeric:tabular-nums}small{color:#a9bfce}
</style><main><header><b>KHMER DUB  /  V22.2 TURBO</b><span id=clock>00:00 / 05:00</span></header><h1>I Acted Evil as a Villain</h1>
<nav id=tabs></nav><video controls playsinline id=film preload=auto></video><div id=note></div><div id=sub></div>
<footer>Review points <button data-time=109.6>01:50 · Speaker</button><button data-time=143.55>02:24 · Lead</button><button data-time=164>02:44 · Short reply</button><button data-time=263.8>04:24 · Ending</button><select aria-label="Jump to a V22.2 cue" id=jump><option value="">V22.2 cues</option></select><select id=changes aria-label="Voice differences"></select></footer><p><small>Use number keys to switch at the same time. Space plays or pauses. The cue menu follows the reviewed timeline.</small></p></main>
<script>const tracks=DATA, $=id=>document.getElementById(id),v=$('film'),tabs=$('tabs'),jump=$('jump');
const stamp=s=>[Math.floor(s/60),Math.floor(s%60)].map(n=>String(n).padStart(2,'0')).join(':');
let idx=-1,pos=0,playing=false,pending=false;
function switchTo(i){if(i===idx||!tracks[i])return;
if(!pending){pos=v.currentTime||0;playing=!v.paused}
idx=i;pending=true;const rate=v.playbackRate;
[...tabs.children].forEach((b,j)=>b.setAttribute('aria-pressed',i===j));$('note').textContent=tracks[i][3];$('sub').textContent='';
v.onloadedmetadata=()=>{v.currentTime=Math.min(pos,v.duration);v.playbackRate=rate;pending=false;if(playing)v.play().catch(()=>{});update()};v.src=tracks[i][1];}
function update(){if(pending)return;const t=v.currentTime;$('clock').textContent=stamp(t)+' / 05:00';const c=tracks[idx][2].find(r=>r[0]<=t&&t<r[1]);$('sub').textContent=c?'#'+c[5]+'  '+c[2]+'   ·   '+c[3]+'   '+c[4]:''}
tracks.forEach(([label],i)=>{const b=document.createElement('button');b.innerHTML='<kbd>'+(i+1)+'</kbd>'+label;b.onclick=()=>switchTo(i);tabs.append(b)});
for(const r of tracks[1][2])jump.add(new Option(stamp(r[0])+'  #'+r[5]+'  '+r[2],Math.max(0,r[0]-.45)));
jump.onchange=()=>{if(jump.value)v.currentTime=+jump.value;jump.blur()};
document.querySelectorAll('[data-time]').forEach(b=>b.onclick=()=>v.currentTime=+b.dataset.time);
document.onkeydown=e=>{if(e.target===changes||e.target===jump||e.altKey||e.ctrlKey||e.metaKey)return;if(+e.key>0)switchTo(+e.key-1);if(e.code==='Space'){e.preventDefault();v.paused?v.play():v.pause()}};
v.ontimeupdate=update;v.onerror=()=>$('note').textContent='Media unavailable. Keep the output and workspace folders together.';const diffs=DIFFS,changes=$('changes');
changes.hidden=!diffs.length;changes.add(new Option(diffs.length+' voice differences',''));
for (let [t,a,b] of diffs) changes.add(new Option(stamp(t)+'  '+a+' → '+b,t));
changes.onchange=()=>{if(changes.value)v.currentTime=+changes.value;changes.blur()};
switchTo(2);
</script></html>"""
(root/'Compare.html').write_text(html.replace('DIFFS',json.dumps(differences,ensure_ascii=False)).replace('DATA',json.dumps(tracks,ensure_ascii=False).replace('</','<\\/')),'utf8')

