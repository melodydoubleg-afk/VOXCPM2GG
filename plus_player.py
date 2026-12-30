from original_plus import P,read,json
cs=read(next(P.glob('work*/placed_v222.json')))
ts=read(next(P.glob('work*/chosen_v222.json')))
rows=[]
for c,t in zip(cs,ts,strict=True):
    assert c['id']==t['id']
    rows.append([c['start'],c['character_name'],c['actor_role'],c['chinese'],c['khmer_spoken'],c['drift_ms'],c.get('timing_flagged'),c.get('uncertain'),t['flags'],c.get('uncertainty_reason')])
page="""<!doctype html><meta charset=utf-8><title>General · Original Plus</title>
<style>body{background:#10161e;color:#eee;font:16px system-ui;margin:2vw}main{display:grid;grid-template-columns:minmax(320px,44%) 1fr;gap:2vw}video{width:100%;height:80vh;background:black}button,select{color:white;background:#223042;padding:10px;border:0;border-radius:6px;margin:3px;cursor:pointer}button:hover,.on{background:#006e63}#list{height:67vh;overflow:auto}#list button{width:98%;text-align:left;line-height:1.75}small{color:#a1dcd2}@media(max-width:750px){main{display:block}video{height:46vh}}</style>
<h2>General · V22.2 Original Plus</h2><main><video id="v" controls playsinline></video><section>
<button id="a">1 Chinese</button><button id="b">2 Khmer</button>
<select id="filter"><option>Timing flags</option><option>Uncertain</option><option>Audio warnings</option><option>M4 lead</option><option>S5 lead</option><option>Unidentified men</option><option>All lines</option></select>
<p id="info"></p><div id="list"></div></section></main><script>
const rows=DATA,src=['General.mp4','original_plus/FILE'], $=s=>document.getElementById(s),v=$('v');
function swap(i){let t=v.currentTime,p=!v.paused;v.src=src[i];$('a').className=i?'':'on';$('b').className=i?'on':'';v.onloadedmetadata=()=>{v.currentTime=t;if(p)v.play()}}
$('a').onclick=()=>swap(0);$('b').onclick=()=>swap(1);document.onkeydown=e=>{if(['1','2'].includes(e.key))swap(+e.key-1)};
function draw(){let i=$('filter').selectedIndex,box=$('list');box.replaceChildren();
let items=rows.filter(r=>[r[6],r[7],r[8].length,r[2].startsWith('M4_'),r[2].startsWith('female_lead_S5'),['P04','P05'].includes(r[2]),true][i]);if(!i)items.sort((a,b)=>Math.abs(b[5])-Math.abs(a[5]));
$('info').textContent=items.length+' lines · Select a line to play with 2 seconds of context';
for(let [s,n,id,zh,kh,d,tm,u,flags,reason] of items){let el=document.createElement('button'),tag=document.createElement('small');tag.textContent=[new Date(s*1000).toISOString().slice(14,19),n,id,d+' ms',flags.join(', '),u?reason:''].filter(Boolean).join(' · ');el.append(tag,document.createElement('br'),zh,document.createElement('br'),kh);el.onclick=()=>{v.currentTime=Math.max(0,s-2);v.play()};box.append(el)}box.scrollTop=0}
$('filter').onchange=draw;swap(1);draw()</script>"""
(P.parent/'Review.html').write_text(page.replace('FILE',next(P.glob('PRO*.mp4')).name).replace('DATA',json.dumps(rows).replace('</','<\\/')),'utf8')
print(sum(bool(r[6]) for r in rows),sum(bool(r[8]) for r in rows))
