from plus_r1 import *
import json
c=read(d/'placed_v222.json')
t=read(d/'chosen_v222.json')
old={x['id']:x for x in src}
a={x['id']:x for x in prior}
checks={x['id']:x for x in read(d/'identity_checks.json')['checks']}
data=[]
for x,z in zip(c,t,strict=True):
    i=x['id'];y=old[i];r=checks[i]
    note=[]
    if x['actor_role']!=y['actor_role']:note.append('Voice '+y['actor_role']+' → '+x['actor_role'])
    if x['khmer_spoken']!=y['khmer_spoken']:note.append('Dialogue edited')
    if y['timing_flagged']:note.append('Previous drift '+str(y['drift_ms'])+' ms')
    if a[i]['flags']:note.append('Previous '+', '.join(a[i]['flags']))
    data.append([x['start'],x['character_name'],x['actor_role'],x['chinese'],x['khmer_spoken'],x['drift_ms'],x['timing_flagged'],x['uncertain'],z['flags'],' · '.join(note+[r['status']]+r['reasons']),x['actor_role']!=y['actor_role'],x['khmer_spoken']!=y['khmer_spoken'],y['timing_flagged'],bool(a[i]['flags'])])
template=(R/'plus_player.py').read_text('utf8').split('page="""')[1].split('"""')[0]
template=template.replace('Original Plus','Original Plus R1').replace('2 Khmer</button>','2 Plus</button><button id="r1">3 R1</button>').replace("'original_plus/FILE'","'original_plus/FILE','OriginalPlus_R1/General_R1.mp4'").replace("$('b').className=i?'on':''","$('b').className=i===1?'on':'';$('r1').className=i===2?'on':''").replace('document.onkeydown=',"$('r1').onclick=()=>swap(2);document.onkeydown=").replace("['1','2']","['1','2','3']").replace('swap(1);draw()','swap(2);draw()').replace('u?reason:', 'reason?reason:').replace('<option>Timing flags','<option>Voice edits</option><option>Dialogue edits</option><option>Previous timing flags</option><option>Previous audio warnings</option><option>Timing flags').replace('=>[r[6]', '=>[r[10],r[11],r[12],r[13],r[6]').replace('if(!i)items','if(i===4)items')
(P.parent/'Review_R1.html').write_text(template.replace('FILE',next(P.glob('PRO*.mp4')).name).replace('DATA',json.dumps(data).replace('</','<\\/')),'utf8')
print(Counter(x['status'] for x in checks.values() if x['original_flag']))
print('changed voices',sum(r[10] for r in data),'changed text',sum(r[11] for r in data),'warnings',Counter(f for z in t for f in z['flags']))
print('prior drops',[(i,old[i]['uncertain'],old[i]['timing_flagged'],a[i]['flags']) for i in set(old)-set(checks)])
print('new timing',[(x['id'],x['drift_ms']) for x in c if x['timing_flagged']])
