from pathlib import Path
import json,sys,subprocess,os
from collections import Counter,defaultdict
from plus_guard import au,safety,schedule_fitted
R=Path(__file__).resolve().parent
root=R/'Plus40';p=root/'original_plus';w=next(p.glob('work*'));old=root/'OriginalPlus_R1';d=root/'OriginalPlus_R2'
bank=d/'takes';bank.mkdir(exist_ok=True,parents=True)
read,save=au.read,au.save
lines=read(old/'placed_v222.json');prior=read(old/'chosen_v222.json')
by={x['id']:x for x in lines};orig={x['id']:x for x in prior}
review={x['id']:x for x in read(old/'identity_checks.json')['checks'] if x['original_flag'] and x['status']!='corroborated'}
assert len(review)==487 and len(lines)==1046
texts={101:'ចប់ភារកិច្ច',102:'មិនត្រឹមតែ',103:'បានត្រឡប់ទៅវិញ',112:'រាល់លើក',113:'ឯងបាន',306:'ធ្វើខ្លួនពាល',414:'ខុសហើយ!',436:'ខ្ញុំដប់ប្រាំបី បងដប់ប្រាំបួន',633:'គាត់ទេ ខ្ញុំមិនមែនទេ!',634:'អា៎!',718:'ខ្ញុំព្រៃ? ចុះឯងវិញ?',786:'ស៊័នយ្វាន់មីង!',802:'ខ្ញុំឱ្យគេច្រកបាវ',810:'ឯង?',818:'កន្លះខែទៅណា?',876:'យុនលៀនធ្លាប់',877:'ជួយមីងនៅសមរភូមិ'}
def gen(jobs,name):
    save(d/(name+'.json'),jobs)
    todo=[j for j in jobs if not Path(j['path']).exists()]
    if todo:
        save(d/'todo.json',todo)
        env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
        subprocess.run([sys.executable,'-B','-u',str(R/'plus_generate_r2.py'),str(d/'todo.json')],check=True,env=env)
def jobs_for(i,text,n,first,ref=None):
    return [au.request(dict(by[i],khmer_spoken=text),bank,k,Path(ref or orig[i]['ref'])) for k in range(first,first+n)]
if __name__=='__main__':
    todo=[]
    for j,x in enumerate(lines):
        i=x['id']
        if orig[i]['flags'] or any(y['timing_flagged'] for y in lines[max(0,j-2):j+2]):
            todo.extend(jobs_for(i,x['khmer_spoken'],8,41))
        if i in texts and texts[i]!=x['khmer_spoken']:todo.extend(jobs_for(i,texts[i],8,51))
    gen(todo,'round1')
