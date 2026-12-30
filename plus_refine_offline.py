"""Reusable offline second pass for any Original Plus job. Original outputs are read only."""
import argparse,subprocess,sys
from plus_preflight import inspect_job
from plus_guard import select,schedule_fitted,safety,au,Path
def refine(project,out,duration):
    from original_plus import patch
    work,=project.glob('work_v22_2_*')
    roster,=(project/'cast_locks').glob('cast_lock*.json')
    cast=au.read(roster)
    out.mkdir(parents=True,exist_ok=False)
    before=inspect_job(work,cast,out/'before')
    lines=au.read(work/'placed_v222.json')
    takes=au.read(work/'chosen_v222.json')
    bank=out/'takes';bank.mkdir()
    redo=set(before['retake_ids'])
    jobs=[]
    for x,t in zip(lines,takes,strict=True):
        if x['id'] in redo:
            jobs.extend(au.request(x,bank,k,Path(t['ref'])) for k in range(10,14))
    if jobs:
        au.save(out/'jobs.json',jobs)
        subprocess.run([sys.executable,'-B','-u',str(Path(__file__).with_name('plus_generate.py')),str(out/'jobs.json')],check=True)
    original={x['id']:x for x in takes}
    candidates=[x for x in au.read(work/'generation/analysis.json') if x['id'] in original and all(x[k]==original[x['id']][k] for k in ('text','ref'))]
    selected=select(lines,candidates+au.analyze(jobs),duration)
    au.schedule_fitted=schedule_fitted
    patch(au.render,[('slots=plan(lines,selected,duration)','slots,processed=schedule_fitted(lines,selected,duration,processed)'),('z=fit(y,speed)','z=y')])
    audio,qa=au.render(lines,selected,duration,next(work.rglob('bgm.wav')),out)
    qa['tts_reused_from_previous_versions']=sum(Path(t['path']).parent!=bank for t in selected)
    qa['warnings']=sum(bool(t['flags']) for t in selected)
    qa['production_blocked']=bool(qa['production_blocked'] or not before['ready'])
    safety(lines,cast,out)
    au.save(out/'quality.json',qa)
    return qa
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--seconds',required=True,type=float)
    a=p.parse_args()
    print(refine(a.project.resolve(),a.output.resolve(),a.seconds))
