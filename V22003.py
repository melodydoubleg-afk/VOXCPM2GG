"""V22003 | V22.3 Turbo Plus. Launch in a dedicated Python process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from turbo222_r2 import load, save, inspect, verify, guard


def bind_final(rows, cast, voices, previous, work):
    import zipbank
    from plus_guard import safety
    roles = {r['cid']: r for r in cast['characters']}
    # Honor acoustic corrections for supporting roles, never silently change a lead.
    for c in rows:
        role = roles.get(c['character_id'])
        if role and role['gender'] != c['locked_gender']:
            if 'LEAD' in role['rank'] or not c.get('r2_reason'):
                raise ValueError('Cast gender conflict ' + role['cid'])
            role['gender'] = c['locked_gender']
    # Avoid film-specific supporting character preferences if gender differs.
    local = dict(cast, characters=[r for r in roles.values()
                 if r['cid'] not in ('CHAR_管家','CHAR_母親','CHAR_父親') or
                 'LEAD' in r['rank']])
    mapping = zipbank.bind(rows, local, voices, previous)
    for c in rows:
        role = roles.get(c['character_id'])
        if role and role['gender'] != c['locked_gender']:
            raise ValueError('Voice gender conflict ' + role['cid'])
    verify(rows, voices)
    safety(rows, cast, work)
    return mapping


def install_usage(t, folder):
    import inspect as source
    import khmer_dub_pro_cli as k
    lock = threading.Lock()
    rates = folder.parent / 'rates.json'
    prices = load(rates) if rates.exists() else {}

    def record(model, usage, stage):
        if hasattr(usage, 'model_dump'):
            usage = usage.model_dump()
        u = usage if isinstance(usage, dict) else {}
        a = u.get('promptTokenCount', u.get('total_input_tokens'))
        b = u.get('totalTokenCount', u.get('total_tokens'))
        cache = u.get('cachedContentTokenCount') or u.get('total_cached_tokens') or 0
        output = b-a if isinstance(b,int) and isinstance(a,int) and b>=a else None
        usd = None
        if model in prices and output is not None:
            x,y,z = prices[model]
            usd = ((a-cache)*x + output*y + cache*z)/1e6
        row = dict(model=model,stage=stage,input=a,output=output,cached=cache,usd=usd)
        with lock, (folder/'usage.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(row),file=f)

    # Instrument the two existing call sites before Turbo wraps model selection.
    for fn, marker, args in [
        (k.call_gemini_json,'data = json.loads(raw)', 'data.get("usageMetadata"), "text/image"'),
        (t._call_gemini_video_auditor,'parsed = _parse_json_strict(inter.output_text or "")',
         'getattr(inter,"usage",None), "video"')]:
        src = source.getsource(fn)
        if src.count(marker)!=1:
            raise RuntimeError('Unsupported Gemini implementation: '+fn.__name__)
        line = '                '+marker
        if line not in src:
            raise RuntimeError('Unexpected Gemini indentation')
        code = src.replace(line, line+'\n                _v22003_usage(m,'+args+')')
        fn.__globals__['_v22003_usage'] = record
        exec(compile(code,'<V22003 usage>','exec'),fn.__globals__)
    return record


def install_audio(audio):
    from plus_guard import select
    original_choose = audio.choose
    def choose(lines,takes,total,overrides=None):
        if overrides is None or overrides:
            return original_choose(lines,takes,total,overrides)
        try:
            return select(lines,takes,total)
        except ValueError:
            # Let Turbo retry a shorter clean take if the Plus plan is infeasible.
            return original_choose(lines,takes,total,overrides)
    def prepare(lines,root,refs):
        root.mkdir(parents=True,exist_ok=True)
        jobs=[audio.request(c,root,n,refs[c['actor_role']]) for c in lines
              for n in range(3 if c['actor_role'].startswith('female_lead_S5') else 2)]
        audio.batch(jobs,root,'initial')
        return jobs
    audio.choose=choose
    audio.prepare=prepare

def install(t,folder):
    import turbo222_speakers as sp,turbo222_audio as audio,khmer_dub_pro_cli as k
    from fresh25_refine import precise
    from turbo222_review_hooks import install as review
    from turbo222_wife_lock import reconcile
    import zipbank
    from plus_guard import safety
    voices = zipbank.voices()
    baseline = dict(k.SAVED_VOICES)

    final_file = folder/'voices.json'
    active_cast = {}
    install_audio(audio)
    review()
    speaker_stage=sp.run
    master=audio.master
    render=audio.render
    memory_file=folder/'verified.json'
    expected={}
    def process(clip,wav,cues,out,audit=None):
        rows=speaker_stage(clip,wav,cues,out,audit)
        cast=load(t.v215._ACTIVE_CAST_LOCK_PATH)
        memory=load(memory_file) if memory_file.exists() else {}
        for r in cast['characters']:
            if r['cid'] in memory:
                r['voice']=memory[r['cid']]
                r['gender']=baseline[r['voice']]['gender']
        reconcile(rows,cast,baseline)
        # Locate the token stream with the matching inference result.
        out=Path(out)
        cache=next(p.parent for p in sorted(out.rglob('stage2c_v221.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
                   if [(x['id'],x['chinese']) for x in load(p)['cues']]==[(x['id'],x['chinese']) for x in rows])
        report=out.parent/'r2_review.json'
        rows=inspect(rows,wav,load(cache/'tokens.json'),baseline,cast,memory,report)
        errors=load(report)['conflicts']
        if errors:raise ValueError('Unresolved speaker conflict(s) '+str(errors)+' in '+str(report))
        previous=load(final_file) if final_file.exists() else {}
        mapping=bind_final(rows,cast,voices,previous,out.parent)
        k.SAVED_VOICES.update(voices)
        expected.clear()
        active_cast.update(cast)
        save(final_file,mapping)
        save(memory_file,memory)
        for i,c in enumerate(rows,1):
            c['r2_source_id']=c['id'];c['id']=i
            expected[i]=(c['character_id'],c['voice_id'],c['start'],c['chinese'])
        save(out.parent/'r2_verified.json',rows)
        save(out.parent/'voice_map.json',{c['character_id']:c['voice_file'] for c in rows})
        return rows
    def check(rows):
        if not expected or len(expected)!=len(rows) or any(expected.get(c['id'])!=(c['character_id'],c['voice_id'],c['start'],c['chinese']) for c in rows):
            raise ValueError('Dialogue or identity lost after verification')
        verify(rows,voices)
    def voice(cues,*args,**kwargs):
        check(cues)
        if any(not c.get('khmer_spoken','').strip() for c in cues):raise ValueError('Empty translation')
        cues.sort(key=lambda c:c['start'])
        return master(cues,*args,**kwargs)
    def mix(lines,selected,duration,bgm_wav,work_dir,ranges=None):
        check(lines);guard(lines,selected,k.SAVED_VOICES)
        safety(lines,active_cast,work_dir)
        audio.plan=precise
        result=render(lines,selected,duration,bgm_wav,work_dir,ranges)
        safety(lines,active_cast,work_dir)
        if any(c['truncated_ms'] or c['placed_end']<=c['placed_start'] for c in lines):raise ValueError('Incomplete playback')
        return result
    sp.run=process;audio.master=voice;audio.render=mix

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movie',type=Path,required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--duration',type=int,default=0)
    p.add_argument('--cast',type=Path,help='Optional matching character registry')
    a=p.parse_args()
    movie=a.movie.resolve(strict=True)
    if min(a.start,a.duration)<0: p.error('Use nonnegative times in seconds')
    fingerprint=hashlib.sha256(f'{movie}:{movie.stat().st_size}:{movie.stat().st_mtime_ns}'.encode()).hexdigest()[:12]
    folder=Path(__file__).resolve().parent/'KhmerDub_Output'/'V22003'/fingerprint
    folder.mkdir(parents=True,exist_ok=True)
    os.environ.pop('V222_PROJECT',None);os.environ.pop('V222_STAGE2C_ONLY',None)
    os.environ['V219_NO_STAGE1_SEED']='1'
    import turbo222 as t
    t.ROOT_DIR=str(folder)
    t.v215.CAST_LOCKS_DIR=str(folder/'turbo222_cast')
    if a.cast:
        target=Path(t.v215.get_cast_lock_path(str(movie)))
        supplied=load(a.cast)
        if target.exists() and load(target)!=supplied:raise ValueError('Different registry already present')
        save(target,supplied)
    install_usage(t,folder)
    original=t._install_v22_hybrid_patches
    def patched():
        original()
        install(t,folder)
    t._install_v22_hybrid_patches=patched
    sys.argv=[t.__file__,'--movie',str(movie),'--start',str(a.start),'--duration',str(a.duration),'--output-dir',str(folder/'renders')]
    print('V22003 | V22.3 Turbo Plus',folder,flush=True)
    try:
        t.main()
    finally:
        from turbo222_worker import stop
        stop()
if __name__=='__main__':main()


