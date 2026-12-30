"""Original Plus, isolated General benchmark."""
import json,os,sys,threading,time,subprocess,inspect,datetime,ctypes,statistics
from pathlib import Path
R=Path(__file__).resolve().parent
D=R/'Plus40'
P=D/'original_plus'
P.mkdir(exist_ok=True)
clip=D/'General.mp4'
usage=P/'usage.jsonl'
lock=threading.Lock()
lite='gemini-3.5-flash-lite'
flash='gemini-3.8-flash'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),'utf8')
def paid():
    path=Path(os.environ['LOCALAPPDATA'])/'V222Plus40.dpapi'
    if not path.exists():raise SystemExit('Run PlusKey.cmd first. No fallback to other keys.')
    from ctypes import wintypes as w
    class Blob(ctypes.Structure):
        _fields_=[("size",w.DWORD),("ptr",ctypes.c_void_p)]
    buf=ctypes.create_string_buffer(bytes.fromhex(path.read_text("ascii").strip()))
    src=Blob(len(buf)-1,ctypes.addressof(buf));dest=Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(src),None,None,None,None,1,ctypes.byref(dest)):raise ctypes.WinError()
    try:key=ctypes.string_at(dest.ptr,dest.size).decode("utf-16-le").strip()
    finally:
        ctypes.memset(dest.ptr,0,dest.size)
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dest.ptr))
    if len(key)<24:raise SystemExit('Invalid key length')
    return key
def meter(model,u,start,stage):
    if hasattr(u,'model_dump'):u=u.model_dump()
    u=u or {}
    a=u.get('promptTokenCount') or u.get('total_input_tokens') or 0
    b=u.get('totalTokenCount') or u.get('total_tokens') or 0
    cache=u.get('cachedContentTokenCount') or u.get('total_cached_tokens') or 0
    day=datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    prices={lite:(.30,2.50,.03),flash:(.75,3.75,.075) if day<'2027-01-01' else (1.5,7.5,.15)}
    x,y,z=prices[model]
    usd=((a-cache)*x+cache*z+(b-a)*y)/1e6 if b>=a>0 else None
    row=dict(utc=day,stage=stage,model=model,elapsed=round(time.monotonic()-start,3),input=a,output=b-a,cached=cache,usd=usd)
    with lock,usage.open('a',encoding='utf8') as f:print(json.dumps(row),file=f)
def patch(fn,edits):
    src=inspect.getsource(fn)
    for a,b in edits:
        if src.count(a)!=1:raise ValueError(a)
        src=src.replace(a,b)
    ns=fn.__globals__
    ns['_plus_meter']=meter
    exec(compile(src,'<OriginalPlus>','exec'),ns)
    return ns[fn.__name__]
def install(key, new_movie=False):
    for name in ('V222_PROJECT','V222_STAGE2C_ONLY','GEMINI_API_KEY','GOOGLE_API_KEY'):os.environ.pop(name,None)
    os.environ['V219_NO_STAGE1_SEED']='1'
    import credentials
    def keys():
        nonlocal key
        with lock:
            if key is None:
                path=Path(os.environ['LOCALAPPDATA'])/'V222Plus40.dpapi'
                if not path.exists():
                    print('Waiting for paid key from PlusKey.cmd',flush=True)
                    since=time.monotonic()
                    while not path.exists():time.sleep(3)
                    time.sleep(1)
                    save(P/'key_wait.json',time.monotonic()-since)
                key=paid()
        return [key]
    credentials.load_api_keys=keys
    import khmer_dub_pro_v22_2_hybrid as t,khmer_dub_pro_cli as k,run_v8_mode as launcher
    import zipbank,v222_audio as au,v222_edit
    k.load_api_keys=credentials.load_api_keys
    t.ROOT_DIR=str(P)
    t.v215.CAST_LOCKS_DIR=str(P/'cast_locks')
    lock_path=Path(t.v215.get_cast_lock_path(str(clip)))
    if new_movie:
        cast={}
    else:
        cast=read(next((R/'cast_locks').glob('cast_lock_I Acted*.json')))
        cast['reserved_voices']=dict(t.v216.RESERVED_VOICES)
        for ch in cast['characters']:
            ch['voice']=cast['reserved_voices'].get(ch['rank'],{'OLDER_MAN_UNCLE':'ELDER_MALE','GRANDFATHER_WISE':'PACK_M1_CINEMATIC','PACK_M8_YOUTHFUL':'HERO_MALE'}.get(ch['voice'],ch['voice']))
        save(Path(t.v215.get_cast_lock_path(str(clip))),cast)
    t.V219_CFG['audit_models']=[flash,lite]
    patch(t._call_gemini_video_auditor,[('inter = client.interactions.create(','''_started=time.monotonic()
                inter = client.interactions.create('''),('parsed = _parse_json_strict(inter.output_text','''_plus_meter(m,inter.usage,_started,mode if 'mode' in locals() else 'video')
                parsed = _parse_json_strict(inter.output_text''')])
    raw=patch(k.call_gemini_json,[('?key={api_key}',''),('headers={"Content-Type": "application/json"}','headers={"Content-Type":"application/json","x-goog-api-key":api_key}'),('with urllib.request.urlopen(req, timeout=req_timeout) as resp:', '''_started=time.monotonic()
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:'''),('data = json.loads(raw)','''data = json.loads(raw)
                _plus_meter(m,data.get("usageMetadata"),_started,"text/image")''')])
    def call(*args,**kwargs):
        params=inspect.signature(raw).bind(*args,**kwargs).arguments
        params['models_override']=[lite,flash]
        return raw(**params)
    k.call_gemini_json=call
    launcher._patch_gemini_models=lambda:setattr(k,'call_gemini_json',call)
    voices=zipbank.voices()
    def load_cast():
        if new_movie and not cast:
            cast.update(read(lock_path))
    def bind(_,rows,work):
        load_cast()
        roles={r['cid']:r for r in cast['characters']}
        for c in rows:
            if c.get('character_id') not in roles:
                match=[r for r in roles.values() if c.get('character_name') and c['character_name'] in [r['canonical_name'],*(r.get('aliases') or [])]]
                if len(match)==1:c['character_id']=match[0]['cid']
        local=dict(cast,characters=[r for r in roles.values() if r['cid']!='CHAR_管家' or r['gender']=='FEMALE'])
        mapping=zipbank.bind(rows,local,voices,{})
        for c in rows:
            if c['character_id'] in roles and roles[c['character_id']]['gender']!=voices[c['voice_id']]['gender']:raise ValueError('Gender mismatch '+c['character_id'])
        save(P/'voices.json',mapping)
        k.SAVED_VOICES.update(voices)
        return rows
    v222_edit.load_edit=bind
    import v221_speakers
    v221_speakers._plus_bind=bind
    patch(v221_speakers.run,[('    voices, registry = {},{}','    _plus_bind(clip,result,out)\n    voices, registry = {},{}')])
    old=launcher._patch_v8_validation
    def validation():
        old()
        orig=k.validate_voice_consistency
        def verify(rows):
            if not rows:return orig(rows)
            if new_movie and lock_path.exists():load_cast()
            if rows[0].get('actor_role') not in voices:
                roles={r['cid']:r for r in cast['characters']}
                for cid in {r['character_id'] for r in rows}:
                    group=[r for r in rows if r['character_id']==cid]
                    if len({r['voice_file'] for r in group})<2:continue
                    target=roles.get(cid,{}).get('gender')
                    from collections import Counter
                    counts=Counter(r['voice_id'] for r in group if not target or k.SAVED_VOICES[r['voice_id']]['gender']==target)
                    voice=counts.most_common(1)[0][0] if counts else roles[cid]['voice']
                    for r in group:
                        r.update(actor_role=voice,voice_id=voice,voice_file=k.SAVED_VOICES[voice]['file'],locked_gender=k.SAVED_VOICES[voice]['gender'])
                return orig(rows)
            mapping=read(P/'voices.json')
            assert len(set(mapping.values()))==len(mapping)
            for c in rows:
                assert mapping[c['character_id']]==c['actor_role'] and voices[c['actor_role']]['file']==c['voice_file']
        k.validate_voice_consistency=verify
    launcher._patch_v8_validation=validation
    patch(au.prepare,[('c["actor_role"]=="HEROINE_FEMALE"','c["actor_role"].startswith("female_lead_S5")')])
    # Keep the original acoustic settings. Reuse only validated takes within this run.
    import soundfile as sf
    def batch(jobs,root,tag,solo=False):
        if not jobs:return
        save(root/(tag+'.json'),jobs)
        def good(j):
            try:
                a=sf.info(j['path']);return a.frames>=2400 and a.samplerate==48000
            except Exception:return False
        pending=[j for j in jobs if not good(j)]
        if not pending:return
        req=P/'pending.json';save(req,pending)
        subprocess.run([sys.executable,'-B','-X','utf8','-u',str(R/('plus_generate_r2.py' if new_movie else 'plus_generate.py')),str(req)]+(['--solo'] if solo else []),check=True)
        assert all(map(good,jobs))
    au.batch=batch
    return t,bind,cast,validation
def summary():
    rows=[json.loads(x) for x in usage.read_text().splitlines()] if usage.exists() else []
    total=sum(r['usd'] or 0 for r in rows)
    result=dict(requests=len(rows),unmetered=sum(r['usd'] is None for r in rows),estimated_gross_usd=total,seconds=sum(read(P/'times.json')),models={})
    for m in {r['model'] for r in rows}:
        rr=[r for r in rows if r['model']==m]
        result['models'][m]=dict(calls=len(rr),input=sum(r['input'] for r in rr),output=sum(r['output'] for r in rr),median_s=statistics.median(r['elapsed'] for r in rr))
    rep=next(P.glob('*_report.json'),None)
    if rep:
        data=read(rep);cs=data['cues'];qc=data['v219_final_qc_summary']
        result.update(cues=len(cs),uncertain=sum(bool(c.get('uncertain')) for c in cs),qa=data['qa_stats'],final_audit=qc,projected_usd=[total*d/2400 for d in (8596.933,8190.8,7430.44,7523.172)])
    save(P/'metrics.json',result)
if __name__=='__main__':
    check='--check' in sys.argv
    if not check and (P/'complete').exists():raise SystemExit('Already complete')
    start=time.monotonic()
    t,bind,cast,validation=install('offline' if check else None)
    if check:
        import tempfile,khmer_dub_pro_cli as k
        with tempfile.TemporaryDirectory() as tmp:
            P=Path(tmp)
            rows=[dict(character_id=r['cid'],locked_gender=r['gender']) for r in cast['characters'] if r['rank'] in ('MALE_LEAD','SECOND_MALE_LEAD','FEMALE_LEAD','SECOND_FEMALE_LEAD')]
            bind(None,rows,None);validation();k.validate_voice_consistency(rows)
            print([c['actor_role'] for c in rows])
        sys.exit()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    sys.argv=[t.__file__,'--movie',str(clip),'--duration','2400','--rotate','0','--brand','none','--speech-style','day2day','--output-dir',str(P)]
    try:
        t.main()
        movie=next(P.glob('PRO*.mp4'))
        subprocess.run(['ffmpeg','-v','error','-xerror','-i',movie,'-f','null','-'],check=True)
        assert next(P.glob('*_report.json'))
        (P/'complete').touch()
    finally:
        tm=P/'times.json'
        save(tm,(read(tm) if tm.exists() else [])+[time.monotonic()-start])
        summary()
