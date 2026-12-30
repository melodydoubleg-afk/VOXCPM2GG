from pathlib import Path
import sys,time,json,subprocess,os,hashlib,shutil
R=Path(__file__).resolve().parent
D=R/'KhmerDub_Output/Fresh25'
clip=D/'Chinese.mp4'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8');tmp.replace(p)
def work(v):return D/v/('work_'+('v22_2' if v=='original' else 't222')+'_Chinese_1500s')
def child(v):
    os.environ.pop('V222_PROJECT',None)
    os.environ.pop('V222_STAGE2C_ONLY',None)
    os.environ['V219_NO_STAGE1_SEED']='1'
    if v=='original':import khmer_dub_pro_v22_2_hybrid as t
    else:import fresh25_transport as t
    import khmer_dub_pro_cli as k,run_v8_mode as launcher
    folder=D/v
    t.ROOT_DIR=str(folder)
    t.v215.CAST_LOCKS_DIR=str(folder/('cast_locks' if v=='original' else 'turbo222_cast'))
    cast=read(next((R/'cast_locks').glob('cast_lock_He Left His Dying Wife*.json')))
    cast['reserved_voices']=dict(t.v216.RESERVED_VOICES)
    for ch in cast['characters']:
        ch['voice']=cast['reserved_voices'].get(ch['rank'],{'OLDER_MAN_UNCLE':'ELDER_MALE','DAD_WARM_FATHER':'PACK_M1_CINEMATIC','PACK_M8_YOUTHFUL':'HERO_MALE'}.get(ch['voice'],ch['voice']))
        if ch['canonical_name']=='苏语凝':ch['aliases']+=['苏雨宁','苏语宁']
    save(Path(t.v215.get_cast_lock_path(str(clip))),cast)
    patch=launcher._patch_v8_validation
    def install():
        patch()
        validate=k.validate_voice_consistency
        def check(rows):
            from turbo222_wife_lock import reconcile
            reconcile(rows,cast,k.SAVED_VOICES)
            validate(rows)
        k.validate_voice_consistency=check
    launcher._patch_v8_validation=install
    if v=='refined':
        from fresh25_refine import activate
        activate()
    sys.argv=[t.__file__,'--movie',str(clip),'--duration','1500','--rotate','0','--brand','none','--no-khmer-subs','--speech-style','day2day','--output-dir',str(folder)]
    t.main()
def execute(v):
    folder=D/v;folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():return
    if not (folder/'start.json').exists():
        assert not work(v).exists()
        save(folder/'start.json',dict(start=time.time(),source=hashlib.sha256(clip.read_bytes()).hexdigest(),empty=True))
    begin=time.monotonic()
    with (folder/'run.log').open('a',encoding='utf8') as f:
        p=subprocess.Popen([sys.executable,'-B','-u',__file__,'child',v],cwd=R,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        for line in p.stdout:
            print(round(time.monotonic()-begin,2),line.decode('utf8','replace').rstrip(),file=f,flush=True)
        code=p.wait()
    elapsed=time.monotonic()-begin
    prev=folder/'attempts.json'
    runs=read(prev) if prev.exists() else []
    runs.append(dict(seconds=elapsed,returncode=code));save(prev,runs)
    if code:raise RuntimeError(v+' failed; see run.log')
    assert (work(v)/'placed_v222.json').exists()
    save(folder/'done.json',dict(seconds=sum(x['seconds'] for x in runs),end=time.time()))
if __name__=='__main__':
    if sys.argv[1:2]==['child']:child(sys.argv[2])
    else:
        for v in ['original','refined']:execute(v)
        subprocess.run([sys.executable,'-B','-u','fresh25_report.py'],check=True)

