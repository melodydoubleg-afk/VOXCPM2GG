from pathlib import Path
import os,sys,json,subprocess,ctypes,time,shutil,collections,hashlib,msvcrt
root=Path(__file__).resolve().parent
os.chdir(root)
out=root/'KhmerDub_Output/V222Turbo/Wife30'
out.mkdir(parents=True,exist_ok=True)
movie=next((Path.home()/'Videos/4K Video Downloader+').glob('He Left His Dying Wife*.mp4'))
work=root/f'work_t222_{movie.stem}_1800s'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2),'utf8');t.replace(p)
def child():
    import turbo222 as t,khmer_dub_pro_cli as k,run_v8_mode as v
    cast=read(next(Path('cast_locks').glob('cast_lock_He Left His Dying Wife*.json')))
    cast['reserved_voices']=dict(t.v216.RESERVED_VOICES)
    for ch in cast['characters']:
        ch['voice']=cast['reserved_voices'].get(ch['rank'],{'OLDER_MAN_UNCLE':'ELDER_MALE','DAD_WARM_FATHER':'PACK_M1_CINEMATIC','PACK_M8_YOUTHFUL':'HERO_MALE'}.get(ch['voice'],ch['voice']))
        if ch['canonical_name']=='苏语凝':ch['aliases']+=['苏雨宁','苏语宁']
    save(root/'turbo222_cast'/('cast_lock_'+movie.stem+'.json'),cast)
    # Reconcile only window-local voice choices before the unchanged consistency checks.
    original=v._patch_v8_validation
    def patch():
        original()
        validate=k.validate_voice_consistency
        def check(rows):
            from turbo222_wife_lock import reconcile
            reconcile(rows,cast,k.SAVED_VOICES)
            validate(rows)
        k.validate_voice_consistency=check
    v._patch_v8_validation=patch
    sys.argv=['turbo222.py','--movie',str(movie),'--duration','1800','--rotate','270','--brand','promelody','--speech-style','day2day','--output-dir',str(out)]
    t.main()

def run():
    lock=open(out/'run.lock','a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',V219_NO_STAGE1_SEED='1',V222_PROJECT='',V222_STAGE2C_ONLY='0')
    start=time.monotonic()
    def status(stage,**fields):
        save(out/'status.json',dict(stage=stage,elapsed=round(time.monotonic()-start,1),updated=time.ctime(),**fields))
    try:
        with (out/'progress.log').open('a',encoding='utf8') as log:
            for attempt in range(3):
                status('Processing',attempt=attempt+1)
                p=subprocess.Popen([sys.executable,'-B','-u',__file__,'worker'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                recent=[]
                for b in p.stdout:
                    line=b.decode('utf8','replace').strip()
                    if not line:continue
                    if 'AIza' in line or '?key=' in line:line='API response redacted'
                    print(f'{time.monotonic()-start:.1f}',line,file=log,flush=True)
                    recent=(recent+[line])[-18:]
                if not p.wait():break
                if attempt==2 or not any('TimeoutError' in x or '503 Service' in x for x in recent):raise RuntimeError('Processing failed. See progress.log')
                time.sleep(20)
            status('Checking export')
            video=next(out.glob('Turbo_*.mp4'))
            report=read(next(out.glob('Turbo_*_report.json')))
            duration=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',video]))
            if abs(duration-1800)>1:raise ValueError('Wrong duration')
            subprocess.run(['ffmpeg','-v','error','-xerror','-i',video,'-map','0:v:0','-map','0:a:0','-f','null','-'],check=True,stderr=log)
            rows=report['cues']
            voices={}
            for r in rows:
                if voices.setdefault(r['character_id'],r['voice_file'])!=r['voice_file']:raise ValueError('Voice conflict')
            target=out/'Wife30.mp4'
            if not target.exists():os.link(video,target)
            status('Rendered',duration=duration,voices=voices,cues=len(rows),checks=report['qa_stats'],audit=report['v219_final_qc_summary'],video=str(target))
    except Exception as e:
        status('Stopped',error=str(e));raise
if __name__=='__main__':
    child() if 'worker' in sys.argv else run()

