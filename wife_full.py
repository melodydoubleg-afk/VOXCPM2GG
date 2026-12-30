from turbo222_wife30 import *
import re
full=out.parent/'WifeFull'
full.mkdir(exist_ok=True)
target=movie.parent/'Full Promelody'/(movie.stem+' - Khmer V22.2 Turbo.mp4')
bounds=[0,54001,108214,162549,216949,257908]
def part(i):return full/f'part{i+1}'
def tag(i):return f'_{bounds[i]//30}s_{bounds[i+1]//30}s'
def wd(i):return root/f'work_t222_{movie.stem}{tag(i)}' if i else work
def media(i):return part(i)/'dub.mp4' if i else out/'Wife30.mp4'
def report(i):return read(next((part(i) if i else out).glob('Turbo_*_report.json')))
def worker(i):
    import turbo222 as t,khmer_dub_pro_cli as k,run_v8_mode as v
    import wife_full_locks as fix
    cast=read(next(Path('turbo222_cast').glob('cast_lock_He Left*.json')))
    previous={}
    for j in range(i):
        for c in report(j)['cues']:previous[c['character_id']]=c['voice_id']
    orig=v._patch_v8_validation
    def patch():
        orig()
        validate=k.validate_voice_consistency
        def check(rows):
            fix.bind(rows,cast,k.SAVED_VOICES,previous)
            validate(rows)
        k.validate_voice_consistency=check
    v._patch_v8_validation=patch
    install=t._install_v22_hybrid_patches
    def install_all():
        install()
        fix.protect(k,part(i),report(i-1)['cues'][-12:])
    t._install_v22_hybrid_patches=install_all
    a,b=bounds[i:i+2]
    sys.argv=['turbo222.py','--movie',str(movie),'--duration',str((b-a)/30),'--start',str(a/30),'--rotate','270','--brand','promelody','--speech-style','day2day','--output-dir',str(part(i))]
    t.main()
def prepare(i):
    a,b=bounds[i:i+2]
    wd(i).mkdir(exist_ok=True)
    clip=wd(i)/('clip_v8'+tag(i)+'.mp4')
    if clip.exists():return
    tmp=clip.with_suffix('.tmp.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{a/30:.8f}','-i',movie,'-t',f'{(b-a)/30:.8f}','-map','0:v','-map','0:a','-c:v','h264_nvenc','-preset','p4','-cq','15','-r','30','-c:a','aac','-b:a','256k','-ar','48000',tmp],check=True)
    tmp.replace(clip)
def runall():
    lock=open(full/'queue.lock','a+b')
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',V219_NO_STAGE1_SEED='1',V222_PROJECT='',V222_STAGE2C_ONLY='0')
    start=time.time()
    def status(msg):save(full/'status.json',dict(started=time.ctime(start),updated=time.ctime(),stage=msg,elapsed=round(time.time()-start)))
    try:
        for i in range(1,5):
            part(i).mkdir(exist_ok=True)
            if media(i).is_file() and (part(i)/'done.json').exists():continue
            status(f'Preparing part {i+1} of 5')
            prepare(i)
            with (part(i)/'run.log').open('a',encoding='utf8') as log:
                for attempt in range(4):
                    status(f'Processing part {i+1} of 5, attempt {attempt+1}')
                    p=subprocess.Popen([sys.executable,'-B','-u',__file__,str(i)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                    recent=[]
                    for line in p.stdout:
                        s=line.decode('utf8','replace').strip()
                        if not s:continue
                        if 'AIza' in s or '?key=' in s:s='Redacted API response'
                        recent=(recent+[s])[-25:]
                        print(round(time.time()-start,1),s,file=log,flush=True)
                    if p.wait()==0:break
                    if attempt>=3 or not any(x in ' '.join(recent) for x in ('TimeoutError','503 Service','WinError 32','ConnectionError','temporarily unavailable')):raise RuntimeError(f'Part {i+1} stopped. See run.log')
                    time.sleep(15)
                video=next(part(i).glob('Turbo_*.mp4'))
                d=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',video]))
                if abs(d-(bounds[i+1]-bounds[i])/30)>.5:raise ValueError('Part duration mismatch')
                qa=report(i)['qa_stats']
                if not media(i).exists():os.link(video,media(i))
                save(part(i)/'done.json',dict(duration=d,checks=qa))
        status('Merging and verifying')
        from wife_merge import finish
        finish()
        status('Complete')
    except Exception as e:
        status('Stopped: '+str(e));raise
if __name__=='__main__':
    if len(sys.argv)>1:worker(int(sys.argv[1]))
    else:runall()

