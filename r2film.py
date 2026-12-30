from pathlib import Path
import time,os,sys,subprocess,ctypes,msvcrt,shutil,json,hashlib
from turbo222_r2 import load as read,save
root=Path(__file__).resolve().parent
os.chdir(root)
output=Path.home()/'Videos/4K Video Downloader+'/ 'Full Promelody'
movie=Path(os.environ['VOXCPM2_R2_MOVIE'])
assert movie.is_file()
full=output/'_R2_Wife'
full.mkdir(exist_ok=True)
target=output/(movie.stem+' - Khmer V22.2 Turbo Refined R2.mp4')
bounds=[0,54001,108214,162549,216949,257908]
cache=root/'KhmerDub_Output'
short=cache/'TurboR2'
def part(i):return full/f'part{i+1}'
def wd(i):return part(i)
def media(i):return part(i)/'dub.mp4'
def report(i):return read(part(i)/'report.json')
def tag(i):return '_1800s' if i==0 else f'_{bounds[i]//30}s_{bounds[i+1]//30}s'
def source(i):return root/f'work_t222_{movie.stem}{tag(i)}' if i<3 else full/f'work_t222_{movie.stem}{tag(i)}'
def sec(i):return (bounds[i+1]-bounds[i])/30
def status(msg):
    save(full/'status.json',dict(updated=time.ctime(),stage=msg,terminal_pid=os.getpid(),destination=str(target)))
    print(time.ctime(),msg,flush=True)
def launch():
    lock=open(full/'queue.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',V219_NO_STAGE1_SEED='1',V222_PROJECT='',V222_STAGE2C_ONLY='0')
    source_id=[str(movie),movie.stat().st_size,movie.stat().st_mtime_ns]
    if (full/'input.json').exists():assert read(full/'input.json')==source_id
    else:save(full/'input.json',source_id)
    if target.exists():raise FileExistsError(target)
    for i in range(5):
        p=part(i);p.mkdir(exist_ok=True)
        if (p/'done.json').exists() and media(i).exists():continue
        for attempt in range(1,5):
            status(f'Segment {i+1}/5, attempt {attempt}')
            with (p/'run.log').open('a',encoding='utf8') as f:
                r=subprocess.Popen([sys.executable,'-B','-u','r2film_part.py',str(i)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                recent=[]
                for b in r.stdout:
                    s=b.decode('utf8','replace').strip()
                    if not s:continue
                    if 'AIza' in s or '?key=' in s:s='Redacted API response'
                    print(time.strftime('%H:%M:%S'),s,file=f,flush=True);recent=(recent+[s])[-20:]
                if r.wait()==0:break
                if attempt>=4 or not any(k in str(recent) for k in ('Timeout','503','429','ConnectionError','temporarily','WinError 32','out of memory')):raise RuntimeError(f'Check segment {i+1} run.log')
                time.sleep(attempt*30)
        assert abs(float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',media(i)]))-sec(i))<.45
        memory=read(full/'memory.json') if (full/'memory.json').exists() else {}
        for c in report(i)['cues']:
            cid=c['character_id']
            if memory.setdefault(cid,c['voice_id'])!=c['voice_id']:raise ValueError('Voice drift: '+cid)
        save(full/'memory.json',memory);save(p/'done.json',dict(end=time.ctime(),duration=sec(i)))
    status('Merging and checking all frames')
    import wife_merge as m
    for k in ('full','target','bounds','wd','media','report'):setattr(m,k,globals()[k])
    m.finish();status('Complete')
if __name__=='__main__':
    try:launch()
    except Exception as e:status('Stopped: '+str(e));raise

