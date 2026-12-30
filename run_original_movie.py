"""Run Original or Original Plus R2 without a previous film's edits."""
import argparse, hashlib, os, sys
from pathlib import Path

def setup(movie, folder, plus, offline=False):
    import khmer_dub_pro_v22_2_hybrid as t
    os.environ.pop('V222_PROJECT',None)
    os.environ.pop('V222_STAGE2C_ONLY',None)
    os.environ['V219_NO_STAGE1_SEED']='1'
    folder.mkdir(parents=True,exist_ok=True)
    t.ROOT_DIR=str(folder)
    t.v215.CAST_LOCKS_DIR=str(folder/'cast_locks')
    if plus:
        import original_plus as op, v222_audio as au
        from plus_r2_schedule import schedule
        from plus_guard import safety, select
        op.P,op.clip,op.usage=folder,movie,folder/'usage.jsonl'
        _,bind,cast,validation=op.install('offline' if offline else op.paid(),new_movie=True)
        au.r2_schedule=schedule
        render=op.patch(au.render,[('slots=plan(lines,selected,duration)','slots,processed=r2_schedule(lines,selected,duration,processed)'),('z=fit(y,speed)','z=y')])
        def checked(lines,selected,duration,bgm_wav,work_dir,ranges=None):
            safety(lines,cast,work_dir)
            result=render(lines,selected,duration,bgm_wav,work_dir,ranges)
            safety(lines,cast,work_dir)
            return result
        au.render=checked
        au.r2_select=select
        op.patch(au.master,[('best=choose(cues,candidates,total_dur,picks)','best=r2_select(cues,candidates,total_dur)')])
    return t

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--movie',type=Path,required=True)
    parser.add_argument('--plus-r2',action='store_true')
    parser.add_argument('--duration',type=int,default=0)
    parser.add_argument('--start',type=int,default=0)
    args=parser.parse_args()
    movie=args.movie.resolve(strict=True)
    if not movie.is_file() or min(args.duration,args.start)<0:parser.error('Invalid movie or time')
    os.chdir(Path(__file__).resolve().parent)
    key=hashlib.sha256(f'{movie}:{movie.stat().st_size}:{movie.stat().st_mtime_ns}'.encode()).hexdigest()[:12]
    out=Path.cwd()/'KhmerDub_Output'/('OriginalPlus_R2' if args.plus_r2 else 'V22.2')/key
    t=setup(movie,out,args.plus_r2)
    sys.argv=[t.__file__,'--movie',str(movie),'--start',str(args.start),'--duration',str(args.duration),'--output-dir',str(out/'renders')]
    t.main()
