"""Launch an isolated R2 movie or segment. Use the same movie file for each --start."""
from turbo222_r2 import *
import argparse,sys,os
def install(t,folder):
    import turbo222_speakers as sp,turbo222_audio as audio,khmer_dub_pro_cli as k
    from fresh25_refine import precise
    from turbo222_review_hooks import install as review
    from turbo222_wife_lock import reconcile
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
                r['gender']=k.SAVED_VOICES[r['voice']]['gender']
        reconcile(rows,cast,k.SAVED_VOICES)
        # Locate the token stream with the matching inference result.
        out=Path(out)
        cache=next(p.parent for p in sorted(out.rglob('stage2c_v221.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
                   if [(x['id'],x['chinese']) for x in load(p)['cues']]==[(x['id'],x['chinese']) for x in rows])
        report=out.parent/'r2_review.json'
        rows=inspect(rows,wav,load(cache/'tokens.json'),k.SAVED_VOICES,cast,memory,report)
        errors=load(report)['conflicts']
        if errors:raise ValueError('Unresolved speaker conflict(s) '+str(errors)+' in '+str(report))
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
        verify(rows,k.SAVED_VOICES)
    def voice(cues,*args,**kwargs):
        check(cues)
        if any(not c.get('khmer_spoken','').strip() for c in cues):raise ValueError('Empty translation')
        cues.sort(key=lambda c:c['start'])
        return master(cues,*args,**kwargs)
    def mix(lines,selected,duration,bgm_wav,work_dir,ranges=None):
        check(lines);guard(lines,selected,k.SAVED_VOICES)
        audio.plan=precise
        result=render(lines,selected,duration,bgm_wav,work_dir,ranges)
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
    folder=Path(__file__).resolve().parent/'KhmerDub_Output'/'TurboR2'/fingerprint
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
    original=t._install_v22_hybrid_patches
    def patched():
        original()
        install(t,folder)
    t._install_v22_hybrid_patches=patched
    sys.argv=[t.__file__,'--movie',str(movie),'--start',str(a.start),'--duration',str(a.duration),'--output-dir',str(folder/'renders')]
    t.main()
if __name__=='__main__':main()
