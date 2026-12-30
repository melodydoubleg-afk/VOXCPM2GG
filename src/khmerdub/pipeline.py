"""V22004. Run only in a dedicated process. Drafts and approved exports are separate."""
import argparse,hashlib,json,os,sys,subprocess,time,inspect,shutil
from pathlib import Path
from turbo222_r2 import save,load,inspect as inspect_rows,verify
from .casting import library,bind,classify,status
from .review import adjudicate,join_turns,digest
from . import worker
from .api import install_api_hardening, load_paid_api_key, verify_paid_api_key
ROOT=Path(__file__).resolve().parents[2]

def install(t,folder,bank,corrections=None,previous=None):
    import turbo222_speakers as sp,turbo222_audio as audio,khmer_dub_pro_cli as k
    from turbo222_review_hooks import install as review
    from turbo222_wife_lock import reconcile
    from . import audio as active_audio
    review()
    speaker_stage=sp.run
    expected={}
    active={}
    def process(clip,wav,cues,out,audit=None):
        rows=speaker_stage(clip,wav,cues,out,audit)
        out=Path(out);work=out.parent
        cast=load(t.v215._ACTIVE_CAST_LOCK_PATH)
        base=dict(k.SAVED_VOICES)
        memory={}
        reconcile(rows,cast,base)
        cache=next(p.parent for p in sorted(out.rglob('stage2c_v221.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
                   if [(x['id'],x['chinese']) for x in load(p)['cues']]==[(x['id'],x['chinese']) for x in rows])
        path=work/'r2_review.json'
        rows=inspect_rows(rows,wav,load(cache/'tokens.json'),base,cast,memory,path)
        conflicts=load(path)['conflicts']
        for c in rows:classify(c,conflicts)
        save(work/'pre_review04.json',rows)
        if corrections:
            from .corrections import apply_review
            rows=apply_review(rows,cast,corrections,folder.parent.name)
            save(work/'applied_review.json',corrections)
        adjudicate(t,clip,rows,cast,work)
        path=folder/'voices.json'
        previous=load(path) if path.exists() else {}
        mapping=bind(rows,cast,bank,previous,work)
        k.SAVED_VOICES.update(bank)
        active.update(cast)
        save(path,mapping)
        save(work/'reviewed04.json',rows)
        rows=join_turns(rows)
        status(rows,work)
        for c in rows:expected[c['id']]=(c['character_id'],c['voice_id'],c['start'],c['chinese'])
        save(work/'r2_verified.json',rows)
        save(work/'voice_map.json',{c['character_id']:c['voice_file'] for c in rows})
        return rows
    def translate_v22004(cues,work_dir,total_dur,speech_style='day2day'):
        from .translation import translate_cues_v22004,is_clean_khmer_line
        if corrections and corrections.get('script'):
            work=Path(work_dir)
            script=corrections['script']
            if len(cues)!=len(script):raise ValueError('Review script length changed')
            for i,(c,line) in enumerate(zip(cues,script)):
                if (line['source_ids']!=c['source_ids'] or line['chinese']!=c['chinese']
                    or line['speaker']!=c['character_id'] or not is_clean_khmer_line(c['chinese'],line['spoken'])):
                    raise ValueError('Review script does not match cue '+str(c['id']))
                c.update(khmer_spoken=line['spoken'],khmer_sub=line['spoken'],speech_style=speech_style,
                         avail_sec=k.compute_available_window(cues,i,total_dur))
            save(work/'glossary04.json',load(previous/work.name/'glossary04.json'))
            return cues
        return translate_cues_v22004(k,active,cues,work_dir,total_dur,speech_style=speech_style)
    def voice(cues,*args,**kwargs):
        if not expected or len(expected)!=len(cues) or any(expected.get(c['id'])!=(c['character_id'],c['voice_id'],c['start'],c['chinese']) for c in cues):raise ValueError('Identity changed in translation')
        verify(cues,bank)
        if any(not c.get('khmer_spoken','').strip() for c in cues):raise ValueError('Empty translation')
        cues.sort(key=lambda c:c['start'])
        return active_audio.master(k,active,bank,cues,*args,previous=previous,**kwargs)
    sp.run=process;k.stage3_translate_parallel=translate_v22004;audio.master=voice

def checks(report,video,seconds):
    qa=report['qa_stats'];cues=report['cues']
    reasons=[]
    if qa.get('production_blocked',True):reasons.append('audio, speaker or translation review')
    ids=[i for c in cues for i in c.get('source_ids',[])]
    if len(ids)!=qa.get('source_count') or len(ids)!=len(set(ids)):reasons.append('source coverage')
    if not cues or any(c.get('uncertain') or c.get('speaker_flags') or c.get('translation_review') or c.get('timing_flagged') or not c.get('khmer_spoken') for c in cues):reasons.append('unresolved cues')
    for field in ['v219_source_audit_summary','v219_final_qc_summary']:
        if (report.get(field) or {}).get('overall_verdict')!='PASS':reasons.append(field)
    if (report.get('v219_source_audit_summary') or {}).get('human_review_count'):reasons.append('source review')
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,duration:format=duration','-of','json',str(video)]))
    durations={s['codec_type']:float(s.get('duration',0)) for s in probe['streams']}
    if min(durations.get('video',0),durations.get('audio',0))<=0 or abs(durations.get('video',0)-durations.get('audio',0))>.25:reasons.append('stream mismatch')
    if seconds and abs(float(probe['format']['duration'])-seconds)>.5:reasons.append('duration')
    r=subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(video),'-map','0:v:0','-map','0:a:0','-f','null','-'],capture_output=True)
    if r.returncode or r.stderr:reasons.append('decode')
    return dict(reasons=reasons,streams=durations,decode_errors=r.stderr.decode(errors='replace')[:500],approved=not reasons)

def configure(t,folder,args,bank,verify_key=True,paid_key=None):
    import khmer_dub_pro_cli as k
    t.ROOT_DIR=str(folder)
    t.v215.CAST_LOCKS_DIR=str(folder/'turbo222_cast')
    Path(t.v215.CAST_LOCKS_DIR).mkdir(exist_ok=True)
    t.v215.get_cast_lock_path=lambda movie_path:str(Path(t.v215.CAST_LOCKS_DIR)/'cast_lock_V22004.json')
    # Use a shorter preview scan across the movie plus denser subtitle coverage of the requested section.
    # The movie fingerprint already namespaces the cache. Keep long Unicode filenames out of FFmpeg paths.
    scan=t.v215.scan_movie_subtitles_fast
    scan_source=inspect.getsource(scan).replace('stem = Path(movie_path).stem','stem = "preview" if Path(movie_path).parent==_folder04 else "source"')
    ns=dict(scan.__globals__,_folder04=folder)
    exec(scan_source,ns)
    scan=ns[scan.__name__]
    saved_scan={}
    def fast(movie_path,step_sec=3.5,max_samples=2800):
        if movie_path in saved_scan:return saved_scan[movie_path]
        if not args.duration:return scan(movie_path,step_sec,max_samples)
        wide=scan(movie_path,step_sec,min(320,max_samples))
        sample=folder/'preview_scan.mp4'
        if not sample.exists():
            subprocess.run(['ffmpeg','-v','error','-y','-ss',str(args.start),'-i',movie_path,'-t',str(args.duration),'-map','0:v:0','-c','copy',str(sample)],check=True)
        detail=scan(str(sample),step_sec,min(400,max_samples))
        wide['lines']=sorted(wide['lines']+[dict(x,t=x['t']+args.start) for x in detail['lines']],key=lambda x:x['t'])
        saved_scan[movie_path]=wide
        return wide
    t.v215.scan_movie_subtitles_fast=fast
    # Apply hooks in memory only, failing closed if the base runner changes.
    def replace(fn,edits):
        src=inspect.getsource(fn)
        for before,after in edits:
            if src.count(before)!=1:raise RuntimeError('Base runner changed: '+before)
            src=src.replace(before,after)
        exec(compile(src,'<V22004>','exec'),fn.__globals__)
    replace(t._v219_run_movie,[('stem = Path(movie_path).stem','stem = "V22004"'),('from turbo222_worker import start','from v22004_worker import start'),('"pipeline_version": "v22.2-Turbo"','"pipeline_version": "V22004"')])
    # Enforce paid-only Gemini API key, 90-second request timeout, and enhanced retry/recovery.
    install_api_hardening(t,folder=folder,api_key=paid_key,verify=verify_key)
    auditor=t._call_gemini_video_auditor
    def bounded(*a,**kw):
        if len(a)<8:kw['max_attempts']=min(kw.get('max_attempts',6),6)
        started=time.monotonic()
        try:
            try:return auditor(*a,**kw)
            except TimeoutError as e:
                # A missing chunk is carried through as NEEDS_HUMAN_REVIEW, never a pass.
                raise RuntimeError('Timed out, retain for source review') from e
        finally:print('V22004 video call seconds',round(time.monotonic()-started,2),flush=True)
    t._call_gemini_video_auditor=bounded
    original=t._install_v22_hybrid_patches
    def patched():
        original()
        install(t,folder,bank,getattr(args,'corrections',None),getattr(args,'previous',None))
    t._install_v22_hybrid_patches=patched
    # Keep stderr for failed concatenation, then retry with local relative inputs.
    run=subprocess.run
    def reliable(cmd,*a,**kw):
        if isinstance(cmd,list) and 'concat' in cmd and '-shortest' in cmd and kw.get('cwd'):
            cmd=list(cmd);kw=dict(kw,stderr=subprocess.PIPE)
            try:return run(cmd,*a,**kw)
            except subprocess.CalledProcessError as e:
                (folder/'concat_error.log').write_bytes(e.stderr or b'')
                dest=Path(cmd[-1]);scratch=Path(kw['cwd'])/'joined04.mp4'
                cmd[cmd.index('-i')+1]='concat_list.txt';cmd[-1]=scratch.name
                result=run(cmd,*a,**kw);scratch.replace(dest);return result
        return run(cmd,*a,**kw)
    subprocess.run=reliable

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--movie',type=Path)
    p.add_argument('--duration',type=int,default=0)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--cast',type=Path)
    p.add_argument('--review',type=Path,help='Local source-specific cue corrections')
    p.add_argument('--verify-key',action='store_true',help='Verify paid Gemini API key and exit')
    args=p.parse_args()
    if args.verify_key:
        info=verify_paid_api_key(load_paid_api_key())
        print(json.dumps(info,ensure_ascii=False,indent=2),flush=True)
        return
    if not args.movie:p.error('--movie is required unless --verify-key is set')
    movie=args.movie.resolve(strict=True)
    if not movie.is_file() or min(args.start,args.duration)<0:p.error('Invalid movie or interval')
    key=hashlib.sha256(f'{movie}:{movie.stat().st_size}:{movie.stat().st_mtime_ns}'.encode()).hexdigest()[:12]
    bank=library()
    version=digest([bank,load(ROOT/'config'/'selected_voices.json')['source_sha256']])
    args.corrections=load(args.review) if args.review else None
    if args.review:
        if not args.corrections:raise ValueError('Empty review')
        args.previous=ROOT/'KhmerDub_Output'/'V22004'/key/f'{args.start}_{args.duration}_{version[:8]}'
        version=digest([version,args.corrections])
    folder=ROOT/'KhmerDub_Output'/'V22004'/key/f'{args.start}_{args.duration}_{version[:8]}'
    drafts=folder/'previews';drafts.mkdir(parents=True,exist_ok=True)
    print('V22004',folder,flush=True)
    for name in ['V222_PROJECT','V222_STAGE2C_ONLY']:os.environ.pop(name,None)
    os.environ['V219_NO_STAGE1_SEED']='1'
    import turbo222 as t
    configure(t,folder,args,bank)
    if args.cast:
        path=Path(t.v215.get_cast_lock_path(str(movie)))
        cast=load(args.cast)
        if path.exists() and load(path)!=cast:raise ValueError('Different cast already present')
        save(path,cast)
    sys.argv=[t.__file__,'--movie',str(movie),'--start',str(args.start),'--duration',str(args.duration),'--output-dir',str(drafts)]
    started=time.monotonic()
    try:t.main()
    finally:worker.stop()
    path=next(drafts.glob('*_report.json'))
    report=load(path)
    video=path.with_name(path.name.replace('_report.json','.mp4'))
    result=checks(report,video,args.duration)
    result['elapsed']=round(time.monotonic()-started,2)
    result['preview']=str(video)
    work=next(folder.glob('work_t222_*'))
    source=load(work/'pre_review04.json')
    if sorted(c['id'] for c in source)!=sorted(i for c in report['cues'] for i in c['source_ids']):
        result['reasons'].append('lost source turn')
    if load(work/'r2_review.json').get('possible_gaps'):result['reasons'].append('possible missing dialogue')
    result['approved']=not result['reasons']
    if result['approved']:
        released=folder/'approved';released.mkdir(exist_ok=True)
        shutil.copy2(video,released/'V22004.mp4')
    save(folder/'release.json',result)
    print('V22004 release decision',result,flush=True)
if __name__=='__main__':main()

