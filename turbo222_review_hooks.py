"""Opt-in hooks for isolated Turbo processes. Never install in an existing worker."""
from pathlib import Path
from turbo222_refined import plan,scoped,timing
def bind(rows,directory,audit):
    if not any(directory.glob('win*/v219_source_audit.json')):
        return audit
    scoped(rows,directory)
    by_id={}
    for c in rows:
        uid=c.get('scoped_id')
        c['local_utterance_id']=c.get('v219_utterance_id')
        c['v219_utterance_id']=uid
        if uid and c['scoped_speaker']:
            by_id[uid]=dict(utterance_id=uid,speaker=c['scoped_speaker'])
        elif c['local_utterance_id']:
            c['uncertain']=True
    return dict(audit or {},audited_utterances=list(by_id.values()))
def install(normalize=None):
    import turbo222_speakers as speakers,turbo222_audio as audio,turbo222_retry as retry
    import khmer_dub_pro_cli as k
    if getattr(speakers,'review_enabled',False):raise RuntimeError('Already installed')
    run=speakers.run
    def review(clip,wav,cues,out,audit=None):
        audit=bind(cues,Path(out).parent,audit)
        result=run(clip,wav,cues,out,audit)
        for c in result:
            c['timing_flags']=list(c.get('v221_timing_review',[]))
            c['speaker_flags']=list(c.get('v221_speaker_review',[]))
        timing(result,wav)
        return result
    speakers.run=review
    speakers.review_enabled=True
    audio.plan=retry.plan=plan
    if normalize:
        def names(rows):
            for c in rows:
                if c.get('khmer_spoken'):
                    for field in ('khmer_spoken','khmer_sub'):
                        if c.get(field):c[field]=normalize(c.get('chinese',''),c[field])
            return rows
        master=audio.master
        rewrite=k.rewrite_overflow_lines_gemini
        def voice(cues,*args,**kwargs):
            return master(names(cues),*args,**kwargs)
        def shorten(*args,**kwargs):
            return names(rewrite(*args,**kwargs))
        audio.master=voice
        k.rewrite_overflow_lines_gemini=shorten
