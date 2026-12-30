"""Exercise the actual R2 hooks without API calls or alterations to saved runs."""
from r2_retest import *
import tempfile
from types import SimpleNamespace
import run_turbo_r2 as cli
import turbo222_speakers as sp
import khmer_dub_pro_cli as k
import shutil
with tempfile.TemporaryDirectory(dir=out) as name:
    p=Path(name)
    q=p/'speaker_qc';q.mkdir()
    base=load(old/'placed_v222.json')
    save(q/'stage2c_v221.json',dict(cues=base))
    shutil.copy2(w/'speaker_qc/tokens.json',q/'tokens.json')
    k.SAVED_VOICES=voices
    sp.run=lambda *args:copy.deepcopy(base)
    audio.master=lambda cues,*args,**kwargs:cues
    t=SimpleNamespace(v215=SimpleNamespace(_ACTIVE_CAST_LOCK_PATH=D/'refined/turbo222_cast/cast_lock_Chinese.json'))
    cli.install(t,p)
    result=sp.run(None,w/'vocals_16k_mono.wav',base,q)
    assert len(result)==585
    assert all(c['voice_id']=='PACK_F2_GENTLE' for c in result if c['character_name']=='管家')
    assert audio.master(result)==result
    try:audio.master(result[:-1])
    except ValueError:pass
    else:raise AssertionError('Accepted missing cue')
    print('R2 integration OK')
