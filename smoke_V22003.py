"""Offline integration smoke test. Run as its own process."""
import tempfile
import numpy as np
import soundfile as sf
import V22003 as app
import turbo222 as t
import turbo222_speakers as sp
import turbo222_audio as audio
import khmer_dub_pro_cli as k

with tempfile.TemporaryDirectory() as tmp:
    folder=app.Path(tmp)/'movie'
    folder.mkdir()
    app.save(folder.parent/'rates.json',{'mock':[1,2,0.5]})
    record=app.install_usage(t,folder)
    record('mock',dict(promptTokenCount=100,totalTokenCount=130),'test')
    assert app.load(folder/'usage.jsonl')['usd']==.00016
    t._install_v22_hybrid_patches()
    v=next(v for v,r in k.SAVED_VOICES.items() if r['gender']=='MALE')
    cast=dict(reserved_voices={'MALE_LEAD':v},characters=[
        dict(cid='A',canonical_name='A',gender='MALE',rank='MALE_LEAD',voice=v)])
    t.v215._ACTIVE_CAST_LOCK_PATH=folder/'cast.json'
    app.save(t.v215._ACTIVE_CAST_LOCK_PATH,cast)
    wav=folder/'test.wav'
    sf.write(wav,np.zeros(32000),16000)
    def synthetic(clip,wav,cues,out,audit):
        rows=[dict(id=1,character_id='A',character_name='A',voice_id=v,locked_gender='MALE',
                   start=.2,end=1.,chinese='你好')]
        app.save(out/'stage2c_v221.json',dict(cues=rows))
        app.save(out/'tokens.json',[])
        return rows
    sp.run=synthetic
    app.install(t,folder)
    for segment in ('first','second'):
        out=folder/segment/'speaker_qc'
        rows=sp.run(None,wav,[],out)
        assert rows[0]['voice_id'].startswith('M4_')
        assert (out.parent/'identity_checks.json').exists()
        rows[0]['voice_id']='changed'
        try:audio.master(rows)
        except ValueError as e:assert 'identity lost' in str(e)
        else:raise AssertionError('identity change accepted')
    print('V22003 integration passed')
