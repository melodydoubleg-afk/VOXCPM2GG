import sys, subprocess, tempfile
from pathlib import Path
def check(mode, root):
    import numpy as np, soundfile as sf
    wav=root/'test.wav'
    signal=(.1*np.sin(np.arange(24000)*.05)).astype('float32')
    sf.write(wav,signal,48000)
    lines=[dict(id=i,start=.2+i,end=.8+i) for i in range(2)]
    takes=[dict(id=i,seconds=.5,path=str(wav),onset=0.) for i in range(2)]
    if mode=='turbo':
        import turbo222 as t, run_turbo_r2
        t.ROOT_DIR=str(root)
        t.v215.CAST_LOCKS_DIR=str(root/'cast_locks')
        t._install_v22_hybrid_patches()
        run_turbo_r2.install(t,root)
        from fresh25_refine import precise
        slots=precise(lines,takes,3)
    else:
        from run_original_movie import setup
        t=setup(root/'new.mp4',root,mode=='plus',offline=True)
        t._install_v22_hybrid_patches()
        import v222_audio as au
        if mode=='plus':
            import zipbank,original_plus as op,v222_edit
            assert len(zipbank.voices())==28
            lock=Path(t.v215.get_cast_lock_path(str(root/'new.mp4')))
            assert not lock.exists()
            op.save(lock,dict(characters=[dict(cid='new',canonical_name='New',gender='MALE',rank='MALE_LEAD')]))
            rows=[dict(character_id='new',locked_gender='MALE')]
            v222_edit.load_edit(None,rows,root)
            assert rows[0]['actor_role'].startswith('M4_')
            slots,_=au.r2_schedule(lines,takes,3,[signal,signal])
        else:
            slots=au.plan(lines,takes,3)
    assert len(slots)==2 and 0<=slots[0][0]<slots[1][0]<2.5
    assert all(0<speed<=1.15 for _,speed in slots)
    print(mode,'PASS',slots)
if __name__=='__main__':
    if len(sys.argv)==1:
        procs=[subprocess.Popen([sys.executable,'-B','-X','utf8',__file__,mode]) for mode in ('original','turbo','plus')]
        sys.exit(int(any([p.wait() for p in procs])))
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1],Path(tmp))
