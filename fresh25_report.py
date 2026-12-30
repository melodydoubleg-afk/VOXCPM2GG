from fresh25 import *
import secrets,re
import soundfile as sf,numpy as np
def metrics(v):
    p=D/v;w=work(v)
    cs=read(w/'placed_v222.json')
    ts=read(w/'chosen_v222.json')
    movie=next(p.glob('*.mp4'))
    assert len(cs)==len(ts)>0
    start=read(p/'start.json')['start']
    for t,c in zip(ts,cs):
        f=Path(t['path']).resolve()
        assert f.is_relative_to((w/'generation').resolve()) and f.stat().st_mtime>=start-2 and t['id']==c['id']
    ck=[x for x in w.rglob('*tr_ckpt*.json') if x.stat().st_mtime>=start-2]
    save(p/'provenance.json',dict(generated=len(ts),translation_checkpoints=[str(x) for x in ck],source=read(p/'start.json')['source'],waves=[str(t['path']) for t in ts]))
    assert ck or (w/'v20_day2day_cache.json').exists()
    with sf.SoundFile(w/'pro_v5_voices_48k.wav') as f:
        silent=0
        for c in cs:
            f.seek(round(c['placed_slot_start']*f.samplerate))
            y=f.read(round((c['placed_slot_end']-c['placed_slot_start'])*f.samplerate))
            silent+=int(np.max(abs(y))<.003)
    drift=[abs(c['drift_ms']) for c in cs]
    names=[c for c in cs if '庭深' in c['chinese']]
    qc=read(next(p.glob('*_qc_audit.json')))
    q=subprocess.run(['ffmpeg','-nostdin','-v','info','-i',str(movie),'-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True)
    log=q.stderr.decode('utf8','replace').split('Summary:')[-1]
    loud=float(re.search(r'I:\s+([-\d.]+) LUFS',log)[1])
    peak=float(re.search(r'Peak:\s+([-\d.]+) dBFS',log)[1])
    return dict(seconds=round(read(p/'done.json')['seconds'],1),cues=len(cs),mean_ms=round(float(np.mean(drift)),1),max_ms=max(drift),late=sum(x>150 for x in drift),warnings=sum(bool(t['flags']) for t in ts),review=sum(bool(c.get('uncertain')) for c in cs),silent=silent,overlaps=sum(a['placed_slot_end']>b['placed_slot_start'] for a,b in zip(cs,cs[1:])),truncated=sum(bool(c['truncated_ms']) for c in cs),LUFS=loud,true_peak=peak,spellings=sum('ទីងសិន' in c['khmer_spoken'] for c in names),mentions=len(names),qc=qc['overall_verdict'],defects=qc['defects_by_type'],audit=qc['summary_counts'])
if __name__=='__main__':
    versions=['original','refined']
    results={v:metrics(v) for v in versions}
    save(D/'metrics.json',results)
    if not (D/'key.json').exists():
        secrets.SystemRandom().shuffle(versions)
        save(D/'key.json',dict(zip('AB',versions)))
    labels={}
    for label,v in read(D/'key.json').items():
        labels[label]='V22.2 Original' if v=='original' else 'V22.2 Turbo Refined'
        movie=next((D/v).glob('*.mp4'))
        subprocess.run(['ffmpeg','-y','-v','error','-i',str(clip),'-i',str(movie),'-map','0:v:0','-map','1:a:0','-c','copy','-movflags','+faststart',str(D/(label+'.mp4'))],check=True)
    html=(R/'blind25_template.html').read_text('utf-8-sig').replace('__KEY__',json.dumps(labels)).replace('blind25-','fresh25-').replace('25 MIN','FRESH · 25 MIN')
    (D/'Listen.html').write_text(html,'utf8')
    subprocess.run([sys.executable,'-B','-u','fresh25_verify.py'],check=True)
