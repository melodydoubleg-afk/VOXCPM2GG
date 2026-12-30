from r2film import *
from turbo222_r2 import inspect,verify,guard,retag
import copy
def init(i):
    import fresh25_transport as t,khmer_dub_pro_cli as k,run_v8_mode as v
    import turbo222_review_hooks
    t.ROOT_DIR=str(full)
    t.v215.CAST_LOCKS_DIR=str(full/'turbo222_cast')
    cast=read(next((root/'turbo222_cast').glob('cast_lock_He Left*.json')))
    for r in cast['characters']:
        if r['cid']=='CHAR_沈老':r['voice']='USER_NOBLE_MALE'
        if r['cid']=='CHAR_管家':r.update(voice='PACK_F2_GENTLE',gender='FEMALE')
    path=Path(t.v215.get_cast_lock_path(str(movie)))
    save(path,cast)
    t.v215._ACTIVE_CAST_LOCK_PATH=str(path)
    t._install_v22_hybrid_patches()
    v._apply_classic_5_voices();v._patch_rotation('0');v._patch_v8_validation()
    v._patch_v8_rewrite_resilience();v._patch_gemini_models();v._patch_v8_acoustic_gender_guard()
    turbo222_review_hooks.install()
    voices=k.SAVED_VOICES
    for name in ('SWEET_YOUNG_FEMALE','USER_NOBLE_MALE','MATURE_MOTHER_FEMALE','BESTFRIEND_MALE','PACK_F2_GENTLE'):
        f=root/'references/_sanitized_v20'/(name+'_v20clean.wav')
        if name not in voices:voices[name]=dict(gender='MALE' if name in ('USER_NOBLE_MALE','BESTFRIEND_MALE') else 'FEMALE',path=str(f),file=f.name)
    return t,k,v,cast
def fresh(i,p,t,k,v,cast):
    from wife_full_locks import bind
    s=source(i)
    a,b=bounds[i:i+2]
    s.mkdir(exist_ok=True)
    file=s/('clip_v8'+tag(i)+'.mp4')
    if not file.exists():
        tmp=file.with_suffix('.tmp.mp4')
        subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{a/30:.8f}','-i',str(movie),'-t',f'{sec(i):.8f}','-map','0:v','-map','0:a','-c:v','h264_nvenc','-preset','p4','-cq','15','-r','30','-c:a','aac','-b:a','256k','-ar','48000',str(tmp)],check=True)
        tmp.replace(file)
    checkpoint=s/('stage2c_verified'+tag(i)+'.json')
    if not checkpoint.exists():
        check=k.validate_voice_consistency
        def validate(rows):
            bind(rows,cast,k.SAVED_VOICES,read(full/'memory.json'));check(rows)
        k.validate_voice_consistency=validate
        os.environ['V222_STAGE2C_ONLY']='1'
        t._v219_run_movie(str(movie),a/30,sec(i),'270',True,'day2day',str(p),'promelody')
        os.environ['V222_STAGE2C_ONLY']='0'
        k.validate_voice_consistency=check
    return read(checkpoint)['cues']
def reviewed(i,rows,voices,cast):
    from wife_full_locks import bind
    prior=read(full/'memory.json')
    bind(rows,cast,voices,prior)
    mapping={}
    def group(cid,*ranges):
        for span in ranges:
            for j in ([span] if isinstance(span,int) else range(span[0],span[1]+1)):mapping[j]='CHAR_'+cid
    if i==1:
        group('男友人',(4,7));group('EXTRA_FEMALE',(50,52),67)
        group('苏语凝',97,98);group('傅庭深',568);group('南初',710,711)
    elif i==2:
        group('母親',111,196,197,198);group('南初',113,433)
        group('魏少雍',378,379,380)
        group('奶奶',(652,685),(687,690),(720,740),(745,750),759,760,(762,765))
        group('傅庭深',761)
    elif i==3:
        group('奶奶',*[x['id'] for x in rows if x['character_name']=='母親' and x['id']<=406])
        group('傅庭深',212,835,836)
        group('EXTRA_MALE',620)
        group('南初',697)
        c=rows[151]
        assert c['chinese']=='我已经，你被辞退了'
        b=c.copy();b.update(id=max(x['id'] for x in rows)+1,start=308.5,clean_vocal_start=308.5,sub_start=308.5,duration=.91,chinese='你被辞退了')
        c.update(end=308.49,clean_vocal_end=308.49,sub_end=308.49,duration=.41,chinese='我已经…',reviewed_from='two speakers')
        rows.insert(152,b);group('傅庭深',b['id'])
    elif i==4:
        group('苏语凝',36,(338,340))
        group('魏少雍',(40,42),(230,234),(324,327))
        group('男友人',(332,337),(341,342),(357,359))
        group('傅庭深',(362,364))
        group('南初',445,446,(457,460))
        group('EXTRA_FEMALE',(349,353),*[x['id'] for x in rows if x['id']>=466 and x['character_name']=='傅嫣然'])
    roles={r['cid']:r for r in cast['characters']}
    for c in rows:
        cid=mapping.get(c['id'])
        if not cid and i>=3 and ('Grandmother speaking' in c.get('v219_evidence','') or c['character_name'] in ('奶奶','祖母')):cid='CHAR_奶奶'
        if cid:
            c.update(character_id=cid,character_name=roles.get(cid,{}).get('canonical_name',cid[5:]),confirmed_by_user=False,r2_editorial=True,reviewed_from=c['character_name'])
            vid={'CHAR_奶奶':'MATURE_MOTHER_FEMALE','CHAR_男友人':'BESTFRIEND_MALE'}.get(cid) or roles[cid]['voice']
            retag(c,vid,voices)
    return rows
def process(i,p,render):
    from fresh25_refine import precise
    from wife_names import normalize
    import turbo222_audio as audio
    from wife_full_locks import protect
    from turbo222_worker import stop
    t,k,v,cast=init(i);s=source(i)
    voices=k.SAVED_VOICES
    if i==1:rows=read(s/'placed_v222.json')
    elif i==2:rows=read(next((cache/'V222Turbo/WifeFull/part3').glob('translated_*.json')))
    else:rows=fresh(i,p,t,k,v,cast)
    reviewed(i,rows,voices,cast)
    tokens=next((s/'speaker_qc').rglob('tokens.json'))
    rows=inspect(rows,s/'vocals_16k_mono.wav',read(tokens),voices,cast,{'CHAR_管家':'PACK_F2_GENTLE'},p/'r2_review.json')
    conflicts=read(p/'r2_review.json')['conflicts']
    if conflicts:
        print('Review evidence',conflicts)
        save(p/'conflicts.json',[c for c in rows if c['id'] in conflicts])
        decisions=read(p/'decisions.json') if (p/'decisions.json').exists() else {}
        for c in rows:
            if c['id'] not in conflicts:continue
            cid=decisions.get(str(c['id']))
            if cid=='retain':c.update(uncertain=True,r2_checked=True)
            elif cid:
                r=next(r for r in cast['characters'] if r['cid']==cid)
                c.update(character_id=cid,character_name=r['canonical_name'],r2_checked=True)
                retag(c,r['voice'],voices)
            else:raise ValueError('Unresolved speaker conflict '+str(c['id']))
    prior=read(full/'memory.json')
    for j,c in enumerate(rows,1):
        if prior.get(c['character_id'],c['voice_id'])!=c['voice_id']:raise ValueError('Changed voice '+c['character_id'])
        c['source_id']=c['id'];c['id']=j
    verify(rows,voices)
    save(p/'approved.json',rows)
    if 'check' in sys.argv:return
    protect(k,p,report(i-1)['cues'][-12:])
    if i>2:rows=k.stage3_translate_parallel(rows,str(p),total_dur=sec(i),speech_style='day2day')
    for c in rows:
        c['khmer_sub']=c['khmer_spoken']=normalize(c['chinese'],c['khmer_spoken'])
        if not c['khmer_spoken'].strip():raise ValueError('No translation')
    if len(rows)!=len(read(p/'approved.json')):raise ValueError('Translation dropped dialogue')
    verify(rows,voices)
    orig=audio.render
    def mix(lines,best,*args,**kw):
        guard(lines,best,voices)
        audio.plan=precise
        return orig(lines,best,*args,**kw)
    audio.render=mix
    if i==1:
        old=read(s/'chosen_v222.json')
        bank=p/'takes';bank.mkdir(exist_ok=True)
        same=[];jobs=[]
        for c in rows:
            ref=Path(voices[c['voice_id']]['path']);q=old[c['source_id']-1]
            if not c.get('r2_insert') and q['text']==audio.normalize(c['khmer_spoken']) and Path(q['ref']).resolve()==ref.resolve():same.append(dict(q,id=c['id']))
            else:jobs.extend(audio.request(c,bank,n,ref) for n in range(4))
        print('R2 reusing',len(same),'verified takes, generating',len(jobs))
        audio.batch(jobs,bank,'initial');stop()
        selected=audio.choose(rows,same+audio.analyze(jobs),sec(i))
        _,qa=mix(rows,selected,sec(i),s/('demucs_fast'+tag(i))/'bgm.wav',p)
        qa['tts_reused_from_previous_versions']=len(same)
    else:
        _,qa=audio.master(rows,str(s/('demucs_fast'+tag(i))/'bgm.wav'),str(p),sec(i),speech_style='day2day')
    render(i,p,rows,qa)
if __name__=='__main__':
    process(int(sys.argv[1]),part(int(sys.argv[1])),None)




