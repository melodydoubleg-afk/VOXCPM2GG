from r2film import *
import soundfile as sf,numpy as np
def first(p):
    base=cache/'V222Turbo/Wife30-Refined'
    lines=[]
    for folder,offset in ((base,0),(short,19)):
        for c in read(folder/'placed_v222.json'):
            if folder==base and 19<=c['start']<1519:continue
            if c['character_id']=='CHAR_女管家':c.update(character_id='CHAR_管家',character_name='管家')
            for k in ['start','end','clean_vocal_start','clean_vocal_end','sub_start','sub_end','placed_slot_start','placed_slot_end','placed_start','placed_end']:
                if c.get(k)!=None:c[k]+=offset
            lines.append(c)
    lines.sort(key=lambda c:c['start'])
    for j,c in enumerate(lines):c.update(id=j+1)
    assert all(x['placed_end']<=y['placed_start'] for x,y in zip(lines,lines[1:]))
    assert all(c['voice_id']=='PACK_F2_GENTLE' for c in lines if c['character_name']=='管家')
    print('R2 verified dialogue',len(lines),'including repeated calls',[(c['start'],c['voice_id']) for c in lines if 435<c['start']<437])
    # Place the reviewed R2 dialogue stem on its exact original timeline, retaining a continuous music bed.
    import turbo222_audio as audio
    y,s=sf.read(base/'pro_v5_voices_48k.wav',dtype='float32')
    z,r=sf.read(short/'pro_v5_voices_48k.wav',dtype='float32')
    assert s==r==48000 and len(z)==1500*s
    y[19*s:1519*s]=z
    master,_=audio.mix(y,source(0)/'demucs_fast_1800s/bgm.wav')
    sf.write(p/'pro_v5_master_48k.wav',master,s,subtype='PCM_24')
    save(p/'placed_v222.json',lines)
    return lines,dict(total_cues=len(lines),timing_flagged_turns=sum(c['timing_flagged'] for c in lines),cutoff_turns=sum(bool(c['truncated_ms']) for c in lines))
def render(i,p,lines,qa):
    import run_v8_mode as v,khmer_dub_pro_cli as k
    v._patch_rotation('0')
    boxes=read(next(source(i).glob('spoken_turns*.json')))['blur_boxes']
    clip=source(i)/('clip_v8'+tag(i)+'.mp4')
    master=p/'pro_v5_master_48k.wav'
    stage=p/'stage.mp4'
    if not (p/'stage.ready').exists() or stage.stat().st_mtime<master.stat().st_mtime:
        k.stage5_render_compact_blur_video(str(clip),str(master),lines,boxes,str(stage),work_dir=str(p),vid_w=1080,vid_h=1920,burn_khmer_subs=True)
        (p/'stage.ready').touch()
    print('Applying Promelody overlay')
    v._apply_brand_overlay(str(stage),str(media(i)),str(p),'promelody','270',sec(i))
    save(p/'report.json',dict(cues=lines,qa_stats=qa,v219_final_qc_summary=None))
if __name__=='__main__':
    i=int(sys.argv[1]);p=part(i)
    if i==0:
        lines,qa=first(p);render(i,p,lines,qa)
    else:
        from r2film_other import process
        process(i,p,render)
