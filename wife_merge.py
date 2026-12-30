from wife_full import *
import numpy as np,soundfile as sf,csv
def cmd(*args):return subprocess.run([str(a) for a in args],check=True,capture_output=True,text=True,encoding='utf8',errors='replace').stdout
def probe(video):
    return json.loads(cmd('ffprobe','-v','error','-show_entries','stream=codec_type,nb_frames,width,height,duration,r_frame_rate:format=duration','-of','json',video))
def finish():
    sr=48000
    parts=[];cast={};reviews=[];summary=[]
    joined=full/'joined.wav'
    with sf.SoundFile(joined,'w',sr,2,subtype='PCM_24') as wav:
        for i in range(5):
            a,b=bounds[i:i+2]; count=b-a
            vid=media(i);data=probe(vid)
            st=next(s for s in data['streams'] if s['codec_type']=='video')
            assert st['width']==1920 and st['height']==1080 and st['r_frame_rate']=='30/1',st
            n=int(st['nb_frames'])
            if abs(n-count)>5:raise ValueError('Unexpected part length '+str(n-count))
            if n!=count:
                trim=full/f'video{i}.mp4'
                if n>count:
                    cmd('ffmpeg','-y','-v','error','-i',vid,'-map','0:v:0','-frames:v',count,'-c:v','copy',trim)
                else:
                    cmd('ffmpeg','-y','-v','error','-i',vid,'-map','0:v:0','-vf','tpad=stop_mode=clone:stop_duration=0.3','-frames:v',count,'-c:v','h264_nvenc','-cq',15,trim)
                vid=trim
            parts.append("file '"+vid.as_posix().replace("'","'\\''")+"'\nduration "+str(count/30)+"\n")
            samples=count*1600
            with sf.SoundFile(wd(i)/'pro_v5_master_48k.wav') as src:
                assert src.samplerate==sr and src.channels==2 and abs(len(src)-samples)<sr
                for offset in range(0,samples,480000):
                    length=min(samples-offset,480000)
                    x=src.read(length,dtype='float32',fill_value=0)
                    fade=min(length,240)
                    if i and offset==0:x[:fade]*=np.linspace(0,1,fade)[:,None]
                    if i<4 and offset+length==samples:x[-fade:]*=np.linspace(1,0,fade)[:,None]
                    wav.write(x)
            r=report(i)
            for c in r['cues']:
                cid=c['character_id']
                if cast.setdefault(cid,c['voice_id'])!=c['voice_id']:raise ValueError('Voice mismatch '+cid)
                if c.get('uncertain') or c.get('timing_flagged') or c.get('original_character_id'):
                    reviews.append(dict(part=i+1,id=c['id'],seconds=round(a/30+c['placed_start'],3),character=cid,voice=c['voice_id'],drift=c.get('drift_ms'),flag=c.get('uncertainty_reason'),source=c['chinese'],khmer=c['khmer_spoken']))
            summary.append(dict(part=i+1,frames=n,expected=count,qa=r['qa_stats'],audit=r['v219_final_qc_summary'],capacity=sum(bool(c.get('original_character_id')) for c in r['cues'])))
    with (full/'Review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        if reviews:
            writer=csv.DictWriter(f,fieldnames=reviews[0].keys());writer.writeheader();writer.writerows(reviews)
    save(full/'checks.json',dict(parts=summary,voices=cast))
    manifest=full/'concat.txt'
    manifest.write_text(''.join(parts),'utf8')
    tmp=full/'WifeFull.mp4'
    # Use a video-only concat to avoid audio priming offsets in the segment files.
    cmd('ffmpeg','-v','error','-y','-f','concat','-safe','0','-i',manifest,'-i',joined,'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-ar',48000,'-b:a','192k','-movflags','+faststart',tmp)
    data=probe(tmp)
    assert abs(float(data['format']['duration'])-bounds[-1]/30)<.15,data
    assert abs(float(data['streams'][0]['duration'])-float(data['streams'][1]['duration']))<.15
    for frame in bounds[1:-1]:
        cmd('ffmpeg','-v','error','-xerror','-ss',frame/30-2,'-i',tmp,'-t',4,'-f','null','-')
    cmd('ffmpeg','-v','error','-xerror','-i',tmp,'-map','0:v','-map','0:a','-f','null','-')
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():os.link(tmp,target)
    elif not target.samefile(tmp):raise FileExistsError(target)
    save(full/'verified.json',dict(file=str(target),probe=data,joins=[x/30 for x in bounds[1:-1]],decode='PASS'))
if __name__=='__main__':finish()
