from r2_evidence import *
from r2_edit import switch
import csv
def investigate():
    src=defaultdict(list)
    for f in sorted(w.glob('win*/v219_source_audit.json')):
        for a in read(f)['audited_utterances']:src[a['evidence']].append(a)
    assert len(list(w.glob('win*/v219_source_audit.json')))==8
    final=read(w/'v219_final_qc_audit.json')['audited_utterances']
    faces=defaultdict(Counter)
    for x in lines:
        if x.get('lrasd_confirmed') and x.get('lrasd_face_id') and x['id'] not in switch and x.get('v219_delivery_mode')=='ON_SCREEN':
            faces[x['lrasd_face_id']][x['character_name']]+=1
    result={}
    for x,k,s,m in evidence():
        i=x['id'];name=x['character_name']
        if i not in review and i not in switch:continue
        u=src[x.get('v219_evidence','')]
        u=next((v for v in u if v['utterance_id']==x.get('v219_utterance_id')),u[0] if len(u)==1 else {})
        closest=min(final,key=lambda y:abs(y['global_start_sec']-x['placed_start']))
        nearest=closest['speaker'] if abs(closest['global_start_sec']-x['placed_start'])<.26 else ''
        fid=x.get('lrasd_face_id')
        votes=faces[fid].copy()
        if x.get('lrasd_confirmed') and x.get('v219_delivery_mode')=='ON_SCREEN' and i not in switch:votes[name]-=1
        face=''
        if votes and x.get('lrasd_confirmed') and x.get('v219_delivery_mode')=='ON_SCREEN':
            who,n=votes.most_common(1)[0]
            if n>=4 and n/sum(votes.values())>=.8:face=who
        voice=k if s>=.48 and m>=.04 else ''
        source=u.get('speaker','').replace('母亲','母親').replace('父亲','父親')
        signals=[v for v in (face,voice) if v]
        if i in switch:
            status='edited'
            why=('Sister in blue with mother, continuous family exchange' if i<400 else 'Reaction by woman in red, face and voice agree' if i==519 else 'Masked leader continuity' if i in (547,550) else 'Yun Lian close-up and recurring voice' if i in (652,653,654,666,750,751,752,753) else 'Bandit leader across source windows, voice or FACE_12')
        elif any(v!=name for v in signals) or source and source!=name:
            status='conflict';why='Speaker evidence disagrees'
        elif signals and source==name and u.get('confidence',0)>=.90 and 'UNKNOWN' not in name and not x.get('is_overlap') and not x.get('v219_needs_human_review'):
            status='supported';why='Source plus '+('voice match' if voice else 'recurring speaking face')
        else:
            status='review';why='Insufficient independent support or unidentified role'
        result[i]=dict(status=status,why=why,cached_source=source,voice_match=k,similarity=s,margin=m,face_match=face,earlier_dub_nearby=nearest)
    assert len([i for i in result if i in review])==487
    return result
def report():
    res=investigate()
    cs=read(d/'placed_v222.json');ts=read(d/'chosen_v222.json')
    data=[];counts=Counter(res[i]['status'] for i in review)
    with (d/'R2_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['ID','Time seconds','In R1 unresolved 487','R1 speaker','R2 speaker','R1 voice','R2 voice','R2 status','Reason','Source audit speaker','Voice nearest','Similarity','Margin','Speaking face','Old dub audit nearest','R1 drift ms','R2 drift ms','R1 warnings','R2 warnings','Chinese','R2 Khmer','Source evidence'])
        for x,t in zip(cs,ts,strict=True):
            i=x['id'];o=by[i];a=orig[i];z=res.get(i,{})
            assert i==t['id']
            writer.writerow([i,x['start'],i in review,o['character_name'],x['character_name'],o['actor_role'],x['actor_role'],*[z.get(k,'') for k in ['status','why','cached_source','voice_match','similarity','margin','face_match','earlier_dub_nearby']],o['drift_ms'],x['drift_ms'],','.join(a['flags']),','.join(t['flags']),x['chinese'],x['khmer_spoken'],x.get('v219_evidence','')])
            notes=[z.get('status',''),z.get('why','')]
            if i in switch:notes.append(o['actor_role']+' → '+x['actor_role'])
            if o['timing_flagged']:notes.append('R1 '+str(o['drift_ms'])+' ms')
            notes+=a['flags']
            data.append([x['start'],x['character_name'],x['actor_role'],x['chinese'],x['khmer_spoken'],x['drift_ms'],x['timing_flagged'],i in review,t['flags'],' · '.join(filter(bool,notes)),i in switch,x['khmer_spoken']!=o['khmer_spoken'],o['timing_flagged'],bool(a['flags']),z.get('status') in ('review','conflict')])
    template=(root/'Review_R1.html').read_text('utf8')
    start=template.index('const rows=')+len('const rows=')
    template=template[:start]+json.dumps(data).replace('</','<\\/')+template[template.index(',src=[' ,start):]
    template=template.replace('Original Plus R1','Original Plus R2').replace('3 R1</button>','3 R1</button><button id="r2">4 R2</button>').replace("'OriginalPlus_R1/General_R1.mp4'","'OriginalPlus_R1/General_R1.mp4','OriginalPlus_R2/General_R2.mp4'").replace('v.onloadedmetadata=',"$('r2').className=i===3?'on':'';v.onloadedmetadata=").replace('document.onkeydown=',"$('r2').onclick=()=>swap(3);document.onkeydown=").replace("['1','2','3']","['1','2','3','4']").replace('swap(2);draw()','swap(3);draw()').replace('>Uncertain<','>R1 unresolved<').replace('<option>All lines','<option>Remaining review</option><option>All lines').replace('includes(r[2]),true','includes(r[2]),r[14],true')
    (root/'Review_R2.html').write_text(template,'utf8')
    qa=read(d/'qa.json')
    qa.update(r1_unresolved_review=counts,changed_voices=sum(x[10] for x in data),changed_text=sum(x[11] for x in data),warning_types=Counter(f for t in ts for f in t['flags']),new_timing=[x['id'] for x in cs if x['timing_flagged'] and not by[x['id']]['timing_flagged']],new_warnings=[x['id'] for x in ts if x['flags'] and not orig[x['id']]['flags']],gemini_requests=0)
    save(d/'result.json',qa)
    print(qa)
if __name__=='__main__':report()
