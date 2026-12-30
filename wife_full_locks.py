from collections import defaultdict,Counter
from pathlib import Path
import json,hashlib,re
def bind(rows,cast,voices,prior):
    roles={r['cid']:r for r in cast['characters']}
    aliases={a:r for r in roles.values() for a in [r['canonical_name'],*r['aliases']] if a}
    groups=defaultdict(list)
    for c in rows:
        r=aliases.get(c['character_name'])
        if r and c['character_id'] not in roles:c.update(character_id=r['cid'],character_name=r['canonical_name'])
        groups[c['character_id']].append(c)
    assigned={cid:r['voice'] for cid,r in roles.items() if r['rank'] in cast['reserved_voices'] or r['rank']=='EXTRA'}
    used=set(assigned.values())
    for cid in sorted(groups,key=lambda k:(k.startswith('CHAR_UNKNOWN'),k not in prior,k not in roles,-len(groups[k]),k)):
        cs=groups[cid];r=roles.get(cid,{})
        g=r.get('gender') or Counter(c['locked_gender'] for c in cs).most_common(1)[0][0]
        if cid in prior:g=voices[prior[cid]]['gender']
        if cid not in assigned:
            opts=[prior.get(cid),r.get('voice')]+[x for x,n in Counter(c['voice_id'] for c in cs).most_common()]+sorted(voices)
            v=next((x for x in opts if x in voices and voices[x]['gender']==g and x not in used and (cid not in prior or prior[cid]==x)),None)
            if v:
                assigned[cid]=v;used.add(v)
            else:
                extra='CHAR_EXTRA_'+g
                for c in cs:
                    c.update(original_character_id=cid,character_id=extra,character_name=roles[extra]['canonical_name'],uncertain=True,uncertainty_reason='secondary voice capacity; review '+cid)
                cid=extra
        v=assigned[cid]
        for c in cs:
            if c['locked_gender']!=voices[v]['gender']:c.update(uncertain=True,uncertainty_reason='cast and acoustic gender mismatch')
            c.update(voice_id=v,actor_role=v,voice_file=voices[v]['file'],locked_gender=voices[v]['gender'])
    print('Movie voice locks',assigned,flush=True)

def protect(k,folder,context):
    from turbo222_wife30 import save,read
    orig=k.stage3_translate_parallel
    def translate(cues,work_dir,total_dur,speech_style='day2day'):
        sig=hashlib.sha256(json.dumps([(x['start'],x['end'],x['voice_id'],x['chinese']) for x in cues]).encode()).hexdigest()[:12]
        p=folder/('translated_'+sig+'.json')
        if p.exists():return read(p)
        try:lines=orig(cues,work_dir,total_dur,speech_style=speech_style)
        except RuntimeError as err:
            if 'missing cues' not in str(err) and 'TRANSLATION GATE' not in str(err):raise
            lines=cues
            for j,c in enumerate(lines):
                if c.get('khmer_spoken','').strip():continue
                text={'庭深':'ទិនសិន','庭深啊':'ទិនសិនអើយ','傅庭深':'ហ្វូ ទីងសិន','南初':'ណានឈូ','苏语凝':'ស៊ូយូរនីង'}.get(c['chinese'].strip('。！？ ，'))
                for trial in range(3):
                    if text:break
                    prompt='Translate only the marked line to natural short everyday spoken Cambodian Khmer. Transliterate names into Khmer script. Return JSON object with khmer_spoken. Context: '+str([x['chinese'] for x in lines[max(0,j-2):j+3]])+' Marked line: '+c['chinese']
                    res=k.call_gemini_json(prompt,temperature=.15,max_retries=3)
                    if isinstance(res,list) and res:res=res[0]
                    value=res.get('khmer_spoken','') if isinstance(res,dict) else ''
                    if k._is_valid_khmer_for_zh(c['chinese'],value):text=value
                if not text:raise ValueError('Missing Khmer text for '+str(c['id']))
                c.update(khmer_spoken=text,khmer_sub=text,speech_style=speech_style)
        if len(cues)!=len(lines) or any(not c.get('khmer_spoken','').strip() for c in lines):raise ValueError('Incomplete dialogue')
        save(p,lines)
        return lines
    k.stage3_translate_parallel=translate

