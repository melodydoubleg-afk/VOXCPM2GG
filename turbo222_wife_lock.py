from collections import Counter,defaultdict

def reconcile(rows,cast,voices):
    roles={c['cid']:c for c in cast['characters']}
    names={alias:r for r in roles.values() for alias in [r['canonical_name'],*r.get('aliases',[])] if alias}
    groups=defaultdict(list)
    for c in rows:
        if c['character_id'] not in roles and c['character_name'] in names:
            r=names[c['character_name']]
            c.update(character_id=r['cid'],character_name=r['canonical_name'])
        groups[c['character_id']].append(c)
    assigned={cid:r['voice'] for cid,r in roles.items() if r['rank'] in cast['reserved_voices']}
    used={voices[v]['file'] for v in assigned.values()}
    for cid in sorted(groups,key=lambda i:(i not in roles,i.startswith('CHAR_UNKNOWN'),-len(groups[i]),i)):
        group=groups[cid]; role=roles.get(cid,{})
        gender=role.get('gender') or Counter(c['locked_gender'] for c in group).most_common(1)[0][0]
        if cid not in assigned:
            choices=[role.get('voice')]+[v for v,n in Counter(c['voice_id'] for c in group).most_common()]+sorted(voices)
            v=next((v for v in choices if v in voices and voices[v]['gender']==gender and voices[v]['file'] not in used),None)
            if not v:
                extra='CHAR_EXTRA_'+gender
                if not cid.startswith('CHAR_UNKNOWN') or extra not in assigned:raise ValueError('Voice capacity: '+cid)
                for c in group:c.update(character_id=extra,character_name=roles[extra]['canonical_name'],uncertain=True,uncertainty_reason='unidentified background voice')
                cid=extra
            else:
                assigned[cid]=v;used.add(voices[v]['file'])
        v=assigned[cid]
        for c in group:
            if c['locked_gender']!=voices[v]['gender']:c.update(uncertain=True,uncertainty_reason='cast and acoustic gender disagree')
            c.update(voice_id=v,voice_file=voices[v]['file'],actor_role=v,locked_gender=voices[v]['gender'])
    print('[Turbo 30] Consistency check',len(rows),assigned,flush=True)
