"""Apply local, evidence-backed cue reviews only to the exact source revision."""
import hashlib
import json


def signature(rows):
    fields = ('id', 'start', 'end', 'chinese', 'character_id')
    payload = [[row[k] for k in fields] for row in rows]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def apply_review(rows, cast, review, source):
    if review['source'] != source or review['signature'] != signature(rows):
        raise ValueError('Review belongs to a different source or cue revision')
    roster = {r['cid']: r for r in cast['characters']}
    for role in review.get('roles', []):
        if role['cid'] in roster or role['gender'] not in ('MALE', 'FEMALE'):
            raise ValueError('Invalid new role')
        roster[role['cid']] = role
        cast['characters'].append(role)
    by_id = {row['id']: i for i, row in enumerate(rows)}
    removed = set()
    seen = set()
    for edit in review['edits']:
        ids = edit['ids']
        start = by_id[ids[0]]
        group = rows[start:start + len(ids)]
        if (seen.intersection(ids) or [c['id'] for c in group] != ids
                or not edit['evidence'].strip()
                or any(c.get('confirmed_by_user') or c.get('split_speakers_needed')
                       for c in group)):
            raise ValueError('Invalid or conflicting review')
        seen.update(ids)
        row = group[0]
        if 'end' in edit:
            end = float(edit['end'])
            if (len(ids) != 1 or start + 1 >= len(rows) or not edit.get('text')
                    or not row['end'] < end <= rows[start + 1]['start']):
                raise ValueError('Extension must fit the gap before the next cue')
            row.update(end=end, duration=end-row['start'], sub_end=end, clean_vocal_end=end)
        if len(ids) > 1:
            if (not edit['text'].strip() or not edit.get('speaker')
                    or any(b['start'] - a['end'] > .3 for a, b in zip(group, group[1:]))):
                raise ValueError('Expected contiguous fragments of one utterance')
            removed.update(ids[1:])
            end = max(c['end'] for c in group)
            row.update(end=end, duration=end-row['start'], sub_end=end,
                       clean_vocal_end=end, is_overlap=False, reviewed_ids=ids,
                       timing_flags=sorted({f for c in group for f in c.get('timing_flags', [])}))
        if edit.get('speaker'):
            role = roster[edit['speaker']]
            if row.get('is_overlap') or any(s in role['cid'] for s in ('UNKNOWN', 'EXTRA')):
                raise ValueError('Unresolved speaker')
            row.update(character_id=role['cid'], character_name=role['canonical_name'],
                       locked_gender=role['gender'], speaker_flags=[])
        if 'text' in edit:
            if not edit['text'].strip():
                raise ValueError('Empty correction')
            row['chinese'] = edit['text']
        row['source_review'] = edit
    return [c for c in rows if c['id'] not in removed]
