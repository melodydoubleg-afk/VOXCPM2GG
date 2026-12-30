import tempfile
import unittest
from pathlib import Path

import soundfile as sf
from src.khmerdub.corrections import apply_review, signature
from src.khmerdub.review import join_turns
from src.khmerdub.take_cache import restore
from turbo222_r2 import save


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=i, start=i, end=i+1, character_id='X', chinese='好',
                          speaker_flags=['unknown']) for i in (1, 2)]
        self.cast = dict(characters=[dict(cid='Y', canonical_name='A', gender='MALE')])
        self.review = dict(source='film', signature=signature(self.rows),
                           edits=[dict(ids=[1, 2], text='好', speaker='Y', evidence='one voice')])

    def apply(self):
        return apply_review(self.rows, self.cast, self.review, 'film')

    def test_coverage(self):
        result = join_turns(self.apply())
        self.assertEqual(result[0]['source_ids'], [1, 2])
        self.assertEqual(result[0]['end'], 3)
        self.assertEqual(result[0]['character_id'], 'Y')

    def test_reject_different_clip(self):
        self.review['source'] = 'other'
        self.assertRaises(ValueError, self.apply)

    def test_reject_changed_cues(self):
        self.rows[0]['start'] += .01
        self.assertRaises(ValueError, self.apply)

    def test_extension_cannot_overlap(self):
        self.review['edits'] = [dict(ids=[1], text='你好', evidence='greeting', end=2.1)]
        self.assertRaises(ValueError, self.apply)

    def test_infeasible_tail_does_not_retry_unrelated_turn(self):
        from src.khmerdub.audio import retry_positions, plan
        cues = [dict(start=1.), dict(start=9.8)]
        takes = [dict(seconds=1.), dict(seconds=1.)]
        self.assertRaises(ValueError, plan, cues, takes, 10.)
        early, late = retry_positions(cues, takes, 10., plan)
        self.assertLess(abs(early[0]-1), .14)
        self.assertGreater(late[0]-9.8, .15)

    def test_preserve_user_decisions(self):
        self.rows[1]['confirmed_by_user'] = True
        self.assertRaises(ValueError, self.apply)

    def test_keep_speaker_flags_for_text_only(self):
        self.review['edits'] = [dict(ids=[1], text='你好', evidence='heard greeting')]
        self.assertEqual(self.apply()[0]['speaker_flags'], ['unknown'])

    def test_restore_only_completed_exact_takes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/'0001_0_hash.wav'
            dst = root/'0002_0_hash.wav'
            job = dict(path=str(src), text='a', ref='voice', take=0, solo=False)
            target = dict(job, path=str(dst))
            save(root/'initial.json', [job])
            sf.write(src, [0.] * 4800, 48000)
            self.assertEqual(restore([target], root), [target])
            (root/'initial.ready').touch()
            for change in (dict(text='b'), dict(ref='other'), dict(solo=True),
                           dict(path=str(root/'0002_0_new.wav'))):
                changed = dict(target, **change)
                self.assertEqual(restore([changed], root), [changed])
            self.assertEqual(restore([target], root), [])
            self.assertEqual(src.read_bytes(), dst.read_bytes())
