import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import soundfile as sf
import V22003 as app
import zipbank

class TurboPlus(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.bank=zipbank.voices()
        self.rows=[]
        self.cast=dict(characters=[])
        for i,rank in enumerate(['MALE_LEAD','FEMALE_LEAD','SECOND_MALE_LEAD','SECOND_FEMALE_LEAD','SUPPORT']):
            g='FEMALE' if i%2 else 'MALE'
            cid='C'+str(i)
            self.cast['characters'].append(dict(cid=cid,canonical_name=cid,rank=rank,gender=g))
            self.rows.append(dict(character_id=cid,character_name=cid,id=i+1,start=i+0.2,end=i+.9,
                                  locked_gender=g,khmer_spoken='សួស្តី',chinese='你好'))
    def bind(self,prev=None):
        return app.bind_final(self.rows,self.cast,self.bank,prev or {},self.root)
    def test_memory(self):
        mapping=self.bind()
        for c,prefix in zip(self.rows,['M4_','female_lead_S5','M2_','female_lead_S2']):
            self.assertTrue(c['voice_id'].startswith(prefix))
        self.rows.reverse()
        self.assertEqual(mapping,self.bind(mapping))
        self.assertEqual(len(app.load(self.root/'identity_checks.json')['checks']),5)
    def test_gender(self):
        self.rows[0]['locked_gender']='FEMALE'
        with self.assertRaises(ValueError):self.bind()
    def test_collision(self):
        with self.assertRaises(ValueError):self.bind({'C0':'M4_horror_whisper','C4':'M4_horror_whisper'})
    def test_render(self):
        import turbo222_audio as audio
        from fresh25_refine import precise
        self.bind()
        rows=self.rows[:2]
        refs={c['actor_role']:Path(self.bank[c['actor_role']]['path']) for c in rows}
        with patch.object(audio,'batch'),patch.object(audio,'prepare'),patch.object(audio,'choose',audio.choose),patch.object(audio,'plan',precise):
            app.install_audio(audio)
            jobs=audio.prepare(rows,self.root,refs)
            self.assertEqual(len(jobs),5)
            x=np.arange(24000)/48000
            for j in jobs:
                sf.write(j['path'],.2*np.sin(2*np.pi*(150*x+60*x*x))*np.hanning(len(x)),48000)
            selected=audio.choose(rows,audio.analyze(jobs),3,{})
            app.guard(rows,selected,self.bank)
            bed=self.root/'bed.wav'
            sf.write(bed,np.zeros(144000),48000)
            out,qa=audio.render(rows,selected,3,bed,self.root)
            self.assertEqual(sf.info(out).frames,144000)
            self.assertLessEqual(qa['max_speed'],1.15)
            self.assertEqual(qa['cutoff_turns'],0)

if __name__=='__main__':unittest.main()
