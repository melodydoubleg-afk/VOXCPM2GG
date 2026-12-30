import unittest
from turbo222_r2 import *
class R2(unittest.TestCase):
    def setUp(self):
        self.voices={v:dict(file=v+'.wav',path=__file__,gender=g) for v,g in [('n','MALE'),('f','FEMALE'),('lead','FEMALE')]}
        self.rows=[dict(id=i,character_id='X',character_name='worker',voice_id='n',actor_role='n',voice_file='n.wav',locked_gender='MALE',p_female_raw=.95,visual_confidence=.8,visual_gender='F',start=i*2,end=i*2+1.7,chinese='你好') for i in range(1,6)]
    def test_repeat(self):
        y=np.zeros(600);y[200:242]=.1;y[305:351]=.09
        tokens=[[c,t,t+.08,2] for c,t in zip('你好你好',[2,2.15,3.05,3.18])]
        rows,_=recover(copy.deepcopy(self.rows[:1]),tokens,y)
        self.assertEqual(len(rows),2);self.assertEqual(rows[1]['start'],3.05)
        self.assertLess(rows[0]['end'],rows[1]['start'])
        for bad in (tokens[:2],tokens[:3]+[['好',3.18,3.26,3]]):
            self.assertEqual(len(recover(copy.deepcopy(self.rows[:1]),bad,y)[0]),1)
        self.assertEqual(len(recover(self.rows[:1],tokens,np.ones(600))[0]),1)
    def test_consensus_and_memory(self):
        m={};other=copy.deepcopy(self.rows[:1])
        self.assertFalse(speakers(self.rows,self.voices,set(),m,['lead']))
        self.assertEqual(m,{'X':'f'})
        speakers(other,self.voices,set(),m)
        self.assertEqual(other[0]['voice_id'],'f')
    def test_protected_and_weak(self):
        for rows,protect in [(self.rows,{'X'}),(self.rows[:1],set())]:
            self.assertTrue(speakers(rows,self.voices,protect,{}))
            self.assertEqual(rows[0]['voice_id'],'n')
        self.rows[0]['confirmed_by_user']=True
        speakers(self.rows,self.voices,set(),{})
        self.assertEqual(self.rows[0]['voice_id'],'n')
    def test_collision_and_empty(self):
        with self.assertRaises(ValueError):guard(self.rows,[],self.voices)
        self.rows[1]['character_id']='Y'
        with self.assertRaises(ValueError):verify(self.rows,self.voices)
if __name__=='__main__':unittest.main()
