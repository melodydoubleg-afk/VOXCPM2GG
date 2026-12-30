import unittest
from pathlib import Path
from unittest.mock import patch
import tempfile,os
import v222_audio as a
from v222_edit import load_edit
class TestDub(unittest.TestCase):
 def test_spacing(self):
  (x,r),(y,s)=a.plan([dict(start=.1),dict(start=1.1)],[dict(seconds=1.06),dict(seconds=.8)],2)
  self.assertLessEqual(x+1.06/r+.0219,y)
  self.assertLessEqual(max(r,s),1.15)
 def test_no_crop(self):
  with self.assertRaises(ValueError):a.plan([dict(start=0)],[dict(seconds=2)],1)
 def test_wrong_clip(self):
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,V222_PROJECT='v222_project'):
   p=Path(d)/'wrong';p.write_bytes(b'abc')
   with self.assertRaisesRegex(ValueError,'different source'):load_edit(p,[],d)
 def test_script(self):
  self.assertEqual(a.normalize(' A\u200b  B '),'A B')
  with self.assertRaises(ValueError):a.request({'khmer_spoken':' '},None,0,None)
