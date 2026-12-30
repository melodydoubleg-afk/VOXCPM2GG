import unittest,tempfile,copy
from pathlib import Path
from v22004_cast import *
from v22004_review import join_turns, protect
from types import SimpleNamespace
class Test04(unittest.TestCase):
 def setUp(self):
    folder=tempfile.TemporaryDirectory();self.addCleanup(folder.cleanup)
    self.work=Path(folder.name);self.bank=library()
    fixtures=ROOT/'KhmerDub_Output/V22003'
    f=next((d for d in fixtures.glob('*') if any(d.glob('work*/r2_verified.json')) and any(d.glob('turbo222_cast/cast*.json'))),None)
    if f is None:self.skipTest('Local replay fixtures not installed')
    self.cast=load(next((f/'turbo222_cast').glob('cast*.json')))
    self.rows=load(next(f.glob('work*/r2_verified.json')))
 def test_leads(self):
    m=bind(self.rows,self.cast,self.bank,{},self.work)
    self.assertEqual([m[c['cid']] for c in self.cast['characters'][:4]],['P04','P08','M4_horror_whisper','P07'])
    self.assertEqual(len(m),len({self.bank[v]['family'] for v in m.values()}))
    self.assertEqual(m,bind(self.rows,self.cast,self.bank,m,self.work))
    with self.assertRaises(ValueError):bind(self.rows,self.cast,self.bank,dict(m,bad='female_lead_S5_graceful_angel'),self.work)
 def test_review(self):
    for c in self.rows:classify(c,[])
    before=len(self.rows)
    out=join_turns(self.rows);status(out,self.work)
    self.assertEqual(sum(len(c['source_ids']) for c in out),before)
    self.assertTrue(any(c['speaker_flags'] for c in out))
    self.assertTrue(any(c['timing_flags'] and not c['uncertain'] for c in out))
    print('Replay:',before,len(out),sum(c['uncertain'] for c in out))
 def test_names(self):
    from v22004_translate import has_orphan_khmer_vowel,is_clean_khmer_line
    self.assertTrue(has_orphan_khmer_vowel('អ្នកណាាំងពន្លឺហ្នឹង?'))
    self.assertFalse(has_orphan_khmer_vowel('អ្នកណាបាំងពន្លឺហ្នឹង?'))
    self.assertFalse(is_clean_khmer_line('这谁把光挡上了？','អ្នកណាាំងពន្លឺហ្នឹង?'))
    self.assertTrue(is_clean_khmer_line('这谁把光挡上了？','អ្នកណាបាំងពន្លឺហ្នឹង?'))
    c=dict(id=1,chinese='我不嫁给盛聿川',khmer_spoken='ខ្ញុំ',start=0,end=1)
    protect(SimpleNamespace(call_gemini_json=lambda *a,**kw:dict(rows=[])),[c],self.cast,self.work)
    self.assertTrue(c['translation_review'])
 def test_setup(self):
    import V22004 as m,turbo222 as t,credentials,khmer_dub_pro_cli as k
    fake_paid='TEST_PAID_KEY_'+'X'*24
    m.configure(t,self.work,SimpleNamespace(duration=300),self.bank,verify_key=False,paid_key=fake_paid)
    t._install_v22_hybrid_patches()
    self.assertIn('v22004_worker',t._v219_run_movie.__code__.co_names)
    self.assertEqual(credentials.load_api_keys(),[fake_paid])
    self.assertEqual(k.load_api_keys(),[fake_paid])
 def test_paid_only_and_timeout_and_retry(self):
    import io,os,urllib.error
    from unittest.mock import patch
    import turbo222 as t,credentials,khmer_dub_pro_cli as k
    from v22004_api import install_api_hardening,load_paid_api_key,classify_api_error,REQUEST_TIMEOUT_SECONDS
    with self.assertRaises(RuntimeError):
        load_paid_api_key(self.work/'missing.dpapi')
    fake_paid='PAID_KEY_SECRET_1234567890ABCDEF'
    os.environ['GEMINI_API_KEY']='FREE_SHOULD_BE_REMOVED'
    install_api_hardening(t,folder=self.work,api_key=fake_paid,verify=False)
    self.assertNotIn('GEMINI_API_KEY',os.environ)
    self.assertEqual(credentials.load_api_keys(),[fake_paid])
    self.assertEqual(k.load_api_keys(),[fake_paid])
    self.assertIn(REQUEST_TIMEOUT_SECONDS*1000,t._call_gemini_video_auditor.__code__.co_consts)
    seen=[]
    class _Resp:
        def __init__(self,body):self._body=body
        def read(self):return self._body.encode('utf-8')
        def __enter__(self):return self
        def __exit__(self,*a):return False
    def fake_urlopen(req,timeout=None):
        seen.append((req.full_url,req.get_header('X-goog-api-key'),timeout))
        if len(seen)==1:
            raise urllib.error.HTTPError(req.full_url,503,'Service Unavailable',{},io.BytesIO(b'{}'))
        if len(seen)==2:
            raise TimeoutError('read timed out')
        return _Resp('{"candidates":[{"content":{"parts":[{"text":"{\\"ok\\":true}"}]}}],"usageMetadata":{"promptTokenCount":10,"totalTokenCount":15}}')
    with patch('urllib.request.urlopen',side_effect=fake_urlopen),patch('time.sleep',return_value=None):
        k._GEMINI_KEY_COOLDOWN.clear()
        res=k.call_gemini_json('ping',timeout=12,max_retries=4)
    self.assertEqual(res,{'ok':True})
    self.assertEqual(len(seen),3)
    self.assertTrue(all('?key=' not in u for u,_,_ in seen))
    self.assertTrue(all(hdr==fake_paid for _,hdr,_ in seen))
    self.assertTrue(all(to==90 for _,_,to in seen))
    self.assertTrue((self.work/'usage.jsonl').exists())
    # Fatal 403 must fail fast without burning retries or leaking the key
    fatal_calls=[]
    def fake_403(req,timeout=None):
        fatal_calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url,403,f'Forbidden {fake_paid}',{},io.BytesIO(b'{}'))
    with patch('urllib.request.urlopen',side_effect=fake_403),patch('time.sleep',return_value=None):
        k._GEMINI_KEY_COOLDOWN.clear()
        with self.assertRaises(RuntimeError) as ctx:
            k.call_gemini_json('ping',max_retries=5)
    self.assertEqual(len(fatal_calls),1)
    self.assertNotIn(fake_paid,str(ctx.exception))
    self.assertEqual(classify_api_error(TimeoutError('x'))[0],'transient')
if __name__=='__main__':unittest.main()

