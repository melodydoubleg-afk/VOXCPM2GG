"""Offline tests for the repository entry point and selected voice metadata."""
import hashlib
import json
import unittest
import main

class Project(unittest.TestCase):
    def test_defaults(self):
        self.assertIn(main.DEFAULT, main.PIPELINES)
        cmd = main.command(['--movie', 'one film.mp4', '--duration', '300'])
        self.assertIn(str(main.ROOT / main.PIPELINES[main.DEFAULT][0]), cmd)
        self.assertEqual(cmd[-3:], ['one film.mp4', '--duration', '300'])

    def test_routes(self):
        for version, (entry, *extra) in main.PIPELINES.items():
            with self.subTest(version=version):
                self.assertTrue((main.ROOT / entry).is_file())
                cmd = main.command(['--pipeline',version,'--pipeline-help'])
                self.assertEqual(cmd[4:], [str(main.ROOT / entry),*extra,'--help'])

    def test_reference_config(self):
        directory=main.ROOT/'config'
        selected=json.loads((directory/'selected_voices.json').read_text('utf-8-sig'))
        raw=(directory/selected['source']).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),selected['source_sha256'])
        voices=json.loads(raw.decode('utf-8-sig'))['voices']
        self.assertEqual([v['voice'] for v in voices], selected['voice_ids'])
        self.assertEqual(len(set(selected['voice_ids'])), selected['voice_count'])

    def test_worker_compatibility(self):
        import v22004_worker
        from src.khmerdub import worker
        self.assertIs(v22004_worker,worker)

if __name__ == '__main__':
    unittest.main()
