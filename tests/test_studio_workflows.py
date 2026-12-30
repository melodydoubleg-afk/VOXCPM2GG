"""Regression checks without GPU models or changes to real projects."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def backend_functions():
    from fastapi import HTTPException
    from fastapi.responses import JSONResponse
    tree = ast.parse((ROOT / "cue_voice_studio.py").read_text(encoding="utf-8"))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {"_save_payload", "api_render", "_find_dub_video"}:
            node.decorator_list = []
            selected.append(node)
    env = dict(os=os, json=json, uuid4=uuid4, Dict=dict, Any=object, JSONResponse=JSONResponse,
               HTTPException=HTTPException, cli=types.SimpleNamespace(SAVED_VOICES={"VOICE": {"gender": "FEMALE"}}))
    env["load_confirmations_lockfile"] = lambda wd: json.loads((Path(wd) / "cast_confirmations.json").read_text()) if (Path(wd) / "cast_confirmations.json").exists() else {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "studio_functions", "exec"), env)
    return env


class StudioWorkflows(unittest.TestCase):
    def test_save_is_validated_and_preserves_existing_overrides(self):
        env = backend_functions()
        with tempfile.TemporaryDirectory() as wd:
            lock = Path(wd) / "cast_confirmations.json"
            lock.write_text(json.dumps({"turn_overrides": {"old": {"voice_id": "VOICE"}}}))
            payload = {"work_dir": wd, "cue_updates": [{"id": 7, "turn_id": "turn7", "voice_id": "VOICE", "khmer_spoken": "សួស្តី"}]}
            response = env["_save_payload"](payload)
            self.assertTrue(json.loads(response.body)["ok"])
            data = json.loads(lock.read_text(encoding="utf-8"))
            self.assertIn("old", data["turn_overrides"])
            self.assertEqual(data["turn_overrides"]["turn7"]["khmer_spoken"], "សួស្តី")
            before = lock.read_bytes()
            payload["cue_updates"][0]["khmer_spoken"] = " "
            with self.assertRaises(env["HTTPException"]):
                env["_save_payload"](payload)
            self.assertEqual(lock.read_bytes(), before)

    def test_render_snapshots_effective_edits_and_uses_worker_contract(self):
        import glob
        import time
        env = backend_functions()
        captured = {}
        class FakeThread:
            def __init__(self, target, **kwargs): captured["runner"] = target
            def start(self): pass
        env.update(glob=glob, time=time, sys=sys, ROOT_DIR=str(ROOT), _RENDER_LOCK=threading.Lock(),
                   _TTS_LOCK=threading.Lock(), _TTS_CACHE={"vox": None, "prompts": {}},
                   _RENDER_STATE={"running": False}, threading=types.SimpleNamespace(Thread=FakeThread))
        with tempfile.TemporaryDirectory() as wd:
            (Path(wd) / "demucs_fast_180s").mkdir()
            (Path(wd) / "demucs_fast_180s" / "bgm.wav").write_bytes(b"test")
            (Path(wd) / "spoken_turns_test.json").write_text('{"blur_boxes": []}')
            video = str(Path(wd) / "clip_studio_180s.mp4")
            Path(video).write_bytes(b"test")
            env["_find_input_video_for_work_dir"] = lambda _: video
            env["_load_cues_from_project"] = lambda *args: [{"id": 7, "chinese": "source", "duration": 2}]
            env["api_cues"] = lambda *args: env["JSONResponse"]({"cues": [{"id": 7, "voice_id": "VOICE", "khmer_spoken": "saved edit", "character_id": "A", "character_name": "Actor"}]})
            env["api_render"]({"work_dir": wd, "report_path": str(Path(wd) / "report.json")})
            job = json.loads(next(Path(wd).glob("studio_renders/*/job.json")).read_text())
            self.assertEqual(job["cues"][0]["khmer_spoken"], "saved edit")
            self.assertEqual(job["cues"][0]["chinese"], "source")
            self.assertIn("studio_render_worker.py", env["_RENDER_STATE"]["cmd"])
            self.assertNotIn("--work-dir", env["_RENDER_STATE"]["cmd"])
            self.assertEqual(job["work_dir"], wd)
            with self.assertRaises(env["HTTPException"]):
                env["api_render"]({"work_dir": wd})

    def test_worker_final_stages_and_latest_output(self):
        spec = importlib.util.spec_from_file_location("worker", ROOT / "studio_render_worker.py")
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        with tempfile.TemporaryDirectory() as wd:
            work = Path(wd)
            run = work / "run"
            run.mkdir()
            out = str(work / "output.mp4")
            job = dict(work_dir=wd, video="input.mp4", bgm="bgm.wav", output=out, blur_boxes=[],
                       cues=[dict(id=1, voice_id="VOICE", khmer_spoken="user text")])
            path = run / "job.json"
            path.write_text(json.dumps(job))
            calls = []
            def stage4(cues, bgm, run_dir, duration, **kwargs):
                self.assertEqual(cues[0]["actor_role"], "VOICE")
                self.assertEqual(cues[0]["khmer_spoken"], "user text")
                self.assertEqual(run_dir, str(run))
                calls.append(4)
                return "master.wav", {}
            def stage5(*args, **kwargs):
                calls.append(5)
                Path(args[4]).write_bytes(b"rendered")
            k = types.SimpleNamespace(SAVED_VOICES={"VOICE": {"file": "voice.wav"}},
                verify_or_restore_pipeline_lock=lambda **kwargs: True,
                stage4_voxcpm2_rewrite_and_safe_master=stage4, stage5_render_compact_blur_video=stage5)
            v20 = types.SimpleNamespace(k=k, _apply_v20_overrides=lambda *args: None)
            probe = types.SimpleNamespace(stdout=json.dumps({"format": {"duration": 3}, "streams": [{"width": 1280, "height": 720}]}))
            with patch.dict(sys.modules, {"khmer_dub_pro_v20": v20}), patch.object(subprocess, "run", return_value=probe):
                worker.run_job(str(path))
            self.assertEqual(calls, [4, 5])
            self.assertEqual(json.loads((work / "studio_latest.json").read_text())["video"], out)
            self.assertTrue((work / "output_report.json").exists())


if __name__ == "__main__":
    unittest.main()
