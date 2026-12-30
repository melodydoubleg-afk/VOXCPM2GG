"""Render an immutable Studio job using the existing final pipeline stages."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def run_job(job_path):
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    import khmer_dub_pro_v20 as v20
    k = v20.k
    v20._apply_v20_overrides(0.84, 0.22, 0.14, 4, 180.0, 1024, 8, False, False)
    k.verify_or_restore_pipeline_lock(restore=False, quiet=True)
    cues = job["cues"]
    for cue in cues:
        meta = k.SAVED_VOICES[cue["voice_id"]]
        cue.update(actor_role=cue["voice_id"], voice_file=meta["file"],
                   voice_ref_hash=meta.get("audio_sha256", ""), khmer_sub=cue["khmer_spoken"])
    probe = json.loads(subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height:format=duration", "-of", "json", job["video"]
    ], capture_output=True, text=True, check=True).stdout)
    # Use an isolated render directory so old encoded chunks cannot mask edits.
    run_dir = str(Path(job_path).parent)
    # The job already contains saved edits. Never rewrite the user's dialogue.
    k.rewrite_overflow_lines_gemini = lambda *args, **kwargs: []
    print("[Studio] Generating speech and mixing audio", flush=True)
    master, qa = k.stage4_voxcpm2_rewrite_and_safe_master(
        cues, job["bgm"], run_dir, float(probe["format"]["duration"]), speech_style="day2day")
    print("[Studio] Encoding video", flush=True)
    stream = probe["streams"][0]
    k.stage5_render_compact_blur_video(job["video"], master, cues, job["blur_boxes"],
        job["output"], run_dir, vid_w=int(stream["width"]), vid_h=int(stream["height"]))
    if not Path(job["output"]).is_file() or not Path(job["output"]).stat().st_size:
        raise RuntimeError("Renderer did not produce a video")
    report = job["output"][:-4] + "_report.json"
    Path(report).write_text(json.dumps({"cues": cues, "qa_stats": qa}, ensure_ascii=False, indent=2), encoding="utf-8")
    latest = Path(job["work_dir"]) / "studio_latest.json"
    temp = latest.with_suffix(".tmp")
    temp.write_text(json.dumps({"video": job["output"], "report": report}), encoding="utf-8")
    os.replace(temp, latest)
    print("[Studio] Complete: " + job["output"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    run_job(parser.parse_args().job)
