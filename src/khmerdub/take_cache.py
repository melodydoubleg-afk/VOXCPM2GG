"""Reuse local takes only for identical synthesis inputs in a reviewed preview."""
from collections import defaultdict
from pathlib import Path
import shutil

import soundfile as sf
from turbo222_r2 import load


def identity(job):
    # The filename suffix in turbo222_audio.request includes the reference bytes.
    suffix = Path(job['path']).name.split('_', 1)[-1]
    return job['text'], job['ref'], job['take'], job['solo'], suffix


def restore(jobs, previous):
    available = defaultdict(list)
    for tag in ('initial', 'retry', 'rescue'):
        manifest = previous / (tag + '.json')
        if not manifest.is_file() or not manifest.with_suffix('.ready').exists():
            continue
        for old in load(manifest):
            path = Path(old['path'])
            if path.resolve().parent == previous.resolve() and path.suffix == '.wav':
                available[identity(old)].append(path)
    missing = []
    for job in jobs:
        candidates = available[identity(job)]
        while candidates:
            src = candidates.pop()
            try:
                audio = sf.info(src)
                if audio.frames < 2400 or audio.samplerate != 48000 or audio.channels != 1:
                    continue
                shutil.copyfile(src, job['path'])
                break
            except (RuntimeError, OSError):
                continue
        else:
            missing.append(job)
    return missing
