"""One entry point for the installed VOXCPM2 pipelines."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT = (ROOT / 'VERSION').read_text(encoding='utf-8-sig').strip()
PIPELINES = {
    'v22.2-original': ('run_original_movie.py',),
    'v22.2-original-plus-r2': ('run_original_movie.py', '--plus-r2'),
    'v22.2-turbo-r2': ('run_turbo_r2.py',),
    'v22.3': ('V22003.py',),
    'v22.4': ('V22004.py',),
}

def command(argv):
    parser = argparse.ArgumentParser(
        description='VOXCPM2 movie dubbing. Additional options go to the chosen pipeline.',
        epilog='Example: python main.py --movie film.mp4 --duration 300')
    parser.add_argument('--pipeline', choices=PIPELINES, default=DEFAULT,
                        help='Choose a pipeline (default %(default)s)')
    parser.add_argument('--version', action='store_true', help='Print selected version')
    parser.add_argument('--list', action='store_true', help='Show all available versions')
    parser.add_argument('--pipeline-help', action='store_true', help='Show movie and pipeline options')
    opts, args = parser.parse_known_args(argv)
    if opts.list:
        for tag in PIPELINES:
            print(tag + (' (default)' if tag == DEFAULT else ''))
        return None
    if opts.version:
        print('VOXCPM2', opts.pipeline)
        return None
    if opts.pipeline not in PIPELINES:
        parser.error('Unknown default in VERSION: '+opts.pipeline)
    if opts.pipeline_help:
        args = ['--help']
    elif not args:
        parser.print_help()
        return None
    script, *flags = PIPELINES[opts.pipeline]
    return [sys.executable, '-B', '-X', 'utf8', str(ROOT / script), *flags, *args]

if __name__ == '__main__':
    cmd = command(sys.argv[1:])
    if cmd:
        raise SystemExit(subprocess.call(cmd))
