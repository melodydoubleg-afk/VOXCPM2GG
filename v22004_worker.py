"""Compatibility entry point. Edit src/khmerdub/worker.py."""
import sys
if __name__ == '__main__':
    import runpy
    runpy.run_module('src.khmerdub.worker', run_name='__main__')
else:
    from src.khmerdub import worker
    sys.modules[__name__] = worker
