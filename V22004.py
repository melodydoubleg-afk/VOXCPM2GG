"""Compatibility entry point. Edit src/khmerdub/pipeline.py."""
import sys
from src.khmerdub import pipeline as implementation
if __name__ == '__main__':
    implementation.main()
else:
    sys.modules[__name__] = implementation
