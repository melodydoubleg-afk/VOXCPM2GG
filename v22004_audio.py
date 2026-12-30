"""Compatibility entry point. Edit src/khmerdub/audio.py."""
import sys
from src.khmerdub import audio as implementation
sys.modules[__name__] = implementation
