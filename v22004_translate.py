"""Compatibility entry point. Edit src/khmerdub/translation.py."""
import sys
from src.khmerdub import translation as implementation
sys.modules[__name__] = implementation
