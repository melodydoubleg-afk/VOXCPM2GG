"""Compatibility entry point. Edit src/khmerdub/api.py."""
import sys
from src.khmerdub import api as implementation
sys.modules[__name__] = implementation
