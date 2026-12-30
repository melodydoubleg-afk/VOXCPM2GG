"""Compatibility entry point. Edit src/khmerdub/casting.py."""
import sys
from src.khmerdub import casting as implementation
sys.modules[__name__] = implementation
