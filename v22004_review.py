"""Compatibility entry point. Edit src/khmerdub/review.py."""
import sys
from src.khmerdub import review as implementation
sys.modules[__name__] = implementation
