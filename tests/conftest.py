"""Shared test configuration: make `source/` importable exactly as the run launcher does (it is put first on sys.path)."""
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'source'
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
