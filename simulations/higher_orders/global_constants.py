"""Shim so that the original modules of this folder use the constants of src/constants.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from constants import constants  # noqa: E402,F401
