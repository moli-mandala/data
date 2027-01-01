"""``match.py`` of Turner's Nepali dictionary. It finds the CDIAL entry of a word of any language, so both packages use one file."""

import importlib.util
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(__name__, Path(__file__).resolve().parents[1] / "turner_nepali_1931" / "match.py")
sys.modules[__name__] = _SHARED = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SHARED)
