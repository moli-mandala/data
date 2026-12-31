"""Keep superseded source tests as provenance without collecting them as live tests.

These four files were archived alongside their pilot importers. Their original
relative-path assumptions are invalid at the archival location. Current full-source
coverage is exercised by the corresponding tests/*_full_stage.py modules.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent

collect_ignore = [
    "data/other/forms/raw_data/bailey_bhalesi_1908/legacy-pilot/test_bailey_bhalesi_1908.py",
    "data/other/forms/raw_data/bailey_padari_1908/legacy-pilot/test_bailey_padari_1908.py",
    "data/other/forms/raw_data/grierson_malvi_rangri_1908/legacy-pilot/test_grierson_malvi_rangri_1908.py",
    "data/other/forms/raw_data/grierson_suketi_1916/legacy-pilot/test_grierson_suketi_1916.py",
]


def pytest_collectstart(collector):
    """Let a raw_data test import the modules beside it by bare name.

    importlib import mode (needed because these packages reuse test basenames) does not put a
    test's own directory on sys.path. This does what the
    default mode did; tests/ is already covered by ``pythonpath`` in pyproject.toml.
    """
    if isinstance(collector, pytest.Module):
        directory = collector.path.parent
        if directory != ROOT / "tests" and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
