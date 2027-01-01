"""GitHub runs the suite in parts side by side (conftest.py, .github/workflows/python-app.yml).

No test file may get lost between the parts.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import conftest
import pytest

ROOT = Path(__file__).resolve().parents[1]


def runs(path, part):
    """Whether `pytest --part <part>` collects this file."""
    config = SimpleNamespace(getoption=lambda name: conftest.one_part(part))
    return not conftest.pytest_ignore_collect(path, config)


def test_every_file_runs_in_exactly_one_part():
    files = [*ROOT.glob("tests/test_*.py"), *ROOT.glob("data/other/forms/raw_data/*/test_*.py")]
    for parts in (1, 2, 4, 7):
        for path in files:
            assert sum(runs(path, f"{part}/{parts}") for part in range(1, parts + 1)) == 1, path


def test_the_checks_on_github_run_all_parts():
    workflow = (ROOT / ".github/workflows/python-app.yml").read_text(encoding="utf-8")
    parts = [int(number) for number in re.search(r"^ +part: \[(.*)\]$", workflow, re.M)[1].split(",")]
    total = int(re.search(r"--part \$\{\{ matrix\.part \}\}/(\d+) ", workflow)[1])
    assert parts == list(range(1, total + 1))


@pytest.mark.parametrize("text", ["0/4", "5/4", "1/0", "2", "a/b"])
def test_a_part_that_does_not_exist_is_refused(text):
    with pytest.raises(pytest.UsageError, match="the second of four parts"):
        conftest.one_part(text)
