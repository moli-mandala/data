import csv
import importlib.util
import sys
import unicodedata
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "data/other/forms/raw_data/legacy_snapshots.py"
SPEC = importlib.util.spec_from_file_location("legacy_snapshots", SCRIPT)
legacy = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = legacy
SPEC.loader.exec_module(legacy)


def test_legacy_snapshots_are_pinned_rich_and_reproducible():
    for spec in legacy.SPECS.values():
        rows = legacy.rich_rows(spec)
        assert rows
        assert all(len(row) == legacy.RICH_COLUMNS for row in rows)
        assert all(row[2] for row in rows)
        assert len({row[10] for row in rows}) == len(rows)
        legacy.process(spec, install=False, check=True)


def test_corrected_turner_numbers_reach_the_list_but_not_the_evidence():
    with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
        entries = {row[0] for row in csv.reader(stream)}
    for unit, corrections in legacy.TURNER_CORRECTIONS.items():
        def links(rows):
            return {(unicodedata.normalize("NFC", row[2]), row[1]) for row in rows}

        raw, installed = links(legacy.snapshot_rows(legacy.SPECS[unit])), links(legacy.rich_rows(legacy.SPECS[unit]))
        for (form, wrong), right in corrections.items():
            assert (form, wrong) in raw and (form, wrong) not in installed
            assert (form, right) in installed and (not right or right in entries)


def test_a_superseded_snapshot_cannot_overwrite_the_newer_import():
    assert set(legacy.SUPERSEDED) == {"20220913-kholosi"}
    for unit, package in legacy.SUPERSEDED.items():
        assert (ROOT / package).is_dir()
        with pytest.raises(ValueError, match="now imported by"):
            legacy.process(legacy.SPECS[unit], install=True, check=False)
