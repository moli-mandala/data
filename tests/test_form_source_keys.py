"""The table of entry keys, which is made from the registry of permanent IDs when a test needs it."""

import csv
import os

import form_source_keys


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def test_the_table_is_written_when_it_is_missing_or_older_than_the_registry(tmp_path):
    registry, table = tmp_path / "form-identities.csv", tmp_path / "form-source-keys.csv"
    registry.write_text(
        "Form_ID,Legacy_ID,Source_Key,Status\n"
        "f_a,20260914-sheth-0,sheth1923:p1:e1,active\n"
        "f_b,0-12,,active\n"  # Turner's words have no entry key
        "f_c,20260914-sheth-9,sheth1923:p9:e9,retired\n", encoding="utf-8")
    assert form_source_keys.refresh(registry, table)
    assert read(table) == [["Legacy_ID", "Source_Key"], ["20260914-sheth-0", "sheth1923:p1:e1"]]
    assert not form_source_keys.refresh(registry, table)

    os.utime(registry, (table.stat().st_atime, table.stat().st_mtime + 1))
    assert form_source_keys.refresh(registry, table)
    assert sorted(path.name for path in tmp_path.iterdir()) == [registry.name, table.name]


def test_nothing_is_written_before_git_lfs_has_fetched_the_registry(tmp_path):
    registry = tmp_path / "form-identities.csv"
    registry.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n", encoding="utf-8")
    assert not form_source_keys.refresh(registry, tmp_path / "form-source-keys.csv")
    assert [path.name for path in tmp_path.iterdir()] == [registry.name]
