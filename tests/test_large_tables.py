"""The two largest tables are packed in the repository (large_tables.py)."""

import gzip
import os
import subprocess
from pathlib import Path

import pytest

import large_tables

ROOT = Path(__file__).resolve().parents[1]
TABLE = large_tables.TABLES[0]
TEXT = "ID,Form\nf_1,gʰōṭa\n" * 1000


@pytest.fixture
def checkout(tmp_path):
    for name in large_tables.TABLES:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(TEXT, encoding="utf-8")
    return tmp_path


def make_older(path):
    earlier = path.stat().st_mtime - 60
    os.utime(path, (earlier, earlier))


def test_a_table_comes_out_as_it_went_in(checkout):
    assert large_tables.pack(checkout) == list(large_tables.TABLES)
    for name in large_tables.TABLES:
        (checkout / name).unlink()
    assert large_tables.unpack(checkout) == list(large_tables.TABLES)
    assert {(checkout / name).read_text(encoding="utf-8") for name in large_tables.TABLES} == {TEXT}
    assert not list(checkout.rglob("*.unfinished"))


def test_a_table_that_has_not_changed_is_not_packed_again(checkout):
    """Git LFS would keep both files, although they hold the same: here one made by another program."""
    store = large_tables.packed(checkout / TABLE)
    store.write_bytes(gzip.compress(TEXT.encode(), compresslevel=1, mtime=1))
    before = store.read_bytes()
    assert TABLE not in large_tables.pack(checkout)
    assert store.read_bytes() == before
    for text in (TEXT + "f_2,ghar\n", TEXT[:-1]):
        (checkout / TABLE).write_text(text, encoding="utf-8")
        assert large_tables.pack(checkout) == [TABLE]
        assert gzip.decompress(store.read_bytes()).decode() == text


def test_the_same_table_always_gives_the_same_file(checkout):
    large_tables.pack(checkout)
    assert len({large_tables.packed(checkout / name).read_bytes() for name in large_tables.TABLES}) == 1


def test_only_missing_and_outdated_tables_are_unpacked(checkout):
    large_tables.pack(checkout)
    assert large_tables.unpack(checkout) == []
    (checkout / TABLE).write_text("the tables of a build that is not packed yet", encoding="utf-8")
    assert large_tables.unpack(checkout) == []
    make_older(checkout / TABLE)
    assert large_tables.unpack(checkout) == [TABLE]
    assert (checkout / TABLE).read_text(encoding="utf-8") == TEXT


def test_a_checkout_without_the_large_files_is_left_alone(checkout):
    table = checkout / TABLE
    large_tables.packed(table).write_text("version https://git-lfs.github.com/spec/v1\n")
    make_older(table)
    assert large_tables.unpack(checkout) == []
    table.unlink()
    assert large_tables.unpack(checkout) == []
    assert not table.exists()


def test_git_stores_the_packed_tables_in_lfs_and_ignores_the_plain_ones():
    def git(*command):
        return subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True, text=True).stdout

    stored = [f"{name}.gz" for name in large_tables.TABLES]
    assert git("check-attr", "filter", *stored).splitlines() == [f"{name}: filter: lfs" for name in stored]
    assert git("check-ignore", "--no-index", *large_tables.TABLES).split() == list(large_tables.TABLES)
