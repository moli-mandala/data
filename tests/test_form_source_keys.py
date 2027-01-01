"""The two tables of positions are made from the registry, not kept in the repository."""

import csv
import os
import subprocess
from pathlib import Path

import form_source_keys
import pytest

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = """Form_ID,Legacy_ID,Source_Key,Fingerprint,Source,Language_ID,Original,Gloss,Status
f_today,0-10,,x,CDIAL,H,āj,today,active
f_name,keed-1,keed2018:1,x,uchida-rajapurohit2018,Kannada,hesaru,name,active
f_gone,0-11,old:1,x,CDIAL,H,kal,yesterday,retired
"""


def checkout(folder):
    for name in ("cldf", "data"):
        (folder / name).mkdir()
    (folder / form_source_keys.REGISTRY).write_text(REGISTRY, encoding="utf-8")
    (folder / form_source_keys.OLD_ADDRESSES).write_text("Legacy_ID,Form_ID\n0-10,f_name\n0-12,f_today\n", encoding="utf-8")
    return folder


def test_the_tables_hold_each_row_of_the_latest_build_and_the_old_addresses(tmp_path):
    form_source_keys.write(checkout(tmp_path))
    assert (tmp_path / form_source_keys.SOURCE_KEYS).read_text() == "Legacy_ID,Source_Key\nkeed-1,keed2018:1\n"
    # Row 10 was once the address of another word; within a build the row itself counts.
    assert (tmp_path / form_source_keys.ALIASES).read_text() == (
        "Legacy_ID,Form_ID\n0-10,f_today\n0-12,f_today\nkeed-1,f_name\n")


def test_the_tables_are_written_again_only_when_the_registry_is_newer(tmp_path):
    registry = checkout(tmp_path) / form_source_keys.REGISTRY
    for path in (registry, tmp_path / form_source_keys.OLD_ADDRESSES):
        os.utime(path, (1_000_000_000, 1_000_000_000))
    assert form_source_keys.write_if_outdated(tmp_path)
    assert not form_source_keys.write_if_outdated(tmp_path)
    later = (tmp_path / form_source_keys.ALIASES).stat().st_mtime + 1
    os.utime(registry, (later, later))
    assert form_source_keys.write_if_outdated(tmp_path)


def test_a_checkout_without_the_large_files_gets_no_tables(tmp_path):
    (checkout(tmp_path) / form_source_keys.REGISTRY).write_text("version https://git-lfs.github.com/spec/v1\n")
    assert not form_source_keys.write_if_outdated(tmp_path)
    assert not (tmp_path / form_source_keys.ALIASES).exists()


def test_every_file_outside_git_lfs_is_far_below_the_limit_of_github():
    """GitHub refuses a push with a file above 100 MB, which a rebuild would meet only at its very end."""
    def git(*command, **options):
        return subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True, **options).stdout

    names = git("ls-files", "-z")
    attributes = git("check-attr", "-z", "--stdin", "filter", input=names).split(b"\0")
    plain = [os.fsdecode(name) for name, value in zip(attributes[::3], attributes[2::3]) if value != b"lfs"]
    sizes = {name: (ROOT / name).stat().st_size for name in plain if (ROOT / name).is_file()}
    assert {name: size for name, size in sizes.items() if size > 90_000_000} == {}


def test_addresses_of_july_2026_lead_to_the_words_that_had_them():
    """Until January 2027 more than half of them led to another word, which had that position in a later build."""
    words = {"0-32032": ("Pk", "kumāra"), "0-136041": ("L", "vikkaṇ"), "0-138319": ("M", "visavṇẽ"),
             "12-163": ("Phal", "c̣hupíi"), "d3881-3": ("Telugu", "baṟṟe")}
    with (ROOT / form_source_keys.OLD_ADDRESSES).open(encoding="utf-8", newline="") as stream:
        ids = {new: old for old, new in csv.reader(stream) if old in words}
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as stream:
        if stream.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        stream.seek(0)
        found = {ids[row["ID"]]: (row["Language_ID"], row["Original"]) for row in csv.DictReader(stream) if row["ID"] in ids}
    assert found == words
