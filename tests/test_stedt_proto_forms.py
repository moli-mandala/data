"""Published proto-forms as STEDT quotes them: 20270101-stedt-proto-forms, which 20270101-jambu-bodo-garo builds on."""
import csv
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/stedt_proto_forms"
SPEC = importlib.util.spec_from_file_location("stedt_proto_forms", PACKAGE / "build.py")
BUILD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD)
STEM = "20270101-stedt-proto-forms"


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_the_installed_files_follow_the_tables():
    for path, text in BUILD.installed().items():
        assert path.read_text(encoding="utf-8") == text, path


def test_every_form_of_burling_is_there_and_has_an_entry_or_a_reason():
    table = BUILD.table("RB-PB")
    assert len(table) == len({row["Record"] for row in table}) == 112
    linked = [row for row in table if row["Entry"]]
    assert len(linked) == len({row["Entry"] for row in linked}) == 87
    for row in table:
        assert row["Language_ID"] == "PBG" and 440 <= int(row["Page"]) <= 445
        assert row["Form"] and "|" not in row["Form"] and not row["Form"].startswith("*")
        assert bool(row["Entry"]) == bool(row["Entry_Gloss"]) and (row["Entry"] or row["Note"])


def test_each_form_cites_burling_and_heads_its_own_entry():
    forms = rows(ROOT / f"data/other/forms/{STEM}.csv")
    entries = {row[0]: row for row in rows(ROOT / f"data/other/params/{STEM}.csv")}
    assert len(forms) == len(entries) == 87
    for form in forms:
        entry = entries[form[1]]
        assert len(form) == 15 and form[0] == entry[1] == "PBG" and form[2] == entry[2] and form[2].startswith("*")
        assert form[7] == entry[4] and re.fullmatch(r"burling1959protobodo\[p\. 44\d\]", form[7])


def test_no_entry_is_made_twice():
    """Jambu makes the entries of the sets that Burling has no form for."""
    burling = {row[0] for row in rows(ROOT / f"data/other/params/{STEM}.csv")}
    jambu = {row[0] for row in rows(ROOT / "data/other/params/20270101-jambu-bodo-garo.csv")}
    assert not burling & jambu and len(burling | jambu) == 192
