"""Sunny's Burushaski dictionary of Yasin (2023, the letter B): raw_data/sunny_yasin_2023/."""

import csv
import importlib.util
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

import compiled

ROOT = Path(__file__).parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/sunny_yasin_2023"

SPEC = importlib.util.spec_from_file_location("sunny_yasin_2023", PACKAGE / "import_source.py")
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)


@pytest.fixture(scope="module")
def installed():
    with (FORMS / f"{source.STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


@pytest.fixture(scope="module")
def shown():
    """A form as the site shows it."""
    tokenizer = Tokenizer(str(ROOT / "conversion/sunny-yasin.txt"))
    return lambda form: unicodedata.normalize(
        "NFC", tokenizer(unicodedata.normalize("NFC", form), column="IPA").replace(" ", "").replace("#", " "))


def test_importer_reproduces_the_installed_rows(installed):
    words, audit = source.prepare()
    source.finish(source.STEM, PACKAGE, "sunny-yasin", words, audit, seed=0, inputs={}, install=False)
    assert words == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / "sunny-yasin-audit.jsonl").open(encoding="utf-8")]
    assert Counter(line["status"] for line in audit) == {"ingested": 683, "excluded": 13, "repeat": 1}
    assert {row[11] for row in words} - {""} <= installed.keys()


def test_what_is_left_out():
    left = Counter(line["Note"] for line in source.read_table() if line["Kind"] == "excluded")
    assert left == {"a sentence": 9, "name of a place": 2, "name of a person": 1, "only a cross reference to pláq": 1}


def test_how_a_word_belongs_to_another(installed):
    form = {key.partition(":")[2]: row for key, row in installed.items()}
    assert form["36.7"][2:4] == ["bun", "boulder, very large stone"]
    assert form["36.9"][2] == "bunjo" and form["36.9"][11] == "sunny-yasin-2023:36.7"  # its plural
    assert form["23.4"][2:4] == ["bepahar", "male yak"] and form["23.4"][13] == "sunny-yasin-2023:23.3"
    parts = form["19.13"][13].split("|")
    assert form["19.13"][2] == "bebarʰkat" and [installed[part][2] for part in parts] == ["be", "barʰkat"]
    # Two headwords that are spelled alike are two words.
    assert [form[page][3].partition(",")[0] for page in ("7.18", "8.1")] == [
        "cookware made of the stone balloṣ dán", "Balti"]


@pytest.mark.parametrize("printed, expected", [
    ("ballooṣ", "baḷōṣ"), ("barʰkat", "barʰkat"), ("biṣc̣á", "biṣʦ̣á"), ("bumbáll ten", "bumbáḷ ten"),
    ("baćha", "bacʰa"), ("beex", "bēx"), ("boó", "bō̌"), ("báa", "bā̂")])
def test_spelling(shown, printed, expected):
    assert shown(printed) == expected


def test_every_letter_is_known(shown, installed):
    assert [row[2] for row in installed.values() if "�" in shown(row[2])] == []


def test_compiled_words(installed):
    if compiled.awaits_rebuild(source.STEM, installed):
        return
    built = compiled.by_entry_key(installed)
    assert built.keys() == installed.keys()
    assert {row["Language_ID"] for row in built.values()} == {"Bur"}
    bun, plural = built["sunny-yasin-2023:36.7"], built["sunny-yasin-2023:36.9"]
    assert [(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(plural["ID"])] == [(bun["ID"], "variant")]
