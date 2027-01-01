"""Henry Parker's words of the Vedda and of Sinhalese hunters (1909): raw_data/parker_ceylon_1909/."""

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
PACKAGE = FORMS / "raw_data/parker_ceylon_1909"

SPEC = importlib.util.spec_from_file_location("parker_ceylon", PACKAGE / "import_source.py")
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)
TOKENIZER = Tokenizer(str(ROOT / "conversion/parker-ceylon.txt"))


def spelled(form):
    """A form as the site shows it."""
    return unicodedata.normalize(
        "NFC", TOKENIZER(unicodedata.normalize("NFC", form), column="IPA").replace(" ", "").replace("#", " "))


@pytest.fixture(scope="module")
def installed():
    with (FORMS / f"{source.STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10].partition(":")[2]: row for row in csv.reader(stream)}


def test_importer_reproduces_the_installed_rows(installed):
    rows, audit = source.prepare()
    source.finish(source.STEM, PACKAGE, "parker-ceylon", rows, audit, seed=1909, inputs={}, install=False)
    assert rows == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / "parker-ceylon-audit.jsonl").open(encoding="utf-8")]
    assert Counter(row[0] for row in rows) == {"Vedda": 236, "Si": 159}


def test_what_a_row_holds(installed):
    bear = installed["kaele-basa:uyangowwā"]
    assert bear[2:4] == ["uyangowwā", "bear"] and bear[7] == "parker1909ceylon[p. 125]"
    assert installed["kaele-basa:pottā"][6] == "Feminine pottī."
    # N stands for Nevill, and a word found under two headwords cites both pages.
    assert installed["vedda:hæccā"][3] == "bear" and installed["vedda:hæccā"][6] == "From Nevill."
    assert installed["kaele-basa:uyana"][3] == "forest; jungle"
    assert installed["kaele-basa:uyana"][7] == "parker1909ceylon[pp. 128, 129]"
    # Two spellings of one word.
    assert installed["vedda:hipā"][11] == "parker1909ceylon:vedda:sipā"


def test_the_hunters_language_is_a_dialect_of_sinhala(installed):
    tags = {(row[0], row[14]) for row in installed.values()}
    assert tags == {("Vedda", ""), ("Si", "dialect:Si:parker1909-kaelebasa:Kaele-basa")}
    with (ROOT / "cldf/dialects.csv").open(encoding="utf-8", newline="") as stream:
        place, = [row for row in csv.DictReader(stream) if row["ID"] == "parker1909-kaelebasa"]
    assert place["Language_ID"] == "Si" and "approximate" in place["Location"]


@pytest.mark.parametrize("printed, expected", [
    ("uyangowwā", "uyangovvā"), ("kandan̥-paninnā", "kandaŋ-paninnā"), ("gal-boṭā", "gal-boṭā"),
    ("miyala inda", "miyala inda"), ("hæccā", "hæccā")])
def test_spelling(printed, expected):
    assert spelled(printed) == unicodedata.normalize("NFC", expected)


def test_every_letter_is_known(installed):
    assert [row[2] for row in installed.values() if "�" in spelled(row[2])] == []


def test_compiled_words(installed):
    keys = {row[10]: name for name, row in installed.items()}
    if compiled.awaits_rebuild(source.STEM, keys):
        return
    built = {keys[key]: row for key, row in compiled.by_entry_key(keys).items()}
    assert built.keys() == installed.keys()
    assert Counter(row["Language_ID"] for row in built.values()) == {"Vedda": 236, "Si": 159}
    ids = compiled.form_ids()

    def origin(name):
        return [(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(built[name]["ID"])]

    # ‘bear’ is the Sinhala word for a gardener, and ‘snout’ the Sinhala one with cc for ss.
    assert origin("kaele-basa:uyangowwā") == [(ids["carter1924:p127:e21"], "variant")]
    assert origin("vedda:hocca") == [("f_zreimx6bwnvbc", "borrowed")]  # Turner's hossa, CDIAL 4569
    assert origin("vedda:hipā") == [(built["vedda:sipā"]["ID"], "variant")]
