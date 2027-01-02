"""Zarubin's Burushaski words of Yasin (1927): raw_data/zarubin_yasin_1927/."""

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
PACKAGE = FORMS / "raw_data/zarubin_yasin_1927"

SPEC = importlib.util.spec_from_file_location("zarubin_yasin_1927", PACKAGE / "import_source.py")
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
    tokenizer = Tokenizer(str(ROOT / "conversion/zarubin-yasin.txt"))
    return lambda form: unicodedata.normalize(
        "NFC", tokenizer(unicodedata.normalize("NFC", form), column="IPA").replace(" ", "").replace("#", " "))


def test_importer_reproduces_the_installed_rows(installed):
    words, audit = source.prepare()
    source.finish(source.STEM, PACKAGE, "zarubin-yasin", words, audit, seed=0, inputs={}, install=False)
    assert words == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / "zarubin-yasin-audit.jsonl").open(encoding="utf-8")]
    assert Counter(line["Kind"] for line in source.read_table()) == {
        "word": 588, "variant": 30, "compound": 21, "derived": 6}
    related = {parent for row in words for parent in (row[11], *row[13].split("|"))} - {""}
    # A relation leads to the main word and not to one of its further forms.
    assert related <= installed.keys() and not any(installed[parent][11] for parent in related)


def test_what_a_row_holds(installed):
    word = {key.partition(":")[2]: row for key, row in installed.items()}
    fox, kill = word["hāł"], word["äsqaya"]
    assert fox[2:4] == ["hāł", "fox"] and (fox[6], fox[7]) == ("Plural: hālǰú.", "zarubin1927[p. 335]")
    assert (kill[3], kill[6]) == ("to kill", "Past: ä́sqana. The form for ‘him’.")
    assert word["buš"][9] == "Zarubin compares Persian pušak, Shughni and Rushani puš, piš, paš."


def test_how_a_word_belongs_to_another(installed):
    word = {key.partition(":")[2]: row for key, row in installed.items()}
    assert (word["gyert"][11], word["gert"][3]) == ("zarubin1927:gert", "dust")
    assert word["arz äča"][13] == "zarubin1927:arz"
    bear = next(row for key, row in word.items() if row[3] == "she-bear")
    assert len(bear[13].split("|")) == 2


@pytest.mark.parametrize("printed, expected", [
    ("ä́ča", "ǽca"), ("cäł", "ʦæḷ"), ("č̣ángu", "ʦ̣áŋgu"), ("íñgiɣa", "íŋgiɣa"), ("žiǹgé", "źiŋʸgé"), ("teǹǰó", "tenʸjó"),
    ("gunj", "gunʣ"), ("ž́a", "źa"), ("buš́", "buś"), ("g̀ert", "gʸert"), ("wẹ́-ałtan", "vé-aḷtan"), ("gᵊrínǰ", "gᵊrínj"),
    ("túməna", "túməna"), ("akúin gunj", "akúin gunʣ")])
def test_spelling(shown, printed, expected):
    assert shown(printed) == unicodedata.normalize("NFC", expected)


def test_every_letter_is_known(shown, installed):
    assert [row[2] for row in installed.values() if "�" in shown(row[2])] == []


def test_compiled_words(installed):
    if compiled.awaits_rebuild(source.STEM, installed):
        return
    built = compiled.by_entry_key(installed)
    assert built.keys() == installed.keys()
    assert {row["Language_ID"] for row in built.values()} == {"Bur"}
    dust, further = built["zarubin1927:gert"], built["zarubin1927:gyert"]
    assert [(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(further["ID"])] == [(dust["ID"], "variant")]
