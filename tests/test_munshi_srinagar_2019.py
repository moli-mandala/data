"""Munshi's Burushaski words of Srinagar (2019, 2006): raw_data/munshi_srinagar_2019/."""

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
PACKAGE = FORMS / "raw_data/munshi_srinagar_2019"

SPEC = importlib.util.spec_from_file_location("munshi_srinagar_2019", PACKAGE / "import_source.py")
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
    tokenizer = Tokenizer(str(ROOT / "conversion/munshi-srinagar.txt"))
    return lambda form: unicodedata.normalize(
        "NFC", tokenizer(unicodedata.normalize("NFC", form), column="IPA").replace(" ", "").replace("#", " "))


def test_importer_reproduces_the_installed_rows(installed):
    words, audit = source.prepare()
    source.finish(source.STEM, PACKAGE, "munshi-srinagar", words, audit, seed=0, inputs={}, install=False)
    assert words == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / "munshi-srinagar-audit.jsonl").open(encoding="utf-8")]
    assert Counter(row[7].partition("[")[0] for row in words) == {"munshi2019burushaski": 794, "munshi2006burushaski": 75}
    related = {parent for row in words for parent in (row[11], *row[13].split("|"))} - {""}
    assert related <= installed.keys()


def test_what_a_row_holds(installed):
    word = {key.partition(":")[2]: row for key, row in installed.items()}
    assert word["chil"][2:4] == ["chil", "water"]
    # Two words that are spelled alike; the second page of a citation.
    assert [word[name][3] for name in ("aam:1", "aam:2")] == ["mango", "common, usual"]
    assert word["aam:1"][7] == "munshi2019burushaski[pp. 37, 43]" and word["aam:1"][6] == "Plural: aamišu."
    # The dissertation prints bat̪; the row has the spelling of the book.
    assert (word["haalat"][2], word["haalat"][7]) == ("haalat", "munshi2006burushaski[p. 269]")
    assert [line["Printed"] for line in source.read_table() if line["ID"] == "haalat"] == ["ha:lat̪"]


def test_how_a_word_belongs_to_another(installed):
    word = {key.partition(":")[2]: row for key, row in installed.items()}
    assert word["haari"][11] == "munshi-srinagar-2019:hari"
    assert word["ṭuṭaŋkuṣ"][13] == "munshi-srinagar-2019:ṭuṭaŋ"
    assert [installed[part][2] for part in word["tam delas"][13].split("|")] == ["tam", "-del-"]


@pytest.mark.parametrize("printed, expected", [
    ("c̣hiṣ", "ʦ̣ʰiṣ"), ("yuuɹ̣as", "yūỵas"), ("čaɣa", "caɣa"), ("ǰavaan", "javān"), ("mašhuur", "maśhūr"),
    ("-aarki", "-ārki"), ("d-ɣun-", "d-ɣun-"), ("hãã", "hā̃"), ("adɨ-k'ah", "adɨ-kʸah"), ("qaw", "qav"),
    ("tam delas", "tam delas")])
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
    short, sparrow = built["munshi-srinagar-2019:hari"], built["munshi-srinagar-2019:haari"]
    assert [(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(sparrow["ID"])] == [(short["ID"], "variant")]
