"""Lorimer's Burushaski words of Yasin (1962): raw_data/lorimer_yasin_1962/."""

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
PACKAGE = FORMS / "raw_data/lorimer_yasin_1962"

SPEC = importlib.util.spec_from_file_location("lorimer_yasin_1962", PACKAGE / "import_source.py")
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
    tokenizer = Tokenizer(str(ROOT / "conversion/lorimer-yasin.txt"))
    return lambda form: unicodedata.normalize(
        "NFC", tokenizer(unicodedata.normalize("NFC", form), column="IPA").replace(" ", "").replace("#", " "))


def test_importer_reproduces_the_installed_rows(installed):
    words, audit = source.prepare()
    source.finish(source.STEM, PACKAGE, "lorimer-yasin", words, audit, seed=0, inputs={}, install=False)
    assert words == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / "lorimer-yasin-audit.jsonl").open(encoding="utf-8")]
    assert Counter(line["Kind"] for line in source.read_table()) == {
        "word": 3134, "variant": 468, "derived": 62, "compound": 1}
    related = {parent for row in words for parent in (row[11], *row[13].split("|"))} - {""}
    # A relation leads to the main word and not to one of its further forms.
    assert related <= installed.keys() and not any(installed[parent][11] for parent in related)


def test_what_a_row_holds(installed):
    word = {key.partition(":")[2]: row for key, row in installed.items()}
    # The ending of the plural and the base of the present are in the note, the noun class among the tags.
    trap = word["muča"]
    assert trap[2:4] == ["mučˈa", "trap"] and (trap[6], trap[7]) == ("Plural: -mo.", "lorimer1962[p. 167]")
    assert trap[14].split()[:2] == ["noun", "Burushaski-class-X"]
    send = word["-ʌts.h-"]
    assert (send[2], send[6]) == ("-ʌts.h-", "Present base: -ʌts.huč-.")
    # Homonyms are numbered in the key, as in the book.
    assert word["dʌmʌn:2"][3].startswith("true, full")
    # A letter that the scan has cut off is supplied, and the note says so.
    supplied = {line["ID"]: line for line in source.read_table() if "[" in line["Printed"] and line["Kind"] != "variant"}
    assert supplied["ərma·n"]["Printed"] == "[ə]rma·n" and "cut off in the scan" in word["ərma·n"][6]


def test_how_a_word_belongs_to_another(installed):
    word = {key.partition(":")[2]: row for key, row in installed.items()}
    assert (word["ho·ḻ"][11], word["ho·l:1"][3]) == ("lorimer1962:ho·l:1", "armed force, army, troops")
    assert word["gʊiča·ski"][13] == "lorimer1962:guhi·ts"
    assert word["hərɛ č̣hɛn"][13] == "lorimer1962:hərɛ|lorimer1962:č̣hɛn"


@pytest.mark.parametrize("printed, expected", [
    ("mučˈa", "mucá"), ("-ʌts.huč-", "-aʦʰuc-"), ("dʊḻʌs", "duḷas"), ("č̣hʌm", "ʦ̣ʰam"), ("iṣ̌qor", "iṣqor"),
    ("kʌtu·γər", "katūɣar"), ("be·ẓ̌u", "bēẓu"), ("žu·", "źū"), ("wa·u", "vāu"), ("hɛ̃·", "hē̃"), ("ʌŋgre·zi", "aŋgrēzi"),
    ("lʊp lʊp mʌn-", "lup lup man-")])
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
    troops, further = built["lorimer1962:ho·l:1"], built["lorimer1962:ho·ḻ"]
    assert [(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(further["ID"])] == [(troops["ID"], "variant")]
