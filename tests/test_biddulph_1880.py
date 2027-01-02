"""John Biddulph's Burushaski words of Nager (1880): raw_data/biddulph_nager_1880/."""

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
PACKAGE = FORMS / "raw_data/biddulph_nager_1880"

SPEC = importlib.util.spec_from_file_location("biddulph_nager", PACKAGE / "import_source.py")
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)
TOKENIZER = Tokenizer(str(ROOT / "conversion/biddulph-nager.txt"))


def nfc(text):
    return unicodedata.normalize("NFC", text)


def spelled(form):
    """A form as the site shows it."""
    return nfc(TOKENIZER(nfc(form), column="IPA").replace(" ", "").replace("#", " "))


@pytest.fixture(scope="module")
def installed():
    with (FORMS / f"{source.STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10].removeprefix(f"{source.KEY}:"): row for row in csv.reader(stream)}


def test_importer_reproduces_the_installed_rows(installed):
    rows, audit = source.prepare()
    source.finish(source.STEM, PACKAGE, "biddulph-nager", rows, audit, seed=1880, inputs={}, install=False)
    assert rows == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / "biddulph-nager-audit.jsonl").open(encoding="utf-8")]
    assert len(rows) == 748


def test_what_a_row_holds(installed):
    # A word that stands under three English headwords, and the two words that are written ‘booer’.
    good = installed["tultus"]
    assert (good[3], good[7]) == ("good, beautiful; very well", "biddulph1880[pp. xxvi, xxx, xxxvii]")
    assert [installed[f"booer:{number}"][3] for number in (1, 2)] == ["cattle", "melon"]
    # A noun with its gender and plural, and the forms with the other prefixes from the grammar.
    elbow = installed["isùsùn"]
    assert elbow[14] == "noun m dialect:Bur:biddulph1880-nager:Nager" and elbow[7] == "biddulph1880[pp. vi, xxviii]"
    assert elbow[6].startswith("Plural: isùsùnisho. With the prefix for ‘his’; ásùsùn ‘my’, goosùsùn ‘thy’")
    # Misprints of the vocabulary that the grammar puts right.
    assert installed["jamé"][7] == "biddulph1880[pp. iii, xxvi]" and "erootus" not in installed
    # A phrase leads to its parts.
    assert installed["imos manâss"][13] == f"{source.KEY}:imos|{source.KEY}:manâss"


def test_numerals_have_two_genders(installed):
    pairs = {("hun", "hik"), ("ùsko", "iski"), ("wálto", "wálti"), ("tôromo", "tôrimi")}
    for masculine, feminine in pairs:
        assert installed[masculine][14].split()[:2] == ["num", "m"] and installed[feminine][14].split()[:2] == ["num", "f"]


@pytest.mark.parametrize("printed, expected", [
    # u is the vowel of “gun”, ù that of “full”, oo is long.
    ("shùkoorùm", "śukūrum"), ("dummun", "daman"), ("khut", "xat"), ("taiy", "tai"), ("haiyetuss", "hayetas"),
    ("kow", "kau"), ("jowah", "java"), ("hâh", "hā"), ("gutchunch", "gacanc"), ("tsil", "ʦil"), ("dit-thuss", "dit-tʰas"),
    # n with a dot is a nasal vowel, before g the consonant.
    ("loyṇ", "loĩ"), ("yâṇ", "yā̃"), ("iṇgi", "iŋgi"), ("j̣áshetuss", "źaśetas"), ("aiyesh shikum", "ayeś śikam")])
def test_spelling(printed, expected):
    assert spelled(printed) == nfc(expected)


def test_every_letter_is_known(installed):
    assert [row[2] for row in installed.values() if "�" in spelled(row[2])] == []


def test_genders_agree_with_bergers_noun_classes(installed):
    """Masculine is class x or a man, feminine class y; numerals have a series (z) of their own for counting."""
    links = source.HERE.parent / "burushaski_links_2026/words.tsv"
    with links.open(encoding="utf-8", newline="") as stream:
        berger = {line["Word"].removeprefix(f"{source.KEY}:"): line["Berger"] for line in csv.DictReader(stream, delimiter="\t")
                  if line["Source"] == source.STEM and line["Kind"] == "variant"}
    with (source.HERE.parent / "berger_reading_2026/reading.csv").open(encoding="utf-8", newline="") as stream:
        classes = {row["key"]: set(row["classes"].split()) for row in csv.DictReader(stream) if row["classes"]}
    found = Counter()
    for name, key in berger.items():
        gender = {"m", "f"} & set(installed[name][14].split())
        if len(gender) == 1 and key in classes:
            found[bool(classes[key] & ({"X", "H"} if gender == {"m"} else {"Y", "Z"}))] += 1
    assert found == {True: 73, False: 5}


def test_compiled_words(installed):
    keys = {row[10]: name for name, row in installed.items()}
    if compiled.awaits_rebuild(source.STEM, keys):
        return
    built = {keys[key]: row for key, row in compiled.by_entry_key(keys).items()}
    assert built.keys() == installed.keys()
    assert {row["Language_ID"] for row in built.values()} == {"Bur"}
    assert all("�" not in row["Form"] for row in built.values())
    ids = compiled.form_ids()

    def origin(name):
        return sorted((link["Parent_ID"], link["Kind"]) for link in compiled.links_of(built[name]["ID"]))

    assert nfc(built["shùkoorùm"]["Form"]) == "śukūrum" and nfc(built["shùkoorùm"]["Original"]) == nfc("shùkoorùm")
    assert origin("mudull") == [(ids["berger-entry-5626"], "variant")]
    # The book's own Shina list has the word too.
    assert origin("muchâr") == [(ids["biddulph1880:shina:muchâr"], "borrowed")]
    assert origin("imos manâss") == sorted([(built["imos"]["ID"], "component"), (built["manâss"]["ID"], "component")])
