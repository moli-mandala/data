"""Two older Kusunda word lists, Hodgson's of 1857 and the Rosetta Project's: raw_data/kusunda_lists_2027/."""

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
PACKAGE = FORMS / "raw_data/kusunda_lists_2027"

SPEC = importlib.util.spec_from_file_location("older_kusunda_lists", PACKAGE / "import_source.py")
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)


def spelled(profile, form):
    """A form as the site shows it."""
    tokenizer = Tokenizer(str(ROOT / f"conversion/kusunda-{profile}.txt"))
    return unicodedata.normalize(
        "NFC", tokenizer(unicodedata.normalize("NFC", form), column="IPA").replace(" ", "").replace("#", " "))


@pytest.fixture(scope="module")
def installed():
    with (FORMS / f"{source.STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10].partition(":")[2]: row for row in csv.reader(stream)}


def test_importer_reproduces_the_installed_rows(installed):
    words, audit = source.prepare()
    source.finish(source.STEM, PACKAGE, "kusunda-lists", words, audit, seed=0, inputs={}, install=False)
    assert words == list(installed.values())
    assert audit == [json.loads(line) for line in (PACKAGE / "kusunda-lists-audit.jsonl").open(encoding="utf-8")]
    assert Counter(row[7].partition("[")[0] for row in words) == {"hodgson1857kusunda": 250, "rosetta2010kusunda": 324}


def test_every_line_of_the_rosetta_list_is_accounted_for():
    lines = (PACKAGE / "rosetta-kgg.txt").read_text(encoding="utf-8").splitlines()
    words = [line for line in source.read_table("words.tsv", source.WORDS) if line["ID"].startswith("rosetta:")]
    used = [int(number) for word in words for number in word["Place"].split(", ")]
    left = [int(line["Place"].removeprefix("line ")) for line in source.read_table("left_out.tsv", source.LEFT_OUT)
            if line["List"] == "rosetta"]
    assert sorted(used + left) == list(range(1, len(lines) + 1))
    # A word stands on the lines that it cites; the list writes its hyphens as a modifier letter.
    for word in words:
        for number in word["Place"].split(", "):
            printed = unicodedata.normalize("NFC", lines[int(number) - 1].partition(": ")[2]).strip()
            assert printed == unicodedata.normalize("NFC", word["Printed"] or word["Form"]), word


def test_what_a_row_holds(installed):
    assert installed["hodgson:p329:l26"][2:4] == ["ghígna", "two"]
    assert installed["hodgson:p329:l26"][7] == "hodgson1857kusunda[p. 329]"
    # A cell with three words, ‘ox kind’.
    assert [installed[f"hodgson:p328:l36:{number}"][2] for number in (1, 2, 3)] == ["nwágwá", "nógo", "nogmwa"]
    assert installed["hodgson:p328:l36:3"][6] == "Also nwágwá, nógo."
    # “Dallo K.”: K stands for Khas, that is Nepali.
    assert [(row[2], row[9]) for row in installed.values() if row[3] == "round" and row[9]] == [
        ("dallo", "Hodgson marks it as Khas (Nepali).")]
    assert installed["rosetta:l488"][2:4] == ["dziŋə", "two"] and installed["rosetta:l488"][7] == "rosetta2010kusunda[line 488]"


@pytest.mark.parametrize("profile, printed, expected", [
    ("hodgson", "chining", "ciniŋ"), ("hodgson", "gnása", "ŋāsa"), ("hodgson", "ghígna", "gʰīgna"),
    ("hodgson", "háṉgná", "hāŋnā"), ("hodgson", "gahuṉ", "gahũ"), ("hodgson", "mang'bo", "maŋbo"),
    ("hodgson", "huk vi", "huk vi"), ("hodgson", "nwágwá", "nvāgvā"),
    ("rosetta", "tšimnan", "cimnan"), ("rosetta", "tsʰi", "ʦʰi"), ("rosetta", "aːuši", "āuśi"),
    ("rosetta", "maɲi", "mañi")])
def test_spelling(profile, printed, expected):
    assert spelled(profile, printed) == unicodedata.normalize("NFC", expected)


def test_every_letter_is_known(installed):
    assert [row[2] for name, row in installed.items() if "�" in spelled(name.partition(":")[0], row[2])] == []


def test_compiled_words(installed):
    keys = {row[10]: name for name, row in installed.items()}
    if compiled.awaits_rebuild(source.STEM, keys):
        return
    built = {keys[key]: row for key, row in compiled.by_entry_key(keys).items()}
    assert built.keys() == installed.keys()
    assert {row["Language_ID"] for row in built.values()} == {"Kusunda"}
    his, he = built["hodgson:p329:l18"], built["hodgson:p329:l09:4"]
    assert (his["Form"], he["Form"]) == ("gidayī", "gida")
    assert [(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(his["ID"])] == [(he["ID"], "derived")]
