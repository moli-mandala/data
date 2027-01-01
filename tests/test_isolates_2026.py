"""Mohan's Nihali dictionary (2018) and de Silva's Vedda lexicon (1972): raw_data/isolates_2026/."""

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
PACKAGE = FORMS / "raw_data/isolates_2026"
STEMS = {"mohan-nihali": "20261231-mohan-nihali", "desilva-vedda": "20261231-desilva-vedda"}

SPEC = importlib.util.spec_from_file_location("isolates_2026", PACKAGE / "import_source.py")
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)


def installed(name):
    with (FORMS / f"{STEMS[name]}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


@pytest.mark.parametrize("name, records, rows, variants", [
    ("mohan-nihali", 897, 897, 45), ("desilva-vedda", 550, 514, 13)])
def test_importer_reproduces_the_installed_rows(name, records, rows, variants):
    words, audit = source.prepare(name)
    source.finish(STEMS[name], PACKAGE, name, words, audit, seed=0, inputs={}, install=False)
    assert words == list(installed(name).values())
    assert audit == [json.loads(line) for line in (PACKAGE / f"{name}-audit.jsonl").open(encoding="utf-8")]
    assert (len(audit), len(words)) == (records, rows)
    assert sum(bool(row[11]) for row in words) == variants
    assert {row[11] for row in words} - {""} <= {row[10] for row in words}


def test_what_is_left_out_of_the_vedda_lexicon():
    kept = [json.loads(line) for line in (PACKAGE / "desilva-vedda-audit.jsonl").open(encoding="utf-8")]
    assert Counter(line["status"] for line in kept) == {"ingested": 514, "excluded": 34, "repeat": 2}
    assert {line["reason"] for line in kept if line["status"] == "excluded"} == {"name of a person, clan or place"}


def test_representative_words():
    nihali, vedda = installed("mohan-nihali"), installed("desilva-vedda")
    five = nihali["mohan-nihali-2018:599b"]
    assert five[2:4] == ["pãso", "five"] and "one more than three" in five[6]
    # The printed definition is a learner's: the meaning is a short wording of it.
    assert nihali["mohan-nihali-2018:493"][2:4] == ["manʈiŋka", "to request, to beg"]
    assert nihali["mohan-nihali-2018:497v2"][11] == "mohan-nihali-2018:497"
    assert all(row[0] == "Ni" and "dialect:Ni:mohan2018-nihali-jamod:Jamod" in row[14].split()
               for row in nihali.values())
    earth = vedda["desilva-vedda-1972:244"]
    assert earth[2:4] == ["paspojja", "earth"] and earth[7] == "desilva1972vedda[p. 84]"
    # A phrase hangs on the word of its article.
    smile = vedda["desilva-vedda-1972:402.1"]
    assert smile[2:4] == ["hinaapojjak mandokaranavaa", "to smile"] and smile[13] == "desilva-vedda-1972:402"


@pytest.mark.parametrize("profile, printed, shown", [
    ("mohan-nihali", "aːɽa", "āṛa"), ("mohan-nihali", "apʰir", "apʰir"),
    ("desilva-vedda", "kaňdaarni", "kaⁿdārni"), ("desilva-vedda", "äm̌bulaa", "æᵐbulā")])
def test_profiles(profile, printed, shown):
    tokenizer = Tokenizer(str(ROOT / f"conversion/{profile}.txt"))
    form = tokenizer(unicodedata.normalize("NFC", printed), column="IPA").replace(" ", "").replace("#", " ")
    assert unicodedata.normalize("NFC", form) == shown


def test_compiled_words():
    for name in STEMS:
        words = installed(name)
        if compiled.awaits_rebuild(name, words):
            continue
        built = compiled.by_entry_key(words)
        assert {row["Language_ID"] for row in built.values()} == {"Ni" if name == "mohan-nihali" else "Vedda"}
        assert not [row["Form"] for row in built.values() if not row["Form"] or "�" in row["Form"]]
        for key, row in words.items():
            links = {link["Kind"] for link in compiled.links_of(built[key]["ID"])}
            assert not row[11] or links, key
