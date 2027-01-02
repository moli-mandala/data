"""The word lists in Keller's survey report on Ladakh (1986): the source file, its audit and its links."""

import csv
import importlib.util
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/keller_1986"
STEM = "20270102-keller-1986"
KEY = "keller1986ladakh"
CLAUDE = "claude-opus-5-6"
COUNTS = {"Purik": 201, "Balti": 201, "Shamskat": 195, "Amdo": 193, "Zanskari": 131, "Tibetan": 136, "Leh": 142, "Nubra": 130}
DICTIONARIES = ("20261231-platts-urdu", "20261231-platts-urdu-persoarabic", "20261231-grierson-kashmiri",
                "20270101-steingass-persian")


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def column(path, number=0):
    with open(path, encoding="utf-8", newline="") as stream:
        return {line[number] for line in csv.reader(stream) if len(line) > number}


@pytest.fixture(scope="module")
def importer():
    spec = importlib.util.spec_from_file_location("keller_import", PACKAGE / "import_source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows(importer):
    with open(FORMS / f"{STEM}.csv", encoding="utf-8", newline="") as stream:
        return [dict(zip(importer.FIELDS, row, strict=True)) for row in csv.reader(stream)]


@pytest.fixture(scope="module")
def by_key(rows):
    return {row["Entry_Key"].removeprefix(KEY + ":"): row for row in rows}


@pytest.fixture(scope="module")
def spell():
    table = Tokenizer(str(ROOT / "conversion/keller-ladakh.txt"))
    return lambda word: unicodedata.normalize("NFC", " ".join(table(part, column="IPA").replace(" ", "") for part in word.split(" ")))


def test_installed_files_are_what_the_importer_writes(importer, rows):
    built, audit = importer.build()
    importer.check(built, audit)
    assert [dict(zip(importer.FIELDS, row, strict=True)) for row in built] == rows
    assert read(PACKAGE / "audit.csv") == [{name: item[name] for name in importer.AUDIT} for item in audit]


def test_every_place_of_the_lists_is_accounted_for(rows):
    lines = read(PACKAGE / "cells.csv")
    assert [int(line["Number"]) for line in lines] == list(range(1, 211))
    assert {int(line["Page"]) for line in lines} == set(range(11, 25))
    audit = {item["Entry_Key"].removeprefix(KEY + ":"): item for item in read(PACKAGE / "audit.csv")}
    for line in lines:
        for variety in COUNTS:
            cell = re.sub(r"\{.*\}", "", line[variety])
            written = [audit[key]["Written"] for n in range(1, 4) if (key := f"{line['Number']}:{variety}:{n}") in audit]
            if cell == "-":
                assert not written, (line["Number"], variety)
            else:  # the answers in the audit are the cell's, without the label behind them
                assert " / ".join(written) == re.sub(r" \((?:H|f)\)", "", re.sub(r" ?/ ?", " / ", cell)), (line["Number"], variety)
    assert Counter(item["Status"].split(":")[0] for item in audit.values()) == {"installed": 1329, "given already": 9, "left out": 30}
    assert sum(item["Status"].startswith("left out: only U") for item in audit.values()) == 23
    assert Counter(row["Entry_Key"].split(":")[2] for row in rows) == COUNTS and len({row["Entry_Key"] for row in rows}) == len(rows)
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["installed_rows"] == 1329 and manifest["rows_by_variety"] == COUNTS


def test_rows_name_their_place_and_their_variety(importer, rows):
    registered = {row["ID"]: row for row in read(ROOT / "cldf/dialects.csv")}
    assert {language for language, _ in importer.VARIETIES.values()} <= {row["ID"] for row in read(ROOT / "cldf/languages.csv")}
    pages = {line["Number"]: line["Page"] for line in read(PACKAGE / "cells.csv")}
    places = 0
    for row in rows:
        number, variety, _ = row["Entry_Key"].removeprefix(KEY + ":").split(":")
        language, dialect = importer.VARIETIES[variety]
        cited = row["Source"].split(";")
        places += len(cited)
        assert cited[0] == f"{KEY}[p. {pages[number]}, no. {number}]" and row["Language_ID"] == language, row
        assert all(re.fullmatch(KEY + r"\[p\. \d\d, no\. \d+\]", place) for place in cited), row
        tags = [tag for tag in row["Tags"].split() if tag.startswith("dialect:")]
        assert [tuple(tag.split(":")[2:]) for tag in tags] == ([dialect] if dialect else []), row
        assert all(registered[tag.split(":")[2]]["Tag"] == tag and registered[tag.split(":")[2]]["Latitude"] for tag in tags), row
    assert places == 1329 + 9


def test_word_classes(rows):
    classes = {"noun", "verb", "adj", "adv", "num", "interr", "demonstrative", "quantifier", "pron"}
    registered = column(ROOT / "cldf/tags.csv")
    for row in rows:
        tags = [tag for tag in row["Tags"].split() if ":" not in tag]
        assert len(classes.intersection(tags)) == 1 and set(tags) <= registered, row
        assert ("verb" in tags) == row["Gloss"].startswith("to "), row
        assert row["Gloss"] == row["Gloss"].strip() and "�" not in row["Form"] + row["Gloss"] + row["Notes"], row


def test_links_have_one_kind_and_lead_somewhere(rows):
    keys = {row["Entry_Key"] for row in rows}
    words = keys.union(*(column(FORMS / f"{stem}.csv", 10) for stem in DICTIONARIES))
    turner = column(ROOT / "data/cdial/params.csv")
    borrowed = made_of = 0
    for row in rows:
        assert not (row["Parameter_ID"] or row["Variant_Of_Key"] or row["Borrowed_From_Key"] and row["Derivation_Parent_Keys"]), row
        targets = [*filter(None, (row["Borrowed_From_Key"], *row["Derivation_Parent_Keys"].split("|")))]
        for target in targets:
            assert target != row["Entry_Key"] and (target in words or target.startswith("id:") and target[3:] in turner), row
        assert bool(row["Link_Source"]) == bool(targets) and (not targets or row["Link_Source"].split(";")[-1] == CLAUDE), row
        assert ("loanword" in row["Tags"].split()) == ("loan:" in row["Tags"]) and not (row["Borrowed_From_Key"] and "loan:" not in row["Tags"]), row
        borrowed += bool(row["Borrowed_From_Key"])
        made_of += bool(row["Derivation_Parent_Keys"])
    assert (borrowed, made_of) == (13, 56)
    assert sum("loanword" in row["Tags"].split() for row in rows) == 15


def test_known_words(by_key):
    assert by_key["2:Amdo:1"]["Form"] == "ʳgo" and by_key["2:Amdo:1"]["Language_ID"] == "Amdo"
    assert by_key["97:Purik:1"]["Borrowed_From_Key"] == "steingass1892:p0722:e019"  # šadi 'monkey', Persian shādī
    assert by_key["90:Tibetan:1"]["Borrowed_From_Key"] == "id:9964"  # 'buffalo', mahiṣa
    assert by_key["161:Leh:1"]["Derivation_Parent_Keys"] == f"{KEY}:160:Leh:1|{KEY}:151:Leh:1"  # 'eleven'
    assert by_key["17:Balti:1"]["Gloss"] == "fingernail"
    # an answer to another question has its own meaning, and says where it stands
    assert by_key["99:Zanskari:1"]["Gloss"] == "aunt" and by_key["99:Zanskari:1"]["Notes"].startswith("given under 'ant', no. 99")
    assert by_key["132:Balti:1"]["Gloss"] == "heavy" and "adj" in by_key["132:Balti:1"]["Tags"].split()
    # 'eggs' for "axe": one row that cites both lines
    assert "35:Balti:1" not in by_key and by_key["88:Balti:1"]["Source"] == f"{KEY}[p. 16, no. 88];{KEY}[p. 13, no. 35]"


@pytest.mark.parametrize("form, spelled", [
    ("ʳǥo", "rɣo"), ("ʳ̵go", "rgo"), ("čæ̨", "cæ̃"), ("mikh", "mikʰ"), ("ˢnʸuŋba", "sñuŋba"), ("ᵈƶi", "ji"), ("ƶgo", "źgo"),
    ("tshan", "ʦʰan"), ("putza", "puʦa"), ("čhu", "cʰu"), ("t̪aḳ", "taq"), ("ˡđoŋ", "lðoŋ"), ("ǥraħmo ču", "ɣraxmo cu"),
    ("sθtaři", "sθtari"), ("tsa·l", "ʦāl"), ("ną·", "nā̃"), ("dǫ̈", "dö̃"), ("čʰų̈", "cʰü̃"), ("nyu̇ŋ", "ñʉŋ"), ("nišə̈", "niśə"), ("lokwa", "lokva"),
])
def test_spelling(spell, form, spelled):
    assert spell(unicodedata.normalize("NFC", form)) == spelled


def test_no_letter_is_without_a_rule(rows, spell):
    assert not [row["Form"] for row in rows if "�" in spell(row["Form"])]
