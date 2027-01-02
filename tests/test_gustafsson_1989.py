"""Gustafsson's Adiwasi Oriya–Telugu–English dictionary (1989): the source file, its audit and its links."""

import csv
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/gustafsson_1989"
DONORS = ROOT / "data/other/params/20270101-adivasi-odia-loan-donors.csv"
KEY = "gustafsson1989adiwasi"
STEM = "20270101-gustafsson-adiwasi"
CLAUDE = "claude-opus-5-6"
MISSING = {14, 51, 89, 295, 309, 337, 369, 521, 522, 523}  # pages that the scan lacks
# Some links lead to a word of another book: Gwynn's Telugu, Praharaj's Odia, two Telugu vocabularies of occupations, and a few more.
OTHER_BOOKS = (
    "20261231-gwynn-telugu", "20261231-praharaj-odia", "20261231-krishnamurti-vpk-agriculture", "20270101-donappa-vpk-fisheries",
    "20261231-gutob-living", "20261231-callewaert-bhakti", "20261231-sen-bengali", "20261231-platts-urdu",
    "20261231-platts-urdu-persoarabic", "20261231-mcgregor-hindi", "20260813-grierson-lsi",
)


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def column(path, number=0):
    with open(path, encoding="utf-8", newline="") as stream:
        return {line[number] for line in csv.reader(stream) if len(line) > number}


@pytest.fixture(scope="module")
def importer():
    spec = importlib.util.spec_from_file_location("gustafsson_import", PACKAGE / "import_source.py")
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


def test_installed_file_is_what_the_importer_writes(importer, rows):
    built, audit, sidecar = importer.build()
    importer.check(built, audit, sidecar)
    assert [dict(zip(importer.FIELDS, row, strict=True)) for row in built] == rows
    assert read(PACKAGE / "audit.csv") == audit
    assert read(FORMS / f"etymologies/{STEM}.csv") == sidecar


def test_every_entry_is_accounted_for(rows):
    audit = read(PACKAGE / "audit.csv")
    assert Counter(item["Status"] for item in audit) == {
        "installed": 9022, "installed: a phrase inside an entry": 93, "installed: from the appendices": 30,
        "installed: from the English index, the page is missing from the scan": 170,
        "left out: deleted by the book’s errata": 2,
    }
    assert len(rows) == len({row["Entry_Key"] for row in rows}) == 9315
    numbers = {}
    for item in audit:
        page, number = re.fullmatch(KEY + r":p(\d+):(?:e(\d+)(?:b|s\d+)?|[ia]\d+)", item["Entry_Key"]).groups()
        assert ("English index" in item["Status"]) == (int(page) in MISSING), item
        assert bool(item["Leaf"]) != (int(page) in MISSING), item
        if number:
            numbers.setdefault(int(page), set()).add(int(number))
    assert set(numbers) == set(range(1, 532)) - MISSING
    for page, found in numbers.items():
        assert found == set(range(1, len(found) + 1)), page
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["installed_rows"] == 9315 and manifest["errata"] == 91


def test_rows_name_their_page(rows):
    for row in rows:
        page = re.search(r":p(\d+):", row["Entry_Key"])[1]
        assert re.fullmatch(KEY + rf"\[p\. {page}, s\.v\. [^]]+\]", row["Source"]), row
        assert row["Language_ID"] == "AdivasiOriya"
        assert "dialect:AdivasiOriya:beine_oar:Araku%20Valley%20%28OAR%29" in row["Tags"].split()
        assert not re.search(r"[\u0c00-\u0c7f]|\b(?:s\.o|s\.t|o\.s|s\.w)\.", row["Gloss"]), row


def test_links_have_one_kind_and_lead_somewhere(rows):
    keys = {row["Entry_Key"] for row in rows}
    targets = set(keys)
    for path in (ROOT / "data/other/params").glob("*.csv"):
        targets |= {"id:" + key for key in column(path)}
    for stem in OTHER_BOOKS:
        targets |= column(FORMS / f"{stem}.csv", 10)
    numbers = column(ROOT / "data/cdial/params.csv") | column(ROOT / "data/dedr/params.csv")
    kinds = Counter()
    for row in rows:
        kind = [name for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys") if row[name]]
        assert len(kind) <= 1, row
        kinds.update(kind)
        assert not row["Variant_Of_Key"] or row["Variant_Of_Key"] in keys, row
        assert not row["Borrowed_From_Key"] or "loanword" in row["Tags"].split(), row
        for target in filter(None, (row["Parameter_ID"], row["Borrowed_From_Key"], *row["Derivation_Parent_Keys"].split("|"))):
            address = target if row["Parameter_ID"] else target.removeprefix("id:")
            assert target in targets or f"id:{address}" in targets or address.split("-")[0] in numbers, row
        # The book names no origins: each link has the version of Claude that found it, after the article it leads to.
        assert bool(row["Link_Source"]) == bool(set(kind) - {"Variant_Of_Key"}), row
        assert not row["Link_Source"] or re.fullmatch(rf"(?:(?:CDIAL|dedr)\[\d+[A-Za-z]?\];)?{CLAUDE}", row["Link_Source"]), row
    assert kinds == {"Parameter_ID": 1377, "Derivation_Parent_Keys": 5002, "Borrowed_From_Key": 1619, "Variant_Of_Key": 64}


def test_words_in_own_cognate_sets(importer, rows):
    """A link to one of Jambu's own sets has no place in the source file and stands in the etymology sidecar."""
    sets = {line["ID"]: line for line in read(ROOT / "data/cognate-sets/20270101-first.csv")}
    address = {importer.mint_id(importer.fingerprint({}, row["Entry_Key"]), f"{STEM}-{line}", set()): row
               for line, row in enumerate(rows)}
    found = {}
    for link in read(FORMS / f"etymologies/{STEM}.csv"):
        row = address[link["Form_ID"]]
        assert (link["Kind"], link["Rank"], link["Status"], link["Source"]) == ("reflex", "1", "accepted", CLAUDE), link
        assert not any(row[name] for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Link_Source")), row
        found.setdefault(sets[link["Etymon_ID"]]["ID"], []).append(row["Form"])
    assert sorted(found) == ["j11", "j12", "j20", "j53", "j54", "j62", "j68"] and len(found["j53"]) == len(found["j54"]) == 2


def test_known_words(by_key):
    assert by_key["p1:e1"]["Form"] == "ak" and by_key["p1:e1"]["Parameter_ID"] == "13938"
    assert by_key["p1:e5"]["Gloss"] == "a need, necessity" and by_key["p1:e5"]["Borrowed_From_Key"] == "gwynn1991:p7:e16"
    assert by_key["p1:e2"]["Derivation_Parent_Keys"] == f"{KEY}:p1:e1|{KEY}:p271:e4"  # ak debar 'to give a shout'
    assert by_key["p531:e2"]["Borrowed_From_Key"] == "id:12725"  # sresṭo 'best'
    assert by_key["p85:e8b"]["Form"] == "oibai" and by_key["p85:e8b"]["Variant_Of_Key"] == f"{KEY}:p85:e8"
    assert by_key["p76:e9"]["Gloss"].endswith("(2) an edge (as of a table, mountain ridge)")  # as the errata want it
    assert by_key["p22:e9"]["Notes"] == "rarely used"
    assert by_key["p51:i1"]["Notes"].startswith("only in the book’s English index here")
    assert by_key["p1021:a20"]["Gloss"] == "December"
    # the errata delete the first of two words cita and the first of two words zumorbar
    assert not {"p182:e13", "p198:e2"} & set(by_key)
    assert by_key["p182:e14"]["Form"] == "cita" and by_key["p198:e3"]["Form"] == "zumorbar"


def test_word_classes(rows):
    tags = Counter(tag for row in rows for tag in row["Tags"].split())
    assert tags["noun"] == 5212 and tags["verb"] == tags["tr"] + tags["intr"] == 3041
    for row in rows:
        kinds = set(row["Tags"].split())
        assert ("conjunct-verb" in kinds) == (" " in row["Form"] and "verb" in kinds), row
        assert ("multiword-expression" in kinds) == (" " in row["Form"] and "verb" not in kinds), row


def test_no_letter_is_without_a_rule(rows):
    profile = Tokenizer(str(ROOT / "conversion/gustafsson-adiwasi.txt"))
    words = {part for row in rows for part in row["Form"].split(" ")}
    assert not [word for word in words if "�" in profile(word, column="IPA")]
    assert profile("ŋaĩzā", column="IPA") == "ŋ a ĩ z ā"


def test_source_words_of_the_loans_are_used(rows):
    with open(DONORS, encoding="utf-8", newline="") as stream:
        lines = list(csv.reader(stream))
    used = {target.removeprefix("id:") for row in rows for target in (row["Borrowed_From_Key"], *row["Derivation_Parent_Keys"].split("|"))}
    for line in lines:
        assert len(line) == 5 and line[0].startswith("loan-desia-"), line
        if line[1] == "Eng":
            assert line[4] == KEY, line
        else:  # Persian and Arabic words, in the Urdu form that Platts gives
            assert re.fullmatch(r"platts1884\[p\. \d+, s\.v\. .+\]", line[4]), line
    assert len(lines) == 120 and {line[0] for line in lines} <= used
