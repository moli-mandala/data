"""SIL's word lists of thirteen languages of Nepal (Hale 1973, Part IV): the source file, its audit and its links."""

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
PACKAGE = FORMS / "raw_data/hale_1973"
STEM = "20270101-hale-1973"
KEY = "hale1973nepal"
CLAUDE = "claude-opus-5-6"
COUNTS = {
    "N": 2138, "Gurung": 1978, "WesternTamang": 1818, "Ths": 1806, "EasternMagar": 1759, "Kjl": 1971, "Kaike": 850,
    "Jirel": 1050, "SoluKhumbuSherpa": 939, "Sunwar": 1626, "Khaling": 1814, "New": 2024, "Chepang": 1596,
}
# Borrowed words, and words made of a borrowed and a native one, in the twelve lists beside the Nepali one.
LOANS = {
    "Gurung": (540, 170), "WesternTamang": (265, 92), "Ths": (213, 60), "EasternMagar": (551, 173), "Kjl": (389, 83),
    "Kaike": (164, 15), "Jirel": (239, 49), "SoluKhumbuSherpa": (39, 4), "Sunwar": (397, 73), "Khaling": (370, 55),
    "New": (401, 120), "Chepang": (101, 43),
}
DICTIONARIES = ("20261231-turner-nepali", "20261231-platts-urdu", "20261231-platts-urdu-persoarabic")


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def column(path, number=0):
    with open(path, encoding="utf-8", newline="") as stream:
        return {line[number] for line in csv.reader(stream) if len(line) > number}


@pytest.fixture(scope="module")
def importer():
    spec = importlib.util.spec_from_file_location("hale_import", PACKAGE / "import_source.py")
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
def profiles(importer):
    return {name: Tokenizer(str(ROOT / f"conversion/hale-{name.lower()}.txt")) for name in importer.LANGUAGES}


def test_installed_files_are_what_the_importer_writes(importer, rows):
    built, audit, sidecar = importer.build()
    importer.check(built, audit, sidecar)
    assert [dict(zip(importer.FIELDS, row, strict=True)) for row in built] == rows
    assert read(PACKAGE / "audit.csv") == [{name: item[name] for name in importer.AUDIT} for item in audit]
    assert read(FORMS / f"etymologies/{STEM}.csv") == sidecar


def test_every_cell_of_the_lists_is_accounted_for(importer, rows):
    cells = read(PACKAGE / "cells.csv")
    assert len(cells) == len({(cell["Section"], cell["Item"]) for cell in cells}) == 1820
    # a word of a cell has a number, a word that only a footnote has an n, the stem of a Newari word an s
    places = Counter(item["Key"].rsplit(":", 1)[0] for name in ("words.csv", "left_out.csv")
                     for item in read(PACKAGE / name) if item["Key"].rsplit(":", 1)[1].isdigit())
    filled = {f"{cell['Section']}:{cell['Item']}:{name}" for cell in cells for name in importer.LANGUAGES
              if cell[name] not in ("", "-")}
    assert set(places) == filled and len(filled) == 19702
    audit = read(PACKAGE / "audit.csv")
    assert Counter(item["Status"].split(":")[0] for item in audit) == {"installed": 21369, "given already": 211, "left out": 13}
    assert len({row["Entry_Key"] for row in rows}) == len(rows) == 21369
    assert Counter(row["Language_ID"] for row in rows) == COUNTS
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["installed_rows"] == 21369 and manifest["rows_by_language"] == COUNTS and manifest["footnotes"] == 926


def test_rows_name_their_place_in_the_book_and_the_village(importer, rows):
    villages = {language: village for language, village in importer.LANGUAGES.values()}
    names = {language: name for name, (language, _) in importer.LANGUAGES.items()}
    registered = {row["ID"]: row for row in read(ROOT / "cldf/dialects.csv")}
    assert set(villages) <= {row["ID"] for row in read(ROOT / "cldf/languages.csv")}
    earlier = importer.places_of_1970()  # SIL's report of 1970 has some of the words too, and is cited after the book
    repeated = 0
    for row in rows:
        key = row["Entry_Key"].removeprefix(KEY + ":")
        section, number, name, _ = key.split(":")
        places, report = row["Source"].split(";"), earlier.pop(key, [])
        assert places[len(places) - len(report):] == report, row
        del places[len(places) - len(report):]
        repeated += len(places) - 1
        assert name == names[row["Language_ID"]], row
        assert places[0].endswith(f", {section.replace('App', 'App. A')}.{number}]"), row
        for place in places:
            page = re.fullmatch(KEY + r"\[p\. (\d+), (?:[IVX]+(?:\.[A-D](?:\.\d)?)?|App\. A)\.\d+[a-z]?\]", place)
            assert page and 46 <= int(page[1]) <= 314, row
        dialects = [tag.split(":")[2:] for tag in row["Tags"].split() if tag.startswith("dialect:")]
        assert dialects == ([list(villages[row["Language_ID"]])] if villages[row["Language_ID"]] else []), row
        assert all(code in registered and registered[code]["Latitude"] for code, _ in dialects), row
    assert repeated == 211 and not earlier


def test_meanings_and_word_classes(rows):
    for row in rows:
        tags = set(row["Tags"].split())
        assert ("verb" in tags) == bool(re.match(r"to [^(]", row["Gloss"])), row  # "to (dative)" is no verb
        assert not re.search(r"[\^|{}\[\]~]|  ", row["Gloss"]) and "�" not in row["Form"] + row["Gloss"] + row["Notes"], row
    tags = Counter(tag for row in rows for tag in row["Tags"].split())
    assert tags["verb"] == 8030 and tags["noun"] == 7995 and tags["num"] == 365 and tags["stem"] == 67


def test_links_have_one_kind_and_lead_somewhere(rows):
    keys = {row["Entry_Key"] for row in rows}
    words = keys.union(*(column(FORMS / f"{stem}.csv", 10) for stem in DICTIONARIES))
    donors = set().union(*(column(path) for path in (ROOT / "data/other/params").glob("*.csv")))
    turner = column(ROOT / "data/cdial/params.csv")
    kinds = Counter()
    for row in rows:
        kind = [name for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys") if row[name]]
        assert len(kind) <= 1, row
        kinds.update(kind)
        assert not row["Parameter_ID"] or row["Parameter_ID"].split("-")[0] in turner, row  # 5599-2 is a section of 5599
        assert not row["Variant_Of_Key"] or row["Variant_Of_Key"] in keys, row
        assert not row["Borrowed_From_Key"] or "loanword" in row["Tags"].split(), row
        for target in filter(None, (row["Borrowed_From_Key"], *row["Derivation_Parent_Keys"].split("|"))):
            assert target in words or target.startswith("id:") and (target[3:] in donors or target[3:].split("-")[0] in turner), row
        # Turner's Nepali dictionary or another book that shows an origin comes before the version of Claude that found it
        assert bool(row["Link_Source"]) == bool(set(kind) - {"Variant_Of_Key"}), row
        if row["Link_Source"]:
            assert row["Link_Source"].split(";")[-1] == CLAUDE, row
            assert all(re.match(r"(?:turner1931|CDIAL|platts1884|sen1971bengali|hale1973nepal|caughley2000chepang)\[", book) for book in row["Link_Source"].split(";")[:-1]), row
    assert kinds == {"Parameter_ID": 1024, "Derivation_Parent_Keys": 1596, "Borrowed_From_Key": 3903, "Variant_Of_Key": 44}


def test_loans_of_each_language(rows):
    borrowed = Counter(row["Language_ID"] for row in rows if "loanword" in row["Tags"].split())
    made_of = Counter(row["Language_ID"] for row in rows if row["Derivation_Parent_Keys"])
    assert {name: (borrowed[name], made_of[name]) for name in LOANS} == LOANS
    assert borrowed["N"] == 360 and not any(row["Parameter_ID"] for row in rows if row["Language_ID"] != "N")


def test_links_that_only_the_sidecar_has(importer, rows):
    sidecar = read(FORMS / f"etymologies/{STEM}.csv")
    sets = column(ROOT / "data/cognate-sets/20270101-first.csv")
    address = {importer.mint_id(importer.fingerprint({}, row["Entry_Key"]), f"{STEM}-{line}", set()): row
               for line, row in enumerate(rows)}
    assert len(sidecar) == len({link["Form_ID"] for link in sidecar}) == 47
    for link in sidecar:
        row = address[link["Form_ID"]]
        loan = "loanword" in row["Tags"].split()
        assert not any(row[name] for name in ("Parameter_ID", "Borrowed_From_Key", "Derivation_Parent_Keys", "Link_Source")), row
        assert link["Kind"] == ("borrowed" if loan else "reflex") and link["Source"].endswith(CLAUDE), link
        assert link["Etymon_ID"].startswith("f_") if loan else link["Etymon_ID"] in sets, link


def test_known_words(by_key):
    assert by_key["I:30:Nepali:1"]["Form"] == "hāD" and by_key["I:30:Nepali:1"]["Parameter_ID"] == "13952"  # 'bone'
    assert by_key["X.A:71:Newari:1"]["Form"] == "nakha(t)"  # 'festival', from nákṣatra
    assert by_key["X.A:71:Newari:1"]["Borrowed_From_Key"] == "id:6913"
    assert by_key["VI.A:63:Newari:1"]["Borrowed_From_Key"] == "id:4406"  # gha(l) 'jar', from ghaṭa
    assert by_key["XI.A:37:Gurung:2"]["Borrowed_From_Key"] == "id:loan-munda-en-meeting"  # miTingā
    assert {"loan:Nepali", "loan:English"} < set(by_key["XI.A:37:Gurung:2"]["Tags"].split())
    assert by_key["XII.A:16:Magar:1"]["Gloss"] == "careless"  # yāt ma-jāT-ke 'not remembering'
    assert by_key["XII.A:16:Magar:1"]["Borrowed_From_Key"] == "turner1931:p523:e45"
    assert by_key["XI.B.3:12:Newari:1"]["Borrowed_From_Key"] == "platts1884:p0093:e038"  # insā:ph yāta 'to judge'
    # a word that the book gives twice with the same meaning is one row
    assert by_key["I:97:Chepang:1"]["Source"] == f"{KEY}[p. 59, I.97];{KEY}[p. 275, XII.A.23]"
    # the stem of a Newari word is a form of it
    assert by_key["I:30:Newari:1s"]["Variant_Of_Key"] == f"{KEY}:I:30:Newari:1"
    # slips of the book stay and have a remark
    assert by_key["III.A:30:Magar:1"]["Notes"] == "so printed; the word for 'hoof' at III.A.32"
    assert by_key["XIII.B:17:Kham:1"]["Gloss"] == "we (exclusive)" and "exclusive" in by_key["XIII.B:17:Kham:1"]["Tags"].split()


@pytest.mark.parametrize("language, form, spelled", [
    ("Nepali", "hāD", "hāḍ"), ("Nepali", "nāu̩", "nāũ"), ("Gurung", "pluhq", "plṳ́"), ("Gurung", "ā̩:siq", "ā̃ːsí"),
    ("Tamang", "'phā:hle", "ˈpʰā̤ːle"), ("Thakali", "tuhnTu", "tṳnṭu"), ("Magar", "bhālyā", "bʰālyā"), ("Kham", "'ri:h", "ˈrī̤"),
    ("Kaike", "syichye", "syicye"), ("Jirel", "'cyhuq", "ˈcʰu˥"), ("Sherpa", "'chuq", "ˈʦʰu˥"), ("Sherpa", "ši-wiq", "śi-vi˥"),
    ("Sunwar", "bā:kku", "bāːkku"), ("Sunwar", "wo̩y-cer", "võy-cer"), ("Khaling", "phō", "pʰö"), ("Newari", "kwae̩", "kvɛ̄̃"),
    ("Newari", "la(kh)", "la(kʰ)"), ("Chepang", "ti?", "tiʔ"), ("Chepang", "si.sā", "si-sā"),
])
def test_spelling(profiles, language, form, spelled):
    converted = profiles[language](unicodedata.normalize("NFC", form), column="IPA")
    assert unicodedata.normalize("NFC", converted.replace(" ", "")) == spelled


def test_no_letter_is_without_a_rule(importer, rows, profiles):
    names = {language: name for name, (language, _) in importer.LANGUAGES.items()}
    words = {(names[row["Language_ID"]], word) for row in rows for word in row["Form"].split(" ")}
    assert len(words) > 18000
    assert not [(name, word) for name, word in words if "�" in profiles[name](word, column="IPA")]
