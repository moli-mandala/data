"""The word lists in SIL's report on tone in Nepal (Hale and Pike 1970, Part II): the source file, its audit and its links."""

import csv
import importlib.util
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from segments import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/pike_1970"
LATER = FORMS / "raw_data/hale_1973"  # the book of 1973, with longer lists by the same linguists
STEM = "20270102-pike-1970"
KEY = "pike1970tone"
BOOK = "hale1973nepal"
CLAUDE = "claude-opus-5-6"
COUNTS = {"Gurung": 271, "WesternTamang": 856, "Ths": 131, "Chepang": 327, "New": 838, "Sunwar": 799, "SoluKhumbuSherpa": 366}
# Words that the book of 1973 has too: they stand there.
SHARED = {"Gurung": 737, "Thakali": 895, "Chepang": 240, "Newari": 252, "Sunwar": 75, "Sherpa": 492}
# Borrowed words, and words made of a borrowed and a native one.
LOANS = {"Gurung": (86, 37), "WesternTamang": (191, 48), "Ths": (30, 12), "Chepang": (44, 14), "New": (218, 76),
         "Sunwar": (233, 48), "SoluKhumbuSherpa": (15, 4)}
DICTIONARIES = ("20261231-turner-nepali", "20261231-platts-urdu", "20261231-platts-urdu-persoarabic")


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def column(path, number=0):
    with open(path, encoding="utf-8", newline="") as stream:
        return {line[number] for line in csv.reader(stream) if len(line) > number}


def spell(table, form):
    words = unicodedata.normalize("NFC", form).split(" ")
    return unicodedata.normalize("NFC", " ".join(table(word, column="IPA").replace(" ", "") for word in words))


@pytest.fixture(scope="module")
def importer():
    spec = importlib.util.spec_from_file_location("pike_import", PACKAGE / "import_source.py")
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
    return {name: Tokenizer(str(ROOT / f"conversion/pike-{name.lower()}.txt")) for name in importer.LANGUAGES}


def test_installed_files_are_what_the_importer_writes(importer, rows):
    built, audit = importer.build()
    importer.check(built, audit)
    assert [dict(zip(importer.FIELDS, row, strict=True)) for row in built] == rows
    assert read(PACKAGE / "audit.csv") == [{name: item[name] for name in importer.AUDIT} for item in audit]


def test_every_cell_of_the_lists_is_accounted_for(importer, rows):
    lines = read(PACKAGE / "cells.csv")
    assert len(lines) == len({(line["Section"], line["Item"]) for line in lines}) == 1010
    assert [f"{line['Section']}:{line['Item']}" for line in lines if not line["Heading"]] == ["ANIM:101", "FOOD:62", "ROLE:74"]
    cells = {f"{line['Section']}:{line['Item']}:{name}": (line[name], line[f"{name} page"])
             for line in lines for name in importer.LANGUAGES if line[name]}
    places = defaultdict(list)
    for name in ("words.csv", "left_out.csv"):
        for item in read(PACKAGE / name):
            places[item["Key"].rsplit(":", 1)[0]].append(item)
    assert set(places) == set(cells) and len(cells) == 5987
    for place, items in places.items():
        printed, page = cells[place]
        assert {item["Page"] for item in items} == {page} and 28 <= int(page) <= 130, place
        # every piece of a word stands in its cell: "-gw / -mha" after "nhww-" gives nhww-gw and nhww-mha
        for item in items:
            assert all(piece in printed for piece in re.split(r"[ -]", item["Printed"]) if piece != "<?>"), item
    audit = read(PACKAGE / "audit.csv")
    assert Counter(item["Status"].split(":")[0] for item in audit) == {
        "installed": 3588, "in the book of 1973": 2691, "given already": 3, "left out": 1}
    assert len({row["Entry_Key"] for row in rows}) == len(rows) == 3588
    assert Counter(row["Language_ID"] for row in rows) == COUNTS
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["installed_rows"] == 3588 and manifest["rows_by_language"] == COUNTS and manifest["headings"] == 1007


def test_a_word_of_both_books_is_one_row_that_cites_both(importer, profiles):
    with open(FORMS / "20270101-hale-1973.csv", encoding="utf-8", newline="") as stream:
        cited = {row[10]: row[7].split(";") for row in csv.reader(stream)}
    older = {f"{BOOK}:{item['Key']}": item["Form"] for item in read(LATER / "words.csv")}
    later = {name: Tokenizer(str(ROOT / f"conversion/hale-{name.lower()}.txt")) for name in SHARED}
    shared = [item for item in read(PACKAGE / "words.csv") if item["Same_As"].startswith(BOOK)]
    assert Counter(item["Key"].split(":")[2] for item in shared) == SHARED  # Tamang writes its tones in another way
    for item in shared:
        name = item["Key"].split(":")[2]
        assert item["Same_As"].split(":")[3] == name and importer.cite(item) in cited[item["Same_As"]], item
        assert spell(profiles[name], item["Form"]) == spell(later[name], older[item["Same_As"]]), item


def test_rows_name_their_page_and_the_village(importer, rows):
    registered = {row["ID"]: row for row in read(ROOT / "cldf/dialects.csv")}
    assert {language for language, _ in importer.LANGUAGES.values()} <= {row["ID"] for row in read(ROOT / "cldf/languages.csv")}
    places = 0
    for row in rows:
        section, number, name, _ = row["Entry_Key"].removeprefix(KEY + ":").split(":")
        language, village = importer.LANGUAGES[name]
        cited = row["Source"].split(";")
        places += len(cited)
        assert row["Language_ID"] == language and cited[0].endswith(f", {importer.SECTIONS[section]} {number}]"), row
        assert all(re.fullmatch(KEY + r"\[p\. \d{2,3}, [A-Z][a-z]+(?: list)? \d+\]", place) for place in cited), row
        assert [tuple(tag.split(":")[2:]) for tag in row["Tags"].split() if tag.startswith("dialect:")] == [village], row
        assert registered[village[0]]["Latitude"], row
    assert places == 3588 + 3


def test_meanings_and_word_classes(rows):
    registered = column(ROOT / "cldf/tags.csv")
    for row in rows:
        tags = {tag for tag in row["Tags"].split() if ":" not in tag}
        assert tags <= registered and ("verb" in tags) == row["Gloss"].startswith("to "), row
        assert not re.search(r"[\^|{}\[\]~<>]|  ", row["Gloss"]) and "�" not in row["Form"] + row["Gloss"] + row["Notes"], row
    tags = Counter(tag for row in rows for tag in row["Tags"].split())
    assert tags["verb"] == 93 and tags["noun"] == 2089 and tags["num"] == 98


def test_links_have_one_kind_and_lead_somewhere(rows):
    words = {row["Entry_Key"] for row in rows}.union(*(column(FORMS / f"{stem}.csv", 10) for stem in (*DICTIONARIES, "20270101-hale-1973")))
    donors = set().union(*(column(path) for path in (ROOT / "data/other/params").glob("*.csv")))
    turner = column(ROOT / "data/cdial/params.csv")
    kinds = Counter()
    for row in rows:
        kind = [name for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys") if row[name]]
        assert len(kind) <= 1, row
        kinds.update(kind)
        assert not row["Borrowed_From_Key"] or "loanword" in row["Tags"].split(), row
        for target in filter(None, (row["Variant_Of_Key"], row["Borrowed_From_Key"], *row["Derivation_Parent_Keys"].split("|"))):
            assert target != row["Entry_Key"], row
            assert target in words or target.startswith("id:") and (target[3:] in donors or target[3:].split("-")[0] in turner), row
        source = row["Link_Source"].split(";")
        assert source[-1] == (CLAUDE if set(kind) - {"Variant_Of_Key"} else ""), row
        assert not source[:-1] or source[0].startswith("caughley2000chepang[") and row["Language_ID"] == "Chepang", row
    assert kinds == {"Derivation_Parent_Keys": 239, "Borrowed_From_Key": 809, "Variant_Of_Key": 16}


def test_loans_of_each_language(rows):
    borrowed = Counter(row["Language_ID"] for row in rows if "loanword" in row["Tags"].split())
    made_of = Counter(row["Language_ID"] for row in rows if row["Derivation_Parent_Keys"])
    assert {name: (borrowed[name], made_of[name]) for name in LOANS} == LOANS


def test_known_words(by_key):
    assert by_key["SW:19:Sunwar:1"]["Form"] == "matsa" and by_key["SW:19:Sunwar:1"]["Borrowed_From_Key"] == "turner1931:p501:e7"  # 'fish', Nepali mācho
    assert by_key["TOOL:32:Newari:1"]["Borrowed_From_Key"] == "id:12580"  # sykha 'chain', śr̥ṅkhala
    assert "loan:Indo-Aryan" in by_key["HOUSE:30:Newari:1"]["Tags"].split()  # wa: 'fence', vāṭa, not through Nepali
    assert by_key["SW:3:Newari:2"]["Gloss"] == "we" and "exclusive" in by_key["SW:3:Newari:2"]["Tags"].split()
    assert by_key["SW:96:Newari:2"]["Variant_Of_Key"] == f"{KEY}:SW:96:Newari:1"  # nhww-mha beside nhww-gw 'new'
    # a loan whose source word Jambu does not have: the mark and a remark, and no link
    loft = by_key["HOUSE:35:Tamang:1"]
    assert "loan:Nepali" in loft["Tags"].split() and "buĩgal" in loft["Notes"] and not loft["Borrowed_From_Key"]
    # where a list runs one line off, a word has the meaning of its own line and a remark on its place
    assert by_key["ANIM:50:Sunwar:1"]["Gloss"] == "whiskers" and by_key["ANIM:50:Sunwar:1"]["Notes"].startswith('printed beside the number of "rat"')
    assert by_key["ANIM:101:Sunwar:1"]["Gloss"] == "honey"
    # a word that the report gives twice is one row, unless the book of 1973 has it
    assert by_key["SW:97:Sherpa:1"]["Source"] == f"{KEY}[p. 34, Swadesh list 97];{KEY}[p. 114, Human 25]"
    assert "SW:1:Gurung:1" not in by_key


def test_old_forms_stay_out_of_the_source_file(rows):
    old = read(PACKAGE / "old-forms.csv")
    assert [int(item["Number"]) for item in old] == list(range(1, 141))
    assert all(item["Old_Form"] and item["English"] and sum(bool(item[name]) for name in ("Tamang", "Gurung", "Thakali")) >= 1 for item in old)
    assert {row["Language_ID"] for row in rows} == set(COUNTS)


@pytest.mark.parametrize("language, form, spelled", [
    ("Gurung", "ngaq", "ŋā́"), ("Gurung", "syIq", "syĩ́"), ("Gurung", "kih", "ki̤"), ("Gurung", "khowlE", "kʰovlẽ"), ("Gurung", "saaDiq", "sāːḍí"),
    ("Tamang", "cuq", "cu˥"), ("Tamang", "eeg", "ē˧"), ("Tamang", "mento'", "mento˩"), ("Tamang", "ruppala:q", "ruppālā˥˩"),
    ("Tamang", "arepala:g", "ārepālā˧˩"), ("Tamang", "goitet:'", "goitet˩˩"), ("Tamang", "lang", "lāŋ"), ("Tamang", "mahngg", "mā̤ŋ˧"),
    ("Tamang", "bhaasang", "bʰāːsān˧"), ("Thakali", "'kyaahng", "ˈkyā̤ŋ"), ("Thakali", "pahp", "pa̤p"), ("Thakali", "La tihngi", "ɬa ti̤ŋi"),
    ("Chepang", "?i", "ʔi"), ("Chepang", "dhar.kun", "dʰarkun"), ("Chepang", "taangh-o", "tāŋʰ-o"), ("Newari", "sykha", "sikʰa"), ("Newari", "jhyy", "jʰī"),
    ("Newari", "wa:", "vā"), ("Newari", "phwangaa:", "pʰvaŋāː"), ("Newari", "paltay' jw-la", "paltɛ̄ ju-la"), ("Newari", "nhay:kan'", "nʰǣkã"),
    ("Newari", "twty patyyn,", "tuti patī̃"), ("Sunwar", "=goe", "goe"), ("Sunwar", "'go-puki", "ˈgo-puki"), ("Sunwar", '"kootsa', "ˈˈkōcā"),
    ("Sunwar", "boda:l", "bodal"), ("Sunwar", "zu;ga", "jũgā"), ("Sunwar", "=prii-sho", "prī-śo"), ("Sherpa", "'khyoq", "ˈkʰyo˥"),
    ("Sherpa", "'gyaep", "ˈgyɛp"), ("Sherpa", "churtsaa", "cʰurʦā"), ("Sherpa", "kazye", "kaśye"), ("Sherpa", "paNraa", "pãrā"),
])
def test_spelling(profiles, language, form, spelled):
    assert spell(profiles[language], form) == unicodedata.normalize("NFC", spelled)


def test_no_letter_is_without_a_rule(importer, rows, profiles):
    names = {language: name for name, (language, _) in importer.LANGUAGES.items()}
    assert not [row["Form"] for row in rows if "�" in spell(profiles[names[row["Language_ID"]]], row["Form"])]
