"""Rai and Kuegler's vocabulary of Danuwar (1975): the source file, its audit and its links."""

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
PACKAGE = ROOT / "data/other/forms/raw_data/rai_kuegler_1975"
KEY = "rai-kuegler1975danuwar"
CLAUDE = "claude-opus-5-6"
SIDECAR = ROOT / "data/other/forms/etymologies/20270101-rai-kuegler.csv"
# Some links lead to a word of another book: Turner's Nepali dictionary of 1931, Platts's Urdu and McGregor's Hindi.
OTHER_BOOKS = ("20261231-turner-nepali", "20261231-platts-urdu", "20261231-mcgregor-hindi")


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def column(path, number=0):
    with open(path, encoding="utf-8", newline="") as stream:
        return {line[number] for line in csv.reader(stream) if len(line) > number}


@pytest.fixture(scope="module")
def importer():
    spec = importlib.util.spec_from_file_location("rai_kuegler_import", PACKAGE / "import_source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows(importer):
    with open(ROOT / "data/other/forms/20270101-rai-kuegler.csv", encoding="utf-8", newline="") as stream:
        return [dict(zip(importer.FIELDS, row, strict=True)) for row in csv.reader(stream)]


def test_installed_file_is_what_the_importer_writes(importer, rows):
    built, audit, sidecar = importer.build()
    importer.check(built, audit, sidecar)
    assert [dict(zip(importer.FIELDS, row, strict=True)) for row in built] == rows
    assert read(PACKAGE / "audit.csv") == audit
    assert read(SIDECAR) == sidecar


def test_every_entry_is_accounted_for(rows):
    audit = read(PACKAGE / "audit.csv")
    numbered = [item for item in audit if re.match(r"\d", item["Entry"])]
    assert Counter(item["Status"] for item in numbered) == {"installed": 1952, "blank in the book": 7}
    assert len(rows) == 2805 and len({row["Entry_Key"] for row in rows}) == 2805
    assert sum(len(item["Entry_Keys"].split()) for item in audit) == 2805
    # the numbers run on from page to page, and start again at 1 where a new section begins
    numbers = {page: set() for page in range(130)}
    for item in numbered:
        page, number = re.match(r"(\d+):(\d+)", item["Entry"]).groups()
        numbers[int(page)].add(int(number))
    for page in range(1, 130):
        assert numbers[page], page
        for number in numbers[page]:
            assert number == 1 or number - 1 in numbers[page] | numbers[page - 1], (page, number)
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["installed_rows"] == 2805 and manifest["index_lines"] == 2201


def test_rows_name_the_place_in_the_book_and_the_village(rows):
    for row in rows:
        assert re.fullmatch(KEY + r"\[p\. (?:\d+, entry \d+[a-e]?|xvii?|169|170)\]", row["Source"]), row
        assert row["Language_ID"] == "DewasDoneDanuwar"
        assert "dialect:DewasDoneDanuwar:danuwar_rai_phaparbari:Phaparbari" in row["Tags"].split()
        assert not re.search(r"\((?:n|v|aj|av|intr|tr|caus)\.\)", row["Gloss"]), row
    verbs = [row for row in rows if "verb" in row["Tags"].split()]
    assert len(verbs) > 800 and all(row["Gloss"].startswith("to ") for row in verbs if not row["Variant_Of_Key"])


def test_links_have_one_kind_and_lead_somewhere(rows):
    keys = {row["Entry_Key"] for row in rows}
    words = keys.union(*(column(ROOT / f"data/other/forms/{stem}.csv", 10) for stem in OTHER_BOOKS))
    records = set().union(*(column(path) for path in (ROOT / "data/other/params").glob("*.csv")))
    turner = column(ROOT / "data/cdial/params.csv")
    kinds = Counter()
    for row in rows:
        kind = [name for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys") if row[name]]
        assert len(kind) <= 1, row
        kinds.update(kind)
        number = row["Parameter_ID"]  # 5599-2 is a section of 5599, and e61 one of the sets that Jambu added to Turner's
        assert not number or number in records or number.split("-")[0] in turner, row
        assert not row["Borrowed_From_Key"] or "loanword" in row["Tags"].split(), row
        assert not row["Variant_Of_Key"] or row["Variant_Of_Key"] in keys, row
        for target in filter(None, (row["Borrowed_From_Key"], *row["Derivation_Parent_Keys"].split("|"))):
            assert target in words or target.startswith("id:") and (target[3:] in records or target[3:].split("-")[0] in turner), row
        # The book names no origins: each link has the version of Claude that found it, after the dictionary or article that supports it.
        assert bool(row["Link_Source"]) == bool(set(kind) - {"Variant_Of_Key"}), row
        assert not row["Link_Source"] or re.fullmatch(
            rf"(?:(?:CDIAL\[\d+[a-z]?\]|(?:turner1931|platts1884|mcgregor|sen1971bengali)\[p\. \d+\]);)?{CLAUDE}", row["Link_Source"]), row
    assert kinds == {"Parameter_ID": 1369, "Derivation_Parent_Keys": 799, "Borrowed_From_Key": 275, "Variant_Of_Key": 62}


def test_links_to_own_sets_stand_in_the_sidecar(importer, rows):
    """hengaabaa 'to break down the lumps in a field' belongs to hẽgā 'harrow', pharhyaa 'sari' to phariyā 'skirt'."""
    sets = {number for path in (ROOT / "data/cognate-sets").glob("*.csv") if not path.stem.endswith("-words") for number in column(path)}
    address = {importer.mint_id(importer.fingerprint({}, row["Entry_Key"]), f"{importer.STEM}-{line}", set()): row
               for line, row in enumerate(rows)}
    links = {address[link["Form_ID"]]["Form"]: link for link in read(SIDECAR)}
    assert {form: link["Etymon_ID"] for form, link in links.items()} == {"hengaabaa": "j167", "pharhyaa": "j233"}
    for link in links.values():
        row = address[link["Form_ID"]]
        assert link["Etymon_ID"] in sets and link["Kind"] == "reflex" and link["Source"] == CLAUDE, link
        assert not any(row[name] for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Link_Source")), row


def test_known_words(rows):
    by_form = {}
    for row in rows:
        by_form.setdefault((row["Form"], row["Gloss"]), row)
    assert by_form["haatthi", "elephant"]["Parameter_ID"] == "14039"
    assert by_form["pasal", "shop"]["Parameter_ID"] == "8824"
    assert by_form["baajaar", "market"]["Borrowed_From_Key"] == "id:n314"
    assert by_form["haajaar", "thousand"]["Borrowed_From_Key"] == "id:loan-munda-hazar"
    assert by_form["uttar", "north"]["Borrowed_From_Key"] == "id:1767"
    assert by_form["paNydaa", "road"]["Parameter_ID"] == "7753"
    tonight = next(row for row in rows if row["Gloss"] == "tonight")
    assert len(tonight["Derivation_Parent_Keys"].split("|")) == 2
    assert next(row for row in rows if row["Entry_Key"] == f"{KEY}:p43:e4:1")["Notes"] == "The Devanagari part has “ThaaNu”."


@pytest.mark.parametrize("form, spelled", [
    ("paNydaa", "paĩdā"), ("bhaNwri", "bʰaũri"), ("kawwaa", "kauvā"), ("dayaalu", "dayālu"), ("hawhe", "havʰe"),
    ("ukharwhaa", "ukʰarvʰā"), ("sunghabaa", "suŋʰabā"), ("phin.gabaa", "pʰingabā"), ("gaaraanggurung", "gārāŋguruŋ"),
    ("ThaauN", "ṭʰāũ"), ("kiNcbaa", "kĩcbā"),
])
def test_spelling(form, spelled):
    converted = Tokenizer(str(ROOT / "conversion/rai-kuegler.txt"))(form, column="IPA")
    assert unicodedata.normalize("NFC", converted.replace(" ", "")) == spelled


def test_no_letter_is_without_a_rule(rows):
    profile = Tokenizer(str(ROOT / "conversion/rai-kuegler.txt"))
    letters = {part for row in rows for part in re.split(r"[- .]", row["Form"]) if part}
    assert not [form for form in letters if "�" in profile(form, column="IPA")]


def test_source_words_of_the_loans_name_their_page(rows):
    with open(ROOT / "data/other/params/20270101-nepal-loan-donors.csv", encoding="utf-8", newline="") as stream:
        lines = list(csv.reader(stream))
    used = {row["Borrowed_From_Key"].removeprefix("id:") for row in rows}
    for line in lines:
        assert len(line) == 5 and line[0].startswith("loan-nepal-") and line[1] == "H"
        assert re.fullmatch(r"platts1884\[p\. \d+, s\.v\. .+\]", line[4]), line
    assert {line[0] for line in lines} <= used
