"""Thalho's dictionary of Gadap near Karachi (2018), installed on 2027-01-02: Jadgali, Lasi, Sindhi and Balochi.

Its importer shares the module of the five books in test_sla_books_2027.py. The name of this file has no word of the
author, because audit_source_ingestions.py counts a test file for every source that has a word of its name, and two
other sources are by the same author. Nothing here needs rebuilt tables.
"""
import csv
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

import pytest
from segments.tokenizer import Tokenizer

import tags
from source_meta import SourceMeta

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/thalho_gadap_2018"
STEM, SOURCE, CLAUDE = "20270102-thalho-gadap", "thalho2018", "claude-opus-5-6"
# The sources whose words are named as the lenders of some loans, and their files.
LENDING = {"callewaert2009": ["20261231-callewaert-bhakti"], "sen1971bengali": ["20261231-sen-bengali"],
           "cheung2007ediv": ["20261025-cheung-ediv"], "keed2018": ["20260912-keed"],
           "grierson-lsi1928": ["20260813-grierson-lsi"], "kholosi": ["20220913-kholosi"],
           "steingass1892": ["20270101-steingass-persian"], "mewaram1910": ["20261231-mewaram-sindhi"],
           "platts1884": ["20261231-platts-urdu", "20261231-platts-urdu-persoarabic"], SOURCE: [STEM]}


@cache
def rows():
    with (FORMS / f"{STEM}.csv").open(encoding="utf-8", newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


def table(path, **options):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, **options))


@cache
def words():
    return table(PACKAGE / "words.tsv", delimiter="\t", quoting=csv.QUOTE_NONE)


def find(form, language=None):
    return [row for row in rows().values() if row[2] == form and language in (None, row[0])]


def first_column(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row[0] for row in csv.reader(stream)}


def test_importer_rebuilds_the_installed_files(monkeypatch):
    path = PACKAGE / "import_source.py"
    spec = importlib.util.spec_from_file_location("gadap_import_source", path)
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    shared = sys.modules["sindh_sources"]
    built = []

    def compare(stem, here, name, new, audit, *, install, **options):
        summary = shared.finish(stem, here, name, new, audit, install=False, **options)
        assert [{k: v for k, v in item.items() if k[0] != "_"} for item in audit] == shared.read_jsonl(
            here / f"{name}-audit.jsonl")
        assert summary == json.loads((here / f"{name}-manifest.json").read_text(encoding="utf-8"))
        assert shared.sample(new, audit, options["seed"]) == json.loads(
            (here / f"{name}-sample.json").read_text(encoding="utf-8"))
        built.append((stem, *(summary[name] for name in ("source_records", "installed_rows", "inherited", "borrowed"))))
        return summary

    monkeypatch.setattr(sys, "argv", ["import_source.py"])
    assert importer.main(finish=compare) == list(rows().values())
    assert built == [(STEM, 1009, 992, 374, 101)]


def test_rows_use_registered_languages_dialects_tags_and_references():
    languages = {item["ID"] for item in table("cldf/languages.csv")}
    dialects = {item["Tag"]: item for item in table("cldf/dialects.csv")}
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    allowed = tags.GRAMMATICAL_TAGS | tags.GENDER_TAGS | {"loanword", "uncertain"}
    with (FORMS / f"{STEM}.csv").open(encoding="utf-8", newline="") as stream:
        assert sum(1 for _ in csv.reader(stream)) == len(rows()) == 992
    assert {len(row) for row in rows().values()} == {16}
    assert set(SourceMeta([FORMS / f"{STEM}.yaml"]).sources) == {SOURCE}
    assert re.search(rf"^@book\{{{SOURCE},$", bibliography, re.M) and re.search(rf"^@misc\{{{CLAUDE},$", bibliography, re.M)
    for key, row in rows().items():
        assert row[0] in languages and row[2] and row[3]
        assert re.fullmatch(rf"{SOURCE}\[pp?\. \d[\d, –]*\]", row[7]), row[7]
        assert {parent for parent in [row[11], *row[13].split("|")] if parent} <= rows().keys() - {key}
        for tag in row[14].split():
            if tag.startswith("dialect:"):
                place = dialects[tag]
                assert place["Language_ID"] == row[0] and place["Latitude"] and place["Longitude"] and place["Location"], tag
            else:
                assert tag in allowed or tag.startswith("loan:"), tag


def test_text_has_no_open_brackets_or_editors_marks():
    for row in rows().values():
        for text in (row[3], row[6], row[9]):
            for opening, closing in ("()", "[]", "“”"):
                assert text.count(opening) == text.count(closing), (row[10], text)
            assert not re.search(r"\?\?|``|''|\\|_|[<>^{}|]|^[,;.) ]|[,;(]$|  ", text), (row[10], text)


def test_a_word_is_one_row_with_all_its_dialects():
    """The same word with the same meaning stands once for each language, and only Lasi has no dialect here."""
    seen = Counter((row[0], *row[2:5]) for row in rows().values())
    assert not [word for word, times in seen.items() if times > 1]
    assert {row[0] for row in rows().values() if "dialect:" not in row[14]} == {"lasi"}


def test_every_letter_has_a_sound():
    profile = Tokenizer(str(ROOT / "conversion/sindhi-books.txt"))
    spelled = {}
    for row in rows().values():
        form = profile(unicodedata.normalize("NFC", row[2]), column="IPA").replace(" ", "").replace("#", " ")
        assert form and "\ufffd" not in form and not re.search("[čšžɗδ]", form), (row[10], row[2], form)
        spelled[row[2]] = unicodedata.normalize("NFC", form)
    assert [spelled[form] for form in ("uččʰaṇ", "žān", "sō̃t", "pašk", "rēl gāɗī")] == [
        "uccʰaṇ", "źān", "sō̃t", "paśk", "rēl gāᶑī"]


def test_readings_follow_the_sindhi_letters():
    """Each letter of the print has its sound in the reading. This found a wrong letter that two readings had missed."""
    letters = {"ک": "kʰ", "ڪ": "k", "ٻ": "ɓ", "ڄ": "ʄ", "ڳ": "ɠ", "ڏ": "ɗ", "ڦ": "pʰ", "ٿ": "tʰ", "ٺ": "ṭʰ", "ڇ": "čʰ", "ڀ": "bʰ",
               "ڌ": "dʰ", "ڍ": "ḍʰ", "ٽ": "ṭ", "ڊ": "ḍ", "ڻ": "ṇ", "ڙ": "ṛ", "ڃ": "ñ", "ش": "š", "ژ": "ž", "خ": "x", "غ": "ɣ", "ف": "f",
               "ق": "q", "ح": "h", "ج": "j", "چ": "č", "پ": "p", "ب": "b", "ت": "t", "د": "d", "ر": "r", "س": "s", "ز": "z", "ل": "l", "م": "m"}
    different = {}
    for line in words():
        if line["Not_Installed"] or not line["Printed"] or ", " in line["Printed"]:
            continue
        for letter, sound in letters.items():
            if letter in line["Printed"] and sound not in line["Reading"]:
                different[line["Reading"]] = letter
                assert "rinted with" in line["Note"], line
    assert different == {"žānt": "ز", "manīgān": "ت"}


def test_no_page_of_the_dictionary_is_passed_over():
    """Fifteen pages were at first, because both readings went through the words that were typed already."""
    pages = {int(page) for line in words() for page in line["Page"].split(", ")}
    # Stories, verses and names of places; ṇ and hamza begin no word of Gadap.
    assert set(range(38, 150)) - pages == {122, 123, 124, 125, 130, 131, 132, 140, 147}
    assert {page for page in pages if page < 38} == {13, 14, 33, 34, 35}  # the introductions


def test_origins_are_entries_words_of_a_source_or_lenders():
    links = {link["Entry_Key"]: link for link in table(PACKAGE / "links.csv")}
    loans = {loan["Entry_Key"]: loan for loan in table(PACKAGE / "loans.csv")}
    assert len(links) == 374 + 101 and len(loans) == 187 and not links.keys() & loans.keys()
    turner = first_column(ROOT / "data/cdial/params.csv")
    others = set().union(*(first_column(path) for path in (ROOT / "data/other/params").glob("*.csv")))
    lenders, kinds = Counter(), Counter()
    for key, row in rows().items():
        named, link, loan = row[14].split(), links.get(key), loans.get(key)
        assert bool(link or loan) == bool(row[1] or row[12] or "loanword" in named), key
        if not (link or loan):
            continue
        lender = (link or loan)["Borrowed_From"]
        assert not row[11] and not row[13], key
        assert ("uncertain" in named) or not (lender or link["Parameter_ID"]).endswith("?"), key
        if lender:
            assert not row[1] and {"loanword", f"loan:{lender.removesuffix('?')}"} <= set(named), key
            assert row[9].endswith((link or loan)["Why_Borrowed"]) and (link or loan)["Why_Borrowed"], key
            lenders[lender.removesuffix("?")] += 1
        if loan:
            assert row[12] == loan["Source_Word"]
            continue
        entry = link["Parameter_ID"].removesuffix("?")
        assert (row[12] in ("", f"id:{entry}")) if lender else (row[1] == entry and not row[12] and "loanword" not in named), key
        if entry:
            number = re.fullmatch(r"(\d+[a-z]?)(-\d+[a-z]?)?", entry)
            assert number[1] in turner if number else entry in others, key
            kinds[row[0], "loan" if lender else "Turner" if number else "Iranian"] += 1
    assert lenders == {"Persian": 132, "Arabic": 56, "Urdu": 28, "Sindhi": 26, "English": 23, "Balochi": 22, "Portuguese": 1}
    # A word of Sindhi, Jadgali or Lasi is inherited from an entry of Turner, one of Balochi from an Iranian one.
    assert {kind: count for kind, count in kinds.items() if kind[1] != "loan"} == {
        ("S", "Turner"): 199, ("Zadj", "Turner"): 115, ("lasi", "Turner"): 13, ("Bal", "Iranian"): 47}


@pytest.mark.parametrize("prefix", LENDING)
def test_the_source_words_of_loans_are_rows(prefix):
    """The build drops the link to a word that it does not find, without an error."""
    wanted = {loan["Source_Word"] for loan in table(PACKAGE / "loans.csv") if loan["Source_Word"].split(":")[0] == prefix}
    found = set()
    for stem in LENDING[prefix]:
        with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
            found |= wanted & {row[10] for row in csv.reader(stream) if len(row) > 10}
    assert wanted and found == wanted


def test_all_lending_sources_are_checked():
    assert {loan["Source_Word"].split(":")[0] for loan in table(PACKAGE / "loans.csv")} == set(LENDING)


def test_every_link_names_who_stands_behind_it():
    for key, row in rows().items():
        named = row[15]
        assert bool(named) == bool(row[1] or any(row[11:14])), key
        if not named:
            continue
        if row[9].endswith("The book calls it a Balochi word") or (row[11] and re.search(r":\d+:2$", key)):
            assert named == row[7], key  # the book's own statement
        elif row[11]:
            assert named == f"{row[7]};{CLAUDE}", key
        elif number := re.fullmatch(r"(?:id:)?(\d+[a-z]?)(-\d+[a-z]?)?", row[1] or row[12]):
            assert named == f"CDIAL[{number[1]}];{CLAUDE}", key
        else:
            assert named == CLAUDE or (row[0] == "Bal" and re.fullmatch(rf"[^;]+\[[^]]+\](;[^;]+)*;{CLAUDE}", named)), key
    assert sum(row[15] == row[7] for row in rows().values()) > 20


def test_varieties():
    languages = {"Gadap": "S", "Jokhia": "S", "Khaskheli": "S", "Kohistani": "S", "Lari": "S", "Lasi": "lasi", "Jadgali": "Zadj",
                 "Wadhela Baloch": "Zadj", "Balochi": "Bal", "Balochi of Kech": "Bal"}
    spoken = Counter()
    for line in words():
        if not line["Not_Installed"]:
            for name in line["Variety"].split(", "):
                spoken[name] += 1
                assert rows()[f"{SOURCE}:{line['Number']}"][0] == languages[name], line
    assert spoken == {"Gadap": 268, "Jokhia": 31, "Khaskheli": 14, "Kohistani": 84, "Lari": 65, "Lasi": 28, "Jadgali": 193,
                      "Wadhela Baloch": 70, "Balochi": 339, "Balochi of Kech": 2}


def test_jadgali_of_gadap():
    """Jadgali has cʰ where Sindhi has tʰ: in 'to rise', and in the word that marks the present tense, Sindhi tʰō."""
    rising = [row for row in rows().values() if row[2] in ("uččʰaṇ", "uččʰī")]
    assert {(row[0], row[2]) for row in rising} == {(name, form) for name in ("Zadj", "S", "lasi") for form in ("uččʰaṇ", "uččʰī")}
    assert {row[1] for row in rising if not row[11]} == {"1900-2"}
    present = [row for row in rows().values() if row[0] == "Zadj" and row[3].startswith("marks the present tense")]
    assert {row[2] for row in present} == {"čʰō", "čʰī", "sō", "tō"} and {row[1] for row in present} == {"13768"}


def test_what_is_left_out_says_why():
    assert Counter(line["Not_Installed"] for line in words() if line["Not_Installed"]) == {
        "a sentence": 8, "an echo word": 6, "a saying": 1, "the name of a clan": 1, "a word whose meaning the book does not say": 1}
