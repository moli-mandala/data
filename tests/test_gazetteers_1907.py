"""The words in four Gazetteers of Baluchistan (1907), installed on 2027-01-02: Lasi, Jatki, Khetrani, Pashto, Waneci, Brahui.

Their importer shares the module of the five books in test_sla_books_2027.py. The name of this file leaves out Balochistan,
because audit_source_ingestions.py counts a test file for every source that has a word of its name, and Brohi's thesis of
2012 is about Balochistan too. Nothing here needs rebuilt tables.
"""
import csv
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

from segments.tokenizer import Tokenizer

import cognate_sets
import loan_sources
from source_meta import SourceMeta

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/balochistan_gazetteers_1907"
STEM, SOURCE, CLAUDE = "20270102-balochistan-gazetteers", "balochistan-gazetteers1907", "claude-opus-5-6"
PASHTO = {"Psht", "wne", "Bal", "Brahui"}  # kh and gh are x and ɣ here, and kʰ and gʰ in the Indo-Aryan languages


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


def first_column(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row[0] for row in csv.reader(stream)}


def test_importer_rebuilds_the_installed_files(monkeypatch):
    path = PACKAGE / "import_source.py"
    spec = importlib.util.spec_from_file_location("gazetteers_import_source", path)
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    books, shared = sys.modules["sindhi_books"], sys.modules["sindh_sources"]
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

    monkeypatch.setattr(books, "finish", compare)
    monkeypatch.setattr(sys, "argv", ["import_source.py"])
    assert importer.main() == list(rows().values())
    assert built == [(STEM, 2703, 2703, 800, 221)]


def test_rows_use_registered_languages_dialects_tags_and_references():
    languages = {item["ID"] for item in table("cldf/languages.csv")}
    dialects = {item["Tag"]: item for item in table("cldf/dialects.csv")}
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    with (FORMS / f"{STEM}.csv").open(encoding="utf-8", newline="") as stream:
        assert sum(1 for _ in csv.reader(stream)) == len(rows()) == 2703
    assert {len(row) for row in rows().values()} == {16}
    assert set(SourceMeta([FORMS / f"{STEM}.yaml"]).sources) == {SOURCE}
    assert re.search(rf"^@book\{{{SOURCE},$", bibliography, re.M) and re.search(rf"^@misc\{{{CLAUDE},$", bibliography, re.M)
    volume = rf"{SOURCE}\[vol\. (II|III|VI|VIII), pp?\. \d+(, \d+)*\]"
    for key, row in rows().items():
        assert row[0] in languages and row[2] and row[3]
        assert re.fullmatch(rf"{volume}(;{volume})*", row[7]), row[7]
        assert {parent for parent in [row[11], *row[13].split("|")] if parent} <= rows().keys() - {key}
        for tag in row[14].split():
            if tag.startswith("dialect:"):
                place = dialects[tag]
                assert place["Language_ID"] == row[0] and place["Latitude"] and place["Longitude"] and place["Location"], tag
            else:
                assert tag in {"multiword-expression", "loanword", "uncertain"} or tag.startswith("loan:"), tag


def test_text_has_no_open_brackets_or_editors_marks():
    for row in rows().values():
        for text in (row[2], row[3], row[9]):
            for opening, closing in ("()", "[]", "“”"):
                assert text.count(opening) == text.count(closing), (row[10], text)
            assert not re.search(r"\?\?|``|''|\\|_|[<>^{}|]|^[,;.) ]|[,;(]$|  ", text), (row[10], text)


def test_a_word_is_one_row_with_all_its_places():
    """Two volumes often print the same word. With the same meaning it stands once for each language."""
    seen = Counter((row[0], *row[2:5]) for row in rows().values())
    assert not [word for word, times in seen.items() if times > 1]
    assert sum(";" in line["Page"] for line in words()) > 100


def test_every_letter_has_a_sound():
    profiles = {name: Tokenizer(str(ROOT / f"conversion/gazetteers-{name}.txt")) for name in ("indo-aryan", "pashto")}
    sounds = {}
    for row in rows().values():
        profile = profiles["pashto" if row[0] in PASHTO else "indo-aryan"]
        form = profile(unicodedata.normalize("NFC", row[2]), column="IPA").replace(" ", "").replace("#", " ")
        assert form and "\ufffd" not in form, (row[10], row[2], form)
        sounds[row[0], row[2]] = unicodedata.normalize("NFC", form)
    # The same letters are other sounds in the two groups, and a loan may keep the sound of its source.
    assert {word: sounds[word] for word in (
        ("lasi", "khat"), ("lasi", "káro pánri"), ("khet", "gangi"), ("srk", "kharíf"),
        ("Psht", "ghwa"), ("Psht", "t̲saj"), ("Psht", "kanrae"), ("Psht", "angúr"))} == {
        ("lasi", "khat"): "kʰat", ("lasi", "káro pánri"): "kāro pāṇi", ("khet", "gangi"): "gaŋgi", ("srk", "kharíf"): "xarīf",
        ("Psht", "ghwa"): "ɣva", ("Psht", "t̲saj"): "ʦaj", ("Psht", "kanrae"): "kaṇay", ("Psht", "angúr"): "angūr"}


def test_the_pages_are_those_of_the_lists():
    pages = defaultdict(set)
    for line in words():
        for place in line["Page"].split("; "):
            volume, numbers = place.split(" ")[0], place.split(" ", 1)[1]
            pages[volume] |= {int(number) for number in numbers.split(", ")}
    assert pages["II"] == {71, *range(357, 370), *range(375, 401)}  # Loralai: pp. 370-374 are on other matters
    assert pages["III"] == set(range(321, 370))  # Sibi
    assert pages["VI"] == set(range(243, 259))  # Kachhi
    assert set(range(211, 216)) <= pages["VIII"]  # Las Bela has its list there, and words in the text from p. 64 on


def test_origins_are_entries_words_of_a_source_or_lenders():
    links = {link["Entry_Key"]: link for link in table(PACKAGE / "links.csv")}
    loans = {loan["Entry_Key"]: loan for loan in table(PACKAGE / "loans.csv")}
    assert len(links) == 800 + 221 and len(loans) == 478 and not links.keys() & loans.keys()
    turner, dedr = (first_column(ROOT / f"data/{name}/params.csv") for name in ("cdial", "dedr"))
    others = set().union(*(first_column(path) for path in (ROOT / "data/other/params").glob("*.csv")))
    own = {entry["ID"] for entry in cognate_sets.live()}
    lenders, kinds = Counter(), Counter()
    for key, row in rows().items():
        named, link, loan = row[14].split(), links.get(key), loans.get(key)
        assert bool(link or loan) == bool(row[1] or row[12] or "loanword" in named), key
        if not (link or loan):
            continue
        lender = (link or loan)["Borrowed_From"]
        assert not row[11] and not row[13], key
        assert ("uncertain" in named) == (lender or link["Parameter_ID"]).endswith("?"), key
        if lender:
            assert not row[1] and {"loanword", f"loan:{lender.removesuffix('?')}"} <= set(named), key
            assert row[9].endswith((link or loan)["Why_Borrowed"]) and (link or loan)["Why_Borrowed"], key
            lenders[lender.removesuffix("?")] += 1
        if loan:
            assert row[12] == loan["Source_Word"]
            continue
        entry = link["Parameter_ID"].removesuffix("?")
        assert (row[12] in ("", f"id:{entry}")) if lender else (row[1] == entry and not row[12] and "loanword" not in named), key
        if not entry:
            continue
        number = re.fullmatch(r"(\d+[a-z]?)(-\d+[a-z]?)?", entry)
        assert number[1] in turner if number else entry in dedr | others | own, key
        if not lender:
            assert link["Same_Word"], key  # the word of a sister language that shows it
            kinds[row[0], "Turner" if number else "DEDR" if entry in dedr else "other"] += 1
    assert lenders == {"Persian": 325, "Indo-Aryan": 183, "Arabic": 110, "Hindi": 30, "Balochi": 18, "Siraiki": 16, "Pashto": 6,
                       "Sindhi": 6, "Sanskrit": 3, "Panjabi": 1, "Urdu": 1}
    # A word of an Indo-Aryan language is inherited from an entry of Turner or from one that he lacks, one of Pashto or
    # Waneci from an Iranian one, and one of Brahui from one of the Dravidian Etymological Dictionary.
    assert kinds == {("lasi", "Turner"): 228, ("srk", "Turner"): 267, ("srk", "other"): 3, ("khet", "Turner"): 139,
                     ("khet", "other"): 1, ("S", "Turner"): 53, ("Psht", "other"): 94, ("wne", "other"): 5, ("Brahui", "DEDR"): 10}


def test_the_source_words_of_loans_are_rows():
    loan_sources.check(table(PACKAGE / "loans.csv"))


def test_every_link_names_who_stands_behind_it():
    works = Counter()
    for key, row in rows().items():
        assert bool(row[15]) == bool(row[1] or any(row[11:14])), key
        if not row[15]:
            continue
        *named, version = row[15].split(";")
        assert version == CLAUDE, key  # the books give no origins
        number = re.fullmatch(r"(?:id:)?(\d+[a-z]?)(-\d+[a-z]?)?", row[1] or row[12])
        if number:
            assert named[0] == f"CDIAL[{number[1]}]", key
        elif row[11]:
            assert named == row[7].split(";"), key
        elif re.fullmatch(r"d\d+", row[1]):
            assert named == [f"dedr[entry {row[1][1:]}]"], key
        works.update(work.split("[")[0] for work in named)
    # The works that the reasons in links.csv cite with a page.
    cited = {"jukes1900jatki": 13, "singh": 8, "mewaram1910": 6, "platts1884": 4, "mcgregor": 1}
    assert {work: works[work] for work in cited} == cited


def test_varieties():
    languages = {"Lasi": "lasi", "Khetrani": "khet", "Waneci": "wne", "Brahui": "Brahui", "Balochi": "Bal"}
    spoken = Counter()
    for line in words():
        row = rows()[f"{SOURCE}:{line['Number']}"]
        places = line["Variety"].split(", ")
        for name in places:
            spoken[name] += 1
            language = languages.get(name) or ("Psht" if name.startswith("Pashto of ") else
                                               "S" if name == "Jatki of Nasirabad" else "srk")
            assert row[0] == language, line
        assert sum(tag.startswith("dialect:") for tag in row[14].split()) == sum(name not in languages for name in places)
    assert spoken == {
        "Lasi": 421, "Khetrani": 263, "Waneci": 61, "Brahui": 180, "Balochi": 11, "Jatki of Sibi": 368, "Jatki of Kachhi": 275,
        "Jatki of Nasirabad": 122, "Pashto of Loralai": 514, "Pashto of Sibi": 380, "Pashto of Shahrig": 112,
        "Pashto of Kohlu": 80, "Pashto of Sangan": 69, "Pashto of Kowas": 50, "Pashto of Bori": 45, "Pashto of Musa Khel": 39,
        "Pashto of Duki": 29, "Pashto of Sanjawi": 26, "Pashto of Harnai": 15}


def test_the_form_is_the_printed_word():
    """Without the capital, and without the noun that the book puts in brackets behind two adjectives and verbs."""
    for line in words():
        form = rows()[f"{SOURCE}:{line['Number']}"][2]
        if "(" in line["Printed"]:
            assert line["Printed"].lower().startswith(f"{form} (") and line["Note"], line
        else:
            assert form == line["Printed"].lower(), line
