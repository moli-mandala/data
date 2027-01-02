"""Five books in Sindhi installed on 2027-01-01: on Jatki, on the speech of Sibi, on Lari and Kachchhi, on Sindhi in
Balochistan, and on the words of Sindh's coast.

One file for the five, because their importers share ``raw_data/sindhi_books_2027/sindhi_books.py``. It is named
after the publisher of four of them, the Sindhi Language Authority: audit_source_ingestions.py counts a test file for
every source that has a word of its name. Nothing here needs rebuilt tables.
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

import loan_sources
import tags
from source_meta import SourceMeta

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
RAW = FORMS / "raw_data"

# Package -> (file, citation key, lines of words.tsv, installed rows, inherited words, loans of links.csv, loans of loans.csv).
PACKAGES = {
    "baloch_jatki_2003": ("20270101-baloch-jatki-2003", "baloch2003jatki", 1406, 1399, 683, 40, 113),
    "brohi_sibi_1992": ("20270101-brohi-sibi", "brohi1992sibi", 1815, 1813, 1172, 75, 267),
    "junejo_lari_2008": ("20270101-junejo-lari", "junejo2008", 314, 314, 207, 9, 28),
    "brohi_balochistan_2012": ("20270101-brohi-balochistan", "brohi2012balochistan", 708, 708, 533, 60, 77),
    "thalho_coast_2014": ("20270101-thalho-coast", "thalho2014", 2428, 2417, 1064, 53, 127),
}
STEMS = [stem for stem, *_ in PACKAGES.values()]


def load(path):
    spec = importlib.util.spec_from_file_location("_".join(path.relative_to(RAW).with_suffix("").parts), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def rows(stem):
    with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@cache
def installed():
    return {row[10]: row for stem in STEMS for row in rows(stem)}


def table(path, **options):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, **options))


def words(package):
    return table(RAW / package / "words.tsv", delimiter="\t", quoting=csv.QUOTE_NONE)


def find(key, form):
    """The rows of one source with this reading."""
    return [row for name, row in installed().items() if name.startswith(f"{key}:") and row[2] == form]


@cache
def profile():
    return Tokenizer(str(ROOT / "conversion/sindhi-books.txt"))


def house(form):
    """The form in Jambu's letters, as make_cldf.py writes it."""
    spelled = profile()(unicodedata.normalize("NFC", form), column="IPA")
    return unicodedata.normalize("NFC", spelled.replace(" ", "").replace("#", " "))


@pytest.mark.parametrize("package", PACKAGES)
def test_importer_rebuilds_the_installed_files(package, monkeypatch):
    importer = load(RAW / package / "import_source.py")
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
    stem, _, *counts, loans = PACKAGES[package]
    assert importer.main() == rows(stem)
    assert built == [(stem, *counts)] and len(table(RAW / package / "loans.csv")) == loans


@pytest.mark.parametrize("package", PACKAGES)
def test_rows_use_registered_languages_dialects_tags_and_references(package):
    stem, source, *_ = PACKAGES[package]
    languages = {item["ID"] for item in table("cldf/languages.csv")}
    dialects = {item["Tag"]: item["Language_ID"] for item in table("cldf/dialects.csv")}
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    allowed = tags.GRAMMATICAL_TAGS | tags.GENDER_TAGS | {"loanword", "uncertain"}
    keys = {row[10] for row in rows(stem)}
    assert len(keys) == len(rows(stem)) and {len(row) for row in rows(stem)} == {16}
    assert set(SourceMeta([FORMS / f"{stem}.yaml"]).sources) == {source}
    assert re.search(rf"^@book\{{{source},$", bibliography, re.M)
    for row in rows(stem):
        assert row[0] in languages and row[2] and row[3]
        assert re.fullmatch(rf"{source}\[pp?\. \d[\d, –]*\]", row[7]), row[7]
        assert {parent for parent in [row[11], *row[13].split("|")] if parent} <= keys
        for tag in row[14].split():
            if tag.startswith("dialect:"):
                assert dialects[tag] == row[0]
            else:
                assert tag in allowed or tag.startswith("loan:"), tag


@pytest.mark.parametrize("stem", STEMS)
def test_text_has_no_open_brackets_or_editors_marks(stem):
    for row in rows(stem):
        for text in (row[3], row[6], row[9]):
            for opening, closing in ("()", "[]", "“”"):
                assert text.count(opening) == text.count(closing), (row[10], text)
            assert not re.search(r"\?\?|``|''|\\|_|[<>^{}|]|^[,;.) ]|[,;(]$|  ", text), (row[10], text)


@pytest.mark.parametrize("stem", STEMS)
def test_a_word_is_one_row_with_all_its_dialects(stem):
    """The same word with the same meaning stands once for each language; without a dialect it is a row of its own."""
    seen = Counter((row[0], *row[2:5], "dialect:" in row[14]) for row in rows(stem))
    assert not [word for word, times in seen.items() if times > 1]


@pytest.mark.parametrize("stem", STEMS)
def test_the_profile_knows_every_letter(stem):
    for row in rows(stem):
        form = house(row[2])
        assert form and "\ufffd" not in form and not re.search("[čšžɗδ]", form), (row[10], row[2], form)


def test_readings_in_jambus_letters():
    # ڏ is the retroflex implosive, δ is ذ or a soft ڌ; č š ž are written c ś ź.
    assert [house(form) for form in ("ɗaz", "ɠēδū̃", "čʰāɬī", "šālō", "mẽžo", "ʄero")] == [
        "ᶑaz", "ɠēðū̃", "cʰāɬī", "śālō", "mẽźo", "ʄero"]


@pytest.mark.parametrize("package", PACKAGES)
def test_readings_follow_the_sindhi_letters(package):
    """ک and ڪ, and the letters of the implosives, are easily mixed up in these scans and in the typefaces of the books."""
    letters = {"ک": "kʰ", "ٻ": "ɓ", "ڄ": "ʄ", "ڳ": "ɠ", "ڦ": "pʰ", "ٿ": "tʰ", "ٺ": "ṭʰ", "ڇ": "čʰ", "ڀ": "bʰ", "ڻ": "ṇ",
               "ڙ": "ṛ", "ش": "š", "ل": "[lɬ]"}
    for line in words(package):
        if line["Not_Installed"] or not line["Printed"] or len(line["Printed"].split(", ")) > 1:
            continue
        for letter, reading in letters.items():
            assert letter not in line["Printed"] or re.search(reading, line["Reading"]), (line, letter)


def test_origins_are_entries_or_lenders():
    with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
        turner = {row[0] for row in csv.reader(stream)}
    lenders, beside_turner = Counter(), set()
    for package, (stem, _, _, _, inherited, borrowed, loans) in PACKAGES.items():
        origin = {link["Entry_Key"]: link for name in ("links", "loans") for link in table(RAW / package / f"{name}.csv")}
        assert len(origin) == inherited + borrowed + loans
        # Nothing else has an origin. A form takes that of its word and has no line.
        assert {row[10] for row in rows(stem) if row[1] or "loanword" in row[14].split()} == set(origin)
        for key, link in origin.items():
            row, lender = installed()[key], link["Borrowed_From"]
            named = row[14].split()
            assert not row[11] and ("uncertain" in named or not (lender or link["Parameter_ID"]).endswith("?"))
            if lender:
                assert not row[1] and link["Why_Borrowed"] and row[9].endswith(link["Why_Borrowed"])
                assert {"loanword", f"loan:{lender.removesuffix('?')}"} <= set(named)
                assert row[12] in ((link["Source_Word"],) if "Source_Word" in link else ("", f"id:{link['Parameter_ID']}"))
                lenders[lender.removesuffix("?")] += 1
            else:
                number = link["Parameter_ID"].removesuffix("?")
                assert row[1] == number and not row[12] and "loanword" not in named
                if number.split("-")[0] not in turner:
                    beside_turner.add(number)
    assert set(lenders) == {
        "Arabic", "Balochi", "Brahui", "English", "Gujarati", "Hindi", "Pashto", "Persian", "Portuguese", "Sanskrit", "Siraiki",
        "Urdu"}
    assert beside_turner == {"e41", "e54"}  # Indo-Aryan words that Turner lacks and Jambu has as entries


@pytest.mark.parametrize("package", PACKAGES)
def test_the_source_words_of_loans_are_rows(package):
    loan_sources.check(table(RAW / package / "loans.csv"))


def test_every_link_names_who_stands_behind_it():
    """The books give no origins: a link is Claude's, and Turner or the book supports it. What has no link names nobody."""
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    claude = "claude-opus-5-6"
    assert re.search(rf"^@misc\{{{claude},$", bibliography, re.M)
    for key, row in installed().items():
        named = row[15]
        assert bool(named) == bool(row[1] or any(row[11:14])), key
        if key.startswith("brohi1992sibi:") and row[12] and "as Brohi says" in row[9]:  # he names the lender
            assert named.startswith(f"{row[7]};"), key
            named = named.removeprefix(f"{row[7]};")
        if row[11]:
            assert named == (row[7] if key.endswith(":2") else f"{row[7]};{claude}"), key
        elif named and (number := re.fullmatch(r"(?:id:)?(\d+[a-z]?)(-\d+[a-z]?)?", row[1] or row[12])):
            assert named == f"CDIAL[{number[1]}];{claude}", key
        else:
            assert named in ("", claude), key


def test_origins_name_the_section_of_an_entry():
    """Where Turner's entry has sections, words of one shape stand under the same one in all five books."""
    sections = {}
    for row in installed().values():
        if row[1]:
            sections.setdefault((row[1].split("-")[0], row[2]), set()).add(row[1])
    assert not {shape: found for shape, found in sections.items() if len(found) > 1}
    # 'four', 'one', 'to go', 'to hide' and 'there' are not under the plain number, where Prakrit cattārō, ēga, vayai,
    # luppai and ittha stand.
    for key, form, number in (("baloch2003jatki", "čār", "4655-2"), ("baloch2003jatki", "kaṛō", "2462-2"),
                              ("baloch2003jatki", "viñaṇi", "12225-2"), ("brohi1992sibi", "lhikaṇ", "11083-3"),
                              ("baloch2003jatki", "huzē", "1564-3"), ("brohi1992sibi", "hute", "1564-3")):
        assert {row[1] for row in find(key, form) if row[1]} == {number}, form


def test_a_sound_can_show_a_loan():
    """An old l between vowels is r in Sindhi and Lasi, so a word of theirs with l has come from a neighbour; Khetrani keeps l."""
    def origins(key, form):
        return {(row[0], row[1], row[12], *(tag for tag in row[14].split() if tag.startswith("loan:"))) for row in find(key, form)}

    for form, number in (("ɓāl", "9216"), ("ʄālī", "5213"), ("vāl", "11572"), ("kūlo", "3523")):
        assert origins("brohi1992sibi", form) == {("S", "", f"id:{number}", "loan:Siraiki")}, form
    assert origins("brohi2012balochistan", "nolū") == {("S", "", "id:6908", "loan:Siraiki"), ("khet", "6908", "")}
    assert origins("junejo2008", "mar") == {("lasi", "9899", "")}
    # Kachchhi has h or nothing for an old s between vowels: 'garlic' and 'June' are Gujarati.
    assert origins("junejo2008", "lasaṇ") == {("kcch", "", "id:10990", "loan:Gujarati")}
    assert origins("junejo2008", "asāɗ") == {("kcch", "", "id:1473", "loan:Gujarati")}


def test_lasi_has_the_old_words_for_when_and_then():
    """Lasi and the Jadgali of Makran: kar(i) 'when?', jar 'when' and tar 'then' are Sanskrit kárhi, yárhi and tárhi."""
    for key, form, number, spoken in (("brohi1992sibi", "kari", "2910", {"lasi"}), ("brohi1992sibi", "kar", "2910", {"Zadj"}),
                                      ("brohi2012balochistan", "jar", "10429", {"lasi", "Zadj"}),
                                      ("brohi2012balochistan", "tar", "5730", {"lasi", "Zadj"}), ("junejo2008", "tar", "5730", {"lasi"})):
        found = [row for row in find(key, form) if row[3].startswith(("when", "then"))]
        assert {row[0] for row in found} == spoken and {row[1] for row in found} == {number}, form


def test_jatki_of_the_mir_jats():
    """An old s, and h or dh between vowels, is z, zʰ or δ, where Sindhi has h or dʰ."""
    jatki = rows("20270101-baloch-jatki-2003")
    assert {row[0] for row in jatki} == {"jatki_sindh"}
    # 'hare', 'ten', 'twenty' and 'wheat' stand under śaśá, dáśa, viṁśatí and gōdhū́ma.
    assert {form: {row[1].split("-")[0] for row in find("baloch2003jatki", form)} for form in ("sazō", "ɗaz", "vīza", "ɠēδū̃")} == {
        "sazō": {"12357"}, "ɗaz": {"6227"}, "vīza": {"11616"}, "ɠēδū̃": {"4287"}}
    # A form of a word hangs on it: vahō 'he went' on vahaṇ 'to go'.
    (went,) = [row for row in find("baloch2003jatki", "vahō") if row[3] == "he went"]
    assert installed()[went[11]][2:4] == ["vahaṇ", "to go"]
    # The places beside the base of the book are dialects.
    assert Counter(tag.split(":")[3] for row in jatki for tag in row[14].split() if tag.startswith("dialect:")) == {
        "Kachchh": 21, "Garhi%20Khairo": 23, "Usta%20Muhammad": 13, "Golo%20Mir%20Jat": 6, "Sukhyo%20Mir%20Jat": 6}


def test_varieties_of_brohis_book():
    """Jaghdali and Firaki are dialects of Sindhi; the Jadgali of Makran is Jadgali, which Jambu has as Zadjali."""
    spoken = {}
    for line in words("brohi_sibi_1992"):
        if not line["Not_Installed"]:
            row = installed()[f"brohi1992sibi:{line['Number']}"]
            for name in line["Variety"].split(", "):
                spoken.setdefault(name, Counter())[row[0]] += 1
    assert {name: dict(count) for name, count in spoken.items()} == {
        "Firaki": {"S": 1059}, "Jaghdali": {"S": 1031}, "Lari": {"S": 66}, "Utradi": {"S": 48}, "Machki": {"S": 48},
        "Kohistani": {"S": 46}, "Standard Sindhi": {"S": 31}, "Lasi": {"lasi": 87}, "Kachchhi": {"kcch": 66},
        "Khetrani": {"khet": 47}, "Hasniki": {"khet": 14}, "Jadgali of Makran": {"Zadj": 38}, "Dhatki": {"thar": 46},
        "Thari": {"thar": 43}, "Mahrano": {"thar": 5}, "Parkar": {"thar": 5}, "Samroti": {"thar": 5}, "Memoni": {"memoni": 5}}


def test_varieties_of_junejos_book():
    spoken = Counter(name for line in words("junejo_lari_2008") for name in line["Variety"].split(", "))
    assert spoken == {"Kachchhi": 126, "Lasi": 73, "Lari": 58, "Utradi": 36, "Thari": 25, "Vicholi": 6}
    # The plural of 'leg' is ṭangā̃ in the north and ṭangū̃ in Lar.
    (leg,) = find("junejo2008", "ṭang")
    assert leg[1] and leg[14].count("dialect:S:") == 2 and "ṭangā̃ in the north, ṭangū̃ in Lari" in leg[6]


def test_varieties_of_brohis_thesis():
    """Twelve varieties with one form each; the thesis is here only where the book of 1992 has no such form."""
    spoken, earlier = Counter(), set()
    for line in words("brohi_sibi_1992"):
        earlier |= {(name, form, line["Gloss"]) for name in line["Variety"].split(", ") for form in line["Printed"].split(", ")}
    for line in words("brohi_balochistan_2012"):
        language = installed()[f"brohi2012balochistan:{line['Number']}"][0]
        spoken.update((name, language) for name in line["Variety"].split(", "))
        assert not earlier & {(name, form, line["Gloss"]) for name in line["Variety"].split(", ")
                              for form in line["Printed"].split(", ")}, line
    assert spoken == {
        ("Standard Sindhi", "S"): 77, ("Utradi", "S"): 80, ("Machki", "S"): 82, ("Jaghdali", "S"): 56,
        ("Firaki", "S"): 52, ("Khetrani", "khet"): 83, ("Kohistani", "S"): 83, ("Lasi", "lasi"): 79,
        ("Jadgali of Makran", "Zadj"): 78, ("Lari", "S"): 85, ("Kachchhi", "kcch"): 76, ("Thari", "thar"): 77}
    # Lasi and the Jadgali of Makran have a word for 'he' that the other ten lack.
    assert {row[0] for row in find("brohi2012balochistan", "yio") if row[3] == "he, that one"} == {"lasi", "Zadj"}


def test_varieties_of_thalhos_book():
    """The coast, and beside it the Jats, the Kalmati Baloch, two fishing villages of Karachi and the Kachchhi people there."""
    spoken = Counter((name, installed()[f"thalho2014:{line['Number']}"][0]) for line in words("thalho_coast_2014")
                     if not line["Not_Installed"] for name in line["Variety"].split(", "))
    assert spoken == {
        ("Coast", "S"): 2107, ("Jats", "jatki_sindh"): 180, ("Rehri", "S"): 69, ("Kalmati", "S"): 45,
        ("Kachchhi", "kcch"): 28, ("Ibrahim Hyderi", "S"): 16, ("Lari", "S"): 1}


def test_jatki_of_the_coast():
    """The Jats of the creeks talk like the Mir Jats of Baloch's book: z stands where Sindhi has h or jʰ."""
    def jatki(stem):
        found = {}
        for row in rows(stem):
            if row[0] == "jatki_sindh" and row[1]:
                found.setdefault(row[1].split("-")[0], set()).add(row[2])
        return found

    coast, mir = jatki("20270101-thalho-coast"), jatki("20270101-baloch-jatki-2003")
    assert len(coast.keys() & mir.keys()) == 48
    # 'is', 'buffalo', 'grass', 'slaughter!' and 'put!' beside 'to slaughter' and 'to put in'.
    for number, here, there in (("977", "haz", "hazi"), ("9964", "mēz", "mēzi"), ("4471", "gāz", "gāzih"),
                                ("3369", "kuzʰ", "kuzʰaṇ"), ("11759", "vizʰ", "vizʰaṇ")):
        assert here in coast[number] and there in mir[number], number


def test_what_is_left_out_says_why():
    reasons = Counter((package, line["Not_Installed"]) for package in PACKAGES for line in words(package) if line["Not_Installed"])
    assert reasons == {("baloch_jatki_2003", "its meaning is not clear"): 7, ("brohi_sibi_1992", "the name of a region"): 2,
                       ("thalho_coast_2014", "its meaning is not clear"): 11}


def test_new_dialects_are_placed():
    dialects = {item["ID"]: item for item in table("cldf/dialects.csv")}
    used = {tag.split(":")[2] for row in installed().values() for tag in row[14].split() if tag.startswith("dialect:")}
    assert len(used) == 24  # Lari, Upper Sind and the Sindhi of Kohistan were there
    for name in used:
        assert dialects[name]["Latitude"] and dialects[name]["Longitude"] and dialects[name]["Location"], name
