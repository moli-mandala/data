"""The word lists of the Government of Odisha's 21 language courses (2018)."""

import csv
import gzip
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

import compiled
from assign_form_ids import fingerprint, mint_id

ROOT = Path(__file__).resolve().parents[1]
STEM = "20270101-odia-tribal-courses"
NAME = "odia-tribal-courses"
PKG = ROOT / "data/other/forms/raw_data/odia_tribal_courses_2018"
INDO_ARYAN = {"Bhatri", "Bhunjia", "NDu", "Or", "Sadri"}
DRAVIDIAN = {"Gondi", "Koya", "Kui", "Kurux", "Kuwi"}
MUNDA = {"gt", "gu", "ho", "ju", "kh", "mu", "re", "sa", "so"}
MUNDA_SETS = {"jambu2026munda", "munda1968proto", "pinnow1959versuch", "rau", "stampe1985etyma"}


def table(path, header=True):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream) if header else csv.reader(stream))


def load_importer():
    spec = importlib.util.spec_from_file_location("odia_tribal_courses_2018_import", PKG / "import_source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


importer = load_importer()
ROWS = table(f"data/other/forms/{STEM}.csv", header=False)
BY_KEY = {row[10]: row for row in ROWS}
SIDECAR = table(f"data/other/forms/etymologies/{STEM}.csv")
ITEMS = {item["item"]: item for item in table(PKG / "items.csv")}


def word(key):
    """Form, meaning and spelling of an installed word."""
    row = BY_KEY[key]
    return row[2], row[3], row[4]


@cache
def key_of():
    """Permanent ID -> Entry_Key. Until a rebuild has registered a row, its ID is the one that the build will give."""
    known = compiled.form_ids()
    return {known.get(row[10]) or mint_id(fingerprint({}, row[10]), f"{STEM}-{i}", set()): row[10]
            for i, row in enumerate(ROWS)}


@cache
def links():
    return {key_of()[link["Form_ID"]]: link for link in SIDECAR}


# ------------------------------------------------------------------ the installed files


def test_the_importer_gives_the_installed_files(monkeypatch):
    common = sys.modules["common"]

    def compare(stem, here, name, rows, audit, *, install, **options):
        summary = common.finish(stem, here, name, rows, audit, install=False, **options)
        assert stem == STEM and rows == ROWS
        assert audit == common.read_jsonl(PKG / f"{NAME}-audit.jsonl")
        assert summary == json.loads((PKG / f"{NAME}-manifest.json").read_text(encoding="utf-8"))
        assert common.sample(rows, audit, options["seed"]) == json.loads(
            (PKG / f"{NAME}-sample.json").read_text(encoding="utf-8"))
        return summary

    monkeypatch.setattr(importer, "finish", compare)
    monkeypatch.setattr(sys, "argv", ["import_source.py"])
    importer.main()


def test_every_cell_is_accounted_for():
    audit = [json.loads(line) for line in (PKG / f"{NAME}-audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert Counter(item["status"] for item in audit) == {"ingested": 7565, "merged": 77, "excluded": 1}
    assert [item["record"] for item in audit if item["status"] == "excluded"] == ["muduli2018didayicourse:p22:211"]
    assert [key for item in audit for key in item["keys"]] == list(BY_KEY)
    assert {key for item in audit for key in item.get("merged_into", [])} <= set(BY_KEY)
    # every course has the 364 words of the common list but for ten empty or missing cells; 365 to 371 are in single books
    assert list(ITEMS) == [str(number) for number in range(1, 372)]
    missing = {}
    for course in importer.COURSES:
        there = {record["item"] for record in table(PKG / "words" / f"{course}.csv")}
        if gap := {number for number in map(str, range(1, 365)) if number not in there}:
            missing[course] = sorted(ITEMS[number]["english"] for number in gap)
    assert missing == {
        "amanatya2018bhatricourse": ["China bux", "Flax plant"], "munda2018mundacourse": ["Wrist"],
        "wadaka2018kuvicourse": ["Any one", "Goad", "Now", "There"], "digal2018kuicourse": ["Jowar", "Kodoi"],
        "muduli2018gadabacourse": ["Attack"], "sardar2018bhumijcourse": ["Winter"]}


def test_rows_use_registered_languages_and_dialects():
    dialects = {row["Tag"]: row["Language_ID"] for row in table("cldf/dialects.csv")}
    assert {row[0] for row in ROWS} == INDO_ARYAN | DRAVIDIAN | MUNDA <= {row["ID"] for row in table("cldf/languages.csv")}
    assert len(BY_KEY) == len(ROWS) == 8929 and {len(row) for row in ROWS} == {15}
    used = {}
    for row in ROWS:
        assert all(row[i] for i in (0, 2, 3, 4, 6, 7, 10)) and not any(row[i] for i in (1, 5, 8, 9, 11, 12, 13)), row
        course, page, item = re.fullmatch(r"(\w+):p(\d+):(\d+)(?::v\d)?", row[10]).groups()
        assert re.fullmatch(rf"{course}\[pp?\. {page}(, \d+)*\]", row[7]) and item in ITEMS, row
        assert dialects[row[14]] == row[0] if row[14] else row[0] == "Bhunjia", row
        used.setdefault(course, set()).add((row[0], row[14]))
    assert list(used) == list(importer.COURSES) and {len(value) for value in used.values()} == {1}


def test_the_courses_share_the_dialects_of_the_dictionaries():
    tags = {row[10].split(":")[0]: (row[0], row[14]) for row in table("data/other/forms/20261231-odia-tribal.csv", header=False)}
    own = {row[10].split(":")[0]: (row[0], row[14]) for row in ROWS}
    shared = {course: place for course, (_, _, place) in importer.COURSES.items() if isinstance(place, str)}
    assert set(importer.COURSES) - set(shared) == {"amanatya2018bhatricourse", importer.SANTALI}
    assert all(own[course] == tags[dictionary] for course, dictionary in shared.items())


def test_spelling_and_meaning():
    for row in ROWS:
        script, spell = (r"[\u1c50-\u1c7f -]+", importer.santali) if row[0] == "sa" else (
            r"[\u0b00-\u0b7f\u200c’ -]+", importer.latin)
        assert spell(row[4]) == row[2] == unicodedata.normalize("NFC", row[2]), row
        assert re.fullmatch(script, row[4]), row
        assert not re.search(r"[\u0b00-\u0b7f]|\?\?|^[,;. ]|[,;( ]$", row[3]), row
        assert row[3].count("(") == row[3].count(")") and row[6].startswith("Odia "), row


def test_a_word_that_a_course_repeats_is_one_row():
    seen = Counter((row[10].split(":")[0], row[2], importer.senses(row[3])) for row in ROWS)
    assert max(seen.values()) == 1


@pytest.mark.parametrize("native,form", [
    ("ᱠᱟᱹᱴᱩᱵ", "kạṭup’"),  # ᱵ is the checked p’ at the end
    ("ᱜᱩᱵᱽᱨᱤ", "gubri"),  # and b with the sign ahad
    ("ᱛᱮᱵᱟᱜ", "tebak’"),  # and b before a vowel
    ("ᱩᱱᱠᱩᱣᱟᱜ", "unkuwak’"),
    ("ᱟᱡ", "ac’"),
    ("ᱪᱮᱫ ᱞᱮᱠᱟ", "cet’ leka"),
    ("ᱴᱷᱮᱸᱜᱽᱲᱤ ᱡᱟᱝ", "ṭʰẽgṛi jaṅ"),
    ("ᱰᱟᱺᱰᱟ", "ḍạ̃ḍa"),
    ("ᱩᱶᱟᱥ", "uṽas"),
])
def test_santali_is_written_letter_by_letter(native, form):
    assert importer.santali(native) == form


def test_an_unknown_sign_stops_the_import():
    for spell in (importer.santali, importer.latin):
        with pytest.raises(ValueError):
            spell("□")


# ------------------------------------------------------------------ words that were hard to get right


def test_cells_that_say_something_else():
    # Oraon gives its words for 'buttocks' and 'anus' where the list has the trunk of the body
    assert [word(f"oram2018oraoncourse:p15:51{v}")[:2] for v in ("", ":v2", ":v3")] == [
        ("kukku", "head"), ("cutrā", "buttocks"), ("ṛikkā", "anus")]
    # Munda: the first letter of the word for 'head' is misprinted
    assert word("munda2018mundacourse:p15:51") == ("baaḥ", "head", "ବଅଃ")
    assert "the book prints ଜଅଃ for ବଅଃ" in BY_KEY["munda2018mundacourse:p15:51"][6]
    # Binjhal has the same word for 'to dig' and 'to seek'
    assert word("bariha2018binjhalcourse:p27:321")[:2] == ("kʰojab", "to dig")
    assert "perhaps a misprint" in BY_KEY["bariha2018binjhalcourse:p27:321"][6]
    # only Ho and Bhumij print words for two persons, in the case tables
    assert Counter(row[0] for row in ROWS if "from the case table" in row[6]) == {"ho": 3, "mu": 3}


def test_english_words_that_the_odia_corrects():
    """The printed English is wrong in eight places. The meaning follows the Odia, and the note says what is printed."""
    corrected = {item["english"]: item["gloss"] for item in ITEMS.values() if item["remark"]}
    assert corrected == {
        "Thou": "you (plural)", "Of thee": "their, of these", "Ground gram": "chickpea, gram",
        "Nigar": "linseed or niger (oilseed)", "Moonbean": "crape jasmine", "Black berry": "jamun fruit",
        "Flax plant": "sunn hemp (plant)", "Plane": "harrow, leveller"}
    printed = Counter(english for row in ROWS for english in re.findall(r"the book has English “(.+?)”", row[6]))
    assert set(printed) == set(corrected)


def test_sentences_are_the_same_in_every_course():
    with gzip.open(PKG / "sentences.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        sentences = list(csv.DictReader(stream))
    numbers = {}
    for item in sentences:
        numbers.setdefault(item["source"], []).append(int(item["number"]))
    assert len(sentences) == 7770 and list(numbers) == list(importer.COURSES)
    assert all(value == list(range(1, 371)) for value in numbers.values())


# ------------------------------------------------------------------ origins


def test_links_have_the_right_kind():
    assert len(links()) == len(SIDECAR) == 4998
    kinds, uncertain = Counter(), Counter()
    for key, link in links().items():
        language, etymon, kind = BY_KEY[key][0], link["Etymon_ID"], link["Kind"]
        # the work that supports the link, then the version of Claude that made it
        work, version = link["Source"].rsplit(";", 1)
        assert version == "claude-opus-5-6", link
        family = "Indo-Aryan" if language in INDO_ARYAN else "Dravidian" if language in DRAVIDIAN else "Munda"
        source = re.match(r"(CDIAL|dedr|dbia)\[", work)
        native = re.split(r"[\[;]", work)[0] in MUNDA_SETS
        kinds[family, kind, source[1] if source else "Munda set" if native else "word"] += 1
        uncertain[family] += link["Status"] == "uncertain"
        assert link["Rank"] == "1" and link["Status"] in {"accepted", "uncertain"} and BY_KEY[key][2] in link["Notes"]
        if work.startswith("CDIAL["):
            number = work.removeprefix("CDIAL[").removesuffix("]")
            assert etymon == number or etymon.startswith("f_"), link  # f_…: a word that Turner prints inside the entry
            assert kind == "borrowed" or language in INDO_ARYAN, link
        elif re.fullmatch(r"d\d+[a-z]?", etymon):
            assert work == f"dedr[entry {etymon[1:]}]" and kind == ("borrowed" if language in INDO_ARYAN else "reflex")
            assert language not in MUNDA, link  # their loans lead to the word that was borrowed
    assert kinds == {
        ("Indo-Aryan", "reflex", "CDIAL"): 1207, ("Indo-Aryan", "borrowed", "CDIAL"): 121,
        ("Indo-Aryan", "borrowed", "dedr"): 15, ("Indo-Aryan", "borrowed", "word"): 22,
        ("Dravidian", "reflex", "dedr"): 1063, ("Dravidian", "borrowed", "dedr"): 1,
        ("Dravidian", "reflex", "dbia"): 2,  # 'sun', a set of DBIA
        ("Dravidian", "borrowed", "CDIAL"): 545, ("Dravidian", "borrowed", "word"): 26,
        ("Munda", "reflex", "Munda set"): 1060, ("Munda", "borrowed", "CDIAL"): 775, ("Munda", "borrowed", "dedr"): 4,
        ("Munda", "borrowed", "word"): 157}
    assert uncertain == {"Indo-Aryan": 8, "Dravidian": 7, "Munda": 61}
    assert all(("not certain" in link["Notes"]) == (link["Status"] == "uncertain") for link in SIDECAR)


def test_examples_of_origins():
    def origin(key):
        return links()[key]["Etymon_ID"], links()[key]["Kind"]

    assert origin("amanatya2018bhatricourse:p16:76") == ("14024", "reflex")  # āt 'hand', hásta
    assert origin("amanatya2018bhatricourse:p20:165") == ("d1213", "borrowed")  # kā̃dul 'pigeon pea', Telugu kandulu
    assert origin("gond2018gondicourse:p20:165") == ("d1213", "reflex")
    assert origin("gond2018gondicourse:p20:165:v2") == ("10667", "borrowed")  # rāheḍ beside it, *rahala
    assert origin("tappo2018kisancourse:p26:291") == ("d1222", "reflex")  # hāpnā 'to drink', Kurukh xappnā 'to swallow'
    assert origin("tappo2018kisancourse:p28:352") == ("d1416", "reflex")  # hāpnā 'to guard', Kurukh xāpnā
    # One Munda set for 'hand': Sora sii, Juang iti, Gutob titi, Gtaʔ nti, Remo titi, Kharia tiḥ
    for course in ("gamango2018saora", "juanga2018juang", "muduli2018gadaba", "muduli2018didayi", "kirsani2018bonda", "naik2018khadia"):
        assert origin(f"{course}course:p16:76") == ("f_gpvmmix7xbhjq", "reflex")
    assert origin("murmu2018santalicourse:p18:122") == ("6943", "borrowed")  # Santali nạy 'river', nadī́
    for key in ("digal2018kuicourse:p20:165", "madakami2018koyacourse:p20:165",  # no like word in DEDR
                "murmu2018santalicourse:p18:122:v2"):  # gaḍa 'river', whose origin is not known
        assert key in BY_KEY and key not in links()


def test_equal_words_of_the_dictionaries_have_the_same_origin():
    """A word that the dictionary of its language also has, in the same spelling and meaning, leads to the same entry."""
    stem, known = "20261231-odia-tribal", compiled.form_ids()
    word_of = {known.get(row[10]) or mint_id(fingerprint({}, row[10]), f"{stem}-{i}", set()): (row[0], row[2], row[3])
               for i, row in enumerate(table(f"data/other/forms/{stem}.csv", header=False))}

    def origin(link):
        # a rebuild writes the permanent ID of a new source word in place of its name (loan-odisha-…)
        return known.get(link["Etymon_ID"], link["Etymon_ID"]), link["Kind"]

    theirs = {word_of[link["Form_ID"]]: origin(link) for link in table(f"data/other/forms/etymologies/{stem}.csv")}
    ours = {(BY_KEY[key][0], BY_KEY[key][2], BY_KEY[key][3]): origin(link) for key, link in links().items()}
    shared = ours.keys() & theirs.keys()
    assert len(shared) > 300
    assert {word: (ours[word], theirs[word]) for word in shared if ours[word] != theirs[word]} == {}


# ------------------------------------------------------------------ texts about the source


def test_the_bibliography_has_every_course_with_its_numbers():
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    rows = Counter(row[10].split(":")[0] for row in ROWS)
    for course, (number, _, _) in importer.COURSES.items():
        cells = len(table(PKG / "words" / f"{course}.csv"))
        record = re.search(rf"^@book\{{{course},\n(.*?)\n\}}", bibliography, re.M | re.S)[1]
        assert f"in.gov.tribals.{number}}}" in record and "CC BY 4.0" in record
        assert f"{cells} items ({rows[course]} rows)" in record, course


def test_the_readme_has_the_present_numbers():
    readme = (PKG / "README.md").read_text(encoding="utf-8")
    rows, linked = Counter(row[10].split(":")[0] for row in ROWS), Counter(key.split(":")[0] for key in links())
    for course, (number, *_) in importer.COURSES.items():
        cells = len(table(PKG / "words" / f"{course}.csv"))
        line = next(line for line in readme.splitlines() if f"| `{course}` |" in line)
        numbers = [f"{value:,}" if value else "" for value in (cells, rows[course], linked[course])]
        assert f"in.gov.tribals.{number})" in line and [cell.strip() for cell in line.split("|")[5:8]] == numbers
    assert "**7,643** | **8,929** | **4,998**" in readme


def test_the_sample_was_compared_with_the_pages():
    sample = {item["entry_key"] for item in json.loads((PKG / f"{NAME}-sample.json").read_text(encoding="utf-8"))}
    review = table(PKG / "sample-review.csv")
    assert len(review) == 20 and {item["Unit_ID"] for item in review} == sample
    assert {item["Material_Error"] for item in review} == {"no"}
