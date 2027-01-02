"""The Government of Odisha's dictionaries of its tribal languages (2018–2019), twenty volumes."""

import csv
import gzip
import importlib.util
import io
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
STEM = "20261231-odia-tribal"
PKG = ROOT / "data/other/forms/raw_data/odia_tribal_2018"
INDO_ARYAN = {"AdivasiOriya", "Bhunjia", "NDu", "Or", "Sadri"}
DRAVIDIAN = {"Gondi", "Koya", "Kui", "Kurux", "Kuwi"}
MUNDA = {"gt", "gu", "ho", "ju", "kh", "mu", "re", "so"}
MUNDA_SETS = {"jambu2026munda", "munda1968proto", "pinnow1959versuch", "rau", "stampe1985etyma"}
# Every note of the package begins in one of these ways. Links that came later with other work have notes of their own.
OPENINGS = ("The source gives no origin; ", "A word of foreign origin ", "An Indo-Aryan word without an entry in Turner; ",
            "An English word; ", "A Portuguese word ", "A Telugu word, ")
NUMERALS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
            "eighteen nineteen twenty").split()


def table(path, header=True):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream) if header else csv.reader(stream))


def load_importer():
    spec = importlib.util.spec_from_file_location("odia_tribal_2018_import", PKG / "import_source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


importer = load_importer()
ROWS = table(f"data/other/forms/{STEM}.csv", header=False)
BY_KEY = {row[10]: row for row in ROWS}
EVERY_LINK = table(f"data/other/forms/etymologies/{STEM}.csv")
# The links of the package, which its README counts
SIDECAR = [link for link in compiled.without_version(EVERY_LINK) if link["Notes"].startswith(OPENINGS)]
DONORS = {row[0]: row for row in table(f"data/other/params/{STEM}-loan-donors.csv", header=False)}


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
        assert audit == common.read_jsonl(PKG / "odia-tribal-audit.jsonl")
        assert summary == json.loads((PKG / "odia-tribal-manifest.json").read_text(encoding="utf-8"))
        assert common.sample(rows, audit, options["seed"]) == json.loads(
            (PKG / "odia-tribal-sample.json").read_text(encoding="utf-8"))
        return summary

    monkeypatch.setattr(importer, "finish", compare)
    monkeypatch.setattr(sys, "argv", ["import_source.py"])
    importer.main()


def test_every_printed_entry_is_accounted_for():
    audit = [json.loads(line) for line in (PKG / "odia-tribal-audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert Counter(item["status"] for item in audit) == {"ingested": 39109, "merged": 2751, "excluded": 558}
    assert Counter(item["reason"] for item in audit if item["status"] == "excluded") == {
        "a sentence, a heading or a remark, not a word": 335,
        "no word of the Gondi sentence answers to the Odia word": 121,
        "the meaning of the Odia word is not known": 59,
        "the word printed beside it does not belong to this Odia word": 25,
        "no word is printed beside the Odia word": 18}
    assert [key for item in audit for key in item["keys"]] == list(BY_KEY)
    assert {key for item in audit for key in item.get("merged_into", [])} <= set(BY_KEY)


def test_rows_use_registered_languages_and_dialects():
    dialects = {row["Tag"]: row["Language_ID"] for row in table("cldf/dialects.csv")}
    assert {row[0] for row in ROWS} == INDO_ARYAN | DRAVIDIAN | MUNDA <= {row["ID"] for row in table("cldf/languages.csv")}
    assert len(BY_KEY) == len(ROWS) == 42484 and {len(row) for row in ROWS} == {15}
    used = {}
    for row in ROWS:
        assert all(row[i] for i in (0, 2, 3, 4, 7, 10)) and not any(row[i] for i in (1, 5, 8, 9, 11, 12, 13)), row
        volume, page, _ = re.fullmatch(r"(\w+):p(\d+):(\d+)(?::v\d)?", row[10]).groups()
        assert re.fullmatch(rf"{volume}\[pp?\. {page}(, \d+)*\]", row[7]), row
        assert dialects[row[14]] == row[0] if row[14] else row[0] == "Bhunjia", row
        used.setdefault(volume, set()).add((row[0], row[14]))
    assert list(used) == list(importer.VOLUMES) and {len(value) for value in used.values()} == {1}


def test_spelling_and_meaning():
    for row in ROWS:
        assert importer.latin(row[4]) == row[2] == unicodedata.normalize("NFC", row[2]), row
        assert re.fullmatch(r"[\u0b00-\u0b7f\u200c’ \-]+", row[4]), row
        assert not re.search(r"[\u0b00-\u0b7f]|\?\?|^[,;. ]|[,;( ]$", row[3]), row
        assert row[3].count("(") == row[3].count(")"), row
        # The Odia headword stands first in the note. Beside the numerals the Bonda and Desia volumes have figures.
        assert row[6].startswith("Odia ") or row[0] in {"re", "AdivasiOriya"} and row[3] in NUMERALS, row


def test_a_word_that_a_volume_repeats_is_one_row():
    seen = Counter((row[10].split(":")[0], row[2], importer.senses(row[3])) for row in ROWS)
    assert max(seen.values()) == 1


@pytest.mark.parametrize("native,form", [
    ("ଅଠର", "aṭʰara"),
    ("ଉନାଇସ୍", "unāis"),
    ("କଇଁଛ", "kaï̃cʰa"),
    ("କୈଞ୍ଚ", "kaiñca"),  # ai is ଐ, and the two letters ଅଇ are aï
    ("ଦଇ", "daï"),
    ("ଆୱା", "āwā"),
    ("ଡ଼ିଂ", "ṛiṁ"),
    ("ତିଃ", "tiḥ"),
    ("ରି’ତାଂଗ୍", "ri’tāṁg"),
    ("ଖ଼ଞ୍ଜନା", "xañjanā"),
])
def test_the_form_is_the_spelling_letter_by_letter(native, form):
    assert importer.latin(native) == form


def test_an_unknown_sign_stops_the_import():
    with pytest.raises(ValueError):
        importer.latin("କ□")


# ------------------------------------------------------------------ words that were hard to get right


def test_corrected_misprints_keep_the_printed_word():
    # printed ହଡ଼ିନ, in its own sentence ହୁଡ଼ିନ
    assert word("hikaka2018kuvi:p78:14")[2] == "ହୁଡ଼ିନ"
    assert "misprinted ହଡ଼ିନ; the example sentence has ହୁଡ଼ିନ" in BY_KEY["hikaka2018kuvi:p78:14"][6]
    assert sum("misprinted" in row[6] for row in ROWS) == 61


def test_the_gondi_words_are_picked_from_the_sentences():
    gondi = [row for row in ROWS if row[0] == "Gondi"]
    assert len(gondi) == 1918 and all("picked from the example sentence" in row[6] for row in gondi)
    assert not any("picked" in row[6] for row in ROWS if row[0] != "Gondi")


def test_the_word_lists_of_the_lessons_are_in():
    last = Counter()
    for row in ROWS:
        volume, page = row[10].split(":")[:2]
        last[volume] = max(last[volume], int(page[1:]))
    assert {volume: last[volume] for volume in ("hikaka2018kuvi", "naik2018khadia", "muduli2018didayi", "gamango2018saora")} == {
        "hikaka2018kuvi": 126, "naik2018khadia": 128, "muduli2018didayi": 120, "gamango2018saora": 186}
    assert word("naik2018khadia:p128:1") == ("kuluḥtāra", "cheek", "କୁଲୁଃତାର")


def test_sentences_belong_to_an_entry():
    with gzip.open(PKG / "examples.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        examples = list(csv.DictReader(stream))
    audit = {json.loads(line)["record"] for line in (PKG / "odia-tribal-audit.jsonl").open(encoding="utf-8")}
    assert len(examples) == 33352
    assert {f"{item['source']}:p{item['page']}:{item['item']}" for item in examples if item["item"]} <= audit


# ------------------------------------------------------------------ origins


def test_links_have_the_right_kind():
    assert len(links()) == len(SIDECAR) == 21460
    kinds, uncertain = Counter(), Counter()
    for key, link in links().items():
        language, etymon, kind = BY_KEY[key][0], link["Etymon_ID"], link["Kind"]
        family = "Indo-Aryan" if language in INDO_ARYAN else "Dravidian" if language in DRAVIDIAN else "Munda"
        source = re.match(r"(CDIAL|dedr|dbia)\[", link["Source"])
        native = re.split(r"[\[;]", link["Source"])[0] in MUNDA_SETS
        kinds[family, kind, source[1] if source else "Munda set" if native else "word"] += 1
        uncertain[family] += link["Status"] == "uncertain"
        assert link["Rank"] == "1" and link["Status"] in {"accepted", "uncertain"} and BY_KEY[key][2] in link["Notes"]
        if kind == "derived":  # as in the other dictionaries: the pronoun ká with the ending of yahā̃
            assert etymon == "2574" and BY_KEY[key][3].startswith("where"), link
        elif link["Source"].startswith("CDIAL["):
            number = link["Source"].removeprefix("CDIAL[").removesuffix("]")
            assert etymon == number or etymon.startswith("f_"), link  # f_…: a word that Turner prints inside the entry
            assert kind == "borrowed" or language in INDO_ARYAN, link
        elif re.fullmatch(r"d\d+[a-z]?", etymon):
            assert link["Source"] == f"dedr[entry {etymon[1:]}]" and kind == ("borrowed" if language in INDO_ARYAN else "reflex")
            assert language not in MUNDA, link  # their loans lead to the word that was borrowed
    assert kinds == {
        ("Indo-Aryan", "reflex", "CDIAL"): 4414, ("Indo-Aryan", "borrowed", "CDIAL"): 1089,
        ("Indo-Aryan", "derived", "CDIAL"): 3,
        ("Indo-Aryan", "reflex", "dedr"): 3,  # combs, from a Prakrit word in DEDR's appendix
        ("Indo-Aryan", "borrowed", "dedr"): 45, ("Indo-Aryan", "borrowed", "dbia"): 1, ("Indo-Aryan", "borrowed", "word"): 859,
        ("Dravidian", "reflex", "dedr"): 3214, ("Dravidian", "borrowed", "dedr"): 7,
        # Words of the article on vēlā 'time, sun'. The build makes them loans of the word behind it.
        ("Dravidian", "reflex", "dbia"): 4, ("Dravidian", "borrowed", "dbia"): 8,
        ("Dravidian", "borrowed", "CDIAL"): 2911, ("Dravidian", "borrowed", "word"): 724,
        ("Munda", "reflex", "Munda set"): 2616, ("Munda", "borrowed", "CDIAL"): 3854, ("Munda", "borrowed", "dedr"): 12,
        ("Munda", "borrowed", "dbia"): 4, ("Munda", "borrowed", "word"): 1692}
    assert uncertain == {"Indo-Aryan": 42, "Dravidian": 96, "Munda": 218}
    assert all(("not certain" in link["Notes"]) == (link["Status"] == "uncertain") for link in SIDECAR)


def test_links_of_munda_words_name_the_version_of_claude():
    munda = [link for link in EVERY_LINK if BY_KEY[key_of()[link["Form_ID"]]][0] in MUNDA]
    assert len(munda) == 8179 and all(re.search(r";claude-opus-5-6$", link["Source"]) for link in munda)


def test_source_words_are_used_and_cite_a_page():
    cited = [link for link in SIDECAR if link["Etymon_ID"] in DONORS]
    if cited:  # until a rebuild of the tables puts the permanent IDs in their place
        assert {link["Etymon_ID"] for link in cited} == set(DONORS)
        for link in cited:
            donor = DONORS[link["Etymon_ID"]]
            assert link["Source"] == donor[4] and re.search(rf" < {re.escape(donor[2])}(; not certain)?$", link["Notes"]), link
    assert len(DONORS) == 160 and Counter(row[1] for row in DONORS.values()) == {"Eng": 95, "H": 60, "Or": 3, "Port": 2}
    for _, language, form, gloss, source in DONORS.values():
        assert form and gloss
        if language == "Eng":
            assert set(source.split(";")) <= set(importer.VOLUMES)
        else:
            assert re.fullmatch(r"(platts1884|praharaj1931)\[p\. \d+.*\]", source), source


def test_examples_of_origins():
    def origin(key):
        return links()[key]["Etymon_ID"], links()[key]["Kind"]

    assert origin("naik2018bhuyan:p71:3") == ("6943", "borrowed")  # nadī 'river'
    assert origin("panda2019desia:p3:11") == ("198", "reflex")  # alaci 'linseed', not the word of the same sound for 'lazy'
    assert origin("madkami2018koya:p44:13") == ("d3808", "reflex")  # paknād 'to burst'
    assert origin("madkami2018koya:p4:9") == ("f_3lv7ov4u3m7yg", "borrowed")  # mādba 'sky', Telugu mabbu 'cloud'
    # One Prakrit word for 'comb', inherited in Desia and a loan in Gondi
    assert origin("panda2019desia:p16:30") == ("f_oginieexnvedw", "reflex")
    assert origin("gond2018gondi:p22:6") == ("f_oginieexnvedw", "borrowed")
    # Words that neither Turner nor DEDR has stay open: 'girl', 'fish', 'rain'
    for key in ("jagat2018bhunjia:p81:14", "kispatta2018oraon:p120:11", "kispatta2018oraon:p103:6"):
        assert key in BY_KEY and key not in links()
    # Munda words. One set for 'tiger': Kharia kiḍaḥ, Juang kiḷag. Remo ḍurkā came from Odia
    assert origin("naik2018khadia:p77:6") == origin("juanga2018juang:p77:1") == ("f_kjqmns3ku2k5m", "reflex")
    assert origin("majhi2018bonda:p46:23") == ("f_typephddly6cq", "borrowed")
    assert origin("juanga2018juang:p53:8") == ("6943", "borrowed")  # nudi 'river'
    assert origin("gamango2018saora:p47:2") == ("f_akwb23kazwis4", "borrowed")  # pagān 'smoke', Telugu poga
    # Gutob buyāṁ and Gtaʔ bʰūyā̃ 'brother' only look like Sanskrit bʰrā́tr̥: Sora has buñaŋ
    for key in ("muduli2018gadaba:p15:1", "muduli2018didayi:p45:12"):
        assert key in BY_KEY and key not in links()


# ------------------------------------------------------------------ texts about the source


def test_the_bibliography_has_every_volume_with_its_numbers():
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    entries, rows = Counter(), Counter(row[10].split(":")[0] for row in ROWS)
    for volume in importer.VOLUMES:
        entries[volume] = len(table(PKG / "records" / f"{volume}.csv"))
        record = re.search(rf"^@book\{{{volume},\n(.*?)\n\}}", bibliography, re.M | re.S)[1]
        assert f"in.gov.tribals.{importer.VOLUMES[volume][0]}}}" in record and "CC BY 4.0" in record
        assert f"{entries[volume]:,} entries ({rows[volume]:,} rows)" in record, volume


def test_the_readme_has_the_present_numbers():
    readme = (PKG / "README.md").read_text(encoding="utf-8")
    rows, linked = Counter(row[10].split(":")[0] for row in ROWS), Counter(key.split(":")[0] for key in links())
    for volume, (number, *_) in importer.VOLUMES.items():
        entries = len(table(PKG / "records" / f"{volume}.csv"))
        line = next(line for line in readme.splitlines() if f"| `{volume}` |" in line)
        numbers = [f"{value:,}" if value else "" for value in (entries, rows[volume], linked[volume])]
        assert f"in.gov.tribals.{number})" in line and [cell.strip() for cell in line.split("|")[5:8]] == numbers
    assert "**42,418** | **42,484** | **21,460**" in readme


def test_the_sample_was_compared_with_the_pages():
    sample = {item["entry_key"] for item in json.loads((PKG / "odia-tribal-sample.json").read_text(encoding="utf-8"))}
    review = table(PKG / "sample-review.csv")
    assert len(review) == 20 and {item["Unit_ID"] for item in review} == sample
    assert {item["Material_Error"] for item in review} == {"no"}
