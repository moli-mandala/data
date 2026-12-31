"""Sircar, Indian Epigraphical Glossary (1966): source package regression tests."""

import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

import _package_modules

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/sircar_ieg_1966"
_PACKAGE, (parse, import_source) = _package_modules.load(PKG, "parse", "import_source")
KEY = "sircar1966ieg"


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


with import_source.FORM_OUTPUT.open(encoding="utf-8", newline="") as _handle:
    FORMS = [dict(zip(import_source.FORM_FIELDS, row)) for row in csv.reader(_handle)]
BY_KEY = {form["Entry_Key"]: form for form in FORMS}
AUDIT = {row["Record"]: row for row in read(PKG / "audit.csv")}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
LANGUAGES = {row["ID"] for row in read(ROOT / "cldf/languages.csv")}
HAVE_ZIP = import_source.CACHE.exists()


def form(record):
    return BY_KEY[f"{KEY}:{record}"]


# ------------------------------------------------------------------ counts, keys, locators


def test_every_record_is_accounted_for():
    assert len(AUDIT) == 7932
    assert Counter(row["Status"] for row in AUDIT.values()) == {
        "installed": 7617, "installed_no_gloss": 264, "excluded_english_or_modern_name": 21,
        "excluded_english_word_quoted": 3, "excluded_greek_or_roman_coin": 15,
        "excluded_modern_language_name": 9, "excluded_duplicate_record": 3}
    assert len(FORMS) == 8340 == MANIFEST["counts"]["form_count"]
    assert sum(1 for row in FORMS if row["Variant_Of_Key"]) == 409
    installed = {key for row in AUDIT.values() for key in row["Entry_Keys"].split()}
    assert installed == set(BY_KEY)


def test_keys_locators_and_languages():
    assert len(BY_KEY) == len(FORMS)
    for row in FORMS:
        assert re.fullmatch(KEY + r":[\d.]+(:[A-Z]\w*)?(:v\d+)?", row["Entry_Key"]), row
        assert re.fullmatch(KEY + r"\[p\. \d+\]", row["Source"])
        assert row["Language_ID"] in LANGUAGES
        assert row["Parameter_ID"] == ""  # the book cites no dictionary entry
        assert not row["Variant_Of_Key"] or row["Variant_Of_Key"] in BY_KEY
    pages = {int(row["Page"]) for row in AUDIT.values()}
    assert pages == {*range(1, 443), *range(556, 561)}  # 556–560: Addenda et Corrigenda
    assert sum(1 for row in AUDIT.values() if int(row["Page"]) > 442) == 23


def test_rows_are_clean():
    for row in FORMS:
        text = "".join(row.values())
        assert unicodedata.normalize("NFC", text) == text
        assert row["Form"] and not re.search(r"[\ue000-\uf8ff\ufffd<{}%¦]", text), row
        assert not re.search(r"[()\[\],;ṃ]", row["Form"]), row  # one form, anusvāra as printed
        assert not re.search(r"\.\.(?!\.)|;;|\w{4,}\., (?!Dict|Ind)", row["Gloss"]), row


# ------------------------------------------------------------------ representative rows


def test_plain_entry_label_and_two_languages():
    lamba = form("2999")
    assert (lamba["Language_ID"], lamba["Form"], lamba["Gloss"]) == (
        "Sk", "lambā-paṭaha", "a kind of drum")
    assert lamba["Notes"].startswith("Cited from EI 12.")
    assert form("7221")["Language_ID"] == "Tamil"
    assert form("7221")["Gloss"] == "death-duty; fee for crematorium"
    # a label after a citation that itself has full stops
    assert form("4079")["Language_ID"] == "Kannada"
    assert form("4079")["Gloss"] == "explained as ‘a gift’"
    # a second language gets a row of its own
    assert AUDIT["1141"]["Entry_Keys"] == f"{KEY}:1141 {KEY}:1141:Kannada"


def test_variants_and_bracketed_headwords():
    assert form("484")["Form"] == "ardha-jāma"
    alternate = BY_KEY[f"{KEY}:484:v2"]
    assert (alternate["Form"], alternate["Variant_Of_Key"]) == ("ardha-yāma", f"{KEY}:484")
    assert alternate["Gloss"] == form("484")["Gloss"]
    assert form("1094")["Form"] == "Bṛhad-vācaka"  # printed vāchaka; the book writes c elsewhere
    assert {BY_KEY[f"{KEY}:4079:v{n}"]["Form"] for n in (2, 3)} == {"pannāsa", "pannāsu"}


def test_origin_is_separated_from_the_meaning():
    assert (form("1334")["Gloss"], form("1334")["Etymology"]) == (
        "a canine tooth", "derived from Sanskrit daṁṣṭrā")
    assert (form("3536")["Gloss"], form("3536")["Etymology"]) == (
        "a mosque", "Indianised form of Arabic masjid")
    assert form("2544")["Etymology"] == ""  # "a form of marriage ..." is a meaning
    # a word explained only by its origin, and abbreviations, keep that text as the gloss
    assert form("5145")["Gloss"].startswith("corrupt form of saṁvat")
    assert form("1713")["Gloss"] == "abbreviation of dramma"
    # the meaning of the quoted etymon is not taken for the meaning of the headword
    assert form("655")["Gloss"] == "a matter for urgent disposal"


def test_compared_word_carries_its_own_definition():
    sense = parse.define("cf. {%nāmghar%} (<ls>IA</ls> 25), Assamese; a place of worship", "nāma-gṛha")
    assert sense["gloss"] == "a place of worship"
    assert sense["references"] == ["cf. nāmghar, Assamese"]
    sense = parse.define("cf. {%abhiṣeka-kkāṇikkai%} (SITI), presents offered to the king", "abhiṣeka")
    assert sense["gloss"] == "in abhiṣeka-kkāṇikkai: presents offered to the king"
    # the meaning of a compound that stands after the meanings of the simple word
    assert form("5655")["Gloss"].endswith("the land [of a village]; in Tamil sthala-kkāval: village watch")


def test_parser_edge_cases():
    # a definition that follows a citation of its own is a further meaning
    assert parse.define("same as {%a%}. (<ls>EI</ls> 20), a gift")["gloss"] == "same as a; a gift"
    # "etc." and "i. e." do not end a sentence
    assert parse.define("a tax, i. e. a cess, etc., on oil. Other remarks.")["gloss"] == (
        "a tax, i. e. a cess, etc., on oil")
    # an abbreviated citation is kept whole
    sense = parse.define("a gift. Cf. <ls>CII</ls>, Vol. II, Pt. i., p. 28. Cf. {%dāna%} (<ls>EI</ls> 28)")
    assert [text.rstrip(".") for text in sense["references"]] == [
        "Cf. CII, Vol. II, Pt. i., p. 28", "Cf. dāna"]
    # a bracket that the digital edition closes too early (editorial.csv) hides no meaning
    assert form("3570")["Gloss"].startswith("the affairs associated with the royal seal")
    assert parse.split_label("Tamil; name of a tax") == ("Tamil", "label", "name of a tax")
    assert parse.split_label("Sanskrit {%maṇḍapa%}; a hall")[1] == "equivalent"
    assert parse.spellings("also spelt {%pannāsa, pannāsu%} (<ls>IE</ls> 8-6)", "pannasa") == [
        "pannāsa", "pannāsu"]
    assert parse.clean("{{Śāh->Shāh|note}} saṃvat")[0] == "Shāh saṁvat"


# ------------------------------------------------------------------ transcription


def test_profiles_cover_every_installed_form():
    learned = Tokenizer(str(ROOT / "conversion/sircar-ieg.txt"))
    vernacular = Tokenizer(str(ROOT / "conversion/sircar-ieg-vernacular.txt"))
    for row in FORMS:
        if row["Language_ID"] in {"Pers", "Ar", "Gk", "OPers", "Bactr"}:
            continue  # keep the spelling of the source
        profile = learned if row["Language_ID"] in {"Sk", "Pk", "Pa"} else vernacular
        assert "\ufffd" not in profile(row["Form"], column="IPA"), row["Form"]


def test_length_of_e_and_o():
    learned = Tokenizer(str(ROOT / "conversion/sircar-ieg.txt"))
    vernacular = Tokenizer(str(ROOT / "conversion/sircar-ieg-vernacular.txt"))

    def convert(profile, word):
        return profile(word, column="IPA", segment_separator="")

    assert convert(learned, "deva") == "dēva" and convert(learned, "ě") == "e"
    assert convert(vernacular, "eri") == "eri"
    assert convert(learned, "saṁvatsara") == convert(learned, "saṃvatsara") == "saṁvatsara"


# ------------------------------------------------------------------ audit and reproduction


def test_seeded_sample_has_no_material_errors():
    sample = read(PKG / "sample.csv")
    assert len(sample) == 20
    assert {row["Material_Error"] for row in sample} == {"no"}
    assert [row["Record"] for row in sample] == MANIFEST["seeded_sample"]["records"]
    assert MANIFEST["seeded_sample"]["material_errors"] == 0


def test_readme_counts_match_the_manifest():
    text = (PKG / "README.md").read_text(encoding="utf-8").replace(",", "")
    counts = MANIFEST["counts"]
    for number in (counts["records"], counts["form_count"], counts["headword_rows"],
                   counts["variant_rows"], counts["audit_statuses"]["installed"],
                   *counts["language_bases"].values()):
        assert re.search(rf"\b{number}\b", text), number


@pytest.mark.skipif(not HAVE_ZIP, reason="the Cologne archive is not redistributed")
def test_importer_reproduces_the_installed_rows():
    forms, audit = import_source.build(import_source.read_archive(None))
    assert [form["Entry_Key"] for form in forms] == list(BY_KEY)
    assert forms == FORMS
    assert len(audit) == len(AUDIT)
