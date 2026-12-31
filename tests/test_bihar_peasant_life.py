"""Grierson, Bihar Peasant Life (1885): source package regression tests."""

import csv
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

import _package_modules
from make_cldf import parse_file

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/grierson_bihar_1885"
_PACKAGE, (import_source,) = _package_modules.load(PKG, "import_source")
KEY = "grierson1885bihar"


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
RECORDS = {row["Record"]: row for row in read(PKG / "records.csv")}
AUDIT = {row["Record"]: row for row in read(PKG / "audit.csv")}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as _handle:
    CDIAL = {row[0]: row for row in csv.reader(_handle)}


def form(record):
    return BY_KEY[f"{KEY}:{record}"]


def places(record):
    return [tag.split(":")[3] for tag in form(record)["Tags"].split()]


# ------------------------------------------------------------------ counts, keys, locators


def test_every_record_is_accounted_for():
    assert list(AUDIT) == list(RECORDS) and len(AUDIT) == 15000
    assert Counter(row["Status"] for row in AUDIT.values()) == {
        "installed": 14258, "merged_into_first_mention": 742}
    assert len(FORMS) == len(BY_KEY) == 14258 == MANIFEST["counts"]["form_count"]
    assert {row["Entry_Key"] for row in AUDIT.values()} == set(BY_KEY)
    for record, row in AUDIT.items():
        assert (row["Entry_Key"] == f"{KEY}:{record}") == (row["Status"] == "installed"), record


def test_a_word_with_one_meaning_is_one_row_that_cites_every_mention():
    assert len({(row["Form"], row["Native"], row["Gloss"]) for row in FORMS}) == len(FORMS)
    mentions = {}
    for record, row in AUDIT.items():
        mentions.setdefault(row["Entry_Key"], []).append(RECORDS[record])
    for key, records in mentions.items():
        row = BY_KEY[key]
        assert {record["Gloss"] for record in records} == {row["Gloss"]}, key
        assert set(row["Source"].split(";")) == set(map(import_source.locator, records)), key
    assert sum(1 for row in FORMS if ";" in row["Source"]) == 357


def test_keys_locators_and_language():
    for row in FORMS:
        assert row["Language_ID"] == "Bi"
        assert re.fullmatch(KEY + r":(\d+[Aa]?|A\d+)\.\d+", row["Entry_Key"]), row
        for locator in row["Source"].split(";"):
            assert re.fullmatch(KEY + r"\[(p\. \d+, § \d+[Aa]?(, addenda)?|"
                                      r"appendix, p\. [ivx]+, no\. \d+)\]", locator), row
    pages = {int(row["Page"]) for row in RECORDS.values() if row["Page"].isdigit()}
    # these pages have only verses, proverbs or tables
    assert set(range(1, 432)) - pages == {70, 158, 170, *range(277, 287), 312, 410, 427}


def test_rows_are_clean():
    for row in FORMS:
        text = "".join(row.values())
        assert unicodedata.normalize("NFC", text) == text, row
        assert not re.search(r"[\ue000-\uf8ff\ufffd{}<>\[\]%¦]|  ",
                             row["Form"] + row["Gloss"] + row["Native"] + row["Notes"]), row
        assert not re.search(r"[A-Z\-.,;()0-9]", row["Form"]), row
        assert re.fullmatch(r"[^ ,;:.].*([^ ,;:.]|\betc\.)", row["Gloss"]), row
        assert not re.search(r"[^\u0900-\u097f ]", row["Native"]), row
        assert row["Gloss"].count("(") == row["Gloss"].count(")"), row
        assert not (row["Cognateset"] or row["Etymology"] or row["Phonemic"]), row


# ------------------------------------------------------------------ the script


@pytest.mark.parametrize("native, roman", [
    ("हर", "har"),
    ("खिनौरी", "khinaurī"),
    ("लाँगल", "lā̃gal"),
    ("ठेँठी", "ṭhẽṭhī"),
    ("केड़ा", "keṛā"),
    ("पॆह॰ना", "pĕhnā"),        # the small circle: a vowel that is hardly heard
    ("कक॰हा", "kakᵃhā"),        # which stands only where the letters would read as kh
    ("गम॰हेर", "gamᵃher"),
    ("दॊबर॰दा", "dŏbardā"),
    ("पालऽ", "pāla"),           # the sign for a final vowel that is heard
    ("मँझ॰वारऽ", "mãjhwāra"),
    ("कॊल्हुआर", "kŏlhuār"),
    ("गॊरण्टी", "gŏraṇṭī"),
])
def test_transliteration(native, roman):
    assert import_source.transliterate(native) == roman


def test_form_is_the_devanagari_word():
    for record, row in AUDIT.items():
        assert row["Form"] == import_source.transliterate(RECORDS[record]["Native"]), record
    # three words are printed in roman letters only, and have no native spelling
    assert {row["Entry_Key"].split(":")[1] for row in FORMS if not row["Native"]} == {
        "389.3", "1183.78", "1183.79"}
    assert form("1183.78")["Notes"] == "Printed in roman letters only."


def test_the_build_reads_every_form():
    errors = io.StringIO()
    parsed, _ = parse_file(str(import_source.FORM_OUTPUT), errors, file_num=import_source.STEM)
    assert len(parsed) == len(FORMS) and not errors.getvalue()
    built = {node.entry_key.split(":")[1]: node.form for node in parsed}
    assert [built[key] for key in ("1.1", "2.2", "814.8", "747.12", "300.4")] == [
        "har", "ṭʰẽṭʰī", "basāṛ", "kakᵃhā", "kɔlsār"]


def test_misprints_are_corrected_in_the_table():
    corrections = read(PKG / "corrections.csv")
    assert len(corrections) == 88
    for row in corrections:
        assert row["Read"] == RECORDS[row["Record"]]["Native"] != row["Printed"], row


# ------------------------------------------------------------------ places


def test_places_are_registered_dialects():
    registered = {row["Tag"] for row in read(ROOT / "cldf/dialects.csv")
                  if row["Tag"].startswith("dialect:Bi:")}
    codes = {row["Code"] for row in read(PKG / "places.csv")}
    assert len(codes) == 33
    assert {tag for row in FORMS for tag in row["Tags"].split()} <= registered
    assert {code.lstrip("!") for row in RECORDS.values()
            for code in row["Localities"].split()} == codes | {"X"}


def test_places_of_a_word():
    assert form("1.1")["Tags"] == ""  # a general word
    assert places("2.3") == ["South%20Tirhut", "Northeast%20Tirhut"]
    # a word that belongs to no district but stands beside words that do
    assert (places("31.4"), form("31.4")["Notes"]) == (
        [], "General outside the places for which § 31 gives other words.")
    # a word that one district does not use
    assert (places("79.1"), form("79.1")["Notes"]) == ([], "Not in South-East Bihar (§ 79).")


def test_a_reference_in_an_alphabetical_list_does_not_make_a_word_general():
    """§§ 1073–1075, 1183 and 1272 name a word again where another entry refers to it."""
    def mention(section, codes):
        return {"Section": section, "Localities": codes}
    tags = import_source.dialect_tags()
    own, reference = mention("1073", "G"), mention("1073", "")
    assert import_source.places([own, reference], tags) == [tags["G"]]
    # elsewhere, or in another list, a mention without a place says that the word is a general one
    assert import_source.places([own, mention("1183", "")], tags) == []
    assert import_source.places([mention("31", "G"), mention("31", "")], tags) == []
    assert import_source.places([own, mention("31", "X")], tags) == []


# ------------------------------------------------------------------ links


def test_kinds_of_links():
    def link(record):
        row = form(record)
        return row["Parameter_ID"], row["Borrowed_From_Key"], AUDIT[record]["Link_Status"]
    assert link("1.1") == ("14000", "", "inherited")
    # the name of the month keeps kh, where an inherited word has h
    assert link("1082.13") == ("", "id:12149", "borrowed")
    assert AUDIT["1082.13"]["Loan_Sign"] == "keeps kh"
    # "P. gaddī (→ H. gaddī)": Turner himself calls the word a loan
    assert link("125.1") == ("", "id:4053", "borrowed")
    assert AUDIT["125.1"]["Loan_Sign"] == "Turner: from Panjabi through Hindi"
    # Turner has dūbh and sasurār under two numbers each
    assert link("1075.110") == ("", "", "ambiguous")
    assert AUDIT["1075.110"]["Candidates"] == "6203; 6501"
    assert AUDIT["1296.1"]["Candidates"] == "12755; 12754"


def test_link_targets_exist():
    for row in FORMS:
        donor = row["Borrowed_From_Key"]
        assert not row["Parameter_ID"] or row["Parameter_ID"] in CDIAL, row
        assert not donor or donor[3:] in CDIAL and not row["Parameter_ID"], row
        assert not (row["Variant_Of_Key"] or row["Derivation_Parent_Keys"]), row


def test_open_links_name_their_candidates():
    for record, row in AUDIT.items():
        candidates = [part for part in row["Candidates"].split("; ") if part]
        assert all(number in CDIAL for number in candidates), record
        if row["Link_Status"] == "ambiguous":
            assert len(candidates) > 1, record
        elif row["Link_Status"] == "candidates_not_accepted":
            assert candidates, record
        else:
            assert bool(row["Link"]) == (row["Link_Status"] in ("inherited", "borrowed")), record
            assert not candidates, record
        assert bool(row["Loan_Sign"]) == (row["Link_Status"] == "borrowed"), record
        assert bool(row["Link_Basis"]) == (row["Link_Status"] in (
            "inherited", "borrowed", "ambiguous")), record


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
    for number in (counts["form_count"], counts["different_words"], counts["rows_with_places"],
                   counts["corrections"], *counts["audit_statuses"].values(),
                   *counts["link_statuses"].values(), *counts["link_bases"].values()):
        assert re.search(rf"\b{number}\b", text), number


def test_importer_reproduces_the_installed_rows():
    forms, audit = import_source.build()
    assert forms == FORMS
    assert audit == [*AUDIT.values()]
    assert import_source.summary(forms, audit) == MANIFEST["counts"]
