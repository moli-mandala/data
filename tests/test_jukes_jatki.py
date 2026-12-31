"""Jukes, Dictionary of the Jatki or Western Panjábi Language (1900): source package regression tests."""

import csv
import io
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

import _package_modules
from make_cldf import parse_file

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/jukes_jatki_1900"
_PACKAGE, (import_source,) = _package_modules.load(PKG, "import_source")
KEY = "jukes1900jatki"
sys.path.insert(0, str(ROOT))
import tags as registered_tags  # noqa: E402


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
    return [tag.split(":")[3] for tag in form(record)["Tags"].split() if ":srk:" in tag]


# ------------------------------------------------------------------ counts, keys, locators


def test_every_printed_headword_is_accounted_for():
    assert list(AUDIT) == list(RECORDS) and len(AUDIT) == 12221
    assert Counter(row["Status"] for row in AUDIT.values()) == {
        "installed": 12164, "repeats_entry": 33, "letter_heading": 24}
    assert len(FORMS) == len(BY_KEY) == 12475 == MANIFEST["counts"]["form_count"]
    installed = [row for row in AUDIT.values() if row["Status"] == "installed"]
    assert {key for row in installed for key in row["Entry_Keys"].split()} == set(BY_KEY)
    for record, row in AUDIT.items():
        keys = row["Entry_Keys"].split()
        if row["Status"] == "installed":
            assert keys[0] == f"{KEY}:{record}" and len(keys) == len(row["Link_Status"].split())
        elif row["Status"] == "repeats_entry":  # the list on the date palm
            assert row["PDF_Page"] in ("250", "251") and keys[0] in BY_KEY, record
        else:
            assert not keys, record


def test_keys_locators_and_language():
    for row in FORMS:
        page, column, entry = re.fullmatch(
            KEY + r":p(\d+):c([12]):e(\d+)(?::v2)?(?::s\d+)?", row["Entry_Key"]).groups()
        assert row["Source"] == f"{KEY}[p. {page}, col. {column}, entry {entry}]"
        assert row["Language_ID"] == "srk"
    assert {int(record[1:record.index(":")]) for record in RECORDS} == set(range(1, 345))
    for record, row in RECORDS.items():  # the scan has pp. 146 and 147 twice
        page = int(record[1:record.index(":")])
        assert int(row["PDF_Page"]) - page == (10 if page <= 147 else 12), record


def test_rows_are_clean():
    arabic = "\u0600-\u06ff"
    for record in RECORDS.values():
        assert all(value == value.strip() for value in record.values()), record
    for row in FORMS:
        text = "".join(row[field] for field in import_source.FORM_FIELDS if field != "Tags")
        assert unicodedata.normalize("NFC", text) == text, row
        assert not re.search(r"[\ue000-\uf8ff\ufffd{}<>%¦]|  ", text), row
        assert row["Form"] and row["Form"] == row["Form"].strip().lower(), row
        assert not re.search(rf"[.;:()0-9{arabic}]", row["Form"]), row
        assert not re.search(rf"[^{arabic} ]", row["Native"]), row
        assert not re.search(r"^[ ,;:.]|[ ,;:]$|,,|;;| [,;]", row["Gloss"]), row
        assert row["Gloss"].count("(") == row["Gloss"].count(")"), row
        assert not (row["Cognateset"] or row["Phonemic"]), row
    # they refer to Platts's dictionary or to a word that the book lacks
    assert sum(1 for row in FORMS if not row["Gloss"]) == 16


def test_tags_are_registered():
    known = registered_tags.GRAMMATICAL_TAGS | registered_tags.GENDER_TAGS
    known |= {row["Tag"] for row in read(ROOT / "cldf/dialects.csv")
              if row["Tag"].startswith("dialect:srk:")}
    loans = {"loan:English", "loan:Arabic", "loan:Urdu", "loan:Persian"}
    used = Counter(tag for row in FORMS for tag in row["Tags"].split())
    assert set(used) - known == loans
    assert sum(used[loan] for loan in loans) == used["loanword"] == 23


# ------------------------------------------------------------------ from the print to the row


def test_meanings_are_separated_from_the_grammar():
    assert RECORDS["p1:c1:e2"]["Text"] == "Imp. of Áwaṇṛ. To come."
    come = form("p1:c1:e2")
    assert (come["Form"], come["Gloss"], come["Notes"]) == ("á", "come!", "imperative of áwaṇṛ")
    assert come["Derivation_Parent_Keys"] == "" and come["Variant_Of_Key"] == f"{KEY}:p26:c1:e6"
    # a passive or a causal without a meaning of its own, and an entry that only refers to another
    assert form("p4:c2:e14")["Gloss"] == "passive of ‘to be stopped, restrained, prevented’"
    assert form("p5:c2:e4")["Gloss"] == "causal of ‘to rise, to get up, to stand up’"
    assert RECORDS["p5:c1:e6"]["Text"] == "See اٹھوڳ"
    assert form("p5:c1:e6")["Gloss"] == "an eighth share, especially of land"
    assert RECORDS["p5:c1:e6"]["Gloss_From"] == "p5:c2:e6 (see)"


def test_an_entry_with_homonyms_is_divided():
    teal, hard = form("p222:c1:e14"), form("p222:c1:e14:s2")
    assert (teal["Form"], teal["Gloss"], teal["Tags"], teal["Parameter_ID"]) == (
        "karṛá", "the common teal (Boschas crecca)", "noun m", "2787")
    assert (hard["Form"], hard["Gloss"], hard["Tags"], hard["Parameter_ID"]) == (
        "karṛá", "hard", "adj", "2657")
    assert teal["Source"] == hard["Source"]
    # a variant is divided like its main word
    assert form("p24:c2:e17:s2")["Gloss"] == form("p24:c2:e16:s2")["Gloss"] == (
        "out of sight, behind one's back")
    assert form("p24:c2:e17:s2")["Variant_Of_Key"] == f"{KEY}:p24:c2:e16:s2"
    # the senses that stay together are numbered again
    assert form("p128:c2:e12")["Gloss"].startswith("1. a hand") and (
        form("p128:c2:e12:s3")["Gloss"].startswith("yellow jasmine"))
    assert sum(1 for row in AUDIT.values() if " " in row["Entry_Keys"]) == 292


def test_marks_that_hold_for_some_of_the_senses():
    assert (places("p1:c2:e1"), form("p1:c2:e1")["Notes"]) == ([], "sense 2: Shahpur")
    assert places("p1:c1:e3") == ["Shahpur"]
    tenant = form("p173:c2:e1")
    assert tenant["Notes"].startswith(
        "sense 1: Jhang, Multan; sense 2: Dera Ghazi Khan, Muzaffargarh; ")
    assert places("p173:c2:e1") == ["Multan", "Dera%20Ghazi%20Khan", "Muzaffargarh", "Jhang"]
    assert import_source.for_senses(["sense 3: lit. x", "sense 1 opposed to y", "z"], [1, 3]) == [
        "sense 2: lit. x", "sense 1: opposed to y", "z"]
    assert import_source.for_senses(["sense 3: lit. x", "sense 1: w"], [3]) == ["lit. x"]
    assert import_source.numbered(["a", "", "a", "b"]) == ["senses 1, 3: a", "sense 4: b"]
    assert import_source.merged_classes(["noun m", "noun f"]) == ["noun", "mf"]


def test_misprints_stay_in_the_text_and_are_corrected_in_the_columns():
    corrections = read(PKG / "corrections.csv")
    assert Counter(row["Field"] for row in corrections) == {
        "Gloss": 243, "Headword": 91, "Notes": 6, "Native": 5, "Text": 1}
    for row in corrections:
        record = RECORDS[row["Record"]]
        if row["Field"] == "Headword":
            assert (record["Headword_Printed"], record["Headword"]) == (row["Printed"], row["Read"])
        elif row["Field"] in ("Gloss", "Notes"):
            assert row["Printed"].lower() in record["Text"].lower(), row
            assert not re.search(rf"(?<!\w){re.escape(row['Printed'])}(?!\w)",
                                 record[row["Field"]]), row
        elif row["Field"] == "Native":
            assert row["Read"] in record["Native"], row
        else:  # a misprint in the grammar of the entry
            assert row["Printed"] in record["Text"], row


def test_final_aspirates_are_written_as_today():
    assert RECORDS["p29:c2:e16"]["Native"] == "بٹھہ" and form("p29:c2:e16")["Native"] == "بٹھ"
    for printed, headword, native in (
            ("اینٹھہ کڈھنڑ", "Aiṇṭh kaḍhaṇṛ", "اینٹھ کڈھنڑ"),
            ("بانہہ", "Báṇh", "بانہہ"),   # this h is heard
            ("اِیہہ", "Eh", "اِیہہ")):
        assert import_source.native(printed, headword) == native
    # only a final short a is written with a second letter (Bubba, Vigha)
    assert [row["Form"] for row in FORMS
            if re.search("ھ[\u064b-\u0652]*ہ( |$)", row["Native"])] == ["bubba", "vigha"]


def test_words_that_are_printed_in_the_native_script_only():
    words = [record for record, row in RECORDS.items() if row["Reading"] == "native only"]
    assert words == ["p238:c2:e9", "p238:c2:e20"]
    for record in words:
        assert form(record)["Notes"].startswith(
            "printed in the native script only; the romanization is the editors'")


# ------------------------------------------------------------------ links


def test_kinds_of_links():
    def link(record):
        row = form(record)
        return row["Parameter_ID"], row["Borrowed_From_Key"]
    assert link("p222:c1:e14") == ("2787", "")
    # 'sickness' and 'abyss' keep a single stop between vowels
    assert link("p180:c1:e6") == ("", "id:10829") and link("p57:c1:e15") == ("", "id:8054")
    assert AUDIT["p180:c1:e6"]["Loan_Sign"] == "keeps g"
    # Turner calls L. rasoī a loan from Hindi
    assert link("p176:c1:e11") == ("", "id:10656")
    # 'you' (plural) has another origin than 'thou', and its cases belong to it
    assert link("p88:c1:e7") == ("10511", "") and link("p92:c2:e1") == ("5889", "")
    assert form("p88:c1:e6")["Variant_Of_Key"] == f"{KEY}:p88:c1:e7"
    # the second word of a double heading is a variant of the first
    assert form("p108:c1:e9:v2")["Variant_Of_Key"] == f"{KEY}:p108:c1:e9"
    assert MANIFEST["counts"]["link_statuses"] == {
        "unmatched": 7334, "inherited": 3724, "variant": 715, "derived": 518, "borrowed": 115,
        "ambiguous": 65, "candidates_not_accepted": 4}


def test_every_row_has_one_origin_and_its_target_exists():
    for row in FORMS:
        origins = [row[field] for field in (
            "Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys")]
        assert sum(map(bool, origins)) <= 1, row
        number, main, donor, parent = origins
        assert not number or number in CDIAL, row
        assert not donor or donor[3:] in CDIAL, row
        for target in filter(None, (main, parent)):
            assert target in BY_KEY and target != row["Entry_Key"], row


@pytest.mark.parametrize("column", ["Variant_Of_Key", "Derivation_Parent_Keys"])
def test_no_entry_leads_back_to_itself(column):
    for row in FORMS:
        seen = {row["Entry_Key"]}
        while target := row[column]:
            assert target not in seen, target
            seen.add(target)
            row = BY_KEY[target]


def test_open_links_name_their_candidates():
    for record, row in AUDIT.items():
        candidates = [part for part in row["Candidates"].split("; ") if part]
        assert all(re.sub(r"^\d+:", "", part) in CDIAL for number in candidates
                   for part in number.split("/")), row
        statuses = row["Link_Status"].split()
        assert bool(candidates) == bool({"ambiguous", "candidates_not_accepted"} & {*statuses}), row
        assert bool(row["Loan_Sign"]) == ("borrowed" in statuses), row
        assert bool(row["Link"]) == bool({"inherited", "borrowed"} & {*statuses}), row


# ------------------------------------------------------------------ transcription


def test_the_build_reads_every_form():
    errors = io.StringIO()
    parsed, _ = parse_file(str(import_source.FORM_OUTPUT), errors, file_num=import_source.STEM)
    assert len(parsed) == len(FORMS) and not errors.getvalue()
    for node in parsed:
        assert not re.search("(^|[^aeiou\u0304])\u0303",
                             unicodedata.normalize("NFD", node.form.replace("ñ", "n"))), node.form


@pytest.mark.parametrize("printed, house", [
    ("ḅáṇh", "ɓā̃h"),
    ("ḍ̣ehmú", "ᶑehmū"),
    ("j̄áwaṇṛ", "ʄāvaṇ"),
    ("roġ", "roɠ"),
    ("aġarai", "aɣarai"),       # here ġ is the letter ghain
    ("karṛá", "karṛā"),
    ("aiṇṭh", "aiṇṭʰ"),
    ("meṇjh", "meñjʰ"),
    ("k̲h̲ushí", "xuśī"),
    ("naz̤ar", "nazar"),
    ("chhauḍá", "cʰauḍā"),
])
def test_house_transcription(printed, house):
    profile = Tokenizer(str(ROOT / "conversion/jukes-jatki.txt"))
    assert unicodedata.normalize("NFC", profile(
        printed, column="IPA", segment_separator="")) == unicodedata.normalize("NFC", house)


# ------------------------------------------------------------------ audit and reproduction


def test_seeded_sample_has_no_material_errors():
    sample = read(PKG / "sample.csv")
    assert len(sample) == 20
    assert {row["Material_Error"] for row in sample} == {"no"}
    assert [row["Entry_Key"] for row in sample] == MANIFEST["seeded_sample"]["records"]
    assert MANIFEST["seeded_sample"]["material_errors"] == 0


def test_readme_counts_match_the_manifest():
    text = (PKG / "README.md").read_text(encoding="utf-8").replace(",", "")
    counts = MANIFEST["counts"]
    fields = Counter(row["Field"] for row in read(PKG / "corrections.csv"))
    for number in (counts["form_count"], counts["entries_divided"], counts["without_meaning"],
                   counts["meaning_from_another_entry"], counts["corrections"],
                   counts["form_count"] - counts["with_native_spelling"],
                   counts["rows_by_place"]["cdial-srk-shahpur"], fields["Headword"],
                   *counts["audit_statuses"].values(), *counts["link_statuses"].values(),
                   *counts["link_bases"].values()):
        assert re.search(rf"\b{number}\b", text), number


def test_importer_reproduces_the_installed_rows():
    forms, audit = import_source.build()
    assert [{field: row[field] for field in import_source.FORM_FIELDS} for row in forms] == FORMS
    assert audit == [*AUDIT.values()]
    assert import_source.summary(forms, audit) == MANIFEST["counts"]
