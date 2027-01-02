"""The links of the Sheth articles of December 2026 to Turner's dictionary, and September's corrected ones."""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from compiled import home

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "curation/etymology-lab/sheth-complex-cdial-20261231"
sys.path.insert(0, str(PACKAGE))

import build_links as B  # noqa: E402
import correct_20260914 as C  # noqa: E402


@pytest.fixture(scope="module")
def table():
    return B.decisions()


@pytest.fixture(scope="module")
def etyma():
    """Turner's entries in the compiled tables, with the number that a merged one points to."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        return {row["ID"]: row["Redirect"] for row in csv.DictReader(handle)
                if row["Language_ID"] == "Indo-Aryan" and row["ID"][0].isdigit()}


def test_link_files_are_what_the_table_of_decisions_gives(table):
    for stem, rows in B.links(table).items():
        assert B.installed(stem) == rows


def test_every_sense_of_a_headword_was_decided_once(table):
    decided = Counter(f"sheth1923:{line['Entry']}:s{sense}:v1" for line in table for sense in line["Senses"].split(","))
    assert set(decided.values()) == {1}
    rows = B.source_rows(B.PRAKRIT).values()
    headwords = {row.key for row in rows if not row.variant_of and not re.search(":(sub|paradigm):", row.key)}
    assert set(decided) == headwords


def test_only_headwords_and_their_equivalents_have_links_of_their_own():
    """A link takes the place of the one to the main spelling or to the parts of a compound."""
    prakrit, sanskrit = ({row["Form_ID"] for row in B.installed(stem)} for stem in (B.PRAKRIT, B.SANSKRIT))
    rows = {row.id: row for row in B.source_rows(B.PRAKRIT).values()}
    assert prakrit <= set(rows)
    assert not any(rows[form].variant_of or rows[form].parents for form in prakrit)
    assert not any(re.search(":(sub|paradigm):", rows[form].key) for form in prakrit)
    assert sanskrit <= {row.id for row in B.source_rows(B.SANSKRIT).values()}


def test_septembers_links_belong_to_rows_that_hang_on_no_other():
    for stem in (C.PRAKRIT, C.SANSKRIT):
        rows = {row.id: row for row in B.source_rows(stem).values()}
        linked = {row["Form_ID"] for row in B.installed(stem)}
        assert linked <= set(rows)
        assert not [rows[form].key for form in linked if rows[form].variant_of or rows[form].parents]


def test_links_lead_to_entries_of_turner(etyma):
    for stem in (B.PRAKRIT, B.SANSKRIT, C.PRAKRIT, C.SANSKRIT):
        wrong = {home(row["Etymon_ID"]) for row in B.installed(stem)} - {entry for entry, other in etyma.items() if not other}
        assert not wrong, (stem, wrong)


@pytest.mark.parametrize("entry, sense, prakrit, sanskrit", [
    ("p2:e26", 1, "238", "238"),            # अइट्ठ [अदृष्ट]: headword
    ("p17:e19", 1, "68-2x", ""),            # अग्गल 'more': agra with -la
    ("p210:e14", 1, "2668-2", "2668-2"),    # कंटग: not the second number, 14348, in the Addenda
    ("p216:e8", 1, "2814", "-"),            # कड [कृत]: under the verb, where Turner does not print kr̥tá
    ("p227:e1", 1, "2779", "2779"),         # कर 'hand'
    ("p227:e1", 2, "2780", "2780"),         # कर 'tax'
    ("p227:e1", 5, "2782", "-"),            # कर 'hail'
    ("p248:e24", 1, "3597", "3597-2"),      # कुंच [क्रौञ्च]: the word krúñca, the equivalent krauñcá
    ("p461:e22", 1, "6316", "6316"),        # दास 'slave'
    ("p461:e22", 2, "6314", "6314"),        # दास 'fisherman'
    ("p667:e26", 1, "-", "-"),              # मज्जण 'bathing', not mārjana 'cleaning'
    ("p712:e20", 1, "2461", "-"),           # रिट्ठि 'sword'
    ("p712:e20", 2, "10748", "10748"),      # रिट्ठि 'misfortune'
    ("p712:e20", 3, "-", "-"),              # रिट्ठि 'hole'
    ("p841:e12", 1, "-", "-"),              # संथव 'praise': saṁstava is not saṁstāva
    ("p907:e8", 1, "-", "-"),               # सीअ [सद्]: sīdati is not śīyatē
    ("p943:e23", 1, "14017", ""),           # हल्लप्फल "confusion": Turner cites it there
    ("p594:e27", 1, "8955?", ""),           # पाह [प्र + अर्थय्]: the h is irregular
])
def test_decision_that_needed_care(table, entry, sense, prakrit, sanskrit):
    line, = (line for line in table if line["Entry"] == entry and str(sense) in line["Senses"].split(","))
    assert (line["Etymon"], line["Equivalent_Etymon"]) == (prakrit, sanskrit)


def test_uncertain_links_say_why(table):
    uncertain = [line for line in table if "?" in line["Etymon"] + line["Equivalent_Etymon"]]
    assert len(uncertain) == 4
    assert all(line["Remark"] for line in uncertain)


def test_septembers_links_to_words_of_similar_spelling_are_corrected():
    lines = C.corrections()
    assert len({(line["Entry"], line["Senses"]) for line in lines}) == len(lines)
    assert all(line["Was"] not in (line["Etymon"], line["Equivalent_Etymon"]) for line in lines)
    for stem, rows in C.corrected().items():
        assert B.installed(stem) == rows
