"""The numbers and headings by which Turner sorts the words of an entry, and the forms that he names in them."""

import csv
import html
import pickle
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from section_addresses import SectionAddresses  # noqa: E402
from unify_cldf import form_number, heading_text, load_headings  # noqa: E402


@pytest.mark.parametrize("heading, number", [
    ("2", 2),
    ("2. †<b>*kr̥ntyatē</b> 'is cut'", 2),
    ("4. <b>*kr̥mukalī-,</b> <i>°likā</i>- or <i>*kram°</i> or <i>*krum°</i>", 4),
    ("5. Nom", 5),
    ("Addenda: <b>aṅkurá-</b>. 2", 2),
    ("Addenda: <b>avanamati.</b> 1", 1),
    ("Addenda: <b>khalla-</b>². 3", 3),
    # Turner counts the words that they were crossed with, not the forms of the headword
    ("6. X <smallcaps>bandhati</smallcaps>", 0),
    # words of the whole entry
    ("", 0),
    ("Deriv", 0),
    ("Deriv. vbs", 0),
    ("Addenda: <b>kṣudrá-</b>", 0),
    ("Addenda: <b>*gāra-</b> [Cf. <smallcaps>ghāra</smallcaps>-]", 0),
])
def test_a_heading_names_the_form_of_its_words(heading, number):
    assert form_number(heading, last=7) == number


@pytest.mark.parametrize("heading", [
    "ext. -<i>ḍa</i>-", "Caus", "redup", "Poss", "H →", "altern. &lt; 2", "X <smallcaps>antarīya</smallcaps>-",
])
def test_any_other_heading_stays_below_the_number_before_it(heading):
    assert form_number(heading, last=7) == 7
    assert form_number(heading, last=0) == 0


def test_the_text_of_a_heading_has_no_markup():
    assert heading_text("*<i>kī</i>- &lt; <i>kia</i>- replaced by <i>*kītta</i>- ") == "*kī- < kia- replaced by *kītta-"


# ---------------------------------------------------------------- data/cdial/headings.csv

HEADINGS = load_headings()
ROWS = [row for rows in HEADINGS.values() for row in rows.values()]


@pytest.fixture(scope="module")
def main_entry():
    """The entry that an addendum adds to."""
    with (ROOT / "cldf/merges.csv").open(encoding="utf-8", newline="") as handle:
        return {row["Addendum_ID"]: row["Main_ID"] for row in csv.DictReader(handle)}


def test_each_heading_stands_above_words_of_its_entry(main_entry):
    with (ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as handle:
        below, last, entry = defaultdict(set), 0, ""
        for row in csv.reader(handle):
            heading = row[8].partition(":")[2]
            last = form_number(heading, 0 if row[1] != entry else last)
            entry = row[1]
            below[main_entry.get(entry, entry)] |= {last, heading_text(heading)}
    with (ROOT / "data/cdial/headings.csv").open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(ROWS)  # none stands there twice
    assert not [(entry, heading) for entry, rows in HEADINGS.items() for heading in rows if heading not in below[entry]]


def test_each_form_has_an_address_of_its_entry():
    made = SectionAddresses.read()
    with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as handle:
        entries = {row[0] for row in csv.reader(handle)}
    for row in ROWS:
        assert row["Entry"] in entries, row
        if row["Form"]:
            assert re.fullmatch(rf"{row['Entry']}-\d+x?", row["Section"]), row
            assert made.sections[row["Section"]].split(" #")[0] == row["Form"], row
        elif row["Section"]:  # it leads to an entry that is there without it
            assert row["Section"] in entries or row["Section"] in made.sections.keys() - made.leads_to.keys(), row
    # a second row may lead to a form, but only one makes it
    forms = [row["Section"] for row in ROWS if row["Form"]]
    assert len(forms) == len(set(forms))


def test_each_printed_form_stands_in_turners_text(main_entry):
    with (ROOT / "data/cdial/cdial.pickle").open("rb") as handle:
        pages = "\n".join(pickle.load(handle))
    texts = defaultdict(str)
    for number, text in re.findall(r"<hw>\s*<number>\s*([^<]*?)\s*</number>(.*?)</hw>", pages, re.S):
        text = html.unescape(re.sub(r"<[^>]+>", "", text))
        texts[main_entry.get(number, number)] += " " + unicodedata.normalize("NFC", re.sub(r"\s+", " ", text))
    assert not [(row["Entry"], row["Printed"]) for row in ROWS if row["Printed"] not in texts[row["Entry"]]]
    for row in ROWS:
        if row["Form"] and not row["Printed"]:  # Turner only describes it, so the form is a reconstruction of ours
            assert row["Form"].startswith("*") and row["By"], row
        elif row["Form"]:  # his star stays
            assert row["Form"].startswith("*") or not row["Printed"].startswith("*"), row
