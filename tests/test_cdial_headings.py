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
from turner_sections import PLACE  # noqa: E402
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


# ---------------------------------------------------------------- the build


@pytest.fixture
def small_build(tmp_path, monkeypatch):
    """A function that builds some of Turner's entries alone and says where each of his words stands."""
    import burushaski_comparisons
    import link_refs
    import make_cldf
    import unify_cldf

    def table(name, lines):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        with (tmp_path / name).open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(lines)

    def read(name, folder=ROOT):
        with (folder / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.reader(handle))

    def build(*numbers):
        cdial, params, (header, *inferred) = (read(f"data/cdial/{name}.csv") for name in ("cdial", "params", "inferred-extensions"))
        kept = [place for place, line in enumerate(cdial) if line[1] in numbers]
        moved = {str(old): new for new, old in enumerate(kept)}  # the third table names line numbers
        table("data/cdial/cdial.csv", [cdial[place] for place in kept])
        table("data/cdial/params.csv", [line for line in params if line[0] in numbers])
        table("data/cdial/inferred-extensions.csv", [header, *([moved[line[0]], *line[1:]] for line in inferred if line[0] in moved)])
        table("data/cdial/section-addresses.csv", read("data/cdial/section-addresses.csv"))
        for name in ("munda/forms", "munda/params", "dedr/dedr_new", "dedr/pdr", "dedr/params", "dbia/forms", "dbia/params", "etymologies"):
            table(f"data/{name}.csv", [])
        table(make_cldf.MERRIAM_DRAVIDIAN_DB_FILE, [])
        table("data/nuristani_cognates.csv", [["Ancestor_ID"]])
        table("data/strand_oia_redirects.csv", [["Strand_ID", "CDIAL_ID"]])
        for name in ("cross-family-comparisons", "manual-cross-family-comparisons", "dbia/comparisons"):
            table(f"data/{name}.csv", [make_cldf.CROSS_FAMILY_COLUMNS])
        for name in ("languages", "dialects"):
            table(f"cldf/{name}.csv", read(f"cldf/{name}.csv"))
        monkeypatch.chdir(tmp_path)
        for name in ("lang_set", "param_set", "included_params"):
            monkeypatch.setattr(make_cldf, name, set())
        monkeypatch.setattr(make_cldf.cognate_sets, "entries", lambda: [])
        monkeypatch.setattr(make_cldf.cognate_sets, "texts", lambda: [])
        monkeypatch.setattr(unify_cldf, "load_burushaski_catalog", lambda: [])
        monkeypatch.setattr(unify_cldf, "append_burushaski_comparisons", lambda rows: burushaski_comparisons.append_comparisons(
            rows, tmp_path / "cldf/comparisons.csv"))
        monkeypatch.setattr(unify_cldf, "write_burushaski_comparison_audit", lambda rows: burushaski_comparisons.write_audit(
            rows, tmp_path / "data/burushaski-audit.csv"))
        make_cldf.main()
        with open("cldf/parameters.csv", encoding="utf-8", newline="") as handle:
            merges = link_refs.compute_merges(list(csv.DictReader(handle)))
        table("cldf/merges.csv", [["Addendum_ID", "Main_ID"], *merges.items()])
        unify_cldf.main()
        header, *rows = read("cldf/forms.csv", tmp_path)
        forms = {row[0]: dict(zip(header, row)) for row in rows}
        words = defaultdict(set)
        header, *rows = read("cldf/edges.csv", tmp_path)
        for edge in (dict(zip(header, row)) for row in rows):
            if edge["Kind"] == "reflex":
                words[edge["Parent_ID"]].add((forms[edge["Child_ID"]]["Language_ID"], forms[edge["Child_ID"]]["Original"]))
        return {row["ID"]: row["Form"] for row in forms.values() if row["Status"] == "entry" or PLACE.fullmatch(row["ID"])}, words

    return build


def test_a_word_stands_under_the_form_that_turner_has_it_from(small_build):
    forms, words = small_build("2245", "14327", "5401", "14532", "7150", "11048")
    # the number before the words, and a form that only their heading names
    assert forms["11048-2"] == "likʰyatē" and ("H", "likhnā") in words["11048-2"]
    assert forms["7150-2"] == "*nikka" and ("H", "nīkā") in words["7150-2"]
    # an addendum whose headword stands inside the entry: 14327 upaviṣṭa, and 14532 *jhūṭa, the fourth form of 5401
    assert forms["2245-3"] == "upaviṣṭa" and ("Sv", "beṭho") in words["2245-3"]
    assert forms["5401-4"] == "*jʰūṭa" and ("G", "jhūṛī") in words["5401-4"]
    assert not {("H", "likhnā"), ("H", "nīkā"), ("Sv", "beṭho"), ("G", "jhūṛī")} & (words["11048"] | words["7150"] | words["2245"] | words["5401"])
