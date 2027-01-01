"""Loans that Turner lists behind the lending word ("H. makkhan m. (→ N. makkhan)")."""
import csv
import importlib
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from data.cdial import corrections
from infer_extensions import OUT_CSV
from unify_cldf import lending_language, loan_sources, section_flags
from utils import language_code

CDIAL = Path(__file__).parents[1] / "data/cdial"


@pytest.fixture(scope="module")
def loan_lists():
    with pytest.MonkeyPatch.context() as patch:  # data/dedr has a module `abbrevs` too
        patch.setitem(sys.modules, "abbrevs", importlib.import_module("data.cdial.abbrevs"))
        return importlib.import_module("data.cdial.loan_lists")


@pytest.fixture(scope="module")
def rows():
    with (CDIAL / "cdial.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def loans(rows, entry):
    return [(row[0], row[2], row[8].partition(":")[2]) for row in rows if row[1] == entry and "→" in row[8]]


def take(loan_lists, text):
    """The text with ¤ for each list, and (words, doubtful, lending language) of the lists."""
    found = []
    marked = loan_lists.take_lists(text, found)
    assert "→" not in marked
    return loan_lists.MARKS.sub("¤", marked), [loans[1:] for loans in found]


def test_a_list_leaves_the_paragraph_and_stays_in_the_note_of_its_word(loan_lists):
    text, found = take(loan_lists, "H. <i>makkhan</i> m. (→ N. <i>makkhan</i>); G. <i>mākhaṇ</i> n.")
    assert text == "H. <i>makkhan</i> m; ¤. ; G. <i>mākhaṇ</i> n."
    assert found == [("N. <i>makkhan</i>", False, "")]


def test_a_list_without_brackets_ends_at_the_semicolon(loan_lists):
    text, found = take(loan_lists, "P. <i>vaṭṭī</i> → S. <i>vaṭī</i>, K. <i>waṭi</i>; G. <i>vāṭ</i>")
    assert text == "P. <i>vaṭṭī</i> ¤; G. <i>vāṭ</i>"
    assert found == [("S. <i>vaṭī</i>, K. <i>waṭi</i>", False, "")]


def test_a_list_inside_a_list_belongs_to_the_inner_word(loan_lists):
    text, found = take(loan_lists, "H. <i>a</i> (→ P. <i>b</i> (→ K. <i>c</i>), N. <i>d</i>)")
    assert (text, found) == ("H. <i>a</i> ¤", [("P. <i>b</i> (→ K. <i>c</i>), N. <i>d</i>", False, "")])
    assert take(loan_lists, found[0][0]) == ("P. <i>b</i> ¤, N. <i>d</i>", [("K. <i>c</i>", False, "")])


@pytest.mark.parametrize("text", [
    "L. <i>ghor</i> (prob. → Psht. <i>γōr</i>)",
    "L. <i>ghor</i> (? → Psht. <i>γōr</i>)",
    "L. <i>ghor</i> (→ or poss. ← Psht. <i>γōr</i>)",
])
def test_doubt_is_kept(loan_lists, text):
    assert take(loan_lists, text) == ("L. <i>ghor</i> ¤", [("Psht. <i>γōr</i>", True, "")])


def test_a_reconstruction_lends_the_words_behind_it(loan_lists):
    assert take(loan_lists, "[MIA. <i>*nindrā</i>- → Psht. <i>nīnd</i>]")[1] == [("Psht. <i>nīnd</i>", False, "MIA")]
    assert take(loan_lists, "— <i>*kakka</i>- → Par. <i>kak</i>.")[1] == [("Par. <i>kak</i>", False, "Indo-Aryan")]


def test_an_unclosed_bracket_does_not_hide_the_rest(loan_lists):
    text, found = take(loan_lists, "<b>krōśa</b> [√<smallcaps>kruś</smallcaps> H. <i>kos</i> m. (→ N. <i>kos</i>)")
    assert text.endswith("H. <i>kos</i> m; ¤. ") and found == [("N. <i>kos</i>", False, "")]


def test_arrows_that_name_no_loan_are_left_in_the_text(loan_lists):
    for text in ("Kho. <i>dum</i> (→ Par.), Kal. <i>dhūm</i>", "Pers. <i>seb</i> ↛ H. <i>seb</i>"):
        found = []
        assert loan_lists.take_lists(text, found) == text.replace("↛", "→") and not found


def test_examples_after_a_contrast_are_no_loans(loan_lists):
    assert take(loan_lists, "H. <i>a</i> (→ N. <i>b</i>: but S. <i>c</i>)")[1] == [("N. <i>b</i>", False, "")]


def test_readings_must_fit_the_entry():
    corrected, readings = corrections.corrected, [("loan-lists.csv", "EP. <i>", "P. <i>")]
    assert corrected("EP. <i>maknā</i>", readings) == "P. <i>maknā</i>"
    with pytest.raises(ValueError, match="loan-lists.csv: .* stands 0 times"):
        corrected("P. <i>maknā</i>", readings)
    with (CDIAL / "loan-lists.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) > 100
    assert all(row["Reason"] and row["Printed"] != row["Read_As"] for row in table)


@pytest.mark.parametrize(("entry", "expected"), [
    ("10378", [("H", "makkhan", "P →"), ("H", "makhan", "P →"), ("N", "makkhan", "P →"), ("Or", "makhana", "P →")]),
    # Gilgit Shina lends one word, a Middle Indo-Aryan reconstruction the others
    ("1907", [("Ḍ", "hutinā", "gil →"), ("Ash", "utin", "MIA →"), ("Wg", "utin", "MIA →"), ("Kt", "wutin", "MIA →")]),
    # the headword itself lends the word; Jambu has no Malay, to which another arrow leads
    ("12432", [("Bur", "čhiškinʌs", "Indo-Aryan →")]),
])
def test_reviewed_loans(rows, entry, expected):
    assert loans(rows, entry) == expected


def test_each_loan_is_stored_once(rows):
    found = [row for row in rows if "→" in row[8]]
    assert len(found) > 1300
    count = Counter((row[1], row[8], row[0], row[2]) for row in found)
    assert [loan for loan, times in count.items() if times > 1] == []


def test_every_section_label_names_one_lending_language(rows):
    # 12772 has a heading of Turner's own with an arrow: ``Pre-IA. *ċvitra- … Kaf. c̣- → Ind. *ciṭṭa-``
    labels = {row[8].partition(":")[2] for row in rows if "→" in row[8] and row[1] != "12772"}
    assert all(label.endswith((" →", " →?")) for label in labels)
    codes = set()
    for table, column in (("languages.csv", "ID"), ("dialects.csv", "Source_Language_ID")):
        with (CDIAL.parents[1] / "cldf" / table).open(encoding="utf-8-sig", newline="") as handle:
            codes |= {row[column] for row in csv.DictReader(handle)}
    assert {language_code(label.partition(" →")[0]) for label in labels} <= codes


def test_no_mark_of_the_list_finder_reaches_the_table(rows):
    assert not [row for row in rows if any(c == "↛" or "\U000F0000" <= c <= "\U000FFFFD" for c in "".join(row))]


def row(identifier, language, form, section, note="", tags=""):
    return {
        "ID": identifier, "Parameter_ID": "7", "Language_ID": language, "Original": form,
        "Cognateset": section, "Description": note, "Tags": tags,
    }


def test_a_loan_hangs_on_the_word_whose_note_lists_it():
    aliases = {
        "gil": {"Language_ID": "Sh", "Tag": "dialect:Sh:gil:Gilgit", "Name": "Gilgit"},
        "Pas": {"Language_ID": "Pas", "Tag": "", "Name": ""},
    }
    forms = [
        row("head", "Indo-Aryan", "a", "1:", "m; (→ Par. <i>pa</i>)"),
        row("plain", "Sh", "b", "2:", "(→ Bur. <i>bo</i>)"),
        row("gilgit", "Sh", "c", "2:", "(→ Ḍ. <i>co</i>)", "dialect:Sh:gil:Gilgit"),
        row("hindi", "H", "d", "2:"),
        row("hindi-2", "H", "e", "2:", "(prob. → N. <i>e</i>, P. <i>e</i>)"),
        row("hindi-3", "H", "f", "2:", "(→ N. <i>f</i> (→ Ku. <i>f</i>))"),
        row("1", "Par", "pa", "1:Indo-Aryan →"),
        row("2", "Bur", "bo", "2:Sh →"),
        row("3", "D", "co", "2:gil →"),
        row("4", "P", "e", "2:H →?"),
        row("5", "N", "f", "2:H →", "(→ Ku. <i>f</i>)"),
        row("6", "Ku", "f", "2:N →"),
        row("7", "Psht", "x", "2:MIA →"),
        row("8", "N", "y", "3:H →"),
    ]
    assert loan_sources(forms, {"Indo-Aryan", "Sh", "H", "N", "MIA"}, aliases) == {
        "1": "head", "2": "plain", "3": "gilgit", "4": "hindi-2", "5": "hindi-3", "6": "5",
    }


def test_the_label_before_the_arrow_names_the_lender():
    assert [lending_language(heading) for heading in ("H →", "WPah.poet →?", "Indo-Aryan →")] == ["H", "WPah.poet", "Indo-Aryan"]
    # 12772: S. ciṭo, P. ciṭṭā 'white'
    assert lending_language("Pre-IA. <i>*ċvitra</i>- &gt; <i>*ċritta</i>- &gt; Kaf. <i>c̣</i>- → Ind. <i>*ciṭṭa</i>-") == "Kaf"


def test_a_doubted_loan_is_uncertain():
    assert section_flags("H →?") == ["uncertain"] and section_flags("H →") == []


def test_no_suffix_is_inferred_from_the_shape_of_a_loan():
    with OUT_CSV.open(encoding="utf-8", newline="") as handle:
        assert not [row for row in csv.DictReader(handle) if "→" in row["Cognateset"]]
