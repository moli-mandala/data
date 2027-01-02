"""Answers that a comma divides in one cell (YAML `forms.comma_alternates`, with `gloss.parallel`).

Six survey lists ask for two forms of a verb in one prompt ("eat!, he ate") and write both answers in one
cell; others write two words for one thing there ("pʌhʌ, hiɖu" 'roof'). Each answer is a word of its own, as
in tests/test_slash_alternates.py for the cells that a slash divides.
"""
import csv
import io
from pathlib import Path

import pytest

import form_corrections
import make_cldf
import source_meta

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"


def read(stem):
    errors = io.StringIO()
    rows, _ = make_cldf.parse_file(str(FORMS / f"{stem}.csv"), errors, file_num="F", param_counter={})
    assert not errors.getvalue()
    return rows


def answers(rows, key):
    return [(row.form, row.gloss) for row in rows if row.entry_key.split(":variant:")[0] == key]


def test_expansion_rules():
    expand = make_cldf.expand_comma_alternates
    assert expand("khɑ, khɑjo") == ["khɑ", "khɑjo"]
    assert expand("sudʒi, susi, sudʒi") == ["sudʒi", "susi"]
    # a comma within brackets divides nothing, and a dangling one adds no answer
    assert expand("gel (o, a)") == ["gel (o, a)"]
    assert expand("hap,") == ["hap"]
    assert expand("hap") == ["hap"]


def test_meanings_go_with_the_answers_in_their_order():
    def cell(form, gloss, **settings):
        return make_cldf.answers_in_cell(form, gloss, commas=True, **settings)

    # the group says which answers can be spellings of one word: only those with the same meaning
    assert cell("khɑ, khɑjo", "eat!, he ate", parallel=True) == [
        ("khɑ", "eat!", (0, 0)), ("khɑjo", "he ate", (1, 0))]
    assert cell("hap, goɖhu", "snake", parallel=True) == [("hap", None, (0, 0)), ("goɖhu", None, (0, 0))]
    # one answer to two questions, or three to two, keep the whole prompt
    assert cell("khɑ", "eat!, he ate", parallel=True) == [("khɑ", None, (0, 0))]
    assert [answer[1] for answer in cell("a, b, c", "eat!, he ate", parallel=True)] == [None] * 3
    # a list that does not promise this order
    assert [answer[1] for answer in cell("khɑ, khɑjo", "eat!, he ate")] == [None, None]
    # a slash within an answer stands for another form of it
    assert cell("le / leu, leʒo", "take!, he took", slashes=True, parallel=True) == [
        ("le", "take!", (0, 0)), ("leu", "take!", (0, 0)), ("leʒo", "he took", (1, 0))]


@pytest.mark.parametrize("stem, more, variants", [
    ("20260828-sil-nimadi", 253, 0),
    ("20260828-sil-bareli-pauri", 501, 2),
    ("20260914-sil-bhumij", 164, 0),
    ("20260829-sil-northern-dhule-bhils", 58, 2),
    ("20260829-sil-adi", 1, 1),
    ("20260927-behera-whole-additions", 22, 0),
])
def test_two_answers_in_one_cell_are_two_words(stem, more, variants):
    left_out = {key for key, item in form_corrections.load().items() if item.action == "drop"}
    with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        raw = [row for row in csv.reader(stream) if row[10] not in left_out]
    rows = read(stem)
    later = [row for row in rows if "." in row.id]
    assert len(rows) == len(raw) + more and len(later) == more
    assert not any("," in row.form for row in rows)
    assert sum(bool(row.variant_of) for row in later) == variants
    # the first answer keeps the address of the cell
    assert [row.entry_key for row in rows if "." not in row.id] == [row[10] for row in raw]


def test_an_order_and_what_was_done():
    rows = read("20260828-sil-nimadi")
    assert answers(rows, "silnimadi2012:g194:sil-nimadi-2012-sonipura-patidar:i1") == [
        ("ūḍijā", "fly!"), ("ūḍigayo", "it flew")]
    fly, flew = (row for row in rows if row.entry_key.startswith("silnimadi2012:g194:sil-nimadi-2012-sonipura-patidar:i1"))
    assert (fly.ipa, flew.ipa) == ("uɖidʒɑ", "uɖigʌjo")
    assert fly.old_form == flew.old_form == "uɖidʒɑ, uɖigʌjo"
    assert flew.entry_key == f"{fly.entry_key}:variant:2" and not flew.variant_of_key

    rows = read("20260828-sil-bareli-pauri")
    # the prompt says "he is, he was hungry"
    assert answers(rows, "silbareli2018:g184:sil-bareli-2018-rathwi-bareli-chiklia:i1") == [
        ("bʰūkalū cʰe", "he is hungry"), ("bʰūkalū hɔtū", "he was hungry")]

    rows = read("20260927-behera-whole-additions")
    eat, ate = (row for row in rows if row.entry_key.startswith("behera2022korwakodaku:comparison:item182:sitek:response1"))
    assert (eat.form, ate.form) == ("kʰəl", "u kʰəlok")
    # the cell was tagged as an expression of several words, and only one of its answers is one
    assert "multiword-expression" not in eat.tags.split() and "multiword-expression" in ate.tags.split()
    # "Khŏṛō, au" is one answer in a list without the setting
    assert source_meta.load().file_flag("20260927-behera-whole-additions", "forms", "comma_alternates") is True


def test_a_cell_that_the_comma_divides_by_default_has_a_meaning_for_each_answer_too():
    """The lists of Malvi and Rajasthani do not set `comma_alternates`, so a comma divides their cells as in most files."""
    rows = [row for row in read("20260828-sil-malvi") if "item 197, Ujjaini-Malvi-Harsodan]" in row.source]
    assert [(row.form, row.gloss, row.old_form, row.variant_of) for row in rows] == [
        ("jāo", "go!", "dʒɑo", ""), ("gyo", "he went", " gjo", "")]
    rows = [row for row in read("20230521-rajasthani") if "pjasa" in row.old_form and "," not in row.gloss]
    assert [(row.form, row.gloss) for row in rows] == [("pyāsāhe", "he is thirsty"), ("pyāsātʰā", "he was thirsty")]


def test_a_corrected_word_is_corrected_in_its_phonemic_spelling_too():
    correction = form_corrections.Correction("k", "a|ida", "edit", "alida", "", "why")
    cell = ["ho", "", "a|ida", "ate", "", "a|ida", "", "", "", "", "k"]
    row = make_cldf.Row(cell, "F-0")
    assert form_corrections.apply(row, {"k": correction}) and row.form == row.ipa == "alida"
    cell[5] = "another analysis"
    row = make_cldf.Row(cell, "F-0")
    assert form_corrections.apply(row, {"k": correction}) and row.form == "alida" and row.ipa == cell[5]


@pytest.mark.parametrize("table, printed, word", [
    # Norton and Fawcett write a comma between syllables
    ("cust-norton-korku-1884", "mī,ā", "mīā"),
    ("cust-norton-korku-1884", "tūrū,ī,ā", "tūrūīā"),
    ("fawcett-saora-1888", "ka,ke,yan", "kakeyan"),
])
def test_a_comma_between_syllables_is_no_part_of_the_word(table, printed, word):
    assert make_cldf.convertors[table](printed, column="IPA").replace(" ", "") == word
