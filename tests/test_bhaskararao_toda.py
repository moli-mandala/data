import csv
import importlib.util
import re
import sys
import unicodedata
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
RAW_DATA = ROOT / "data/other/forms/raw_data"
FORMS = ROOT / "data/other/forms/20260813-bhaskararao-toda.csv"
AUDIT = RAW_DATA / "20260813-bhaskararao-toda-audit.csv"
ALIASES = ROOT / "data/other/form_aliases/20261231-bhaskararao-toda.csv"
SCRIPT = RAW_DATA / "bhaskararao_toda.py"
SPEC = importlib.util.spec_from_file_location("bhaskararao_toda_extractor", SCRIPT)
toda = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = toda
SPEC.loader.exec_module(toda)

VALID = {number: number for number in ("11", "212", "221", "2017", "4096")}
# a page that the dictionary does not have, so that no reading made by hand applies
PAGE = 999


def article(number, head, text):
    return toda.Entry(PAGE + 16, PAGE, number, head, [f"{head} {text}"])


def words(*articles):
    rows, audit, held = toda.build_rows(articles, VALID)
    assert all(len(row) == toda.RICH_COLUMNS for row in rows)
    return {row[10].rsplit(f"p{PAGE}:", 1)[1]: row for row in rows}, audit, held


def key(place):
    return f"bhaskararao-toda2025:{place}"


@pytest.fixture(scope="module")
def forms():
    with FORMS.open(encoding="utf-8", newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


@pytest.fixture(scope="module")
def audit():
    with AUDIT.open(encoding="utf-8", newline="") as stream:
        return {row["Entry_Key"]: row for row in csv.DictReader(stream)}


# ---------------------------------------------------------------- reading


def test_a_mark_that_the_pdf_puts_on_a_later_letter_goes_back():
    entry = article(1, "kiɫy-̣ (kiɫc-)̣", "vt. to pinch with fingers. 2")
    assert toda.read_entry(entry) == ("kiɫ̣y- (kiɫ̣c-)", "vt. to pinch with fingers. 2")


@pytest.mark.parametrize("head, form, stems, others", [
    ("ark- (arky-)", "ark-", ["arky-"], []),
    ("tok oːx- (oːy-)", "tok oːx-", ["tok oːy-"], []),          # only the last part is printed
    ("poːr- (pa-, paš-, poː; pod-)", "poːr-", ["pa-", "paš-", "poː", "pod-"], []),
    ("kaṟfišky, kaṟfïšky", "kaṟfišky", [], ["kaṟfïšky"]),
    ("koyk-teːḏt = koyk-eːfïl", "koyk-teːḏt", [], ["koyk-eːfïl"]),
    ("ka(f)", "ka(f)", [], []),
])
def test_a_head_holds_a_word_with_its_stems_and_other_forms(head, form, stems, others):
    result = toda.read_head(head)
    assert (result.form, result.stems, result.others) == (form, stems, others)


def test_homonym_numbers_and_question_marks_are_no_part_of_a_word():
    assert (toda.read_head("ark- (1)").form, toda.read_head("ark- (1)").sense) == ("ark-", "1")
    doubted = toda.read_head("piɫ̣y naṛθt (?)")
    assert (doubted.form, doubted.uncertain) == ("piɫ̣y naṛθt", True)


def test_labels_become_canonical_tags():
    assert toda.split_label("vt., vi. to move") == (("verb", "tr", "intr"), "to move")
    assert toda.split_label("dem.adv. there") == (("demonstrative", "adv"), "there")


def test_dedr_parser_retains_multi_entry_citations_and_repairs_leading_zero():
    assert toda.dedr_links("DEDR 212, 0221, TGT 120", VALID) == (["212", "221"], [])
    assert toda.dedr_links("DEDR 9999", VALID) == ([], ["9999"])


def test_the_works_that_an_article_cites_are_cut_off():
    assert toda.split_citations("to dig. DEDR 11, TGT 122, PB 5")[0] == "to dig"
    assert toda.references("DEDR 11, TGT 122, PB 5, 7; Sak. 306") == [
        "emeneau-toda1984[p. 122]", "bhaskararao-toda-notes[p. 5, 7]", "Sak-Toda[p. 306]",
    ]


@pytest.mark.parametrize("text, gloss, drawer, remark", [
    ("food; abak ïḍ- ‘to put in the mouth’", "food", "examples", "abak ïḍ- ‘to put in the mouth’"),
    ("charity (cf. Skt. dharma-)", "charity", "etymology", "cf. Skt. dharma-"),
    ("half-opened door (poːy ‘mouth’)", "half-opened door", "etymology", "poːy ‘mouth’"),
    ("spider (obl. twaːloz̡-)", "spider", "notes", "obl. twaːloz̡-"),
    ("to pierce, to open (boil) (TGT)", "to pierce, to open (boil)", "notes", "‘to open (boil)’: TGT"),
    ("(tree) dries up, dies", "(tree) dries up, dies", "notes", None),
])
def test_remarks_leave_the_meaning(text, gloss, drawer, remark):
    result = toda.take_remarks(text)
    assert result.gloss == gloss
    assert getattr(result, drawer) == ([remark] if remark else [])


# ---------------------------------------------------------------- rows


def test_an_article_that_only_names_a_stem_becomes_the_form_of_its_word():
    rows, audit, held = words(
        article(1, "keːɫ̣- (keːṭ-)", "vi., vt. to hear. DEDR 2017, TGT 34"),
        article(2, "keːṭ-", "v. S of keːɫ̣-"),
    )
    assert list(rows) == ["e1", "e1:variant:1"]
    assert rows["e1"][1:4] == ["d2017", "keːɫ̣-", "to hear"]
    assert rows["e1"][14] == "verb intr tr"
    variant = rows["e1:variant:1"]
    assert (variant[1], variant[2], variant[3]) == ("", "keːṭ-", "to hear")
    assert variant[9] == "Second stem of keːɫ̣-"
    assert variant[11] == variant[13] == key(f"p{PAGE}:e1")
    assert variant[14] == "verb intr tr variant"
    assert held == {key(f"p{PAGE}:e2"): key(f"p{PAGE}:e1:variant:1")}
    assert audit[1]["Status"] == "second stem" and audit[1]["Refers_To"] == key(f"p{PAGE}:e1")


def test_a_case_form_takes_its_meaning_from_its_word():
    rows, _, _ = words(
        article(1, "mirxm", "n. wild animal. DEDR 11"),
        article(2, "mirxt-", "n. obl. of mirxm ‘wild animal’"),
    )
    assert rows["e2"][1:4] == ["", "mirxt-", "wild animal"]
    assert rows["e2"][11] == key(f"p{PAGE}:e1")
    assert rows["e2"][14] == "noun obl variant"
    assert rows["e2"][6] == "oblique of mirxm"


def test_the_quoted_meaning_decides_between_homonyms():
    rows, _, _ = words(
        article(1, "niːs-", "vi. to weave"),
        article(2, "niːs-", "vi. to swim"),
        article(3, "niːš-", "v. S of niːs- ‘to swim’"),
    )
    assert rows["e3"][3] == "to swim"
    assert rows["e3"][11] == key(f"p{PAGE}:e2")


def test_loans_and_comparisons():
    rows, _, _ = words(
        article(1, "irp", "n. ant (< Badaga irupu)"),
        article(2, "astif", "n. foundation (perhaps from Ta.)"),
        article(3, "tarm", "n. charity (Skt. dharma-)"),
        article(4, "tadam", "n. various (< tam-dam)"),
    )
    assert (rows["e1"][3], rows["e1"][9]) == ("ant", "< Badaga irupu")
    assert rows["e1"][14] == "noun loanword"
    assert rows["e2"][14] == "noun loanword uncertain"
    assert (rows["e3"][9], rows["e3"][14]) == ("cf. Skt. dharma-", "noun")
    assert rows["e4"][14] == "noun"


# ---------------------------------------------------------------- the dictionary


def test_every_article_is_accounted_for(forms, audit):
    assert len(audit) == 7560  # total stated in the dictionary preface
    status = [row["Status"] for row in audit.values()]
    assert {name: status.count(name) for name in set(status)} == {
        "ingested": 6823, "second stem": 729, "other form": 6, "corrupt": 2,
    }
    assert all(row["Reason"] for row in audit.values() if row["Status"] != "ingested")
    assert all(row["Tags"] for row in audit.values())
    assert not any(row["Unresolved_DEDR_IDs"] for row in audit.values())
    assert all(place in forms for place, row in audit.items() if row["Status"] == "ingested")
    assert not any(place in forms for place, row in audit.items() if row["Status"] != "ingested")


def test_the_word_list_is_sound(forms):
    assert len(forms) == 8181
    assert all(row[7].startswith("bhaskararao-toda2025[p. ") for row in forms.values())
    assert not any("�" in "".join(row) for row in forms.values())
    # two second stems whose word has no article have no meaning in the book either
    assert {place for place, row in forms.items() if not row[3]} == {key("p20:e28"), key("p196:e1")}
    for place, row in forms.items():
        for parent in filter(None, row[13].split("|")):
            assert parent.startswith("id:d") or parent in forms, place
        assert not row[11] or (row[11] == row[13] and "variant" in row[14].split()), place
    # abbreviations are written out, and citations stand in the Source column
    leftover = re.compile(r"\b(?:obl|dat|acc|abl|TGT|PB|Sak)\.?\s|\bS[₁₂]")
    assert not [place for place, row in forms.items() if leftover.search(row[3] + row[9])]


def test_every_retired_address_leads_to_a_word(forms):
    with ALIASES.open(encoding="utf-8", newline="") as stream:
        aliases = {row["Retired_Source_Key"]: row["Target_Source_Key"] for row in csv.DictReader(stream)}
    assert len(aliases) == 822
    assert not aliases.keys() & forms.keys()
    assert set(aliases.values()) <= forms.keys()


def test_the_audit_alone_reproduces_the_word_list(forms, audit):
    entries = toda.entries_from_audit(AUDIT)
    rows, again, _ = toda.build_rows(entries, toda.read_dedr_ids(ROOT / "data/dedr/params.csv"))
    assert {row[10]: row for row in rows} == forms
    assert {row["Entry_Key"]: row for row in again} == audit


def test_readings_by_hand_keep_the_letters_of_the_book():
    """They move marks and spaces; no reading adds, drops, or changes a letter."""
    def letters(text):
        return "".join(char for char in unicodedata.normalize("NFD", text) if char.isalpha() and char != "ː")

    differ = []
    for entry in toda.entries_from_audit(AUDIT):
        if toda.readings().get(entry.key, {}).get("Article"):
            printed = entry.text[len(entry.head):] if entry.text.startswith(entry.head) else entry.text
            read = toda.read_entry(entry)[1]
            if letters(read) not in letters(printed):
                differ.append(entry.key)
    assert differ == [key("p32:e15")]


def test_an_article_with_several_numbers_says_what_each_stands_for(audit):
    with toda.ORIGINS.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    explained = {}
    for row in rows:
        assert row["Role"] in {"part", "origin", "possible", "sense", "not"}
        explained.setdefault(row["Entry_Key"], []).append(row)
    assert explained.keys() <= audit.keys()
    assert {
        place for place, row in audit.items()
        if "|" in row["DEDR_IDs"] and row["Status"] == "ingested"
    } <= explained.keys()
    for place, numbers in explained.items():
        reasons = " ".join(row["Reason"] for row in numbers)
        for row in numbers:
            number = row["DEDR"].rstrip("?")
            assert re.search(rf"(?<!\d)0?{number}(?!\d)", audit[place]["Raw_Entry"] + reasons), (place, number)


def test_known_articles(forms):
    # a compound of two older words
    ten = forms[key("p128:e15")]
    assert (ten[1], ten[2], ten[13]) == ("", "nalpoθ", "id:d3655|id:d3918")
    # “come!” had the number of “milk”
    assert forms[key("p202:e5")][1:4] == ["d5270", "poːs̱", "come! (imperative plural)"]
    # the numbers of ačok only quote it in “two ačok” and “five ačok”
    assert forms[key("p1:e5")][1] == forms[key("p1:e5")][13] == ""
    # two older words in one article; each keeps the address that it had
    assert forms[key("p106:e11")][1:4] == ["d4876", "miːn", "star"]
    assert forms[key("p106:e11:link:2")][1:4] == ["d4885", "miːn", "fish"]
    # the book doubts between two origins
    crazy = forms[key("p59:e20")]
    assert (crazy[1], crazy[13]) == ("d1596", "id:d1597")
    assert crazy[14] == "noun adj uncertain"
    # the PDF has lost the bar of s̱
    assert forms[key("p165:e8")][1:4] == ["d3986", "pas̱", "tooth, teeth"]
    # example sentences are notes, and a form in another work is named with it
    assert forms[key("p196:e23")][3] == "(long) distance"
    assert forms[key("p196:e23")][6].startswith("Examples: nïm poθy-noːṛ-ṣn pods̱-aː? ‘Did you come")
    assert forms[key("p9:e23")][6] == "Emeneau 1984, p. 100: aṯïk"
    # the colophon of the book follows its last article
    assert forms[key("p278:e18")][3] == "run!, ‘Start running!’"
