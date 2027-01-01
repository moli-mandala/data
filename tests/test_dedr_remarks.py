"""What DEDR prints beside a meaning: doubts, references, origins, labels, comments, lost lines."""

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize

import pytest

from data.dedr.abbrevs import repaired_page, source_markup_repairs

ROOT = Path(__file__).parents[1]
DEDR = ROOT / "data/dedr"
sys.path.insert(0, str(DEDR))  # the parser and its modules import each other by their bare names

import parser_utils as markup  # noqa: E402
import remarks  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    with (DEDR / "dedr_new.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


@pytest.fixture(scope="module")
def word(rows):
    """``word("d474", "Tam", "iruvar")`` gives (meaning, note, origin, tags) of its first row."""
    found = {}
    for row in rows:
        found.setdefault((row[1], row[0], normalize("NFC", row[2])), (row[3], row[6], row[9], row[14]))
    return lambda entry, language, form: found.get((entry, language, normalize("NFC", form)))


# ---- remarks.py: what is meaning and what is a remark -------------------------------------------

@pytest.mark.parametrize("printed, meaning, notes, origins, tags", [
    # a reference to the Gondi vocabulary, and the numbers of the first edition
    ("to climb (<i>Voc.</i> 8). DED(S, N) 34", "to climb", ["Burrow & Bhattacharya 1960, no. 8"], [], []),
    # the dictionary would also accept another origin
    ("depth (or with 11 Ta. <b>akar̤</b>)", "depth",
     ['or with <a data-entry="d11">DEDR 11</a> Tamil akar̤'], [], ["uncertain"]),
    ("a letter (&lt; Te.)", "a letter", [], ["from Telugu"], ["loanword"]),
    ("grain (? &lt; IA)", "grain", [], ["perhaps from Indo-Aryan"], ["loanword", "uncertain"]),
    # a use of the word, and a bracket that belongs to the meaning
    ("two (in cpds.)", "two", ["in cpds"], [], []),
    ("modesty, shame (loc.)", "modesty, shame", ["local usage"], [], []),
    ("to become full (as the moon)", "to become full (as the moon)", [], [], []),
    ("ten (in 11, 12, 14-18)", "ten", ["in 11, 12, 14-18"], [], []),
    # numbered senses stay, a sense that the digital text repeats is said once
    ("to shine; to burn; to shine", "to shine; to burn", [], [], []),
])
def test_remarks_leave_the_meaning(printed, meaning, notes, origins, tags):
    assert remarks.split_remarks(printed) == (meaning, notes, origins, tags)


def test_cross_references_become_links_with_languages_written_out():
    assert remarks.link_entries("cf. 4922 Ta. muṭi") == 'cf. <a data-entry="d4922">DEDR 4922</a> Ta. muṭi'
    assert remarks.link_entries("see App. 46") == 'see <a data-entry="da46">DEDR appendix 46</a>'
    assert remarks.link_entries("see 3621A") == 'see <a data-entry="d3621A">DEDR 3621A</a>'
    assert "data-entry" not in remarks.link_entries("in 14 days")
    assert remarks.expand_labels("cf. Ta. yāṇṭu") == "cf. Tamil yāṇṭu"


def test_a_word_that_equals_another_takes_its_meaning():
    equal = markup.cite_equivalents("<b><i>Ko.</i> ma·mn</b> = Ta. <b>māmaṉ</b>.")
    assert markup.EQUAL in equal  # the cited word is no word of its own
    rows = [["Tam", "d1", "māmaṉ", "maternal uncle"] + [""] * 11,
            ["Kota", "d1", "ma·mn", f"{markup.EQUAL}Ta. māmaṉ{markup.END_EQUAL}"] + [""] * 11]
    remarks.resolve_equivalents(rows, {"Ta": "Tam", "Ko": "Kota"})
    assert (rows[1][3], rows[1][6]) == ("maternal uncle", "= Tamil māmaṉ")


# ---- parser_utils.py: the steps before the words are read ---------------------------------------

def test_a_question_mark_doubts_the_word_after_it():
    assert markup.take_doubt("collarbone. ?") == ("collarbone. ", True)
    assert markup.take_doubt("what?") == ("what?", False)


def test_a_bracket_about_the_word_is_not_its_meaning():
    assert markup.take_word_remarks("(before vowel) two") == ("(before vowel)", "two")
    assert markup.take_word_remarks("(nūṟṟu-) 100") == ("(nūṟṟu-)", "100")
    assert markup.take_word_remarks("(of cattle) to low") == ("", "(of cattle) to low")
    # before "id." every bracket but a source is about the word
    assert markup.take_word_remarks("(misprinted jagon) id.", before_idem=True) == ("(misprinted jagon)", "id.")
    assert markup.take_word_remarks("(Mu.) id., spill", before_idem=True) == ("", "(Mu.) id., spill")
    assert markup.take_word_remarks("[i.e. <b>aṛka</b>] id.") == ("(i.e. <b>aṛka</b>)", "id.")


def test_idem_is_resolved_after_a_source_and_in_a_phrase():
    def resolved(*meanings):
        rows = [["Go", "d1", "x", meaning] for meaning in meanings]
        markup.resolve_idem(rows)
        return [row[3] for row in rows[1:]]

    assert resolved("to roll over", "(Mu.) id., spill, (Ma.) lie down") == ["(Mu.) to roll over, spill, (Ma.) lie down"]
    assert resolved("hiccough", "in kuta ve'uri: id.", "id.") == ["in kuta ve'uri: hiccough", "hiccough"]
    # the informants of the first word say nothing about the next one
    assert resolved("(Y.) well in sand, (G.) well", "id.") == ["well in sand, well"]
    # one printed meaning that several words share keeps them
    assert resolved("navel", "id., (Ph. also) navel-string", "id., (Ph. also) navel-string") == [
        "navel, (Ph. also) navel-string", "navel, (Ph. also) navel-string"]


def test_labels_of_other_forms_are_no_tags_of_the_word():
    assert markup.grammatical_tags("piṛu (<i>pl.</i> piṛka)") == []
    assert markup.grammatical_tags("to win over (<i>acc.</i>) someone") == []
    assert markup.grammatical_tags("to split (<i>tr.</i>)") == ["tr"]
    assert markup.clean_form_html("arjāl (<i>pl.</i> -or)", "id.") == ("arjāl (pl. -or)", "id.")
    assert "loc" not in markup.GRAMMATICAL_MARKERS  # "(loc.)" after a Tamil word means local usage


def test_derived_forms_are_set_apart_from_the_next_word():
    # "<i>adj.</i> anta; akkaṭa there": anta is the adjective of the word before it
    grouped = markup.group_derived_forms(
        "<b><i>Ta.</i> av</b> that thing; <b><i>adj.</i> anta; akkaṭa</b> there.")
    runs = re.findall(r"<b>(.*?)</b>", grouped)
    assert any("anta" in run and "akkaṭa" not in run for run in runs)
    assert markup.derived_form("<i>adj.</i> anta")[0] == "adjective"


def test_line_ends_and_length_marks_of_the_digital_text():
    assert markup.join_line_ends("ety&lt;-&gt; mology") == "etymology"
    assert markup.join_line_ends("12&lt;-&gt; 14") == "12-14"
    assert markup.close_spaced_length_marks("ca · vrm") == "ca·vrm"
    # it also puts a space after each glottal stop
    assert markup.close_spaced_length_marks("<b>riˀ -</b>, <b>muˀ eṭ</b> we; <b>aˀ</b> to") == (
        "<b>riˀ-</b>, <b>muˀeṭ</b> we; <b>aˀ</b> to")


def test_letters_that_the_digital_text_sets_in_a_font_of_its_own():
    assert repaired_page(1, "<b>ka<at>Q</at>x, n<at>E</at>ñjəla, ma\u00b7<at>D</at>i<at>G</at>a, poζm</b>") == (
        "<b>kaθx, nɛñjəla, ma\u0387δiγa, poz̡m</b>")
    # a small capital in the words of the Gowda, but not in names and not in English
    assert repaired_page(1, "(Gowda) <b>am E, oṇikE</b> ELM <b>Eṟama</b>") == (
        "(Gowda) <b>amɛ, oṇikɛ</b> ELM <b>Eṟama</b>")


def test_a_slash_inside_a_phrase_stands_for_one_word():
    split = markup.split_alternatives
    assert split("bala key/gey") == ["bala key", "bala gey"]
    assert split("arm/aṛm nay") == ["arm nay", "aṛm nay"]
    assert split("köṇ/köṇïl ïn- (ïḏ-)") == ["köṇ ïn- (ïḏ-)", "köṇïl ïn- (ïḏ-)"]
    # whole words, phrases and stems stay as they are
    assert split("gedi/ gelu/gellu (gedd-)") == ["gedi", "gelu", "gellu (gedd-)"]
    assert split("a esi/b esi") == ["a esi", "b esi"]
    assert split("ōṛ- (pl. ōḍ/ōṇ gu)") == ["ōṛ- (pl. ōḍ/ōṇ gu)"]


def test_comments_of_the_editors_are_cut_from_the_article():
    entry = "<b><i>Ta.</i> eli</b> rat. For <b>orli/urli</b>, see 994. DED 1."
    assert "orli" not in markup.cut_comments(entry)
    assert "eli" in markup.cut_comments(entry)
    assert ["orli" in entry[start:end] for start, end in markup.comments(entry)] == [True]


# ---- the table of repairs -----------------------------------------------------------------------

def test_every_repair_of_the_table_has_a_reason_and_is_loaded():
    with (DEDR / "markup-repairs.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == len({(repair["Entry"], repair["Old"]) for repair in table})
    for repair in table:
        assert repair["Reason"].strip() and repair["Old"] != repair["New"], repair["Entry"]
        printed = (repair["Old"].replace("·", "\u0387"), repair["New"].replace("·", "\u0387"))
        assert printed in source_markup_repairs[repair["Entry"]]


def test_articles_that_the_website_lacks_are_put_back():
    page = repaired_page(105, "<div> <number>1118</number> x </div> <div> <number>1120</number> y </div>")
    assert page.index("<number>1118") < page.index("<number>1119") < page.index("<number>1120")
    with (DEDR / "params.csv").open(encoding="utf-8", newline="") as handle:
        assert {"d1119", "d3993", "d4055", "d4453"} <= {row[0] for row in csv.reader(handle)}


# ---- the installed words ------------------------------------------------------------------------

@pytest.mark.parametrize("key, expected", [
    # words that the import had lost or run into a neighbour
    (("d474", "Tam", "iruvar"), ("two persons", "", "", "")),
    (("d1119", "Tam", "kaṭalāṭi"), ("<i>Achyranthes aspera</i>", "", "", "")),
    (("d23", "Tam", "akkāttai"), ("elder sister", "", "", "")),
    # words that the page prints in plain type
    (("d2852", "koya", "oy"), ("porcupine", "Ko.", "", "")),
    (("d3189", "kollimalai", "tātt"), ("banana bunch", "Koll.", "", "")),
    # dialects of Tamil that the page names in plain type
    (("d4707", "Yerukula", "mogurú"),
     ("hair", "Hodgson, Miscellaneous Essays relating to Indian Subjects, 2. 119", "", "")),
    (("d1975", "tappu", "kibari"), ("wall", "T.", "", "")),
    (("d764", "Kui", "emba"), ("there, then", "", "", "")),
    (("d851", "Kota", "eṛv- (eṛt-)"), ("to make to spring up from position", "", "", "")),
    (("d13", "Tulu", "kari agilů"), ("<i>Agallochum</i>", "", "", "")),
    # the dictionary's own doubt
    (("d7", "Tam", "akappu"), ("depth", 'or with <a data-entry="d11">DEDR 11</a> Tamil akar̤', "", "uncertain")),
    # forms with a printed label take the meaning of their own word, not of the next one
    (("d1", "Tam", "anta"),
     ("that man, that woman, those persons/that person, that thing, those things", "adjective of av", "", "adj")),
    (("d1213", "Telugu", "kandulu"), ("pigeon pea, <i>Cajanus indicus</i>", "plural of kandi", "", "pl")),
    # words that only equal another word
    (("d4813", "Toda", "mimy"),
     ("maternal uncle's wife, mother-in-law, wife's or husband's mother, father's sister", "= Tamil māmi", "", "")),
    # a loan is said of its own language only: Gadaba manḍa has just "id."
    (("d4673", "Kolami", "menekṭi"), ("wrist", "", "from Marathi", "loanword")),
    (("d4673", "pottangi", "manḍa"), ("wrist", "P.", "", "")),
    # ... and of the last word before it: Toda püs̱y is not from Badaga huli, üly is
    (("d4307", "Toda", "püs̱y"), ("tiger", "", "", "")),
    (("d4307", "Toda", "üly"), ("tiger", "", "from Badaga huli", "loanword")),
    (("d378", "Kannada", "āri-varal"), ("hailstone", "", "< paral", "")),
    # lines, labels and letters that the digital text lacks or gets wrong and the printed book has
    (("d2107", "Tam", "koppuḷi (-pp-, -tt-)"), ("to gargle", "", "", "")),
    (("d4366", "Tulu", "būruga"), ("<i>Eriodendron anfractuosum</i>", "", "", "")),
    (("d198", "Telugu", "araka"), ("a plough with bullocks, etc. complete", "", "", "")),
    (("d4322", "Kota", "puḷy"), ("sour", "", "", "")),
    (("d5204", "Kannada", "boguḷu"), ("to bark, cry out", "", "", "")),
    (("d1989", "tiptur", "kɛppe"), ("temple", "Tipt.", "", "")),
    (("d4146", "tinn", "poṛaδi"), ("nape", "Tinn.", "", "")),
    # what the last sentence of an article says of some of its words
    (("d2240", "Telugu", "kōlamu"),
     ("a dance, dancing", 'B.; or with <a data-entry="d2237">DEDR 2237</a> Tamil kōl', "", "uncertain")),
    (("d2206", "Mal", "gōṣṭhi"), ("grimaces, pranks", "", "perhaps from Sanskrit", "loanword uncertain")),
    # a phrase with a slash
    (("d5276", "Kannada", "bala gey"), ("right hand", "", "", "")),
    # dialects: Salur is not plain Gadaba, and a word may belong to a dialect named inside a list
    (("d4186", "salur", "piy- (piṭ-)"), ("to live", "S.3", "", "")),
    (("d1080", "Kuwi", "kākhali"), ("to laugh", "F.", "", "")),
    (("d4423", "mudu", "hiji"), ("to pick up", "M.", "", "")),
    # labels
    (("d25", "Tam", "akkili-pikkili"), ("confusion, confusion of mind", "local usage", "", "")),
    (("d3684", "Pengo", "ēneŋ"), ("you", "(acc.-dat. niŋgeŋ, gen. nī)", "", "")),
    (("d1", "Tam", "atu"),
     ("that man, that woman, those persons/that person, that thing, those things", "(before consonant)", "", "")),
    # "id." and "in:"
    (("d2402", "Parji", "carpi"), ("cowdung", "(prob. rather caṛpi)", "", "")),
    (("d2402", "Gadaba", "saṛpi"), ("cowdung", "Oll.", "", "")),
    (("d1718", "Kuwi", "kuta"), ("in kuta ve'uri: hiccough", "Ṭ.", "", "")),
    (("d229", "Naiki", "ar"), ("half, in ar sōla: a measure", "", "", "")),
])
def test_installed_words(word, key, expected):
    assert tuple(normalize("NFC", text) for text in word(*key)) == expected


def test_words_of_comments_and_plant_names_are_no_words_of_the_language(rows):
    forms = defaultdict(set)
    for row in rows:
        forms[row[1]].add((row[0], row[2]))
    # 833 "For orli/urli, see 994", 634 "umari Salicornia"
    assert not {form for _, form in forms["d833"]} & {"orli", "urli"}
    assert ("Mal", "umari") in forms["d634"]
    names = [form for values in forms.values() for _, form in values
             if re.search(r"\s[A-Z][a-z]{4,}", re.sub(r"\(.*", "", form))]
    assert not names


def test_no_mark_up_or_open_bracket_is_left(rows):
    def balanced(text):
        depth = 0
        for sign in text:
            depth += (sign == "(") - (sign == ")")
            if depth < 0:
                return False
        return not depth

    for row in rows:
        for text in (row[2], row[3], row[6], row[9]):
            assert balanced(text) and text.count("<i>") == text.count("</i>"), row
            assert not re.search(r"</?(?:b|super|at|c|div)\b|\bDEDS?\b ?\(?\d|&(?!lt;|gt;|amp;| )", text), row
        assert not re.search(r"[,:]$|^\bid\b\.?$", row[3]), row


def test_every_linked_entry_exists(rows):
    with (DEDR / "params.csv").open(encoding="utf-8", newline="") as handle:
        entries = {row[0] for row in csv.reader(handle)}
    targets = {target for row in rows for text in (row[3], row[6], row[9])
               for target in re.findall(r'data-entry="([^"]+)"', text)}
    assert len(targets) > 500 and targets <= entries
