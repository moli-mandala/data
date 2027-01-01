"""What the importer of CDIAL makes of the meanings that Turner leaves out and of the words that he only names."""
import csv
import importlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CDIAL = ROOT / "data/cdial"


@pytest.fixture(scope="module")
def entries():
    found = defaultdict(lambda: defaultdict(set))
    with (CDIAL / "cdial.csv").open(encoding="utf-8", newline="") as handle:
        for language, entry, word, meaning, *_ in csv.reader(handle):
            found[entry][language, word].add(meaning)
    return found


MEANINGS = {
    # L. P. ghoṛā m., … WPah. ghoṛu n. 'foal', … H. ghoṛ, °ṛā m., … G. ghoṛɔ m., ghoṛũ n. 'poor horse', M. ghoḍā m.
    "a meaning that belongs to one form": ("4516", {
        ("WPah", "ghoṛu"): "foal", ("H", "ghoṛā"): "horse", ("G", "ghoṛũ"): "poor horse", ("M", "ghoḍā"): "horse"}),
    # OAw. citerā m. 'painter', citeraï 'paints', lakh. citērā
    "the meaning of the form that is most alike": ("4805", {("OAw", "citeraï"): "paints", ("lakh", "citērā"): "painter"}),
    # Pa. -kampa- in paṭhavik° m. 'earthquake'
    "the meaning of a compound": ("2765", {("Pa", "kampa"): "tremor"}),
    # P. kukkaṛ m., °ṛī f. under kukkuṭá- m. 'cock', kukkuṭī- f. 'hen'
    "a feminine under a feminine headword": ("3208", {("P", "kukkaṛī"): "hen"}),
    # H. bhaĩs, °sī f., °sā m. under mahiṣá- m. 'buffalo', máhiṣī- f. 'buffalo cow'
    "a gender that is printed behind the next word": ("9964", {("H", "bhaĩs"): "buffalo cow"}),
    # Or. chokarā m., H. chokrā (→ Mth. chokᵃṛā, N. chokaṛā), °rī f. under *chōkara- 'boy'
    "no masculine meaning for a feminine": ("5070", {("H", "chokrā"): "boy", ("H", "chokrī"): ""}),
    # Pa. eḷaka- m. 'ram, wild goat', °akā-, °ikā-, °ikī- f.
    "a Pali feminine in -ā": ("2512", {("Pa", "eḷaka"): "ram, wild goat", ("Pa", "eḷakā"): "a kind of sheep"}),
    # Pa. minana- n. 'measurement', Pk. miṇaï, miṇaṇa- n.
    "a noun beside a verb": ("10132", {("Pk", "miṇaï"): "measures", ("Pk", "miṇaṇa"): "measurement"}),
    # H. ghariyā f. 'wasps' nest'
    "an apostrophe behind a plural": ("4411", {("H", "ghariyā"): "wasps' nest"}),
    # A. zā 'h.'s b.'s wife'
    "a shortened kinsman": ("10453", {("A", "zā"): "husband's brother's wife"}),
    # kr̥tá- 'done' …: Pa. kata-, … — ext. with -lla-: … M. kelā under karṓti 'does'
    "a later group of a paragraph": ("2814", {("M", "kelā"): "done"}),
    # G. pāg m. 'foot, leg' … — G. pāg X pā̃t, see pādānta- under padga- 'on foot', m. 'footsoldier'
    "a word to which Turner comes back": ("7766", {("G", "pāg"): "foot, leg"}),
    # varṣá- n. 'rain' RV., 'the Rains' AV. 2. 'year' ŚBr.
    "numbered meanings of one headword": ("11392", {("Indo-Aryan", "varṣá"): "rain; the Rains; year"}),
    # áśva- m. 'horse' RV., áśvā- f. RV., aśvaká- 'small horse'
    "a spelling of the headword with a text of its own": ("920", {("Indo-Aryan", "áśvā"): "horse"}),
    "an entry without descendants": ("63", {("Indo-Aryan", "agnírūpa"): "like fire"}),
    "a bracket that is not closed": ("7876", {("Indo-Aryan", "parivāra"): "cover, surroundings; hedge; followers"}),
    # 1. … P. garahaṇ, … m. 'seizure', gahiṇā 'pledge, pawn' … 2. Sk. gahanā- f. 'ornament', Pk. gahaṇaya- n., … P. gahiṇā m.
    "a word of two groups": ("4364", {("P", "gahiṇā"): "pledge, pawn | ornament"}),
}


@pytest.mark.parametrize(("entry", "expected"), MEANINGS.values(), ids=MEANINGS)
def test_meaning(entries, entry, expected):
    assert {word: entries[entry].get(word) for word in expected} == {
        word: set(meaning.split(" | ")) for word, meaning in expected.items()}


LANGUAGES = {
    # †*pēḍa-² 'tree': P. peṛ m. 'tree', WPah.kṭg. pēṛ m., J. pē'ṛ m., H. peṛ m.
    "words on the headword's line": ("8377a", [("H", "peṛ")], [("Indo-Aryan", "peṛ")]),
    # Aś.shah. man. atra
    "dialects that share a word": ("228", [("shah", "atra"), ("man", "atra")], []),
    # WPah.kṭg. (kc.) śɔ́̄r m. 'autumn, harvest', poet. śε῀r
    "words of poems": ("12329", [("WPah.poet", "śε῀r")], [("kṭg", "śε῀r")]),
    # M. … m. 'oozing, streamlet'; — oḷ, oḷī f. 'streamlet, gutter'
    "words behind a dash": ("750", [("M", "oḷ")], []),
    # P. vuṭṭhā pp. of barsnā 'to rain'
    "a word that is only named": ("12087", [], [("P", "barsnā")]),
    # L. jāh 2 sg. imper. of vañjaṇ 'to go'
    "an imperative and its verb": ("10452", [], [("L", "vañjaṇ")]),
    # K. achur, pl. -ar m. 'letter of the alphabet'
    "an ending": ("38", [("K", "achar")], [("K", "ar")]),
    # Prob. separate from S. muhāṇo m. 'member of a class of Moslem boatmen'
    "a word that Turner keeps apart": ("10320", [], [("S", "muhāṇo")]),
}


@pytest.mark.parametrize(("entry", "listed", "not_listed"), LANGUAGES.values(), ids=LANGUAGES)
def test_words_of_an_entry(entries, entry, listed, not_listed):
    assert entries[entry].keys() >= set(listed)
    assert not entries[entry].keys() & set(not_listed)


@pytest.fixture(scope="module")
def mentions():
    with pytest.MonkeyPatch.context() as patch:  # data/dedr has a module `abbrevs` too
        for name in ("abbrevs", "loan_lists"):
            patch.setitem(sys.modules, name, importlib.import_module(f"data.cdial.{name}"))
        return importlib.import_module("data.cdial.mentions")


@pytest.mark.parametrize(("text", "words"), [
    # words of the paragraph
    ("Pk. <i>a</i>, S. <i>bi</i> m. 'x'; Tor. <i>ū</i> 'water'", "a bi ū"),
    ("Kal. <i>c̣hir</i> cf. Pk. <i>chīra</i>- n. 'milk'", "c̣hir chīra"),
    ("Replaced by Pa. <i>vassa</i>-, Pk. <i>vāsa</i>-", "vassa vāsa"),
    # a reconstruction, a cited type, a base form, another entry
    ("H. <i>chīnnā</i> 'to snatch' &lt; <i>*chinna</i>-; N. <i>chinnu</i>", "chīnnā chinnu"),
    ("Ku. <i>sīṇo</i> with <i>ṇ</i> after type <i>sitta</i>- ~ <i>siccaï</i>; M. <i>śĩċṇẽ</i>", "sīṇo śĩċṇẽ"),
    ("L. <i>jāh</i> 2 sg. imper. of <i>vañjaṇ</i> 'to go', P. <i>jāṇā</i>", "jāh jāṇā"),
    ("S. <i>vuṭho</i> pp.; <i>g̠aṭho</i> s.v. <smallcaps>grasta</smallcaps>-", "vuṭho"),
    # the same word again, but not a synonym that only another language has had
    ("P. <i>dhuṇ</i> f. 'sound'; Ku. <i>dhuṇ</i>; P. <i>dhun</i> f. = <i>dhuṇ</i>", "dhuṇ dhuṇ dhun"),
    ("Mth. <i>hārī</i> 'string of beads'; M. <i>hār</i> f. 'line' = <i>hārī</i> f.", "hārī hār hārī"),
    # a language that Turner compares, with all of its words
    ("Paš. <i>aṅg</i> (Pers. <i>angušt</i> 'finger'), cf. Pers. <i>angišt</i>, <i>angār</i>; Shum. <i>āṅg</i>", "aṅg āṅg"),
    # the donor of a loan, but not the language after the comma
    ("B. <i>cãwar</i> 'fly-whisk' ← H. <i>cãvar</i>", "cãwar"),
    ("Kho. <i>čamar</i> ← G., WPah. <i>ċɔ̃r</i> m.", "čamar ċɔ̃r"),
])
def test_named_words_are_hidden(mentions, text, words):
    assert re.findall("<i>(.*?)</i>", mentions.hide(text)) == words.split()
    assert mentions.shown(mentions.hide(text)) == text


def test_a_label_inside_a_meaning_lists_no_word(mentions):
    assert mentions.hide("P. <i>rattī</i> 'seed of A. <i>precatorius</i>'").count("A.") == 0


@pytest.mark.parametrize(("before", "short", "full"), [
    ("kolhā", "°lā", "kolā"),
    ("ugālnā", "ugār°", "ugārnā"),
    ("kalyapāla", "°yāp°", "kalyāpāla"),
    ("korā", "k° lugā", "korā lugā"),
    ("udumbára", "udú°", "udúmbara"),  # one accent
    ("lōkiya", "°ika", "lōkika"),
    ("ēkatta", "°tatā", "ēkattatā"),
    ("panhī", "°hiyā", "panhiyā"),
    ("aggāgāra", "agy°", "agyāgāra"),
    ("bāp", "bāp", "bāp"),
])
def test_shortened_forms_are_written_out(before, short, full):
    assert importlib.import_module("data.cdial.shortened").written_out(short, before) == full


def test_a_group_behind_a_dash_keeps_the_numbered_form_of_its_paragraph():
    with (CDIAL / "cdial.csv").open(encoding="utf-8", newline="") as handle:
        form = {(entry, language, word): section.partition(":")[2] for language, entry, word, *_, section in csv.reader(handle)}
    # 2. Ku. chopṇo 'to conceal'; …; — K. ċhŏpa f. 'silence'
    assert form["5058", "K", "ċhŏpa"] == form["5058", "Ku", "chopṇo"] == "2"
    # 2. K. mā̃ch …; Addenda: Kho. mac̣hi 'honey'
    assert form["9989", "K", "mā̃ch"] == "2" and form["9989", "Kho", "mac̣hi"] == ""


def test_no_word_is_left_shortened(entries):
    assert not [word for words in entries.values() for word in words if "°" in word[1]]


def test_the_two_tables_of_readings_say_what_they_do():
    with (CDIAL / "text-corrections.csv").open(encoding="utf-8", newline="") as handle:
        corrections = list(csv.DictReader(handle))
    assert len(corrections) > 600
    assert all(row["Reason"] and row["Printed"] != row["Read_As"] for row in corrections)
    with (CDIAL / "meaning-scopes.csv").open(encoding="utf-8", newline="") as handle:
        scopes = list(csv.DictReader(handle))
    assert len(scopes) > 100
    assert {row["Passed_On"] for row in scopes} == {"yes", "no"}


def test_a_misspelt_headword_is_right_in_the_text_of_its_entry_too():
    """link_refs.py finds the entry that Turner refers to by this text: pāráyati¹ 'brings over' (8106) was
    typed pāyáyati¹, so that pārá- 'bringing across' led to pāráyati² 'fills' (8107)."""
    with (CDIAL / "params.csv").open(encoding="utf-8", newline="") as handle:
        heads = {row[0]: row for row in csv.reader(handle)}
    with (CDIAL / "text-corrections.csv").open(encoding="utf-8", newline="") as handle:
        respelt = [row for row in csv.DictReader(handle) if re.fullmatch("<b>[^<]*</b>[¹²³⁴⁵]?", row["Printed"])]
    assert len(respelt) >= 12
    for row in respelt:
        text = heads[row["Entry_ID"]][3]
        assert row["Read_As"] in text and row["Printed"] not in text, row["Entry_ID"]
    assert (heads["8106"][1], heads["8107"][1]) == ("pāráyati", "pāráyati")
