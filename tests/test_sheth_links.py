"""The links of Sheth's Prakrit dictionary to Turner's and to the DEDR, and the two tables of decisions behind them."""
import copy
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "curation/etymology-lab/sheth-complex-cdial-20261231"
sys.path.insert(0, str(PACKAGE))

import build_links as B  # noqa: E402
import claims  # noqa: E402

FIRST, SECOND = B.PARTS
STEMS = [stem for part in B.PARTS for stem in (part, B.sanskrit(part))]


@pytest.fixture(scope="module")
def turner():
    return claims.Turner()


def line(part, entry, sense):
    found, = (line for line in B.decisions(part) if line["Entry"] == entry and str(sense) in line["Senses"].split(","))
    return found


def one_line(text):
    return re.sub(r"\s+", " ", text)


@pytest.mark.parametrize("part", B.PARTS)
def test_link_files_are_what_the_table_of_decisions_gives(part):
    for stem, rows in B.links(part).items():
        assert B.installed(stem) == rows, stem


@pytest.mark.parametrize("part", B.PARTS)
def test_every_sense_of_a_headword_was_decided_once(part):
    decided = Counter(f"{place}:v1" for decision in B.decisions(part) for place in B.places(decision))
    assert set(decided.values()) == {1}
    headwords = {row.key for row in B.source_rows(part).values()
                 if not row.variant_of and not re.search(":(sub|paradigm):", row.key)}
    assert {key for key in decided if ":sub:" not in key} == headwords


def test_a_compound_stands_in_the_table_only_with_a_link():
    """The others hang on their first word, as all compounds do."""
    compounds = [decision for decision in B.decisions(SECOND) if ":sub:" in decision["Entry"]]
    assert compounds and all(decision["Etymon"] != "-" for decision in compounds)
    assert not [decision for decision in B.decisions(FIRST) if ":sub:" in decision["Entry"]]


@pytest.mark.parametrize("part", B.PARTS)
def test_tables_quote_the_dictionary_as_it_stands_in_the_source_files(part):
    with (ROOT / f"data/other/forms/{part}.csv").open(encoding="utf-8", newline="") as handle:
        notes = {row[10]: row[6] for row in csv.reader(handle)}
    prakrit, sanskrit = B.source_rows(part), B.source_rows(B.sanskrit(part))
    changed = []
    for decision in B.decisions(part):
        places = B.places(decision)
        rows = [prakrit[f"{place}:v1"] for place in places]
        equivalent = sanskrit.get(f"{places[0]}:sanskrit")
        meaning = next((row.gloss for row in rows if row.gloss), "") or notes[rows[0].key]
        if (decision["Word"], decision["Equivalent"]) != (
                rows[0].form, equivalent.native if equivalent else rows[0].bracket):
            changed.append(decision["Entry"])
        elif decision["Meaning"].removesuffix(" …") not in one_line(meaning):
            changed.append(decision["Entry"])
    assert not changed


@pytest.mark.parametrize("part", B.PARTS)
def test_second_spellings_and_verb_forms_have_no_links_of_their_own(part):
    """A link would take the place of the one to the headword."""
    prakrit, sanskrit = ({row["Form_ID"] for row in B.installed(stem)} for stem in (part, B.sanskrit(part)))
    rows = {row.id: row for row in B.source_rows(part).values()}
    assert prakrit <= set(rows)
    assert not [rows[form].key for form in prakrit if rows[form].variant_of or ":paradigm:" in rows[form].key]
    assert sanskrit <= {row.id for row in B.source_rows(B.sanskrit(part)).values()}


@pytest.mark.parametrize("stem", STEMS)
def test_links_lead_to_entries_of_turner_and_loans_to_the_dedr(stem, turner):
    rows = B.installed(stem)
    linked, loans = ({row["Etymon_ID"] for row in rows if row["Kind"] == kind} for kind in ("reflex", "borrowed"))
    assert {row["Kind"] for row in rows} <= {"reflex", "borrowed"}
    assert linked <= set(turner.entries) and not linked & turner.merged
    assert loans <= set(turner.dravidian)


@pytest.mark.parametrize("part, entry, sense, prakrit, sanskrit", [
    (FIRST, "p93:e24", 1, "-", "-"),             # अस्सत्थ [अस्वस्थ] 'ill', not the tree
    (FIRST, "p170:e35", 1, "2356?", "2356"),     # उल्लण [उल्बण]: Turner refers from it to *urvara
    (FIRST, "p189:e9", 1, "1853?", ""),          # ऊसअ 'pillow': Turner has it under 2555 too, and doubts both
    (FIRST, "p214:e14", 1, "2588", "2588"),      # कच्छ [कक्ष] 'armpit'
    (FIRST, "p214:e14", 2, "2589", "2589"),      # कच्छ [कक्ष] 'undergrowth'
    (FIRST, "p214:e14", 7, "-", "-"),            # कच्छ [कक्ष] 'harem'
    (FIRST, "p214:e14", 8, "2592", "2592"),      # कच्छ [कक्ष] 'girth': kakṣyā̀
    (FIRST, "p214:e14", 17, "2618", "-"),        # कच्छ [कक्ष] 'watery land': the word kaccha
    (FIRST, "p47:e1", 3, "d58?", ""),            # अण्णी "father's sister": the DEDR has it in two entries
    (FIRST, "p85:e14", 1, "754?", ""),           # अवहण्ण "mortar": Turner has only Marathi vāhaṇ there
    (FIRST, "p108:e30", 1, "1127", "1127"),      # आडि "a kind of bird"
    (FIRST, "p108:e30", 2, "-", "-"),            # आडि "a kind of fish": one of the sets of Jambu, j84
    (FIRST, "p134:e27", 2, "1592", ""),          # इल्ल "sickle"
    (FIRST, "p134:e27", 3, "d2559", ""),         # इल्ल "poor": Dravidian illa "is not"
    (FIRST, "p263:e33", 1, "3562?", ""),         # कोड्ड: kuḍḍa "wonder", not kuḍḍa "wall", where Turner has it
    (FIRST, "p265:e36", 1, "3615", ""),          # कोल्हुअ 'jackal'
    (FIRST, "p265:e36", 2, "3536", ""),          # कोल्हुअ 'sugarcane press'
    (FIRST, "p377:e4", 1, "11006", ""),          # णंगल 'beak': Turner has it with 'plough'
    (FIRST, "p463:e4", 1, "6140-5", "6140"),     # दिण्ण [दत्त]: the word *dinna, the equivalent dattá
    (FIRST, "p482:e40", 1, "5301", "-"),         # दोसिणी [दोषिणी] 'moonlight': jyṓtsnā
    (FIRST, "p488:e34", 1, "6249", ""),          # धार 'small': dahrá, which Sheth does not see
    (FIRST, "p710:e9", 1, "10674", "10674"),     # राय [राग] 'love'
    (FIRST, "p710:e9", 3, "10673", "10673"),     # राय [राग] 'colour'
    (FIRST, "p710:e13", 1, "10700", "10700"),    # राय [रात्र] 'night'
    (FIRST, "p822:e35", 1, "6696", "6696"),      # वेस 'enmity': the bracket वेष is a misprint for द्वेष
    (FIRST, "p828:e14", 1, "-", "-"),            # सइ [सकृत्] 'once'
    (FIRST, "p860:e26", 1, "12249", "12249"),    # सत्त [शक्त] 'able'
    (FIRST, "p860:e27", 1, "12292", "12292"),    # सत्त [शप्त] 'cursed'
    (FIRST, "p860:e29", 1, "13085-5", "13085-5"),  # सत्त [सक्त] 'attached'
    (FIRST, "p862:e2", 1, "13882", ""),          # सत्थ 'gone': srasta
    (FIRST, "p911:e1", 1, "-", "-"),             # सुअरिअ [सुचरित]: Turner only names it, in an entry that he deletes
    (FIRST, "p917:e40", 1, "13476", "-"),        # सुपण्ण: the bracket सुवर्ण is a misprint for सुपर्ण
    (SECOND, "p2:e26", 1, "238", "238"),         # अइट्ठ [अदृष्ट]: headword
    (SECOND, "p17:e19", 1, "68-2x", ""),         # अग्गल 'more': agra with -la
    (SECOND, "p210:e14", 1, "2668-2", "2668-2"),  # कंटग: not the second number, 14348, in the Addenda
    (SECOND, "p86:e31", 1, "-", "-"),            # अवाय 'arrival of water', an artificial word, not apāya 'misfortune'
    (SECOND, "p216:e8", 1, "2814", "2814"),      # कड [कृत]: Turner has kr̥tá under the verb
    (SECOND, "p227:e1", 1, "2779", "2779"),      # कर 'hand'
    (SECOND, "p227:e1", 2, "2780", "2780"),      # कर 'tax'
    (SECOND, "p227:e1", 5, "2782", "-"),         # कर 'hail'
    (SECOND, "p248:e24", 1, "3597", "3597-2"),   # कुंच [क्रौञ्च]: the word krúñca, the equivalent krauñcá
    (SECOND, "p258:e28", 1, "d1911", "d1911"),   # कूर "boiled rice": the DEDR compares the Sanskrit word too
    (SECOND, "p461:e22", 1, "6316", "6316"),     # दास 'slave'
    (SECOND, "p461:e22", 2, "6314", "6314"),     # दास 'fisherman'
    (SECOND, "p667:e26", 1, "-", "-"),           # मज्जण 'bathing', not mārjana 'cleaning'
    (SECOND, "p688:e31", 1, "10264-3", "10264-3"),  # मिआ, a queen: not 14755a, the number of the Addenda
    (SECOND, "p712:e20", 1, "2461", "2461"),     # रिट्ठि 'sword': Turner refers from riṣṭi to r̥ṣṭí
    (SECOND, "p712:e20", 2, "10748", "10748"),   # रिट्ठि 'misfortune'
    (SECOND, "p712:e20", 3, "-", "-"),           # रिट्ठि 'hole'
    (SECOND, "p814:e19:sub:1", 1, "11618-2", ""),  # वीसम 'twentieth', not the one from viśrama 'rest'
    (SECOND, "p841:e12", 1, "-", "-"),           # संथव 'praise': saṁstava is not saṁstāva
    (SECOND, "p907:e8", 1, "12494?", "-"),       # सीअ [सद्]: Turner derives it from śī́yatē
    (SECOND, "p922:e41:sub:1", 1, "13520", ""),  # सुवण्णआर 'goldsmith': a compound with its own entry
    (SECOND, "p943:e23", 1, "14017", ""),        # हल्लप्फल "confusion": Turner cites it there
    (SECOND, "p594:e27", 1, "8955?", ""),        # पाह [प्र + अर्थय्]: the h is irregular
])
def test_decision_that_needed_care(part, entry, sense, prakrit, sanskrit):
    decision = line(part, entry, sense)
    assert (decision["Etymon"], decision["Equivalent_Etymon"]) == (prakrit, sanskrit)


@pytest.mark.parametrize("part", B.PARTS)
def test_uncertain_links_say_why(part):
    uncertain = [decision for decision in B.decisions(part) if "?" in decision["Etymon"]]
    assert uncertain and all(decision["Remark"] for decision in uncertain)
    assert not [decision for decision in B.decisions(part) if "?" in decision["Equivalent_Etymon"]]


@pytest.mark.parametrize("part, older", [(FIRST, 891), (SECOND, 1868)])
def test_links_name_the_version_of_claude_where_turner_does_not_have_the_word(part, older):
    """Links that were in the files before this rule, of 1 January 2027, keep their source."""
    named, unnamed, without = set(), set(), 0
    for decision in B.decisions(part):
        for stem, end, basis, sure in (
                (part, "v1", decision["Basis"], B.TURNER_HAS),
                (B.sanskrit(part), "sanskrit", decision["Equivalent_Basis"], B.TURNER_HAS_EQUIVALENT)):
            rows = [B.source_rows(stem).get(f"{place}:{end}") for place in B.places(decision)]
            if basis:
                (unnamed if basis in sure else named).update(row.id for row in rows if row)
    for stem in (part, B.sanskrit(part)):
        for row in B.installed(stem):
            version = row["Source"].split(";")[2:]
            assert version in ([], [B.VERSION])
            assert not (version and row["Form_ID"] in unnamed), row
            without += not version and row["Form_ID"] in named
    assert without <= older


@pytest.mark.parametrize("column, false", [
    ("Etymon", "14201"),                                  # a number of the Addenda that is merged into 135
    ("Headword", "kákṣa 'undergrowth'"),
    ("Cited", "Pk. kaccha 'river bank'"),
    ("Cited", "Pk. kaccha 'armpit, side' (note)"),
    ("Cited", ""),
    ("Basis", "reading"),
    ("Word", "kakkha"),
    ("Equivalent_Basis", "note"),
    ("Equivalent_Headword", "kákṣā 'armpit'"),
])
def test_a_false_statement_about_turner_is_found(turner, column, false):
    decision = line(FIRST, "p214:e14", 1)
    assert list(claims.wrong(decision, False, "kakṣa", turner)) == []
    assert list(claims.wrong(decision | {column: false}, False, "kakṣa", turner))


@pytest.mark.parametrize("part, entry, word, column, false", [
    (SECOND, "p610:e15", "pulli", "Etymon", "d4306"),
    (SECOND, "p610:e15", "pulli", "Headword", "Kannada puli 'lion'"),
    (SECOND, "p610:e15", "pulli", "Cited", "Pkt. puli 'tiger'"),
    (SECOND, "p610:e15", "pulli", "Cited", "Pkt. pulli 'lion'"),
    (SECOND, "p610:e15", "pulli", "Cited", ""),
    (SECOND, "p610:e15", "pulli", "Basis", "form"),
    (SECOND, "p610:e15", "pulli", "Basis", "reading"),
    (FIRST, "p228:e30", "karalī", "Basis", "word"),      # the DEDR writes karālī
    (FIRST, "p928:e21", "sūlā", "Basis", "word"),        # the DEDR names no Prakrit word there
    (SECOND, "p258:e28", "kūra", "Equivalent_Headword", "Kannada puli 'tiger'"),
])
def test_a_false_statement_about_the_dedr_is_found(turner, part, entry, word, column, false):
    decision = line(part, entry, 1)
    assert decision["Word"] == word
    assert list(claims.wrong(decision, False, word, turner)) == []
    assert list(claims.wrong(decision | {column: false}, False, word, turner))


def test_a_verb_rests_on_a_word_of_turner_only_if_that_is_a_verb(turner):
    """गडयड 'to thunder': Turner has only the noun beside it, gaḍayaḍa 'sound of thunder'."""
    noun, verb = line(SECOND, "p285:e31", 1), line(SECOND, "p285:e32", 1)
    assert noun["Cited"] == verb["Cited"] == "Pk. gaḍayaḍa 'sound of thunder'"
    assert (noun["Basis"], verb["Basis"]) == ("word", "form")
    for decision, is_verb in ((noun, False), (verb, True)):
        assert list(claims.wrong(decision, is_verb, "", turner)) == []
        assert list(claims.wrong(decision, not is_verb, "", turner))


def test_what_jambu_moves_is_still_in_turners_dictionary(turner):
    """The tables of decisions say what he has, also where Jambu gives one of his words another origin or joins two entries."""
    jambu = copy.copy(turner)
    word = ("Pk", "pōaï", "plaits")
    jambu.cited = turner.cited | {"8785": turner.cited["8785"] - {word}, "j479": {word}}
    thread = line(SECOND, "p615:e48", 1)
    assert list(claims.wrong(thread, True, "", jambu)) == []
    assert list(claims.wrong(thread | {"Cited": "Pk. pōaï 'sews'"}, True, "", jambu))

    jambu = copy.copy(turner)  # as if one of his entries were joined with another one
    jambu.entries = turner.entries | {"10674": turner.entries["10674"] | {"Redirect": "10673"}}
    love = line(FIRST, "p710:e9", 1)
    cited = next(word for word in turner.cited["10674"] if love["Cited"].startswith(f"{word[0]}. {word[1]}"))
    jambu.cited, jambu.own = (words | {"10674": words["10674"] - {cited}, "10673": words["10673"] | {cited}}
                              for words in (turner.cited, turner.own))
    assert love["Etymon"] == "10674"
    assert list(claims.wrong(love, False, "rāga", jambu)) == []
    jambu.entries = turner.entries
    assert list(claims.wrong(love, False, "rāga", jambu))


def test_a_number_that_jambu_had_by_mistake_gives_way_to_the_one_in_the_book(turner):
    """12642-2 in the tables until they are built again, 12643 in the book."""
    dryness = line(FIRST, "p936:e15", 1)
    assert dryness["Etymon"] == dryness["Equivalent_Etymon"] == "12643"
    assert "12643" in turner.entries and "12642-2" not in turner.entries
    assert list(claims.wrong(dryness, False, "śōṣa", turner)) == []
