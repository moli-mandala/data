"""What the site shows as the meaning (gloss_policy)."""

import csv

from gloss_policy import SPELLINGS, public_gloss, say_once, senses, spelt_as_meant, unquoted


def test_joined_letters_are_set_apart():
    assert public_gloss("ﬁre; ﬂour", "zoller2005") == "fire; flour"


def test_a_repeated_sense_is_said_once():
    assert say_once("friend; friendship; friend") == "friend; friendship"
    assert say_once("hand; Hand") == "hand"
    assert say_once("evil.; evil; sin.") == "evil.; sin."
    assert say_once("one; ; ; once") == "one; once"
    # not the same sense
    assert say_once("to go; go") == "to go; go"
    # numbered senses keep their numbers
    assert say_once("1. cow; 2. cow") == "1. cow; 2. cow"


def test_senses_are_cut_only_between_them():
    assert senses("to flow (river; stream); to run") == ["to flow (river; stream)", "to run"]
    assert senses("ridge &lt; heap; hill") == ["ridge &lt; heap", "hill"]


def test_quotation_marks_around_the_whole_meaning_go():
    assert public_gloss("“width”", "wolf-kota") == "width"
    assert unquoted("'cloud'") == "cloud"
    assert unquoted("‘Shiva’s consort’") == "Shiva’s consort"
    assert unquoted("“footprint”; tire track") == "“footprint”; tire track"
    assert unquoted("“that” or “this”") == "“that” or “this”"


def test_marks_with_nothing_on_one_side_go():
    assert public_gloss("; moat", "dedr") == "moat"
    assert public_gloss("before,", "ghatage-kasargod1970") == "before"
    assert public_gloss("1) tape-recorder;; 2) typewriter", "woods2019halbi") == "1) tape-recorder; 2) typewriter"
    assert public_gloss("to throw, <i>āsār</i>; , <i>āsāre kani</i>", "CDIAL") == "to throw, <i>āsār</i>; <i>āsāre kani</i>"
    assert public_gloss("कोई, , दूसरा", "sheth1923") == "कोई, दूसरा"
    # the end of an entity is no semicolon
    assert public_gloss("sound of a drum &lt;, x &gt;", "x") == "sound of a drum &lt;, x &gt;"


def test_name_of_is_written_out():
    assert public_gloss("dwarf 2. N. of Vishnu", "uchida-rajapurohit2018") == "dwarf 2. name of Vishnu"


def test_misspelt_english_words_are_spelt_as_meant():
    assert public_gloss("rotton arecanut", "bhat1971koraga") == "rotten arecanut"
    assert public_gloss("(the bird) flys", "ssnp") == "(the bird) flies"
    assert public_gloss("Femal duck", "torwali2023") == "Female duck"
    assert public_gloss("lamp wor- ship", "ghatage-konkani1963") == "lamp worship"
    assert public_gloss("light (xheavy)", "amri") == "light (not heavy)"
    # a word that only begins or ends like a misspelt one, or stands in another script or with marks, stays
    for gloss in ("retailer", "harbour", "tassled", "Śaivas", "the ḍhūlfī̃ bush", "an- call"):
        assert public_gloss(gloss, "zoller2005") == gloss


def test_the_spelling_table_is_in_order():
    with SPELLINGS.open(encoding="utf-8", newline="") as handle:
        rows = [(row["Printed"], row["Meant"]) for row in csv.DictReader(handle, delimiter="\t")]
    printed = [row[0] for row in rows]
    assert printed == sorted(set(printed))
    assert all(a == a.lower() and a.strip() == a and b.strip() and a != b for a, b in rows)
    # what is meant is never itself taken for a misspelling
    assert {b: spelt_as_meant(b) for _, b in rows} == {b: b for _, b in rows}
