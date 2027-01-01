"""What the site shows as the meaning (gloss_policy)."""

from gloss_policy import public_gloss, say_once, senses, unquoted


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
