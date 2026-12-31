"""What the site shows as the meaning (gloss_policy)."""

from gloss_policy import public_gloss, say_once, senses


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
