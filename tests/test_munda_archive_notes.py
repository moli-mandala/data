"""The typing code of the Munda Lexical Archive files (munda_archive_notes, form_note_policy)."""

import pytest

from form_note_policy import apply_form_note_policy, unfounded_tags
from gloss_policy import public_gloss
from munda_archive_notes import is_doubted, letters, public_meaning, public_remarks


@pytest.mark.parametrize("typed, ho, shown", [
    ("gaD", False, "gaḍ"),
    ("ba[k]oy", False, "bakoy"),
    ("ja?", False, "jaʔ"),
    ("bhe?To", False, "bʰeʔṭo"),
    ("o~i", False, "õi"),
    ("e=moy", False, "e-moy"),
    ("chATu", True, "caṭu"),       # Ho: ch is c, capital vowels mean nothing
    ("ara:", True, "araʔ"),        # a colon is the checked vowel
    ("a_ndi", True, "āndi"),       # an underscore is length
])
def test_letters(typed, ho, shown):
    assert letters(typed, ho) == shown


def test_remarks_are_readable():
    notes, etymology = public_remarks("|<gaD>(Z) `to be cut'.  Syn. <ha-bo->(C).  ^bird.  ??CUT?", "")
    assert notes == "analysis: gaḍ ‘to be cut’; synonym ha-bo-"
    assert etymology == ""
    # what was meant for the editors or for our own audit stays in the source file
    assert public_remarks("Explicit numbered senses in one source record.", "") == ("", "")
    assert public_remarks("", "*Des.<aDu>(G) `gone'")[1] == "Cf. Desia aḍu ‘gone’"
    assert public_remarks("", "#Or.?")[1] == "Perhaps from Oriya"


def test_only_the_archive_itself_makes_a_word_uncertain():
    # queries about the layout of the file do not doubt the word
    assert not is_doubted("to cut", "??CUT?", "")
    assert not is_doubted("to cut", "??head?", "")
    assert is_doubted("to cut?", "", "")
    assert is_doubted("to cut", "??meaning?", "")
    assert unfounded_tags("to cut", "", "DSGO[1]", "") == {"uncertain"}
    assert unfounded_tags("to cut?", "", "DSGO[1]", "") == set()
    assert unfounded_tags("to cut", "", "dedr", "") == set()


def test_words_cited_in_a_meaning():
    assert public_meaning("kuRci tree") == "kuṛci tree"
    assert public_meaning("a (stringed) musical instrument, Des.DuDuGga") == (
        "a (stringed) musical instrument, Desia ḍuḍuŋga")
    assert public_meaning("(with bir `jungle') very thick", ho=True) == "(with bir ‘jungle’) very thick"
    assert public_meaning("(with DiyaG `') to gather up", ho=True) == "(with ḍiyaŋ) to gather up"
    # ordinary English is left alone
    for plain in ("Aldebaran in the constellation Taurus", "to breed silkworms; D.D.T.", "Garuga pinnata, Roxb."):
        assert public_meaning(plain, ho=True) == plain


def test_the_build_applies_them_to_the_four_files_only():
    assert public_gloss("kuRci tree", "DSGT[7]") == "kuṛci tree"
    assert public_gloss("the McCoy", "dedr") == "the McCoy"
    assert apply_form_note_policy("Syn. <ha-bo->(C).", "DSGO[7]", "")[0] == "synonym ha-bo-"
