"""Answers of one village that are spelled alike: one word with two senses, or two words (one_word.py)."""

import io

import pytest

import make_cldf
import one_word
import source_meta


@pytest.mark.parametrize("gloss, other", [
    ("five", "I"), ("sky", "when"), ("eye", "fire"), ("four", "he died"), ("earth", "teeth"),
    ("he fell", "he died"), ("mouth", "I (1 person singular)"), ("don't wash!", "don't die!"),
    ("frog", "six"), ("sun", "big"), ("salt", "son"), ("1st pl.", "1st sg."),
    ("2nd sg.", "3rd sg."), ("Converb suffix", "Plural suffix (with i-declension nouns)"),
])
def test_two_words(gloss, other):
    assert not one_word.one_word(gloss, other)
    assert not one_word.one_word(other, gloss)


@pytest.mark.parametrize("gloss, other", [
    ("yesterday", "tomorrow"), ("he", "that"), ("she (f., near)", "they (m., dist.)"),
    ("older sister", "younger sister"), ("son", "boy (<15 yrs)"), ("lie down!, he lay down", "sleep!, he slept"),
    ("to fly (bird)", "Fly"), ("dry", "(you are) thirsty"), ("month", "moon"), ("hair (head)", "feather"),
    ("don't eat", "don't drink"), ("to do/make", "to work"), ("(be) wrinkled", "wrinkle (on skin)"),
    ("you (2nd sg, formal)", "you (2nd pl)"),
])
def test_one_word_with_two_senses(gloss, other):
    assert one_word.one_word(gloss, other)
    assert one_word.one_word(other, gloss)


def test_a_third_answer_can_join_two():
    assert one_word.words(["daughter", "son"]) == [[0, 1]]
    assert one_word.words(["door", "roof", "house"]) == [[0], [1, 2]]
    assert one_word.words(["wood", "village", "firewood", "fire"]) == [[0, 2, 3], [1]]


def test_an_answer_without_a_meaning_goes_with_the_first_word():
    assert one_word.words(["", "five", "I", ""]) == [[0, 1, 3], [2]]
    assert one_word.words(["", ""]) == [[0, 1]]


def test_a_glossary_by_english_words():
    """Shina paṣ is 'fur' and 'wool'; the word for 'fortnight' only sounds like it."""
    homonyms = [["Fur", "Fortnight"], ["Wool", "Fortnight"]]
    assert one_word.words(["Fur", "Wool", "Fortnight"], homonyms) == [[0, 1], [2]]
    assert one_word.words(["Abandon", "Forgive", "Scatter"], homonyms) == [[0, 1, 2]]


def row(row_id, gloss, source, param="", key=""):
    return make_cldf.Row(["Kutang", param, "ŋa", gloss, "", "", "", source, "", "", key], row_id)


def test_the_source_can_settle_it():
    meta = source_meta.load()
    answers = [row("1", "five", "someone2000[1]"), row("2", "I", "someone2000[2]")]
    assert make_cldf.words_spelled_alike(answers, meta) == [[0], [1]]
    # one etymon, one word: Turner's numbers and DEDR's were given to each row on its own
    answers = [row("1", "five", "someone2000[1]", "7655"), row("2", "I", "someone2000[2]", "7655")]
    assert make_cldf.words_spelled_alike(answers, meta) == [[0, 1]]


def test_the_groups_of_senses_are_in_order():
    lines = [line for line in one_word.SENSES.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    for line in lines:
        meanings = line.split(", ")
        assert len(meanings) == len(set(meanings)) > 1, line
        assert line == line.casefold() and all(one_word.plain(meaning) for meaning in meanings), line


@pytest.mark.parametrize("source, stem", [
    ("rajapurohit2012", "20260725-drasi"), ("zubair", "20230306-wadiyara"),
])
def test_the_exceptions_are_homonyms_of_the_source(source, stem):
    rows, _ = make_cldf.parse_file(f"data/other/forms/{stem}.csv", errors=io.StringIO(), file_num="F", param_counter={})
    forms = {}
    for entry in rows:
        for meaning in one_word.parts(entry.gloss)[0]:
            forms.setdefault(meaning, set()).add(entry.form)
    for meanings in source_meta.load().flag(source, "identity", "one_word_except"):
        assert set.intersection(*(forms[one_word.plain(meaning)] for meaning in meanings)), meanings
