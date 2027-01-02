"""A word that its source lists several times with one meaning (identity.dedupe_by_meaning)."""

import pytest

import make_cldf
import source_meta


def row(row_id, form, gloss, source, key="", tags="", **graph):
    made = make_cldf.Row(["Gorum", "", form, gloss, "", "", "", source, "", "", key, "", "", "", tags], row_id)
    for name, value in graph.items():
        setattr(made, name, value)
    return made


def key(record):
    return make_cldf.source_entry_dedupe_key(record, source_meta.load())


def test_same_word_same_meaning_same_class():
    first = key(row("1", "alo", "a cow", "DSGO[1]", "a", "noun"))
    assert first and first == key(row("2", "alo", "A cow.", "DSGO[2]", "b", "noun uncertain"))
    assert first != key(row("3", "alo", "a cow", "DSGO[3]", "c", "verb"))
    assert first != key(row("4", "alo", "a bull", "DSGO[4]", "d", "noun"))


def test_records_without_a_meaning_stay_apart():
    assert key(row("1", "alo", "", "DSGO[1]", "a")) != key(row("2", "alo", "", "DSGO[2]", "b"))


def test_other_sources_keep_their_rule():
    assert key(row("1", "alo", "a cow", "CDIAL[1]", "a")) == ""


def test_links_follow_a_folded_record():
    kept, gone = row("1", "alo", "a cow", "DSGO[1]", "a"), row("2", "alo", "a cow", "DSGO[2]", "b")
    child = row("3", "alo-ḍ", "a calf", "DSGO[3]", "c", variant_of_key="b", derivation_parent_keys="b|x|a")
    own = row("4", "aloy", "a cow", "DSGO[4]", "a", variant_of_key="b", variant_of="2")
    make_cldf.redirect_folded_records([kept, None, child, own], [(gone, kept)])
    assert child.variant_of_key == "a" and child.derivation_parent_keys == "a|x"
    # a record never points at itself
    assert own.variant_of_key == "" and own.variant_of == "1"


def test_a_word_that_stands_by_itself_and_as_a_form_of_another_word():
    """Bailey has Surkhuli īde 'here' in his vocabulary, and as the second form of ēttʰī in his grammar."""
    def folded(first="ēttʰī", second="īde", **of_the_first):
        other = row("1", first, "here", "bailey[1]", "a", **of_the_first)
        alone, form = row("2", second, "here", "bailey[2]", "b"), row("3", second, "here", "bailey[3]", "c", variant_of_key="a")
        make_cldf.redirect_folded_records([other, alone, None], [(form, alone)])
        return alone.variant_of_key

    assert folded() == "a"
    # not where the other word is a form of this one, nor for two words that only mean the same
    assert folded(variant_of_key="b") == "" == folded(variant_of_key="c")
    assert folded("mātʰe", "dī") == ""


@pytest.fixture
def survey(monkeypatch):
    meta = source_meta.load()
    monkeypatch.setitem(meta.sources, "survey2000", {"identity": {"dedupe_by_meaning": "village"}})
    return meta


def test_a_survey_prints_an_answer_for_every_group_of_similar_words(survey):
    here, there = "dialect:trp:kalyanpur:Kalyanpur", "dialect:trp:longai:Longai"
    first = key(row("1", "kʰa", "to tie", "survey2000[item 7]", "a", here))
    assert first == key(row("2", "kʰa", "To tie", "survey2000[item 7]", "b", here))
    for other in (
        row("3", "kʰa", "to tie", "survey2000[item 7]", "c", there),  # another village
        row("4", "kʰa", "liver", "survey2000[item 80]", "d", here),  # another meaning
        row("5", "kʰa", "", "survey2000[item 81]", "e", here),
    ):
        assert first != key(other)


def test_two_word_lists_of_one_village_keep_their_words(survey, monkeypatch):
    monkeypatch.setitem(survey.sources, "census2001", survey.sources["survey2000"])
    assert key(row("1", "kʰa", "to tie", "survey2000[7]")) != key(row("2", "kʰa", "to tie", "census2001[7]"))


@pytest.mark.parametrize("tags, words", [
    (["noun m", "noun m"], [[0, 1]]),
    # a table gives the gender, the sentences do not
    (["", "adj m", "adj"], [[0, 1, 2]]),
    # one form for two persons is two cells of a paradigm
    (["verb pret 3sg", "verb pret 3pl", "", "verb pret 3pl"], [[0, 2], [1, 3]]),
    (["uncertain", "dialect:trp:kalyanpur:Kalyanpur"], [[0, 1]]),
])
def test_cells_of_a_paradigm_stay_apart(tags, words, survey):
    assert make_cldf.words_by_grammar([tag.split() for tag in tags]) == words
    answers = [row(str(place), "gia", "went", "survey2000[1]", str(place), tag) for place, tag in enumerate(tags)]
    assert make_cldf.words_spelled_alike(answers, survey) == words


def test_a_word_is_uncertain_if_its_list_doubts_it_each_time():
    def merged(first, second, **village):
        kept = row("1", "gia", "went", "survey2000[1]", tags=first)
        make_cldf.merge_attestation_tags(kept, row("2", "gia", "went", "survey2000[2]", tags=second), **village)
        return kept.tags

    assert merged("verb uncertain", "verb pret", one_village=True) == "verb pret"
    assert merged("verb uncertain", "verb uncertain", one_village=True) == "verb uncertain"
    assert merged("verb uncertain", "verb pret") == "verb uncertain pret"


def test_the_setting_has_three_values():
    with pytest.raises(source_meta.SourceMetaError, match="dedupe_by_meaning"):
        source_meta._validate_block({"identity": {"dedupe_by_meaning": "town"}}, "here")
