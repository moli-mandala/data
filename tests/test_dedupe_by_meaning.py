"""A word that its source lists several times with one meaning (identity.dedupe_by_meaning)."""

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
