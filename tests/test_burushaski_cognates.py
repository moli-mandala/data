import pytest

from burushaski_cognates import (
    SourceForm,
    apply_catalog,
    attach_yoshioka_evidence,
    comparison_form,
    derivations,
    discover_berger_sets,
    discover_hkat_sets,
    load_catalog,
)
from edges_build import build_edges


def form(language, word, gloss, key, parent="", source=""):
    return SourceForm(language, word, gloss, key, parent, "noun", source)


def test_comparison_normalizes_source_transcription_without_erasing_segments():
    assert comparison_form("tɕʰuːmo") == comparison_form("čhúmo")
    assert comparison_form("ariːŋ") == "arin"


def test_berger_requires_an_explicit_cross_dialect_link():
    base = form("Bur", "áḍa", "remaining", "berger-entry-1")
    yasin = form("Werch", "áḍe", "remaining", "berger-entry-1-y", base.key)
    unrelated = form("Werch", "bá", "remaining", "berger-entry-2")
    sets = discover_berger_sets([base, yasin, unrelated])
    assert len(sets) == 1
    assert sets[0]["Proto_Form"] == ""
    assert sets[0]["Evidence_Keys"] == "berger-entry-1|berger-entry-1-y"


def test_hkat_same_meaning_is_not_enough_for_cognacy():
    hunza = form(
        "HKAT-bsk_h", "wiːras", "die", "h-die", source="src[concept 17]"
    )
    nagar = form(
        "HKAT-bsk_n", "ajram", "die", "n-die", source="src[concept 17]"
    )
    assert discover_hkat_sets([hunza, nagar]) == []


def test_hkat_accepts_same_concept_with_phonological_evidence():
    hunza = form(
        "HKAT-bsk_h", "ariːn", "hand", "h-hand", source="src[concept 10]"
    )
    nagar = form(
        "HKAT-bsk_n", "ariːŋ", "hand", "n-hand", source="src[concept 10]"
    )
    sets = discover_hkat_sets([hunza, nagar])
    assert len(sets) == 1
    assert sets[0]["Proto_Form"] == ""
    assert sets[0]["Evidence_Keys"] == "h-hand|n-hand"


def test_eastern_burushaski_requires_both_form_and_gloss_and_excludes_loans():
    hunza = form("HKAT-bsk_h", "tɕʰumo", "fish (noun)", "h-fish", source="src[concept 2]")
    nagar = form("HKAT-bsk_n", "tɕʰumo", "fish (noun)", "n-fish", source="src[concept 2]")
    sets = discover_hkat_sets([hunza, nagar])
    eastern = form("Bur", "čhúmo", "fish", "y-fish")
    synonym = form("Bur", "čhúmo", "animal", "y-wrong-gloss")
    loan = SourceForm("Bur", "čhúmo", "fish", "y-loan", "", "noun loanword", "")
    attach_yoshioka_evidence(sets, [hunza, nagar], [eastern, synonym, loan])
    assert sets[0]["Evidence_Keys"] == "h-fish|n-fish|y-fish"


def test_catalog_makes_proto_entry_and_reflex_edges():
    left = ["l", "Bur", "áḍa", "remaining", "", "", "", "", "", "", "berger", "", "", "local", "", "", ""]
    right = ["r", "Werch", "áḍe", "remaining", "", "", "", "", "", "", "berger", "l", "", "variant", "", "l", ""]
    catalog = [{
        "Set_ID": "ada",
        "Proto_Form": "",
        "Gloss": "remaining",
        "Evidence_Keys": "left|right",
        "Method": "test",
        "Status": "accepted",
        "Notes": "form intentionally blank",
    }]
    proto, keys = apply_catalog([left, right], {"left": "l", "right": "r"}, catalog)
    assert proto[0][0:4] == ["pbsk-ada", "PBr", "", "remaining"]
    assert proto[0][6] == ""
    assert (left[11], left[13]) == ("pbsk-ada", "reflex")
    assert (right[11], right[13], right[15]) == ("pbsk-ada", "reflex", "")
    assert keys == [("pbsk-ada", "proto-burushaski:ada")]


def catalog_row(set_id, keys, form="", source=""):
    return {
        "Set_ID": set_id, "Proto_Form": form, "Gloss": "remaining", "Evidence_Keys": keys, "Method": "test",
        "Status": "accepted", "Notes": "", "Tags": "jambu-reconstruction" if source else "", "Source": source,
    }


def test_only_an_accepted_form_can_head_a_proto_burushaski_entry():
    def rows():
        left = ["l", "Bur", "áḍa", "remaining", "", "", "", "", "", "", "berger", "", "", "local", "", "", ""]
        right = ["r", "Werch", "áḍe", "remaining", "", "", "", "", "", "", "berger", "l", "", "variant", "", "l", ""]
        return [left, right]

    keys = {"left": "l", "right": "r"}
    with pytest.raises(ValueError, match="Proto_Form must be blank here"):
        apply_catalog(rows(), keys, [catalog_row("ada", "left|right", "*áḍa")])
    proto, _ = apply_catalog(rows(), keys, [catalog_row("ada", "left|right", "*áḍa", "jambu2026burushaski")])
    form, original, tags, source = (proto[0][index] for index in (2, 6, 9, 10))
    assert (form, original, tags, source) == ("*áḍa", "*áḍa", "jambu-reconstruction", "jambu2026burushaski")


def test_one_word_of_both_dialects_is_enough_for_proto_hunza_nager_only():
    def word(*dialects):
        tags = " ".join(f"dialect:Bur:Berger-{code}" for code in dialects)
        return ["w", "Bur", "akíyum", "ugly", "", "", "", "", "", tags, "berger", "", "", "local", "", "", ""]

    item = catalog_row("hunza-nager-w", "word", "*akíyum", "jambu2026burushaski")
    both = word("HZ:Hunza", "NG:Nager")
    proto, _ = apply_catalog([both], {"word": "w"}, [item | {"Language_ID": "PHN"}])
    assert proto[0][:3] == ["pbsk-hunza-nager-w", "PHN", "*akíyum"]
    assert (both[11], both[13]) == ("pbsk-hunza-nager-w", "reflex")
    for dialects, language in ((("HZ:Hunza", "NG:Nager"), "PBr"), (("HZ:Hunza",), "PHN")):
        with pytest.raises(ValueError, match="fewer than two"):
            apply_catalog([word(*dialects)], {"word": "w"}, [item | {"Language_ID": language}])


def test_the_sets_of_comparisons_are_left_to_the_module_that_makes_them():
    item = catalog_row("ia-3138-0", "gone|gone-yasin", "*qʰús", "jambu2026burushaski")
    assert apply_catalog([], {}, [item]) == ([], [])


def test_the_entry_of_a_derived_word_is_derived_from_the_entry_of_its_base():
    catalog = [catalog_row("base", "b|b-yasin"), catalog_row("derived", "d|d-yasin"), catalog_row("alone", "a|a-yasin")]
    ids = {key: key.upper() for key in ("b", "b-yasin", "d", "d-yasin", "a", "a-yasin", "x")}
    # d comes from b. The base of a, x, has no entry, and neither has the word y, which comes from b too.
    entries, words = derivations(catalog, ids, [("D", "B"), ("A", "X"), ("Y", "B")])
    assert entries == [("pbsk-derived", "pbsk-base")]
    assert words == {"D", "A"}


def test_a_derived_word_with_an_entry_stays_derived_from_its_base():
    def row(ident, origin=""):
        return [ident, "Bur" if origin else "PBr", "*ada", *[""] * 8, origin, "", "reflex" if origin else "", "", "", ""]

    rows = [row("pbsk-base"), row("pbsk-derived"), row("B", "pbsk-base"), row("D", "pbsk-derived")]
    pairs = [("D", "B"), ("pbsk-derived", "pbsk-base")]
    edges, _, _ = build_edges(rows, pairs, formed={"D"})
    assert {tuple(edge[:4]) for edge in edges} == {
        ("B", "pbsk-base", "reflex", 1), ("D", "pbsk-derived", "reflex", 1), ("D", "B", "derived", 1),
        ("pbsk-derived", "pbsk-base", "derived", 1)}
    # any other word with two parents gets the second one as another hypothesis
    edges, _, _ = build_edges(rows, pairs)
    assert ["D", "B", "reflex", 2] in [edge[:4] for edge in edges]


def test_checked_in_proto_burushaski_catalog_has_no_reconstructed_forms():
    catalog = load_catalog()
    # 1,194 of Berger's Hunza and Nager words with their Yasin form, and 119 sets of word lists.
    assert len(catalog) == 1313
    assert all(row["Proto_Form"] == "" for row in catalog)
