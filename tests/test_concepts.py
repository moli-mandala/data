import concepts
from concepts import _legacy_senses, _split_top_level, assign, map_glosses, sense_candidates
from gloss_homonyms import read_senses


def test_sense_candidates_preserve_context_and_pos():
    assert ("kill (v.)", "verb") in sense_candidates("kill (v.)")
    assert ("bank (river edge)", "") in sense_candidates("bank (river edge)")


def test_sense_candidates_split_enumerations_but_not_slashes():
    assert sense_candidates("hair, body hair") == [
        ("hair, body hair", ""),
        ("hair", ""),
        ("body hair", ""),
    ]
    assert sense_candidates("arm/hand") == [("arm/hand", "")]


def test_split_top_level_preserves_punctuation_inside_brackets():
    assert _split_top_level("to pay (fine, debt); to repay") == [
        "to pay (fine, debt)",
        "to repay",
    ]


def test_legacy_candidates_remain_available_for_compatibility():
    assert _legacy_senses("kill (v.); murder") == ["kill", "murder"]


def test_map_glosses_keeps_multiple_enumerated_concepts():
    concepts = {cid for cid, _label, _pos in map_glosses(["hair, body hair"])["hair, body hair"]}
    assert {"1040", "189"} <= concepts


def test_map_glosses_keeps_combined_slash_concept():
    concepts = {cid for cid, _label, _pos in map_glosses(["arm/hand"])["arm/hand"]}
    assert "2121" in concepts


def names(gloss):
    return {label for _cid, label, _pos in map_glosses([gloss])[gloss]}


def test_an_is_an_article_like_a():
    assert names("an elephant") == names("a elephant") == {"ELEPHANT"}
    assert names("a dog; an old man") == {"DOG", "OLD MAN"}


def test_a_number_inside_a_text_is_no_numeral():
    assert names("7") == {"SEVEN"}
    assert names("5 (five)") == {"FIVE"}
    assert names("“swamp”; spring IV: 95") == {"SWAMP"}
    assert names("a fourth part; 1/4 cowrie") <= {"FOURTH", "COWRIE"}
    assert names("100,000") == {"ONE HUNDRED THOUSAND"}


def test_the_voice_of_a_kharia_verb_is_no_meaning():
    assert names("active: break; middle: become broken") == names("break; become broken")


def meaning(word, name):
    return {word: [sense for sense in read_senses()[word] if sense.name == name]}


def links(gloss, meanings):
    catalogue, found = assign([("a", gloss)], {"a": meanings})
    return {catalogue[concept][0] for _form, concept in found}


def test_a_settled_meaning_replaces_the_one_that_the_spelling_gives():
    assert links("fly", {}) == {"FLY (MOVE THROUGH AIR)"}
    assert links("fly", meaning("fly", "FLY (INSECT)")) == {"FLY (INSECT)"}
    assert links("mosquito, fly", meaning("fly", "FLY (INSECT)")) == {"MOSQUITO", "FLY (INSECT)"}
    assert links("wing; to fly", meaning("fly", "FLY (MOVE THROUGH AIR)")) == {"WING", "FLY (MOVE THROUGH AIR)"}


def test_a_meaning_without_a_concept_gives_no_link():
    assert links("arrow, quiver", meaning("quiver", "tremble")) == {"ARROW"}


def test_close_meanings_may_stay():
    # the mapper tells COLD (CHILL) from COLD, and the table accepts both
    chill = links("cold (chill)", {})
    assert links("cold (chill)", meaning("cold", "COLD")) == chill


def test_other_forms_keep_their_links():
    catalogue, found = assign([("a", "fly"), ("b", "fly")], {"a": meaning("fly", "FLY (INSECT)")})
    assert [(form, catalogue[concept][0]) for form, concept in found] == [
        ("a", "FLY (INSECT)"),
        ("b", "FLY (MOVE THROUGH AIR)"),
    ]


def test_an_address_that_leads_on_to_another_word_has_no_meaning_of_its_own(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(concepts, "settled_meanings", lambda folder: {})
    (tmp_path / "cldf").mkdir()
    (tmp_path / "cldf/forms.csv").write_text("ID,Gloss,Redirect\nf_copy,water,f_word\nf_word,water,\n", encoding="utf-8")
    concepts.main()
    links = (tmp_path / "cldf/form_concepts.csv").read_text(encoding="utf-8").split()
    assert [link.split(",")[0] for link in links] == ["Form_ID", "f_word"]
