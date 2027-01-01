"""Second stems in brackets go from the word to its notes (second_stems, forms.stems_in_notes)."""

import pytest

import source_meta
from second_stems import split_second_stems

@pytest.mark.parametrize("form, tags, word, note", [
    ("tin- (tint-)", "", "tin-", "(tint-)"),
    ("rēmb-(-it-)", "", "rēmb-", "(-it-)"),
    ("caṭ (pl. caṭṭul)", "", "caṭ", "(pl. caṭṭul)"),
])
def test_a_stem_moves(form, tags, word, note):
    moved, stems, _ = split_second_stems(form, form, tags)
    assert (moved, stems) == (word, note)


@pytest.mark.parametrize("form", ["vār(u)", "mā(ŋ)-", "k(h)am", "pal"])
def test_an_optional_sound_stays(form):
    assert split_second_stems(form, form, "")[:2] == (form, "")


def test_the_label_that_only_the_tag_kept_comes_back():
    word, stems, tags = split_second_stems("caṭ (caṭṭul)", "caṭ (caṭṭul)", "pl")
    assert (word, stems) == ("caṭ", "(pl. caṭṭul)") and "pl" not in tags.split()


def test_the_dravidian_dictionaries_ask_for_it():
    keys = source_meta.load().keys_where("forms", "stems_in_notes", True)
    assert set(keys) == {
        "dedr", "dbia", "krishnamurti", "merriam2026dravidiandb", "bhaskararao-toda2025", "wolf-kota",
        "burrow-emeneau1972den1", "burrow-emeneau1972den2",
    }
