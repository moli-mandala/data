"""The parts of a word that a survey brackets (``without_brackets``, forms.bracketed_parts)."""

import csv
from pathlib import Path

import pytest

import source_meta
from make_cldf import without_brackets

FORMS = Path(__file__).resolve().parents[1] / "data/other/forms"


@pytest.mark.parametrize("form, word", [
    ("kha (mɔ)", "kha-mɔ"),                                    # Kokborok 'to tie'
    ("(kai̯) ʂa", "kai̯-ʂa"),                                    # 'one'
    ("tʃa (jɛ tɔŋɔ)", "tʃa-jɛ tɔŋɔ"),                          # 'to eat', an ending of two words
    ("tɔi̯ʂa( mi)", "tɔi̯ʂa-mi"),
    ("ʂuŋ (gogɨ", "ʂuŋ-gogɨ"),                                 # a bracket that was never closed
    ("butha (khui̯m )", "butha-khui̯m"),
    ("tɔi̯", "tɔi̯"), ("tʃɔŋlɛi̯ŋ tɔi̯", "tʃɔŋlɛi̯ŋ tɔi̯"),
])
def test_an_ending_or_prefix_joins_the_word(form, word):
    assert without_brackets(form, "affixes") == word


@pytest.mark.parametrize("form, word", [
    ("piʃa (tiɾi)", "piʃa tiɾi"), ("(tiɾi) piʃa", "tiɾi piʃa"),  # 'daughter'
    ("(ɡo)bɾi", "ɡo-bɾi"),                                      # 'four'
    ("tʃuŋ(bijok̚)", "tʃuŋ-bijok̚"),
])
def test_a_part_that_stands_apart_is_a_word(form, word):
    assert without_brackets(form, "words") == word


def test_the_bangladesh_surveys_ask_for_it():
    meta = source_meta.load()
    assert set(meta.keys_where("forms", "bracketed_parts", "affixes")) == {
        "kim-kim-sangma-ahmad2011tripura", "kim-roy-sangma2011kukichin",
    }
    assert set(meta.keys_where("forms", "bracketed_parts", "words")) == {
        "kim-ahmad-kim-sangma2011kochbd", "kim-kim-sangma2012garo",
        "census2016westbengal",
    }


@pytest.mark.parametrize("cell, word", [("kOr(a)", "kOr-a"), ("kha(oa)", "kha-oa"), ("pala(no)", "pala-no")])
def test_the_bengali_verbal_noun_of_the_census_keeps_its_ending(cell, word):
    with (FORMS / "20260911-more-west-bengal.csv").open(encoding="utf-8", newline="") as handle:
        assert cell in {row[2] for row in csv.reader(handle)}
    assert without_brackets(cell, "words") == word


@pytest.mark.parametrize("name", ["20260826-sil-tripura", "20260828-sil-kuki-chin-bangladesh"])
def test_no_bracket_is_left(name):
    with (FORMS / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        bracketed = [row[2] for row in csv.reader(handle) if "(" in row[2] or ")" in row[2]]
    assert len(bracketed) > 100
    for form in bracketed:
        word = without_brackets(form, "affixes")
        assert not set("()") & set(word) and "--" not in word and word == word.strip("- ")
