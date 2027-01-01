"""Survey lists whose marks the PDF reader moved to the next letter (``raw_data/slipped_marks.py``)."""

import csv
import importlib.util
import sys
import unicodedata
from pathlib import Path

import pytest

FORMS = Path(__file__).resolve().parents[1] / "data/other/forms"
SPEC = importlib.util.spec_from_file_location("slipped_marks", FORMS / "raw_data/slipped_marks.py")
slipped = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = slipped
SPEC.loader.exec_module(slipped)


def check(pairs, **settings):
    for read, printed in pairs.items():
        assert slipped.restore(read, **settings) == printed
        assert slipped.restore(printed, **settings) == printed


def test_a_mark_goes_back_to_its_letter_and_takes_the_gap_with_it():
    check({
        "tʌ̪ ɳɳi": "t̪ʌɳɳi", "th̪ uɖu": "t̪huɖu", "tt̪i̪": "t̪t̪i", "nʌgɛːtt̪ ̪": "nʌgɛːt̪t̪", "ʋɛɭutt̪ʌ̪ tɨ̪": "ʋɛɭut̪t̪ʌt̪ɨ",
        "d̪udʱ̪": "d̪ud̪ʱ", "ketɾ̪ɑ": "ket̪ɾɑ", "hɑtᵊ̪ɭɑj": "hɑt̪ᵊɭɑj", "pʌn̪tu̪": "pʌn̪t̪u", "kʌtt̪r̪ikkɑi": "kʌt̪t̪rikkɑi",
        "cɑd̃ i": "cɑ̃di", "mɛ ̃": "mɛ̃", "muc̃ ʰ": "mũcʰ", "gəː̃si": "gə̃ːsi", "mɔt̃ ̪": "mɔ̃t̪", "ɲultõ̪ ŋ": "ɲult̪õŋ",
        "khoi ̯(huim̯ i)": "khoi̯ (hui̯mi)", "khual̯ai ̯": "khua̯lai̯", "ɾaŋgiaʔ̯": "ɾaŋgia̯ʔ", "ɾuki ̩": "ɾuki̩",
    })


def test_a_space_between_two_words_stays():
    check({"bɑi ̃təɾəf": "bɑĩ təɾəf", "mʌɾʌmʌt,̪ mʌɾigojo": "mʌɾʌmʌt̪, mʌɾigojo", "bɔɽo bhai ̯/ dada": "bɔɽo bhai̯ / dada"})
    check({"pɑtt̪ɑ̪ gobi": "pɑt̪t̪ɑ gobi", "dzao, dzato̪ th̪o": "dzao, dzat̪o t̪ho"}, words=frozenset({"gobi", "t̪ho"}))


def test_a_space_in_front_of_a_mark_goes_only_where_the_list_says_so():
    check({"kut ̪t ̪ə": "kut̪t̪ə", "bəɾət ̪ / bərəo": "bəɾət̪ / bərəo", "d̪ɐt̃ ̪": "d̪ɐ̃t̪", "bəʈəbʰəɪ ̯jɐ": "bəʈəbʰəɪ̯jɐ"},
          gap_before_mark=True)
    assert slipped.restore("kut ̪ ə") == "kut̪ ə"


def test_an_accent_goes_back_to_its_vowel_and_a_tie_to_its_stop_in_the_koch_survey():
    check({
        "kɑń": "kɑ́n", "kʰəṕ ək̚": "kʰə́pək̚", "bɑḱ ʰɑn": "bɑ́kʰɑn", "t͡ʃɪk̆ ɑ": "t͡ʃɪ̆kɑ", "mɑj sɑĺɑŋ": "mɑj sɑ́lɑŋ",
        "met́͡ʃɑkɑj": "mét͡ʃɑkɑj", "hɑdʒ͡ ɑn": "hɑd͡ʒɑn", "nuŋ dujdʒ͡ on": "nuŋ dujd͡ʒon",
    }, accents=True)
    # elsewhere ś and ḱ are letters
    for form in ("aśū", "ḱar", "hɑdʒ͡ ɑn"):
        assert slipped.restore(form) == form


def test_what_is_printed_so_stays():
    check({form: form for form in (
        "pɑ̃ ni", "t̪s̪i", "n̪d̪i", "l̪ʌmbi", "s̪uni", "ɾ̪iʈʌ", "ei̯ ɖo", "t̪ʃʰo", "aɪ̯", "bʰu̯a", "kɔ̃ː", "r̩ʃi", "ŋ̩ga", "k̚", "e̞", "d̤a",
    )})
    # ñ is a letter of the Kurukh and Badaga lists and no slipped tilde
    check({"bañja": "bañja", "ñel": "ñel"}, letters=frozenset({"ñ"}))
    # a tilde that a font stores in front of its vowel belongs to that vowel
    assert slipped.restore("p͂a:c") == "pã:c"


def test_gaps_inside_a_word_are_closed_where_the_list_says_so():
    """Some census volumes print a gap before the colon of a long vowel, and some words letter by letter."""
    for name, read, printed in (
        ("20260911-more-rajasthan", "raho : ri", "raho:ri"), ("20260911-more-rajasthan", "ca: l", "ca:l"),
        ("20260911-more-himachal", "sal : i", "sa:li"), ("20260911-more-himachal", "sal:i", "sa:li"),
        ("20260911-census-bihar", "hunAka :sAbkE", "hunAka: sAbkE"),
        ("20260911-census-tamil-nadu", "d o s t", "dost"), ("20260911-census-tamil-nadu", "ɡuɳdu m a:di", "ɡuɳdu ma:di"),
        ("20260911-more-jharkhand", "F.M.C : bo:lo", "bo:lo"),
        # two words, and a list without such gaps
        ("20260911-more-rajasthan", "sa: ph kArna", "sa:ph kArna"), ("20260911-more-rajasthan", "ba:p ka: ghAr", "ba:p ka: ghAr"),
        ("20260911-more-kisan", "tsəũ ra", "tsəũra"), ("20260828-sil-nimadi", "ek : do", "ek : do"),
    ):
        assert slipped.restore_form(name, read) == printed
        assert slipped.restore_form(name, printed) == printed


def test_a_form_without_a_slipped_mark_is_returned_as_it_was():
    decomposed = unicodedata.normalize("NFD", "ãkʰĩ")
    assert slipped.restore_form("20220913-kvari", decomposed) == decomposed
    assert slipped.restore_form("20260828-sil-nimadi", "ek  ghoɖo") == "ek  ghoɖo"


@pytest.mark.parametrize("name", slipped.LISTS)
def test_the_installed_list_holds_no_slipped_mark(name):
    with (FORMS / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows
    for row in rows:
        assert [slipped.restore_form(name, cell) for cell in (row[2], row[5])] == [row[2], row[5]]
        assert unicodedata.combining(row[2][0]) == 0, row


def test_known_words():
    def words(name, language, meaning):
        with (FORMS / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
            return {row[2] for row in csv.reader(handle) if row[3] == meaning and language in row[0]}

    assert "t̪ʌɳɳi" in words("20260826-sil-palakkad", "", "water")
    assert words("20230522-bundeli", "bundeli_atarra", "seven") == {"sɐt̪"}
    assert "mɑ̃" in words("20260911-census-uttar-pradesh", "", "mother")
    assert "pã:c" in words("20260911-more-jharkhand", "", "five")
