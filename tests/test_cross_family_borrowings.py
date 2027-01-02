"""Which links across language families the build turns into loans (unify_cldf.mark_cross_family_borrowings)."""
from pathlib import Path

import pytest

from unify_cldf import UNIFIED, load_language_clades, mark_cross_family_borrowings

ROOT = Path(__file__).resolve().parents[1]


def row(key, language, origin=""):
    """A row of the built table with only what the step reads."""
    cells = dict.fromkeys(UNIFIED, "")
    cells.update(ID=key, Language_ID=language, Origin_ID=origin, Relation="reflex" if origin else "etymon")
    return [cells[name] for name in UNIFIED]


@pytest.mark.parametrize("language, ancestor, relation", [
    ("Bal", "Indo-ir", "reflex"),  # Balochi pas 'goat' under *páću: Proto-Indo-Iranian is the ancestor of Iranian too
    ("Wkh", "Indo-ir", "reflex"),
    ("S", "Indo-ir", "reflex"),
    ("so", "Indo-ir", "borrowed"),  # Sora is a Munda language
    ("Tamil", "Indo-ir", "borrowed"),
    ("Bal", "Indo-Aryan", "borrowed"),
    ("S", "Indo-Aryan", "reflex"),
    ("so", "Indo-Aryan", "borrowed"),
    ("Tamil", "Indo-Aryan", "borrowed"),
    ("Tamil", "PDr", "reflex"),
    ("Bal", "PIr", "reflex"),
])
def test_a_word_from_another_family_is_a_loan(language, ancestor, relation):
    word = row("word", language, "head")
    marked = mark_cross_family_borrowings([row("head", ancestor), word], load_language_clades(ROOT / "cldf/languages.csv"))
    built = dict(zip(UNIFIED, word))
    assert built["Relation"] == relation and marked == (relation == "borrowed")
    assert built["Borrowed_From"] == ("head" if relation == "borrowed" else "")
