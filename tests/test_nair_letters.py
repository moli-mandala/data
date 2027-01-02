"""Nair's thirteen lists of the tribal languages of Kerala (2013) in house letters.

Their packages were approved with the words as the book prints them, *aana* 'elephant' and *kuul̲i* 'wages'. The
letter table came later, and the packages keep the settings of the review. This test compares the two.
"""

import csv
import io

import pytest
import yaml

import form_corrections
import make_cldf
from house_letters import nair_display
from originals import DATA, NAIR_REVIEWED, nair_reviewed_settings, without_letter_table

FORMS = DATA / "data/other/forms"


def words(name):
    path = FORMS / f"20260927-nair-{name}.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        printed = list(csv.reader(handle))
    errors = io.StringIO()
    parsed, _ = make_cldf.parse_file(str(path), errors, name=path.stem)
    assert not errors.getvalue() and [row.entry_key for row in parsed] == [row[10] for row in printed]
    return printed, parsed


@pytest.mark.parametrize("name", NAIR_REVIEWED)
def test_only_the_letters_changed_since_the_review(name):
    installed, reviewed = FORMS / f"20260927-nair-{name}.yaml", nair_reviewed_settings(name)
    assert without_letter_table(installed) == without_letter_table(reviewed)
    now, then = (yaml.safe_load(path.read_text(encoding="utf-8"))["defaults"]["transcription"] for path in (installed, reviewed))
    assert now == {"profile": "nair-kerala", "preserve_hyphens": True} and then == {"convert": False, "preserve_hyphens": True}

    corrections = form_corrections.load()
    for row, word in zip(*words(name)):
        source_form = corrections[row[10]].new_form if row[10] in corrections else row[2]
        assert word.old_form == source_form
        assert word.form == nair_display(source_form), (row[10], row[2])


def test_known_words():
    """Long vowels, the alveolar letters, a suffix and two misprints."""
    assert nair_display("aana") == "āna" and nair_display("kuul̲i") == "kūḻi" and nair_display("ñãã") == "ñā̃"
    assert nair_display("–kaḷ") == "-kaḷ" and nair_display("vaä") == "vaä"
    shown = {(name, row[2]): word.form for name in ("aranadan", "irula", "malaveda") for row, word in zip(*words(name))}
    assert shown["aranadan", "n̲iinu"] == "ṉīnu" and shown["aranadan", "kool̲i"] == "kōḻi"
    assert shown["irula", "-ina\\"] == "-ina" and shown["malaveda", "– aan"] == "-ān"
