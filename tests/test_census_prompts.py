"""The English meanings of the census volumes (raw_data/census_prompts.py)."""

import csv
import importlib.util
from pathlib import Path

import pytest

FORMS = Path(__file__).parents[1] / "data/other/forms"
LISTS = [
    "census-bihar", "census-danuwar", "census-sikkim2", "census-tamil-nadu", "census-tharu", "census-uttar-pradesh",
    "more-himachal", "more-jharkhand", "more-kisan", "more-rajasthan", "more-west-bengal",
    "selected-angika", "selected-majhi", "selected-orissa",
]
spec = importlib.util.spec_from_file_location("census_prompts", FORMS / "raw_data/census_prompts.py")
census_prompts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census_prompts)


@pytest.mark.parametrize("printed, meant", [
    ("mountai n", "mountain"), ("darknes s", "darkness"), ("to falldown", "to fall down"),
    ("maternalu ncle’sdau ghter", "maternal uncle's daughter"), ("toher,tohim", "to her, to him"),
    ("doɡ", "dog"), ("TRUE", "true"), ("lightenin g", "lightning"), ("barks", "bark (of a tree)"),
    ("rinse(clothes)", "rinse (clothes)"), ("brother- elder", "brother (elder)"), ("farm land", "farmland"),
    # these are right as they stand
    ("well water", "well water"), ("bark", "bark"), ("to be able", "to be able"), ("old rice water", "old rice water"),
    ("bank of river", "bank of river"), ("father's elder brother's wife", "father's elder brother's wife"),
])
def test_a_prompt_is_read_as_it_was_meant(printed, meant):
    assert census_prompts.meaning(printed) == meant


@pytest.mark.parametrize("name", LISTS)
def test_the_installed_meanings_are_the_prompts(name):
    with (FORMS / f"20260911-{name}.csv").open(encoding="utf-8", newline="") as handle:
        meanings = {row[3] for row in csv.reader(handle)}
    assert {text: census_prompts.meaning(text) for text in meanings} == {text: text for text in meanings}
    assert not [text for text in meanings if "ɡ" in text or "’" in text or text != text.strip()]


def test_every_reading_is_a_prompt_that_stays():
    for meant in [*census_prompts.PROMPTS.splitlines(), *census_prompts.READ_AS.values()]:
        assert census_prompts.meaning(meant) == meant
