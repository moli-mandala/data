"""cldf/tags.csv: the hand-edited list of tags, with the name and the group in which the site shows each."""

import csv
import re
from pathlib import Path

import tags

ROOT = Path(__file__).parents[1]


def rows():
    with (ROOT / "cldf/tags.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_every_tag_has_one_row_with_a_name_and_a_group():
    table = rows()
    assert list(table[0]) == ["Tag", "Name", "Category", "Note"]
    listed = [row["Tag"] for row in table]
    assert len(listed) == len(set(listed))
    for row in table:
        assert re.fullmatch(r"\S+", row["Tag"]), row  # a form's tags are separated by spaces
        assert row["Name"] and row["Name"] == row["Name"].strip(), row
        assert row["Category"] in {"gender", "grammatical", "era", "source"}, row


def test_groups_agree_with_the_tags_that_the_notes_yield():
    listed = {}
    for row in rows():
        listed.setdefault(row["Category"], set()).add(row["Tag"])
    assert listed["gender"] == tags.GENDER_TAGS
    assert listed["grammatical"] == tags.GRAMMATICAL_TAGS
    assert listed["era"] == tags.ERA_TAGS
    assert listed["source"] <= tags.SOURCE_TAGS  # a work without a row is shown by its abbreviation
    assert tags.extract_tags("Pashto-noun-class-3; m. RV.; a note") == ("m Pashto-noun-class-3 RV Early-Vedic", "a note")
