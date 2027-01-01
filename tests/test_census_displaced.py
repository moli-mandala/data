import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FORMS = ROOT / "data/other/forms"
sys.path.append(str(FORMS / "raw_data"))
import census_displaced  # noqa: E402


LISTS = {"more-himachal", "more-jharkhand", "more-rajasthan", "more-west-bengal",
         "tamil-nadu", "uttar-pradesh", "bihar", "sikkim2"}


def rows(name):
    with (FORMS / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_every_displaced_cell_has_its_own_meaning_in_the_lists():
    found, noted = {}, set()
    for name in LISTS:
        for row in rows(f"20260911-{name if name.startswith('more') else 'census-' + name}"):
            cell = row[10].rsplit(":v", 1)[0]
            found.setdefault(cell, []).append(row)
            if "Printed under the meaning “" in row[6]:
                noted.add(cell)
    assert {cell.split(":")[0] for cell in census_displaced.DISPLACED} == LISTS
    assert noted == census_displaced.DISPLACED.keys()
    for cell, line in census_displaced.DISPLACED.items():
        meant = line["Meaning"].split(" | ")
        assert [row[3] for row in found[cell]] in (meant, meant * len(found[cell])), cell
        # of two words in a cell one can have the meaning that is printed on the line
        note = census_displaced.NOTE.format(line["Printed"])
        assert all(row[6].endswith(note) == (row[3] != line["Printed"]) for row in found[cell]), cell


def test_the_moved_columns_count_like_their_neighbours():
    numbers = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    column = {}
    for row in rows("20260911-more-himachal"):
        if row[3] in numbers:
            column.setdefault(row[10].split(":")[3], {}).setdefault(row[3], row[2])
    assert [column["c11"][n] for n in numbers[:6]] == ["ikk", "dō", "tin", "tS’ar", "panJ", "tS’e"]
    assert [column["c10"][n] for n in numbers] == ["ikk", "dui", "terai", "chaui", "panch", "tseu", "tsetu", "Aio", "nave", "dAs"]
    # the Paniya words follow the English alphabet: horn, horse, lion, louse, monkey, nest, peacock
    paniya = {row[3]: row[2] for row in rows("20260911-census-tamil-nadu") if ":c7:" in row[10]}
    assert [paniya[g] for g in ("horn", "horse", "lion", "louse", "monkey", "nest", "peacock", "stone", "belly")] == [
        "kombu", "kutire", "ʃiŋɡa:m", "be:n", "kura:ŋɡu", "bakki ku:ɖu", "majilu", "kallu", "paɭɭə"]


def test_columns_that_answer_the_older_questionnaire():
    words = {}
    for row in rows("20260911-census-uttar-pradesh"):
        words.setdefault(row[10].split(":", 1)[1].rsplit(":c", 1)[0], {}).setdefault(row[3], set()).add(row[2])
    assert words["i13"]["island"] == {"di:p", "dwip", "tapu"} and "pokʰəɾ" in words["i13"]["pond"]
    assert words["i75"]["fly"] == {"macʰi", "mɑcʰi", "məkkʰi"} and "mʊɾɡi" in words["i75"]["hen"]
    assert words["i306"]["vomit"] == {"ulʈi", "ulʈi:", "uliʈi hona"} and "mɪlnɑ" in words["i306"]["visit"]


def test_a_changed_cell_stops_the_import():
    cell, line = next((cell, line) for cell, line in census_displaced.DISPLACED.items() if " | " not in line["Meaning"])
    assert census_displaced.place("more-himachal:p1:i1:c1:y1.00", "x", "air", 1) is None
    assert census_displaced.place(cell, line["Text"], line["Printed"], 1) == [
        (line["Meaning"], census_displaced.NOTE.format(line["Printed"]))]
    with pytest.raises(ValueError, match="displaced"):
        census_displaced.place(cell, line["Text"] + "x", line["Printed"], 1)
    pair = next(key for key, row in census_displaced.DISPLACED.items() if " | " in row["Meaning"])
    with pytest.raises(ValueError, match="2 meanings for 3 words"):
        census_displaced.place(pair, census_displaced.DISPLACED[pair]["Text"], census_displaced.DISPLACED[pair]["Printed"], 3)
