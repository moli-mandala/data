import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
FORMS = ROOT / "data/other/forms"
sys.path.append(str(FORMS / "raw_data"))
import census_displaced  # noqa: E402


def rows(name):
    with (FORMS / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_every_displaced_cell_has_its_own_meaning_in_the_lists():
    found, noted = {}, set()
    for row in rows("20260911-more-himachal") + rows("20260911-census-tamil-nadu"):
        cell = row[10].rsplit(":v", 1)[0]
        found.setdefault(cell, []).append(row)
        if "Printed under the meaning “" in row[6]:
            noted.add(cell)
    assert noted == census_displaced.DISPLACED.keys()
    for cell, line in census_displaced.DISPLACED.items():
        meant = line["Meaning"].split(" | ")
        assert [row[3] for row in found[cell]] in (meant, meant * len(found[cell])), cell
        assert all(row[6].endswith(census_displaced.NOTE.format(line["Printed"])) for row in found[cell])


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


def test_a_changed_cell_stops_the_import():
    cell, line = next(iter(census_displaced.DISPLACED.items()))
    assert census_displaced.place("more-himachal:p1:i1:c1:y1.00", "x", "air", 1) is None
    assert census_displaced.place(cell, line["Text"], line["Printed"], 1) == [
        (line["Meaning"], census_displaced.NOTE.format(line["Printed"]))]
    with pytest.raises(ValueError, match="displaced"):
        census_displaced.place(cell, line["Text"] + "x", line["Printed"], 1)
    pair = next(key for key, row in census_displaced.DISPLACED.items() if " | " in row["Meaning"])
    with pytest.raises(ValueError, match="2 meanings for 3 words"):
        census_displaced.place(pair, census_displaced.DISPLACED[pair]["Text"], census_displaced.DISPLACED[pair]["Printed"], 3)
