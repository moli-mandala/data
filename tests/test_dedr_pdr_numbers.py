"""Curated Proto-Dravidian heads must stand under the DEDR article they belong to."""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_params_heads_are_the_curated_rows():
    heads = defaultdict(list)
    for row in rows("data/dedr/pdr.csv"):
        if row[1]:
            heads[row[1]].append(row[2].strip())
    params = {row[0]: row for row in rows("data/dedr/params.csv")}
    assert set(heads) <= set(params)
    for entry, forms in heads.items():
        assert params[entry][1] == ", ".join(forms), entry
    for entry, row in params.items():
        assert not row[1] or entry in heads, entry


def test_reported_headwords_have_their_own_meaning():
    params = {row[0]: row for row in rows("data/dedr/params.csv")}
    assert params["d2916"][1:4] == ["*ñāl-", "", "dog"]
    assert params["d916"][1] == ""
    assert params["d3726"][1:4] == ["*nūl", "", "thread"]
    assert params["d3728"][1] == ""
    assert params["d2910"][1:4] == ["*ñāc-Vṯu", "", "sun"]
    assert params["d1594"][3].startswith("small")


def test_mistyped_website_numbers_are_corrected():
    glosses = defaultdict(list)
    for row in rows("data/dedr/dedr_new.csv"):
        glosses[row[1]].append(row[3])
    assert {entry: len(glosses[entry]) for entry in ("d2187", "d2188", "d2885", "d5382")} == {
        "d2187": 3, "d2188": 2, "d2885": 5, "d5382": 39,
    }
    assert all(gloss.startswith("bone") for gloss in glosses["d2188"])
    assert not any(gloss.startswith("bone") for gloss in glosses["d1288"])
    assert not any("pigeon" in gloss for gloss in glosses["d2835"])
