import csv
from pathlib import Path

from pybtex.database import parse_file

import make_refs


def test_the_file_of_a_dictionarys_words_shows_whether_they_are_in():
    installed = next(Path("data/other/forms").glob("*.csv")).as_posix()
    missing = "data/other/forms/20991231-missing.csv"
    assert make_refs.own_words_are_in(f"{missing}; {installed}")
    assert make_refs.own_words_are_in(f"importer and audit; installed {installed}. Links are Jambu's")
    assert not make_refs.own_words_are_in(f"{missing}; data/other/forms/raw_data/missing/README.md")
    # a record that names no such file is left alone: words of Turner, DEDR or the older Munda table
    assert make_refs.own_words_are_in("data/cdial/cdial.csv")
    assert make_refs.own_words_are_in("")


def test_a_dictionary_that_is_only_cited_so_far_is_not_called_complete():
    """Its record in sources.bib may already say what will be in."""
    with open("cldf/references.csv", encoding="utf-8") as f:
        references = {row["ID"]: row for row in csv.DictReader(f)}
    for key, entry in parse_file("cldf/sources.bib").entries.items():
        if key in references and not make_refs.own_words_are_in(entry.fields.get("provenance", "")):
            assert references[key]["Progress"] == "No", key
            assert all(Path(name).exists() for name in references[key]["Provenance"].split("; ")), key
