"""The reviewed origins of the Kusunda words: raw_data/kusunda_links_2026/links.csv."""

import csv
import importlib.util
from pathlib import Path

import pytest

import compiled
from etymology_assignments import SidecarResolver

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/kusunda_links_2026"
SIDECARS = ROOT / "data/other/forms/etymologies"

SPEC = importlib.util.spec_from_file_location("kusunda_links", PACKAGE / "build_links.py")
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)


def dicts(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def table():
    return dicts(PACKAGE / "links.csv")


@pytest.fixture(scope="module")
def links():
    return source.links()  # raises if a word or an origin no longer has the form of the table


def test_etymology_files_hold_the_table(links):
    for stem, own in links.items():
        installed = [line for line in dicts(SIDECARS / f"{stem}.csv") if line["Source"].startswith(source.SOURCE)]
        assert installed == own


def test_every_link_has_a_target_and_a_reason_where_it_is_uncertain(table):
    known = source.words()
    addresses = {line["Origin"] for line in table if line["Origin"].startswith("f_")}
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as stream:
        donors = {row["Form_ID"]: row["Language_ID"] for row in csv.DictReader(stream)
                  if row["Form_ID"] in addresses and row["Status"] == "active"}
    # A loan leads to a word of Nepali; one, aŋgi ‘shirt’, only to its Hindi relative.
    assert set(donors) == addresses
    assert {language for language in donors.values()} == {"N", "H"}
    assert [address for address, language in donors.items() if language == "H"] == ["f_xqy73e5zjkqmq"]
    for line in table:
        assert line["Origin"] in known or line["Origin"] in donors or line["Origin"].isdigit(), line
        assert line["Kind"] in {"reflex", "variant", "derived", "component", "borrowed"}
        assert line["Status"] == "accepted" or line["Note"], line


def test_representative_words(table):
    of = {}
    for line in table:
        of.setdefault(line["Word"], []).append(line)
    # Watters ip-aɢan, Aaley ipən ‘to sleep’ and so on hang on the same entry.
    assert {of[key][0]["Origin"] for key in ("watters2006kusunda:p144:c2:i023:v01",
                                             "aaley2021kusundagipan:p48:c1:r19:v01")} == {"pkus-84"}
    # A phrase leads to its parts, in order: ata gidaŋ ‘saliva’ is ‘mouth’ and ‘water’.
    assert [line["Origin_Form"] for line in of["watters2006kusunda:p140:c1:i009:v01"]] == ["*ɐta", "*tɐŋ"]
    # Nepali ṭhāũ ‘place’ has ə in Kusunda.
    place = of["watters2006kusunda:p150:c2:i026:v01"][0]
    assert (place["Form"], place["Kind"], place["Status"]) == ("tʰəwə", "borrowed", "accepted")
    # A loan is led to the lender and not to a Proto-Kusunda entry.
    borrowed = {line["Word"] for line in table if line["Kind"] == "borrowed"}
    assert not borrowed & {line["Word"] for line in table if line["Kind"] != "borrowed"}


def test_links_of_an_entry_that_no_build_knows_yet_are_filed_with_its_source():
    resolver = SidecarResolver(registry=[])
    assert resolver.path_for("pkus-16") == SIDECARS / "20260901-aaley-bodt-kusunda.csv"
    with pytest.raises(ValueError, match="non-form child"):
        resolver.path_for("pkus-0")


def test_built_tables_hold_the_reviewed_links(links):
    entries = [name for name in source.words() if name.startswith("pkus-")]
    if compiled.awaits_rebuild("the Kusunda origins", entries):
        return
    missing = {(line["Form_ID"], line["Etymon_ID"], line["Kind"]) for own in links.values() for line in own
               if all((link["Parent_ID"], link["Kind"]) != (line["Etymon_ID"], line["Kind"])
                      for link in compiled.links_of(line["Form_ID"]))}
    assert missing <= compiled.awaiting_rebuild()
