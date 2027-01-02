"""Origins that Munda words share with the same word of another dictionary (January 2027).

What was decided for each word stands in raw_data/shared_origins_2027/words.csv, the links themselves in
the link files of the words' own sources.
"""
import csv
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import compiled
from etymology_assignments import MUNDA_SIDECAR, SidecarResolver

ROOT = Path(__file__).resolve().parents[1]
LINKS = ROOT / "data/other/forms/etymologies"
ACROSS = "f_lv63qw457wklq"  # Proto-Munda *pəˀt 'cross', Rau 2019


def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@cache
def words():
    return table("data/other/forms/raw_data/shared_origins_2027/words.csv")


@cache
def first_links():
    """Word -> its accepted or uncertain links of rank 1 in the link files."""
    links = defaultdict(list)
    for path in [*sorted(LINKS.glob("*.csv")), "data/munda/etymologies.csv"]:
        for row in table(path):
            if row["Rank"] == "1":
                links[row["Form_ID"]].append(row)
    return links


def origins(word, seen=()):
    """The etyma or source words behind a word, through the words that it is a spelling of."""
    links = [(row["Etymon_ID"], row["Kind"]) for row in first_links().get(word, [])] or [
        (row["Parent_ID"], row["Kind"]) for row in compiled.links_of(word) if row["Rank"] == "1"]
    found = set()
    for parent, kind in links:
        if kind == "variant" and parent not in seen:
            found |= origins(parent, (*seen, word))
        else:
            found.add(compiled.form_ids().get(parent, parent))  # the name of an entry, until a rebuild
    return found


def test_each_word_has_one_decision_and_the_link_it_names():
    assert len(words()) == len({row["Form_ID"] for row in words()}) == 2154
    assert Counter(re.sub(r":.*", "", row["Decision"]) for row in words()) == {
        "taken over": 1588, "left out": 517, "linked by hand": 38, "corrected": 11}
    for row in words():
        if row["Decision"].startswith("left out"):
            assert row["Decision"].startswith("left out: ") and not row["Origin"]
            continue
        link, = first_links()[row["Form_ID"]]
        kind, named = row["Origin"].split(": ", 1)
        assert link["Kind"] == kind and f", {link['Source'].split(';')[0]}" in named
        # Claude compared the two words, but the parentheses are Rau's own
        assert link["Source"].endswith(";claude-opus-5-6") or link["Notes"] == "Rau puts the word in parentheses"
        assert named.endswith(" (uncertain)") == (link["Status"] == "uncertain")


def test_the_other_dictionary_has_the_origin_that_was_taken_over():
    known, waiting = set(compiled.form_ids().values()), 0
    for row in words():
        if row["Decision"] == "taken over":
            theirs = origins(row["Other_ID"])
            if not theirs:  # a spelling that only the source file of a dictionary new to the tables links
                assert row["Other_ID"] not in known, row
                waiting += 1
            else:
                assert origins(row["Form_ID"]) == theirs, row
    assert waiting <= 6


def test_notes_of_loans_name_the_word_and_its_source_word():
    named = re.compile(r"; (.+) < (.+?)(?:, with the Sanskrit ending -am)?$")
    for row in words():
        if row["Origin"].startswith("borrowed: "):
            link, = first_links()[row["Form_ID"]]
            word, source = named.search(link["Notes"]).groups()
            assert word and row["Origin"].startswith(f"borrowed: {source}, "), (row, link["Notes"])


def test_across_may_be_a_loan_or_a_munda_word():
    """parom 'across' looks like Sanskrit pāram with its ending, as in Bhaduri's dictionary."""
    across = [row["Form_ID"] for row in words() if row["Origin"] == "borrowed: pārá, CDIAL[8100] (uncertain)"]
    assert len(across) == 12
    links = defaultdict(list)
    for path in LINKS.glob("*.csv"):
        for row in table(path):
            links[row["Form_ID"]].append((row["Rank"], row["Etymon_ID"], row["Kind"], row["Status"]))
    for word in across:
        assert sorted(links[word]) == [("1", "8100", "borrowed", "uncertain"), ("2", ACROSS, "reflex", "accepted")]


def test_examples():
    origin = {row["Form_ID"]: row["Origin"] for row in words()}
    # Ho bakai 'garden' is not the tiger, Gutob urei 'fly' is the insect, and Kharia jama 'collect' not 'to freeze'
    assert origin["f_p4cmmvcs2x5nm"] == origin["f_noejaiclxcmqy"] == "borrowed: *vāsakula, CDIAL[11595]"
    assert origin["f_s3ty43wi7gxmo"].startswith("reflex: *əroj")
    assert origin["f_u6ekvkxj3qmt4"].startswith("borrowed: jamaʿ, platts1884")
    # Sora and Juray ajɛ 'unripe mango' belong to the etymon from which Indo-Aryan kairī may come.
    assert {first_links()[word][0]["Etymon_ID"] for word in ("f_7nbvmggzxn5r2", "f_wp5axrovjvgaa", "f_gsqhvlwqizatg")} == {
        "f_onr3m67gqsqgk"}


def test_words_that_rau_puts_in_parentheses_are_uncertain():
    links = table("data/munda/etymologies.csv")
    linked = {link["Form_ID"] for link in links}
    registered = [row for row in compiled._read("data/form-identities.csv") if row["Form_ID"] in linked]
    original = {row["Form_ID"]: row["Original"] for row in registered}
    assert len(links) == len(original) == 36
    for link in links:
        assert re.fullmatch(r"\(.+\)", original[link["Form_ID"]])
        assert link["Notes"].startswith("Rau puts the word in parentheses")
    # These links stand beside his table and not with another list that cites the same dictionary.
    found = SidecarResolver(registered)
    assert {found.path_for(word) for word in linked} <= {MUNDA_SIDECAR, None}
    assert Counter((link["Kind"], link["Status"]) for link in links) == {
        ("reflex", "uncertain"): 33, ("borrowed", "accepted"): 3}
    # sa nãwã, mu nawã and ho nama 'new' < náva
    assert {link["Etymon_ID"] for link in links if link["Kind"] == "borrowed"} == {"6983"}
