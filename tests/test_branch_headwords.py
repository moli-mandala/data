"""The reconstruction of a branch at the head of a DEDR entry without a Proto-Dravidian form: branch_headwords.py."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import branch_headwords  # noqa: E402
import reconstructions  # noqa: E402
from edges_util import DRAVIDIAN_BRANCHES  # noqa: E402
from reconstruction_spelling import BRANCHES  # noqa: E402
from unify_cldf import DRAVIDIAN_CLADES  # noqa: E402

CLADES = {
    "PDr": "Old Dravidian", "PSTDr": "Old Dravidian", "PSD1": "S. Dravidian I", "PSD2": "S. Dravidian II",
    "PCDr": "C. Dravidian", "PNDr": "Old Dravidian", "PKMDr": "N. Dravidian", "Tamil": "S. Dravidian I",
    "Telugu": "S. Dravidian II", "Gadaba": "C. Dravidian", "Brahui": "Brahui", "Kurux": "N. Dravidian", "Hindi": "W. Hindi",
}
NAMES = {language: language for language in CLADES} | {"PSD1": "Proto-South Dravidian I"}
MERRIAM = "merriam2026dravidiandb[record {}, DEDR 1];starostin2006dravidian"


def tables(*below, entry="d1", cited="pal", links=()):
    """An entry headed by a cited word, with rows (language, form) or (language, form, source, tags) below it."""
    rows = {entry: {"ID": entry, "Language_ID": "PDr", "Form": cited, "Original": "", "Tags": "not-reconstructed",
                    "Source": "dedr[entry 1, DED 2];dedr;Tr-Gondi", "Redirect": "", "Status": "entry"}}
    edges = []
    for number, (language, form, *rest) in enumerate(below):
        source, tags = (*rest, "", "")[:2]
        form_id = f"w{number}"
        rows[form_id] = {"ID": form_id, "Language_ID": language, "Form": form, "Original": "", "Tags": tags,
                         "Source": source or (MERRIAM.format(number) if language in DRAVIDIAN_BRANCHES else "dedr"),
                         "Redirect": "", "Status": ""}
        edges.append({"Child_ID": form_id, "Parent_ID": entry, "Kind": "reflex", "Rank": "1", "Pos": "", "Source": "", "Note": ""})
    for child, change in links:
        edges[child].update(change)
    audit = [{"Parameter_ID": entry, "Headword": cited, "Strategy": "dedr-reflex", "Source_Form_ID": "w0", "Source_Language_ID": "Tamil",
              "Source": "dedr;Tr-Gondi", "Tags": "not-reconstructed", "Note": "A cited word."}]
    branch_headwords.head_entries(rows, edges, audit, CLADES, NAMES)
    return rows, {edge["Child_ID"]: edge["Kind"] for edge in edges}, audit[0]


def test_the_form_of_the_branch_heads_the_entry_and_the_cited_word_stays_below():
    rows, kinds, decision = tables(("Tamil", "pal"), ("PSD1", "*pal-"), ("Tamil", "palam"))
    assert (rows["d1"]["Form"], rows["d1"]["Language_ID"], rows["d1"]["Tags"]) == ("*pal-", "PSD1", "")
    assert rows["d1"]["Source"] == "dedr[entry 1, DED 2];" + MERRIAM.format(1)
    # the form has a row of its own, which says whose it is
    assert rows["w1"]["Form"] == "*pal-"
    assert kinds == {"w0": "reflex", "w1": "variant", "w2": "reflex"}
    assert (decision["Strategy"], decision["Headword"], decision["Source_Form_ID"], decision["Source_Language_ID"],
            decision["Tags"]) == ("merriam-branch", "*pal-", "w1", "PSD1", "")


def test_a_form_that_its_source_doubts_is_marked_at_the_head_too():
    rows, _, decision = tables(("Tamil", "pal"), ("PSD1", "*pal-", "", "noun uncertain"))
    assert (rows["d1"]["Form"], rows["d1"]["Tags"], decision["Tags"]) == ("*pal-", "uncertain", "uncertain")


def test_a_form_does_not_head_words_of_another_branch():
    rows, kinds, decision = tables(("Tamil", "pal"), ("PSD1", "*pal-"), ("Telugu", "palu"), ("Gadaba", "pal"))
    assert (rows["d1"]["Form"], rows["d1"]["Language_ID"], rows["d1"]["Tags"]) == ("pal", "PDr", "not-reconstructed")
    assert set(kinds.values()) == {"reflex"}
    assert decision["Strategy"] == "dedr-reflex"
    assert decision["Note"] == "A cited word. *pal- for Proto-South Dravidian I leaves out Telugu, Gadaba."


@pytest.mark.parametrize("link, head", [
    ({"Kind": "borrowed"}, "*pal-"),  # a loan is not inherited
    ({"Kind": "borrowed", "Parent_ID": "w0"}, "*pal-"),
    ({"Rank": "2"}, "*pal-"),  # only one of several proposals
    ({"Parent_ID": "w0", "Kind": "variant"}, "pal"),  # below another word of the entry
])
def test_only_what_the_entry_passes_on_counts(link, head):
    rows, _, _ = tables(("Tamil", "pal"), ("PSD1", "*pal-"), ("Telugu", "palu"), links=[(2, link)])
    assert rows["d1"]["Form"] == head


def test_the_wider_branch_wins_and_then_the_first_form():
    rows, kinds, _ = tables(("Tamil", "pal"), ("PSD1", "*pal-"), ("PSTDr", "*pāl-"), ("PSTDr", "*pala"), ("PSD2", "*pala-"))
    assert (rows["d1"]["Form"], rows["d1"]["Language_ID"]) == ("*pāl-", "PSTDr")
    # the forms of its two halves can come from it, the other form for the same branch is a rival
    assert kinds == {"w0": "reflex", "w1": "reflex", "w2": "variant", "w3": "variant", "w4": "reflex"}
    # the width alone is not enough
    rows, _, _ = tables(("Brahui", "pal"), ("Kurux", "pal"), ("PSTDr", "*pal-"), ("PNDr", "*val-"))
    assert rows["d1"]["Form"] == "*val-"


def test_a_form_given_for_another_number_comes_last():
    # DEDR 4924 was joined with 5374, and its form stands first in the table
    other = ("PSD1", "*muḍi-vāẓ-ai", "merriam2026dravidiandb[record 5156, DEDR 4924];starostin2006dravidian")
    rows, _, decision = tables(("Tamil", "vāḷa"), other, ("PSD1", "*vāẓ-ai"))
    assert (rows["d1"]["Form"], decision["Source_Form_ID"]) == ("*vāẓ-ai", "w2")
    assert tables(("Tamil", "vāḷa"), other)[0]["d1"]["Form"] == "*muḍi-vāẓ-ai"


def test_a_form_that_fits_none_of_the_words_is_passed_over(monkeypatch):
    monkeypatch.setattr(branch_headwords, "MISFITS", {"d1": "*j-"})
    assert tables(("Tamil", "āni"), ("PSTDr", "*j-"), ("PSTDr", "*āny-"))[0]["d1"]["Form"] == "*āny-"
    assert tables(("Tamil", "āni"), ("PSTDr", "*j-"))[0]["d1"]["Form"] == "pal"
    assert tables(("Tamil", "āni"), ("PSTDr", "*j-"), entry="d2")[0]["d2"]["Form"] == "*j-"


def test_a_form_of_our_own_replaces_the_published_ones():
    own = ("PSD1", "*kamp-", "jambu2026dravidian", reconstructions.OWN_TAG)
    rows, kinds, decision = tables(("Tamil", "kampu"), ("PSTDr", "*k̂oṭ-"), own)
    assert (rows["d1"]["Form"], rows["d1"]["Language_ID"], rows["d1"]["Tags"]) == ("*kamp-", "PSD1", reconstructions.OWN_TAG)
    assert (decision["Strategy"], decision["Tags"]) == ("jambu-branch", reconstructions.OWN_TAG)
    # the wider form cannot come from ours either
    assert kinds == {"w0": "reflex", "w1": "variant", "w2": "variant"}
    # The published form would cover Telugu, but Aryaman preferred ours.  So the cited word stays until the Telugu word is settled.
    rows, _, decision = tables(("Tamil", "kampu"), ("PSTDr", "*k̂oṭ-"), own, ("Telugu", "kambu"))
    assert rows["d1"]["Form"] == "pal"
    assert decision["Note"].endswith("*kamp- for Proto-South Dravidian I leaves out Telugu.")


def test_the_spelling_of_the_book_is_kept_and_a_second_run_changes_nothing():
    rows = {"d1": {"ID": "d1", "Language_ID": "PDr", "Form": "pal", "Original": "", "Tags": "not-reconstructed",
                   "Source": "dedr[entry 1];dedr", "Redirect": "", "Status": "entry"},
            "w0": {"ID": "w0", "Language_ID": "PSTDr", "Form": "*aḏ-", "Original": "ad_-", "Tags": "", "Source": MERRIAM.format(1),
                   "Redirect": "", "Status": ""}}
    edges = [{"Child_ID": "w0", "Parent_ID": "d1", "Kind": "reflex", "Rank": "1"}]
    audit = [{"Parameter_ID": "d1", "Headword": "pal", "Strategy": "dedr-reflex", "Source": "dedr", "Tags": "", "Note": ""}]
    assert branch_headwords.head_entries(rows, edges, audit, CLADES, NAMES) == {"PSTDr": 1}
    assert (rows["d1"]["Form"], rows["d1"]["Original"]) == ("*aḏ-", "*ad_-")
    assert branch_headwords.head_entries(rows, edges, audit, CLADES, NAMES) == {}


def test_both_builds_run_the_step_after_the_spelling():
    lines = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    at = [number for number, line in enumerate(lines) if line.strip() == "$(PY) reconstruction_spelling.py"]
    assert len(at) == 2
    assert all(lines[number + 1].strip() == "$(PY) branch_headwords.py" for number in at)


def test_every_branch_has_its_clades():
    assert set(DRAVIDIAN_BRANCHES) == BRANCHES
    assert set().union(*DRAVIDIAN_BRANCHES.values()) == DRAVIDIAN_CLADES - {"Old Dravidian"}


def test_the_tables_follow_the_rule():
    with (ROOT / "cldf/pdr-headword-audit.csv").open(encoding="utf-8", newline="") as handle:
        audit = list(csv.DictReader(handle))
    if not any(row["Strategy"] == "merriam-branch" for row in audit):
        pytest.skip("these tables were built before the step existed")
    with (ROOT / "cldf/languages.csv").open(encoding="utf-8", newline="") as handle:
        clades = {row["ID"]: row["Clade"] for row in csv.DictReader(handle)}
    children = defaultdict(list)
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Rank"] == "1" and edge["Kind"] in ("reflex", "variant"):
                children[edge["Parent_ID"]].append(edge["Child_ID"])
    trees = {row["Parameter_ID"]: branch_headwords.below(row["Parameter_ID"], children) for row in audit}
    wanted = set(trees).union(*trees.values())
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        rows = {row["ID"]: row for row in csv.DictReader(handle) if row["ID"] in wanted}

    for row in audit:
        entry, group = rows[row["Parameter_ID"]], [rows[form_id] for form_id in trees[row["Parameter_ID"]]]
        if row["Strategy"].endswith("-branch"):
            assert (entry["Form"], entry["Language_ID"]) == (row["Headword"], row["Source_Language_ID"])
            assert branch_headwords.left_out(entry, group, clades) == [], row["Parameter_ID"]
        else:
            assert entry["Language_ID"] == "PDr"

    # what Aryaman accepted for a branch heads its entry, or the audit says which language keeps it from there
    decisions = {row["Parameter_ID"]: row for row in audit}
    own = [row for family in reconstructions.FAMILIES for row in reconstructions.accepted(family)
           if row["Language_ID"] in DRAVIDIAN_BRANCHES]
    # one that was accepted after the tables were built is not in them yet
    own = [row for row in own if any(reconstructions.is_own(rows[form_id]) for form_id in trees[row["ID"]])]
    assert own
    for row in own:
        decision = decisions[row["ID"]]
        assert decision["Strategy"] == "jambu-branch" or f"{row['Form']} for " in decision["Note"] and "leaves out" in decision["Note"]
