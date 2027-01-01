import csv
from collections import Counter, defaultdict
from pathlib import Path

import pytest

import reconstructions
from unify_cldf import select_pdr_headwords


ROOT = Path(__file__).resolve().parents[1]


def form(form_id, parameter_id, language_id, value, source):
    return {
        "ID": form_id,
        "Parameter_ID": parameter_id,
        "Language_ID": language_id,
        "Form": value,
        "Source": source,
    }


def test_headword_precedence_and_non_reconstruction_tag():
    params = [
        {"ID": "d1", "Language_ID": "PDr", "Name": "*legacy"},
        {"ID": "d2", "Language_ID": "PDr", "Name": ""},
        {"ID": "d3", "Language_ID": "PDr", "Name": ""},
        {"ID": "d4", "Language_ID": "PDr", "Name": ""},
        {"ID": "d583A", "Language_ID": "PDr", "Name": ""},
        {"ID": "d4896(a)", "Language_ID": "PDr", "Name": ""},
        {"ID": "da1", "Language_ID": "PDr", "Name": ""},
        {"ID": "dbia1", "Language_ID": "PDr", "Name": ""},
    ]
    forms = defaultdict(list, {
        "d1": [
            form("legacy", "d1", "PDr", "*legacy", "krishnamurti"),
            form("m1", "d1", "PDr", "*merriam", "merriam2026dravidiandb[record 1]"),
        ],
        "d2": [
            form("subgroup", "d2", "PSTDr", "*subgroup", "merriam2026dravidiandb[record 2]"),
            form("m2", "d2", "PDr", "*merriam", "merriam2026dravidiandb[record 3]"),
            form("d2-reflex", "d2", "Tamil", "actual", "dedr"),
        ],
        "d3": [
            form("d3-reflex-1", "d3", "Kannada", "first", "dedr"),
            form("d3-reflex-2", "d3", "Tamil", "second", "dedr"),
        ],
        "d583A": [form("supplement", "d583A", "Tamil", "supplement", "dedr")],
        "d4896(a)": [form("subentry", "d4896(a)", "Tamil", "subentry", "dedr")],
        "da1": [form("addendum", "da1", "Tamil", "addendum", "dedr")],
        "dbia1": [form("dbia-form", "dbia1", "Tamil", "loan", "dbia")],
    })

    decisions = select_pdr_headwords(params, forms)

    assert [row["Name"] for row in params] == [
        "*legacy", "*merriam", "first", "", "supplement", "subentry", "", "",
    ]
    assert decisions["d1"]["Strategy"] == "krishnamurti-pfeiffer"
    assert decisions["d1"]["Source_Form_ID"] == ""
    assert decisions["d2"]["Strategy"] == "merriam-pdr"
    assert decisions["d2"]["Source_Form_ID"] == "m2"
    assert decisions["d3"]["Strategy"] == "dedr-reflex"
    assert decisions["d3"]["Tags"] == "not-reconstructed"
    assert decisions["d4"]["Strategy"] == "unresolved"
    assert decisions["d583A"]["Strategy"] == "dedr-reflex"
    assert decisions["d4896(a)"]["Strategy"] == "dedr-reflex"
    assert "da1" not in decisions
    assert "dbia1" not in decisions


def test_the_doubt_of_a_published_form_stands_on_the_entry_it_heads():
    params = [{"ID": number, "Language_ID": "PDr", "Name": ""} for number in ("d101", "d102", "d103")]
    doubted = form("m1", "d101", "PDr", "*aṭ-", "merriam2026dravidiandb[record 109, DEDR 101]") | {"Tags": "noun uncertain"}
    sure = form("m2", "d102", "PDr", "*aṭ-", "merriam2026dravidiandb[record 110, DEDR 102]") | {"Tags": "noun"}
    # the doubt of a chosen form is settled by the choice
    chosen = form("m3", "d103", "PDr", "*aṭ-", "merriam2026dravidiandb[record 111, DEDR 103]") | {"Tags": "uncertain"}
    choice = {"Form": "*aṭ-", "Printed": "*aṭ-", "Source": "merriam2026dravidiandb"}
    decisions = select_pdr_headwords(params, {"d101": [doubted], "d102": [sure], "d103": [chosen]}, {"d103": choice})
    assert [decisions[p["ID"]]["Tags"] for p in params] == ["uncertain", "", ""]


def own(form_id, parameter_id, language_id, value):
    return form(form_id, parameter_id, language_id, value, "jambu2026dravidian") | {"Tags": reconstructions.OWN_TAG}


def test_an_accepted_form_comes_before_every_other_tier():
    params = [
        {"ID": "d1", "Language_ID": "PDr", "Name": "*legacy-"},
        {"ID": "d2", "Language_ID": "PDr", "Name": ""},
        {"ID": "d3", "Language_ID": "PDr", "Name": "*old"},
        {"ID": "d4", "Language_ID": "PDr", "Name": ""},
    ]
    forms = {
        "d1": [form("legacy", "d1", "PDr", "*legacy", "krishnamurti"), own("own1", "d1", "PDr", "*own")],
        "d2": [form("d2-reflex", "d2", "Tamil", "actual", "dedr"), own("own2", "d2", "PDr", "*first")],
        "d3": [
            form("old", "d3", "PDr", "*old", "krishnamurti"),
            form("k3", "d3", "PDr", "*ar_-", "krishnamurti"),
            form("m3", "d3", "PDr", "*ar_-", "merriam2026dravidiandb[record 3, DEDR 3];starostin2006dravidian"),
        ],
        # only the south has the word, so the form is not Proto-Dravidian and branch_headwords.py puts it at the head
        "d4": [form("d4-reflex", "d4", "Tamil", "actual", "dedr"), own("own4", "d4", "PSD1", "*branch")],
    }
    choice = {"Form": "*aṯ-", "Printed": "*ar_-", "Source": "starostin2006dravidian"}

    decisions = select_pdr_headwords(params, forms, {"d3": choice})

    assert [row["Name"] for row in params] == ["*own", "*first", "*aṯ-", "actual"]
    assert [decisions[p["ID"]]["Strategy"] for p in params] == ["jambu-own", "jambu-own", "jambu-choice", "dedr-reflex"]
    assert [decisions[p["ID"]]["Tags"] for p in params] == [
        "jambu-reconstruction", "jambu-reconstruction", "", "not-reconstructed"]
    # an own form is folded into its entry; the row of a published one stays and says whose it is
    assert [decisions[p["ID"]]["Source_Form_ID"] for p in params] == ["", "", "m3", "d4-reflex"]
    assert decisions["d3"]["Source"].endswith("starostin2006dravidian")


def test_an_entry_names_the_author_of_its_form_even_where_the_row_of_that_form_is_spelled_otherwise():
    params = [{"ID": f"d{n}", "Language_ID": "PDr", "Name": name} for n, name in enumerate(["**ankVl-", "*kam(p)a-", "*mon-"])]
    decisions = select_pdr_headwords(params, {
        "d0": [
            form("k0", "d0", "PDr", "*aṅku", "krishnamurti"),
            form("p0", "d0", "PDr", "**ankVl", "pfeiffer2018"),
            form("m0", "d0", "PDr", "*ankVl-", "merriam2026dravidiandb[record 1]"),
        ],
        "d1": [
            form(reading, "d1", "PDr", reading, "southworth2006proto") | {"Original": "*kam(p)a-"}
            for reading in ("*kama", "*kampa")
        ],
        "d2": [
            form("p2", "d2", "PDr", "**mon", "pfeiffer2018"),
            form("k2", "d2", "PDr", "*mon-", "krishnamurti"),
        ],
    })
    assert [row["Name"] for row in params] == ["**ankVl-", "*kam(p)a-", "*mon-"]
    assert [decisions[row["ID"]]["Source"] for row in params] == ["pfeiffer2018", "southworth2006proto", "krishnamurti"]


def test_no_published_form_is_lost_below_an_accepted_one():
    entry = {"ID": "d1", "Language_ID": "PDr", "Name": "*legacy"}
    with pytest.raises(ValueError, match="would be lost"):
        select_pdr_headwords([entry], {"d1": [own("own1", "d1", "PDr", "*own")]})
    with pytest.raises(ValueError, match="no Proto-Dravidian form"):
        select_pdr_headwords([entry], {"d1": [form("legacy", "d1", "PDr", "*legacy", "krishnamurti")]}, {
            "d1": {"Form": "*x", "Printed": "*x", "Source": "krishnamurti"}})


def test_an_accepted_form_is_found_by_the_spelling_of_its_source():
    # the second stem of Starostin's *ar_- (*-d_-) stands in the notes, so the shown form is shorter
    entry = {"ID": "d315", "Language_ID": "PDr", "Name": ""}
    row = form("m", "d315", "PDr", "*ar_-", "merriam2026dravidiandb[record 335];starostin2006dravidian")
    row["Original"] = "ar_- (*-d_-)"
    choice = {"Form": "*aṯ-", "Printed": "*ar_- (*-d_-)", "Source": "starostin2006dravidian"}
    decisions = select_pdr_headwords([entry], {"d315": [row]}, {"d315": choice})
    assert entry["Name"] == "*aṯ-" and decisions["d315"]["Source_Form_ID"] == "m"


def test_compiled_pdr_headword_audit_and_forms_follow_policy():
    audit_path = ROOT / "cldf/pdr-headword-audit.csv"
    forms_path = ROOT / "cldf/forms.csv"
    if not audit_path.exists() or not forms_path.exists():
        return

    with audit_path.open(encoding="utf-8", newline="") as handle:
        audit = list(csv.DictReader(handle))
    with forms_path.open(encoding="utf-8", newline="") as handle:
        compiled = {row["ID"]: row for row in csv.DictReader(handle)}

    # Until the next rebuild the tables lack 1119, 3993, 4055 and 4453, which the digital text had lost.
    assert len(audit) in (5566, 5570)
    counts = Counter(row["Strategy"] for row in audit)
    before = {"krishnamurti-pfeiffer": 821, "merriam-pdr": 1153, "dedr-reflex": 3591 + len(audit) - 5566, "unresolved": 1}
    assert all(counts[tier] <= number for tier, number in before.items())
    # What Aryaman accepted has taken over from the other tiers, and the published form of a branch from the cited words
    # (tests/test_branch_headwords.py).  Nothing else has changed them.
    accepted = {row["ID"]: row for family in reconstructions.FAMILIES for row in reconstructions.accepted(family)}
    decided = [row for row in audit if row["Strategy"].startswith("jambu-")]
    assert sum(before.values()) - sum(counts[tier] for tier in before) == len(decided) + counts["merriam-branch"]
    for row in decided:
        decision = accepted[row["Parameter_ID"]]
        assert row["Headword"] == decision["Form"]
        own = "jambu-own" if decision["Language_ID"] == "PDr" else "jambu-branch"
        assert row["Strategy"] == ("jambu-choice" if decision["Kind"] == "chosen" else own)
    # DEDR has no word under these numbers any more.  Starostin has a form for the branch for the first, and the article
    # of the second only says "see App. 46".
    assert {row["Parameter_ID"] for row in audit if row["Strategy"] == "unresolved"} <= {"d92", "d4054"}

    for decision in audit:
        entry = compiled[decision["Parameter_ID"]]
        assert entry["Form"] == decision["Headword"]
        if decision["Strategy"] == "dedr-reflex":
            assert "not-reconstructed" in entry["Tags"].split()
            assert not entry["Form"].startswith("*")
        else:
            assert "not-reconstructed" not in entry["Tags"].split()
        if decision["Source_Form_ID"]:
            assert decision["Source_Form_ID"] in compiled
        # tables with the step for the branches are new enough to name the author of every reconstruction
        if counts["merriam-branch"] and entry["Form"].startswith("*"):
            assert not entry["Source"].split(";")[-1].startswith("dedr["), entry["ID"]
