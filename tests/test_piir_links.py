"""Checks on the Proto-Indo-Iranian parents of the Proto-Iranian layer (20261231-piir-links)."""

import csv
import importlib.util
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from etymology_assignments import CDIAL_SIDECAR, REGISTRY, SidecarResolver, read_assignments, sidecar_for_source  # noqa: E402

PACKAGE = ROOT / "data/other/params/raw_data/piir_links_2026"
LINEAGE = ("reflex", "borrowed", "variant")


def _module():
    spec = importlib.util.spec_from_file_location("piir_links_build", PACKAGE / "build.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("piir_links_build", module)
    spec.loader.exec_module(module)
    return module


B = _module()
T = B.Tables()


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --- the tables --------------------------------------------------------------


def test_the_tables_are_consistent():
    assert T.problems() == []


def test_the_consistency_check_notices_a_form_that_the_page_does_not_print():
    broken = B.Tables()
    etymon = next(e for e in broken.etyma if e["Basis"] == "printed")
    key = next(iter(k for k in broken.pages if etymon["Key"] in broken.pages[k]["Etyma"].split() and k[2]))
    broken.pages[key] = dict(broken.pages[key], Excerpt="a line about something else")
    assert any("not in the recorded line" in problem for problem in broken.problems())


def test_every_proto_iranian_entry_has_exactly_one_decision():
    audit = B.audit_rows(T)
    assert len(audit) == len({a["Proto_Iranian"] for a in audit}) == 701 + 587
    assert Counter(a["Decision"] for a in audit) == {
        "linked": 798, "no cognate": 338, "doubtful": 147, "second proposal": 5}
    assert all(a["Reason"] for a in audit if a["Decision"] != "linked")


def test_the_new_forms_are_counted_by_where_they_come_from():
    assert Counter(e["Basis"] for e in T.etyma) == {
        "existing": 150, "printed": 222, "esija": 126, "related": 99, "editorial": 27, "fick": 22, "cheung": 5}


def test_keys_are_frozen():
    keys = [e["Key"] for e in B.new_etyma(T)]
    assert keys == [f"piir-{n:03d}" for n in range(1, 502)]
    fixed = {
        "piir-001": "bʰag-", "piir-043": "dʰagʰ-", "piir-099": "sak-", "piir-123": "Hayš-",
        "piir-179": "Hwar-", "piir-202": "kać-", "piir-249": "praH-", "piir-299": "ćraw-",
        "piir-330": "twarH-", "piir-334": "wak-", "piir-400": "ayta-", "piir-499": "gras-"}
    assert {key: T.by_key[key]["Form"] for key in fixed} == fixed


def test_the_reviewed_sample_still_stands():
    decided = {a["Proto_Iranian"]: a for a in B.audit_rows(T)}
    sample = rows(PACKAGE / "sample.csv")
    assert len(sample) >= 20
    for row in sample:
        now = decided[row["Proto_Iranian"]]
        assert [now[k] for k in ("Form", "Decision", "Etymon", "Etymon_Form")] == [
            row[k] for k in ("Form", "Decision", "Etymon", "Etymon_Form")], row["Proto_Iranian"]


# --- the installed files ------------------------------------------------------


def test_the_installed_files_are_what_the_tables_give():
    with (B.PARAMS / f"{B.STEM}.csv").open(encoding="utf-8", newline="") as handle:
        assert list(csv.reader(handle)) == B.node_rows(T)
    assert rows(B.TEXTS / f"{B.STEM}.csv") == B.text_rows(T)
    assert rows(B.AUDIT) == B.audit_rows(T)


def test_every_form_has_a_source_that_the_bibliography_knows():
    bibliography = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))
    for key, _, form, _, source in B.node_rows(T):
        citations = B.split(source, ";")
        assert citations, f"{key} {form} has no source"
        assert {c.split("[")[0] for c in citations} <= bibliography, key
        assert all(re.fullmatch(r"[^\[\]]+\[[^\[\]]+\]", c) for c in citations), f"{key}: a citation without a place"


def test_only_the_projects_own_forms_are_called_its_own():
    own = {r["Form_ID"] for r in B.text_rows(T) if "this one is Jambu's own" in r["Content"]}
    assert own == {e["Key"] for e in T.etyma if e["Basis"] == "editorial"}


def test_wiktionary_citations_pin_the_revision():
    for row in B.text_rows(T):
        for citation in B.split(row["Source"], ";"):
            if citation.startswith(B.PAGE_KEY):
                assert re.search(r"revision \d+\]$", citation), citation


# --- the links ----------------------------------------------------------------


@pytest.fixture(scope="module")
def durable():
    with REGISTRY.open(encoding="utf-8") as handle:
        if not handle.readline().startswith("Form_ID"):
            pytest.skip("data/form-identities.csv is a Git LFS pointer")
    return B.durable_ids(REGISTRY)


@pytest.fixture(scope="module")
def overlay(durable):
    """(child, parent, kind) → rows of the sidecars, with every id as the sources write it."""
    legacy = {v: k for k, v in durable.items()}
    found = defaultdict(list)
    for row in read_assignments():
        child, parent = (legacy.get(row[k], row[k]) for k in ("Form_ID", "Etymon_ID"))
        found[child, parent, row["Kind"]].append(row)
    return found


def wanted(durable):
    legacy = {v: k for k, v in durable.items()}
    for row in B.wanted_links(T):
        yield (legacy.get(row["Form_ID"], row["Form_ID"]), row["Etymon_ID"], row["Kind"]), row


def test_every_link_is_installed_once_at_its_rank(durable, overlay):
    links = list(wanted(durable))
    assert Counter((r["Kind"], r["Rank"]) for _, r in links) == {
        ("reflex", "1"): 798 + 614, ("reflex", "2"): 5, ("derived", "1"): 124}
    for key, row in links:
        assert [(r["Rank"], r["Status"]) for r in overlay[key]] == [(row["Rank"], "accepted")], key


def test_no_child_has_two_accepted_parents(durable, overlay):
    children = {key[0] for key, _ in wanted(durable)}
    parents = defaultdict(set)
    for (child, parent, kind), found in overlay.items():
        if child in children and kind in LINEAGE:
            parents[child] |= {parent for r in found if r["Rank"] == "1" and r["Status"] == "accepted"}
    assert {child: p for child, p in parents.items() if len(p) > 1} == {}


def test_parents_are_etyma_of_the_two_proto_indo_iranian_files():
    """Never one of Strand's forms: data/strand_piir.csv leads each that repeats an etymon to it."""
    for row in B.wanted_links(T):
        assert row["Etymon_ID"] in T.by_key or row["Etymon_ID"] in T.wiktionary


def test_the_pronoun_this_is_not_the_negative_prefix(overlay):
    assert not any((*pair, "reflex") in overlay for pair in B.WRONG)
    this = next(e for e in T.etyma if "1" in B.split(e["Indo_Aryan"], ";"))
    assert (this["Form"], this["Gloss"]) == ("Ha-", "this")


def test_a_second_install_changes_nothing(durable):
    links, count = B.merge_links(T, REGISTRY)
    assert set(count) == {"already linked"}
    assert [dict(r) for r in links] == [dict(r) for r in read_assignments()]


def test_roots_and_proto_forms_are_filed_with_their_own_source():
    registry = [
        dict(Form_ID="f_root", Legacy_ID="r20", Source_Key="CDIAL:root:20", Source="CDIAL", Status="active"),
        dict(Form_ID="f_verb", Legacy_ID="cheung-ediv-baid", Source_Key="", Source="cheung2007ediv[p. 2]", Status="active"),
        dict(Form_ID="f_lemma", Legacy_ID="esija-2-60-baid-1", Source_Key="", Source="rastorgueva2000esija[vol. 2, p. 60]", Status="active"),
        dict(Form_ID="f_piir", Legacy_ID="wiir-6559614", Source_Key="", Source="CDIAL[9500];wiktionary-piir[x]", Status="active"),
    ]
    resolver = SidecarResolver(registry=registry)
    assert resolver.path_for("f_root") == CDIAL_SIDECAR
    assert resolver.path_for("f_verb") == sidecar_for_source(B.CHEUNG)
    assert resolver.path_for("f_lemma") == sidecar_for_source(B.ESIJA)
    assert resolver.path_for("f_piir") == sidecar_for_source(B.WIKT)


# --- the compiled graph ---------------------------------------------------------


@pytest.fixture(scope="module")
def graph(durable):
    if "piir-001" not in durable:
        pytest.skip("cldf/ was compiled before these links; run `make all`")
    parents = defaultdict(list)
    for edge in rows(ROOT / "cldf/edges.csv"):
        parents[edge["Child_ID"]].append(edge)
    return parents


def test_compiled_links_join_the_two_halves(durable, graph):
    for (child, parent, kind), row in wanted(durable):
        child, parent = durable.get(child, child), durable.get(parent, parent)
        assert [e["Rank"] for e in graph[child] if e["Parent_ID"] == parent and e["Kind"] == kind] == [row["Rank"]]
        assert sum(e["Rank"] == "1" and e["Kind"] in LINEAGE for e in graph[child]) == (kind != "derived" and row["Rank"] == "1")


def test_compiled_entry_texts_reach_every_new_etymon(durable, graph):
    texts = {r["Form_ID"]: r["Content"] for r in rows(ROOT / "cldf/entry-texts.csv")}
    for row in B.text_rows(T):
        assert texts[durable[row["Form_ID"]]] == row["Content"]
