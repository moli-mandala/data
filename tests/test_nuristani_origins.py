"""Nuristani words: inherited from Proto-Indo-Iranian, or borrowed from Indo-Aryan (nuristani_origins.py)."""

import csv
import importlib.util
import re
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import pytest

import compiled
from edges_build import validate_edge_dicts
from nuristani_origins import (
    COMPARISON_PREFIX, GROUP_TAG, ORIGIN_FIELDS, ORIGINS, STRAND, STRAND_FIELDS, consonants, place_words,
    read_catalog, read_origins, read_table,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/params/raw_data/nuristani_piir_2027"
NURISTANI = {"PNur", "Kt", "Kam", "Ash", "Wg", "Pr"}


def _module():
    spec = importlib.util.spec_from_file_location("nuristani_piir_build", PACKAGE / "build.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("nuristani_piir_build", module)
    spec.loader.exec_module(module)
    return module


B = _module()
T = B.Tables()


# --- a small graph -------------------------------------------------------------


def node(i, language, form="", status="", source="strand", tags=""):
    return dict(ID=i, Language_ID=language, Form=form, Original=form, Tags=tags, Status=status, Source=source,
                Redirect="")


def edge(child, parent, kind="reflex", rank="1", source="strand", pos=""):
    return dict(Child_ID=child, Parent_ID=parent, Kind=kind, Rank=rank, Pos=pos, Source=source, Note="")


def says(entry, origin, etymon="", words="others", status="accepted", source="halfmann2025[p. 1]"):
    return dict(zip(ORIGIN_FIELDS, [entry, "", "", origin, status, etymon, "", words, source, ""]))


def run(forms, edges, origins, heads=None, placeholders=None, strand=(), aliases=None):
    """Apply the step, then once more to see that the second run changes nothing."""
    def once():
        changed, compared = place_words(
            forms, edges, (heads or {}, placeholders or {}), origins, list(strand), aliases or {}, NURISTANI)
        validate_edge_dicts(edges, {row["ID"]: row["Status"] for row in forms})
        return changed, compared

    changed, compared = once()
    after = deepcopy((forms, edges))
    assert once()[1] == compared and (forms, edges) == after
    links = defaultdict(list)
    for link in edges:
        links[link["Child_ID"]].append((link["Parent_ID"], link["Kind"], link["Rank"]))
    return links, {row["ID"]: row for row in forms}, compared, changed


@pytest.fixture
def entry():
    """One of Turner's entries with an old form beside it, a Proto-Nuristani form and a word of Strand's."""
    return [node("10", "Indo-Aryan", "dáśa", "entry", "CDIAL"), node("p", "Indo-ir", "dáća", "entry"),
            node("n1", "PNur", "*daća"), node("k", "Kt", "duć")]


def test_inherited_words_go_under_the_old_forms_and_loans_to_the_entry(entry):
    forms = [*entry, node("a", "Ash", "dus"), node("w", "Wg", "das")]
    edges = [edge("n1", "10"), edge("k", "n1"), edge("a", "10"), edge("w", "10")]
    links, _, _, changed = run(forms, edges, [says("10", "inherited", "p"), says("10", "borrowed", words="Wg")],
                               heads={"n1": "10"})
    assert links["n1"] == [("p", "reflex", "1")]
    assert links["k"] == [("n1", "reflex", "1")]
    assert links["a"] == [("p", "reflex", "1")]
    assert links["w"] == [("10", "borrowed", "1")]
    assert changed == {"inherited": 3, "borrowed": 1}


def test_one_word_can_differ_from_the_others_and_from_its_language(entry):
    forms = [*entry, node("f_one", "Kt", "das"), node("f_two", "Kt", "daš")]
    edges = [edge("k", "10"), edge("f_one", "10"), edge("f_two", "10")]
    links, *_ = run(forms, edges, [
        says("10", "borrowed"), says("10", "inherited", "p", "Kt"), says("10", "unknown", words="f_two")])
    assert [links[i][0][:2] for i in ("k", "f_one")] == [("p", "reflex")] * 2
    assert links["f_two"] == []


def test_a_section_without_rows_follows_its_entry(entry):
    """Turner's numbered forms have addresses of their own, ``10-2``, and few of them have another origin than the entry."""
    forms = [*entry, node("10-2", "Indo-Aryan", "*daśat", "entry", "CDIAL"), node("q", "Indo-ir", "daćat", "entry"),
             node("10-3", "Indo-Aryan", "*daśaka", "entry", "CDIAL"), node("a", "Ash", "dus"), node("w", "Wg", "das"),
             node("same", "Kam", "duċ", source="CDIAL")]
    edges = [edge("n1", "10"), edge("k", "n1"), edge("a", "10-2"), edge("w", "10-3"), edge("same", "10-2")]
    origins = [says("10", "inherited", "p"), says("10", "borrowed", words="Wg")]
    links, *_ = run(forms, edges, origins, heads={"n1": "10"})
    assert links["a"] == [("p", "reflex", "1")] and links["w"] == [("10-3", "borrowed", "1")]
    assert links["same"] == [("n1", "reflex", "1")]  # Strand's old form for the word stands under the entry

    edges = [edge("a", "10-2"), edge("w", "10-3")]
    links, *_ = run(forms, edges, [*origins, says("10-2", "inherited", "q")])
    assert links["a"] == [("q", "reflex", "1")] and links["w"] == [("10-3", "borrowed", "1")]


def test_another_record_of_a_word_joins_the_proto_nuristani_form_of_the_first(entry):
    """Kamviri and Katë are dialects of one language, and the sources write its sounds in different ways."""
    forms = [*entry, node("same", "Kam", "dū̃ċ", source="CDIAL"), node("other", "Kam", "dus", source="CDIAL")]
    edges = [edge("n1", "10"), edge("k", "n1"), edge("same", "10"), edge("other", "10")]
    assert consonants("duć") == consonants("dūċ") != consonants("dus")
    links, *_ = run(forms, edges, [says("10", "inherited", "p")], heads={"n1": "10"})
    assert links["other"] == [("p", "reflex", "1")]
    forms[4]["Form"] = "dūċ"
    links, *_ = run(forms, edges, [says("10", "inherited", "p")], heads={"n1": "10"})
    assert links["same"] == [("n1", "reflex", "1")]
    assert next(e["Source"] for e in edges if e["Child_ID"] == "same") == "strand;claude-opus-5-6"


def test_the_reader_is_named_for_words_that_the_source_of_the_origin_does_not_mean(entry):
    forms = [*entry, node("a", "Ash", "dus"), node("w", "Wg", "das")]
    edges = [edge("k", "10"), edge("a", "10", source="claude-opus-5-6"), edge("w", "10")]
    run(forms, edges, [says("10", "inherited", "p", "Kt;Ash"), says("10", "borrowed", words="others")])
    assert {e["Child_ID"]: e["Source"] for e in edges} == {
        "k": "halfmann2025[p. 1]", "a": "halfmann2025[p. 1];claude-opus-5-6", "w": "halfmann2025[p. 1];claude-opus-5-6"}


def test_an_uncertain_reading_keeps_the_other_one_beside_it(entry):
    forms = [*entry, node("a", "Ash", "das")]
    edges = [edge("k", "10"), edge("a", "10")]
    links, by_id, *_ = run(forms, edges, [
        says("10", "inherited", "p", status="uncertain"), says("10", "borrowed", words="Ash", status="uncertain")])
    assert sorted(links["k"]) == [("10", "borrowed", "2"), ("p", "reflex", "1")]
    assert sorted(links["a"]) == [("10", "borrowed", "1"), ("p", "reflex", "2")]
    assert by_id["k"]["Tags"] == by_id["a"]["Tags"] == "uncertain"


def test_a_word_of_two_parts_leads_to_both(entry):
    forms = [*entry, node("q", "Indo-ir", "Hsti-", "entry")]
    edges = [edge("k", "10")]
    run(forms, edges, [says("10", "inherited", "p;q")])
    assert [(e["Parent_ID"], e["Kind"], e["Pos"]) for e in edges if e["Child_ID"] == "k"] == [
        ("p", "component", "1"), ("q", "component", "2")]


def test_the_parts_of_a_compound_and_the_base_of_a_derived_word_follow_the_table(entry):
    forms = [*entry, node("h", "Indo-Aryan", "dāsa", "entry", "CDIAL"), node("d", "Ash", "dusa"), node("o", "Hi", "das")]
    edges = [edge("k", "10", "component", source="claude-opus-5-6", pos="1"), edge("k", "h", "component", pos="2"),
             edge("d", "10", "derived"), edge("o", "10", "derived")]
    links, by_id, *_ = run(forms, edges, [
        says("10", "inherited", "p", "Kt;others"), says("10", "inherited", "p", "Ash", status="uncertain"),
        says("h", "borrowed")])
    assert links["k"] == [("p", "component", "1"), ("h", "component", "1")]
    assert links["d"] == [("p", "derived", "1")] and by_id["d"]["Tags"] == "uncertain"
    assert links["o"] == [("10", "derived", "1")]
    assert edges[1]["Source"] == "halfmann2025[p. 1];claude-opus-5-6"


def test_a_loan_from_elsewhere_and_an_unknown_word_lose_the_link(entry):
    forms = [*entry, node("a", "Ash", "das"), node("w", "Wg", "dos"), node("h", "Indo-Aryan", "dasa", "entry", "CDIAL")]
    edges = [edge("k", "10"), edge("a", "10"), edge("w", "10")]
    links, by_id, *_ = run(forms, edges, [
        says("10", "unknown"), says("10", "loanword", words="Ash"), says("10", "borrowed", "h", "Wg")])
    assert links["k"] == links["a"] == [] and links["w"] == [("h", "borrowed", "1")]
    assert [by_id[i]["Status"] for i in ("k", "a", "w")] == ["unlinked", "unlinked", ""]
    assert [by_id[i]["Tags"] for i in ("k", "a", "w")] == ["", "loanword", ""]


def test_a_variant_follows_its_word_and_curated_origins_stay(entry):
    forms = [*entry, node("v", "Kt", "duč"), node("c", "Ash", "duṣ"), node("d", "Wg", "dos"),
             node("per", "Per", "dah", "entry"), node("l", "Wg", "dah")]
    edges = [edge("k", "10"), edge("v", "k", "variant"), edge("c", "p", source="buddruss"),
             edge("d", "10", "borrowed"), edge("l", "per")]
    links, *_ = run(forms, edges, [says("10", "inherited", "p")])
    assert links["v"] == [("k", "variant", "1")]
    assert links["c"] == [("p", "reflex", "1")]
    assert links["d"] == [("10", "borrowed", "1")]
    assert links["l"] == [("per", "borrowed", "1")]  # never inherited from Persian


def test_another_entry_that_a_source_proposes_can_only_have_lent_the_word(entry):
    forms = [*entry, node("h", "Indo-Aryan", "dasa", "entry", "CDIAL")]
    edges = [edge("k", "10"), edge("k", "h", rank="2", source="review")]
    links, *_ = run(forms, edges, [says("10", "inherited", "p")])
    assert sorted(links["k"]) == [("h", "borrowed", "2"), ("p", "reflex", "1")]


def test_placeholders_and_repeated_old_forms_lead_to_the_entry_that_stays(entry):
    forms = [*entry, node("blank", "Indo-ir"), node("s1", "Indo-ir", "daca", "entry"), node("s2", "Indo-ir", "cuna", "entry"),
             node("x", "Kt", "ćun")]
    edges = [edge("10", "blank"), edge("n1", "blank"), edge("k", "s1"), edge("x", "s2")]
    strand = [dict(zip(STRAND_FIELDS, ["s1", "*dača", "ten", "", "p", "dáća"])),
              dict(zip(STRAND_FIELDS, ["s2", "*čuna", "dog", "ćuna", "", ""]))]
    links, by_id, *_ = run(forms, edges, [says("10", "inherited", "p")], heads={"n1": "10"},
                           placeholders={"blank": "10"}, strand=strand)
    assert by_id["blank"]["Redirect"] == "10" and by_id["10"]["Status"] == "entry" and links["10"] == []
    assert by_id["s1"]["Redirect"] == "p" and links["k"] == [("p", "reflex", "1")]
    assert (by_id["s2"]["Form"], by_id["s2"]["Original"]) == ("ćuna", "čuna")
    assert links["x"] == [("s2", "reflex", "1")]


def test_turners_number_stays_and_his_entry_is_compared_with_the_old_form(entry):
    forms = [*entry, node("a", "Ash", "dus", source="CDIAL;morgenstierne[p. 2]"), node("w", "Wg", "das", source="CDIAL")]
    edges = [edge("k", "10"), edge("a", "10"), edge("w", "10")]
    origins = [says("10", "inherited", "p"), says("10", "borrowed", words="Wg")]
    _, by_id, compared, _ = run(forms, edges, origins)
    assert by_id["a"]["Source"] == "CDIAL[10];morgenstierne[p. 2]" and by_id["w"]["Source"] == "CDIAL"
    assert [(c["Entry_ID"], c["Compared_Entry_ID"], c["Source"]) for c in compared] == [("10", "p", "CDIAL[10]")]
    # An entry that comes from the old form itself needs no comparison with it.
    forms[0]["Status"] = ""
    assert run(forms, [*edges, edge("10", "p")], origins)[2] == []


def test_words_of_an_entry_without_a_row_stay_there_until_it_has_one(entry):
    edges = [edge("k", "10")]
    links, by_id, *_ = run(entry, edges, [])
    assert links["k"] == [("10", "reflex", "1")] and by_id["k"]["Tags"] == GROUP_TAG
    links, by_id, *_ = run(entry, edges, [says("10", "inherited", "p")])
    assert links["k"] == [("p", "reflex", "1")] and by_id["k"]["Tags"] == ""


def test_an_address_that_leads_nowhere_stops_the_build(entry):
    with pytest.raises(ValueError, match="No entry 99"):
        run(entry, [edge("k", "10")], [says("10", "inherited", "99")])
    with pytest.raises(ValueError, match="no blank placeholder"):
        run(entry, [edge("k", "10")], [], placeholders={"p": "10"})


@pytest.mark.parametrize("row, problem", [
    (says("10", "native", "p"), "unknown origin"),
    (says("10", "inherited", "p", status="sure"), "unknown status"),
    (says("10", "inherited"), "inherited without an etymon"),
    (says("10", "loanword", "p"), "an etymon without a link"),
    (says("10", "borrowed", "p;q"), "two sources of one loan"),
    (says("10", "borrowed", source=""), "invalid source"),
    (says("10", "borrowed", words="Kati"), "invalid words"),
    (says("10", "borrowed", words="Kt"), "names words twice or not all of them"),
])
def test_a_row_that_cannot_be_applied_is_refused(tmp_path, row, problem):
    (tmp_path / "data").mkdir()
    with (tmp_path / ORIGINS).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ORIGIN_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match=problem):
        read_origins(tmp_path)


# --- the tables ----------------------------------------------------------------


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_the_new_old_forms_are_consistent_and_installed():
    assert T.problems() == []
    with (B.PARAMS / f"{B.STEM}.csv").open(encoding="utf-8", newline="") as stream:
        assert list(csv.reader(stream)) == B.node_rows(T)
    assert rows(B.TEXTS / f"{B.STEM}.csv") == B.text_rows(T)


def test_the_check_notices_a_form_that_its_source_does_not_print():
    broken = B.Tables()
    strand = next(row for row in broken.etyma if row["Source"].startswith("strand"))
    page = next(row for row in broken.etyma if row["Source"].startswith("wiktionary"))
    strand["Form"] += "x"
    broken.pages[B.page_of(page["Source"])[0], page["Key"]]["Excerpt"] = "another word"
    problems = " ".join(broken.problems())
    assert f"{strand['Key']}: {strand['Printed']} gives" in problems and "does not print" in problems


def test_strands_old_forms_are_rewritten_by_rule():
    printed = {"*d′ača": "dáća", "*kâr-y`a-": "kāryá-", "*angâr-y′a-:-": "angāryā́-", "*čr̥-n-′a": "ćr̥ná"}
    assert {form: B.house(form) for form in printed} == printed
    strand = read_table(ROOT / STRAND, STRAND_FIELDS)
    assert len(strand) == 205
    for row in strand:
        assert bool(row["Form"]) != bool(row["Etymon_ID"]), row
        assert not row["Form"] or B.house(row["Printed"]) == row["Form"], row


def test_every_source_is_in_the_bibliography():
    bibliography = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))
    sources = {source.split("[")[0] for row in read_origins() for source in row["Source"].split(";")}
    assert sources <= bibliography


def test_every_old_form_in_the_table_exists():
    known = {row["Key"] for row in T.etyma} | set(compiled.form_ids().values())
    for row in read_origins():
        for etymon in filter(None, row["Etymon_ID"].split(";")):
            assert etymon in known or re.match(r"\d", etymon), row


# --- the built tables ----------------------------------------------------------


@pytest.fixture(scope="module")
def built():
    if compiled.awaits_rebuild("the origins of Nuristani words", {row["Key"] for row in T.etyma}):
        pytest.skip("the tables wait for a rebuild")
    with (ROOT / "cldf/form-id-aliases.csv").open(encoding="utf-8") as stream:
        aliases = {row["Legacy_ID"]: row["Form_ID"] for row in csv.DictReader(stream)}
    nuristani = {row["ID"] for row in rows("cldf/languages.csv") if row["Clade"] == "Nuristani"}
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as stream:
        forms = {row["ID"]: row for row in csv.DictReader(stream)}
    return forms, aliases, nuristani


def test_no_nuristani_word_descends_from_indo_aryan(built):
    forms, _, nuristani = built
    words, waiting = 0, set()
    for word, row in forms.items():
        if row["Language_ID"] not in nuristani:
            continue
        words += 1
        for link in compiled.links_of(word):
            if link["Kind"] == "reflex" and forms[link["Parent_ID"]]["Language_ID"] == "Indo-Aryan":
                assert GROUP_TAG in row["Tags"].split(), (word, link)
                waiting.add(word)
    assert len(waiting) < words / 100  # the words of a new source can come before the rows of their entries


def test_the_sources_proto_nuristani_forms_and_placeholders_are_placed(built):
    forms, aliases, _ = built
    heads, placeholders = read_catalog()
    for placeholder in placeholders:
        row = forms[aliases.get(placeholder, placeholder)]
        assert row["Redirect"] and not compiled.links_of(row["ID"])
    told = {word for row in read_origins() if row["Origin"] in {"unknown", "loanword"} for word in row["Words"].split(";")}
    for head in {aliases.get(head, head) for head in heads}:
        row = forms[head]
        if row["Language_ID"] == "PNur" and not row["Redirect"] and not compiled.links_of(head):
            assert head in told or "loanword" in row["Tags"].split(), (head, row["Form"])


def test_comparisons_lead_from_turners_entries_to_old_forms(built):
    forms, *_ = built
    made = [row for row in rows("cldf/comparisons.csv") if row["ID"].startswith(COMPARISON_PREFIX)]
    assert made
    for row in made:
        assert forms[row["Compared_Entry_ID"]]["Language_ID"] == "Indo-ir"
        assert row["Source"] == f"CDIAL[{row['ID'].split(':')[1]}]"
