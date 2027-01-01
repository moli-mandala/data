"""Who made a link: the optional sixteenth column of a source CSV, ``Link_Source``, goes into ``Source`` of cldf/edges.csv."""

import csv
import dataclasses
import io
import re
from pathlib import Path

import pytest

import audit_source_ingestions
import form_corrections
import make_cldf
from assign_form_ids import EDGES_FIELDS, apply_assignments
from edges_build import build_edges
from unify_cldf import link_sources

ROOT = Path(__file__).resolve().parent.parent
CLAUDE = "claude-opus-5-6"
CITATION = re.compile(r"([A-Za-z0-9_.:-]+)(\[[^\[\]]+\])?")


def source_row(form, *, parent="", variant="", loan="", bases="", made_by=None):
    row = ["kn", parent, form, "a meaning", "", "", "", "example2027[p. 1]", "", "", f"k:{form}", variant, loan, bases, ""]
    return row if made_by is None else [*row, made_by]


def parsed(tmp_path, rows):
    """The rows as make_cldf.py writes them into cldf/forms.csv, each as a dict."""
    path = tmp_path / "other/forms/20270101-example.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    result, _ = make_cldf.parse_file(str(path), errors=io.StringIO(), file_num="F", param_counter={})
    header = make_cldf.FORMS_HEADER
    assert all(len(row.formatted) == len(header) for row in result)
    return [dict(zip(header, row.formatted)) for row in result]


def test_the_column_is_read_and_may_be_missing(tmp_path):
    with_it, empty, without = parsed(tmp_path, [
        source_row("a", parent="13917", made_by=f"CDIAL[13917];{CLAUDE}"),
        source_row("b", parent="13917", made_by=""),
        source_row("c", parent="13917"),
    ])
    assert [row["Link_Source"] for row in (with_it, empty, without)] == [f"CDIAL[13917];{CLAUDE}", "", ""]
    assert link_sources([with_it, empty, without]) == {with_it["ID"]: f"CDIAL[13917];{CLAUDE}"}


def test_a_second_form_of_the_cell_hangs_on_the_first_by_the_source_itself(tmp_path):
    """The dictionary lists "a, b" together. Who linked the word to Turner did not link b to a."""
    first, second, loan, other_loan = parsed(tmp_path, [
        source_row("a, b", parent="13917", made_by=CLAUDE),
        source_row("c, d", loan="id:13917", made_by=CLAUDE),
    ])
    assert second["Variant_Of"] == first["ID"] and other_loan["Variant_Of"] == loan["ID"]
    # Both forms of a loan are linked to the word that was borrowed.
    assert set(link_sources([first, second, loan, other_loan])) == {first["ID"], loan["ID"], other_loan["ID"]}


def node(form_id, *, origin="", relation="", variant_of="", borrowed_from="", form="x"):
    return [form_id, "kn", form, "", "", "", "", "", "", "", "", origin, "", relation, "", variant_of, borrowed_from]


def test_the_accepted_links_of_a_row_name_who_made_them():
    rows = [
        node("13917"), node("√x", form="√x"),
        node("reflex", origin="13917", relation="reflex"),
        node("loan", origin="13917", relation="borrowed", borrowed_from="13917"),
        node("spelling", origin="loan", relation="variant", variant_of="loan"),
        node("derived", relation="local"), node("compound", relation="local"), node("of root", relation="local"),
        node("says nothing", origin="13917", relation="reflex"),
    ]
    rows = [row if row[13] != "local" else [*row[:13], "", *row[14:]] for row in rows]
    pairs = [("derived", "loan"), ("compound", "loan"), ("compound", "reflex"), ("of root", "√x"), ("reflex", "loan")]
    made_by = {name: f"who made {name}" for name in ("reflex", "loan", "spelling", "derived", "compound", "of root")}
    edges, _, _ = build_edges(rows, pairs, link_sources=made_by)
    sources = {(child, parent, kind, rank): source for child, parent, kind, rank, _, source, _ in edges}
    assert sources == {
        ("reflex", "13917", "reflex", 1): "who made reflex",
        ("reflex", "loan", "reflex", 2): "",  # another origin that the build found by itself
        ("loan", "13917", "borrowed", 1): "who made loan",
        ("spelling", "loan", "variant", 1): "who made spelling",
        ("derived", "loan", "derived", 1): "who made derived",
        ("compound", "loan", "component", 1): "who made compound",
        ("compound", "reflex", "component", 1): "who made compound",
        ("of root", "√x", "derived", 1): "who made of root",
        ("says nothing", "13917", "reflex", 1): "",
    }
    without, _, _ = build_edges(rows, pairs)
    assert not any(edge[5] for edge in without)


@pytest.mark.parametrize("kind", ["reflex", "borrowed", "variant", "derived"])
def test_a_sidecar_says_who_made_a_link_of_the_source_file_unless_the_file_does(tmp_path, kind):
    path = tmp_path / "edges.csv"

    def apply(present, **assignment):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=EDGES_FIELDS, restval="")
            writer.writeheader()
            writer.writerow(dict(Child_ID="f_word", Parent_ID="1", Kind=kind, Rank="1", Source=present))
        forms = [{"ID": "f_word", "Status": ""}, {"ID": "1", "Status": "entry"}, {"ID": "2", "Status": "entry"}]
        row = dict(Form_ID="f_word", Etymon_ID="1", Kind=kind, Rank="1", Status="accepted", Source="", Notes="", Pos="")
        changed = apply_assignments(path, forms, [{**row, **assignment}])
        with path.open(encoding="utf-8", newline="") as stream:
            edges = list(csv.DictReader(stream))
        assert apply_assignments(path, forms, [{**row, **assignment}]) == 0, "a second run changes nothing"
        return changed, {edge["Parent_ID"]: edge["Source"] for edge in edges}

    assert apply("", Source=CLAUDE) == (1, {"1": CLAUDE})
    assert apply(CLAUDE, Source="CDIAL[1]") == (0, {"1": CLAUDE})
    assert apply(CLAUDE, Source="") == (0, {"1": CLAUDE})
    if kind != "derived":  # another origin takes the place of the link, and its source with it
        assert apply(CLAUDE, Etymon_ID="2", Source="CDIAL[2]") == (1, {"2": "CDIAL[2]"})


def test_a_word_that_loses_its_links_loses_their_source():
    row = make_cldf.Row(source_row("a", parent="13917", made_by=CLAUDE), id="1")
    correction = form_corrections.Correction(
        entry_key="k:a", form="a", action="separate", new_form="", new_gloss="", reason="another word")
    assert form_corrections.apply(row, {"k:a": correction})
    assert (row.param, row.link_source) == ("", "")


def test_the_checklist_of_a_source_accepts_the_column():
    numbers = {name: 0 for name in ("blank_form_count", "compiled_rows", "source_grammar_evidence_rows", "compiled_grammar_tagged_rows")}
    empty = {field.name: [] for field in dataclasses.fields(audit_source_ingestions.Unit)}
    unit = audit_source_ingestions.Unit(**{
        **empty, **numbers, "id": "example", "row_count": 1, "entry_key_count": 1, "unique_entry_key_count": 1, "row_widths": {"16": 1}})
    passed, note = audit_source_ingestions.section_evidence(unit)["5. Emit the rich import schema"]
    assert passed, note


def test_every_link_source_names_known_works_and_has_a_link():
    """A key that cldf/sources.bib lacks would show on the site as its bare code."""
    with (ROOT / "cldf/sources.bib").open(encoding="utf-8") as stream:
        known = set(re.findall(r"^@\w+\{([^,\s]+),", stream.read(), re.M))
    wrong = []
    for path in sorted((ROOT / "data/other/forms").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            for number, row in enumerate(csv.reader(stream), 1):
                if len(row) < 16 or not row[15]:
                    continue
                cited = [CITATION.fullmatch(part) for part in row[15].split(";")]
                if not all(match and match[1] in known for match in cited) or not (row[1] or any(row[11:14])):
                    wrong.append(f"{path.name}, row {number}: {row[15]!r}")
    assert not wrong, wrong[:10]
