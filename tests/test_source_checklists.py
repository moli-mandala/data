import csv
import gzip
import io
import warnings
from dataclasses import replace
from pathlib import Path

import pytest
import originals
from pybtex.database import parse_file

import audit_source_ingestions as source_audits
import compiled


ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def all_units():
    return source_audits.build_units()


@pytest.fixture(scope="module")
def generated(all_units):
    """The units that the tables contain and the checklist files that belong to them."""
    units, _ = source_audits.split_at_last_rebuild(all_units)
    return units, source_audits.render_outputs(units)


def test_cleanup_preserves_authored_reviews(monkeypatch, tmp_path):
    monkeypatch.setattr(source_audits, 'OUTPUT_DIR', tmp_path)
    review = tmp_path / 'handwritten-review.md'
    review.write_text('# Source review\n\nIrreplaceable manual audit.\n')
    stale = tmp_path / 'old-generated.md'
    stale.write_text('# Source ingestion checklist — old\n')
    current = tmp_path / 'new-generated.md'
    source_audits.write_outputs({current: b'new checklist\n'})
    assert review.read_text() == '# Source review\n\nIrreplaceable manual audit.\n'
    assert not stale.exists()
    assert current.read_bytes() == b'new checklist\n'


def test_every_installed_ingestion_unit_has_a_fresh_checklist_copy(all_units, generated):
    units, outputs = generated
    assert units
    assert source_audits.check_outputs(outputs) == []
    assert len({unit.id for unit in all_units}) == len(all_units)
    assert all((ROOT / "source_checklists" / f"{unit.id}.md").exists() for unit in units)


def test_retrospective_audit_accounts_for_every_installed_input_row(all_units):
    audit = gzip.decompress(source_audits.render_installed_record_audit(all_units)).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(audit, newline="")))

    assert len(rows) == sum(unit.row_count for unit in all_units)
    assert all(row["Status"] == "installed" for row in rows)
    assert all(row["Row_SHA256"] for row in rows)


def test_source_checklist_machine_gates_are_clean_before_full_validation(generated):
    units, _ = generated
    for unit in units:
        assert unit.blank_form_count == 0, unit.id
        assert unit.replacement_character_count == 0, unit.id
        assert unit.unresolved_references == [], unit.id
        assert unit.unregistered_languages == [], unit.id
        assert unit.unregistered_dialect_tags == [], unit.id
        assert unit.profiles, unit.id
        assert unit.audits, unit.id
        assert unit.tests, unit.id
        assert unit.compiled_rows > 0, unit.id


def check_waiting_source(unit):
    """The gates for a source that the tables do not contain yet, read from its own files."""
    codes = source_audits.load_registry_ids("languages.csv") | source_audits.load_dialect_registry()[0]
    assert unit.blank_form_count == 0, unit.id
    assert unit.replacement_character_count == 0, unit.id
    assert [code for code in unit.languages if code not in codes] == [], unit.id
    assert unit.source_keys, unit.id
    # The rebuild makes references.csv from the bibliography.
    bibliography = set(parse_file(str(ROOT / "cldf/sources.bib")).entries)
    assert [key for key in unit.source_keys if key not in bibliography] == [], unit.id
    assert unit.profiles, unit.id
    assert unit.audits, unit.id
    assert unit.tests, unit.id
    # The rebuild also writes the checklist. A copy that is here already has to be the right one.
    checklist = source_audits.OUTPUT_DIR / f"{unit.id}.md"
    assert not checklist.exists() or checklist.read_bytes() == source_audits.render_outputs([unit])[checklist]


def test_sources_added_since_the_last_rebuild_pass_every_gate_that_needs_no_tables(all_units):
    _, waiting = source_audits.split_at_last_rebuild(all_units)
    for unit in waiting:
        check_waiting_source(unit)
        warnings.warn(
            f"{unit.id} is not in the tables yet: its grammar tags, its line in references.csv and "
            "its checklist are checked once they are rebuilt",
            originals.NotCheckedHere,
        )


def test_only_a_source_that_the_manifest_does_not_list_can_wait(all_units):
    listed = next(unit for unit in all_units if unit.id == "20261231-turner-nepali")
    lost = replace(listed, compiled_rows=0, compiled_grammar_tagged_rows=0)
    assert source_audits.split_at_last_rebuild([lost]) == ([lost], [])

    new = replace(listed, id="a-new-source")
    assert source_audits.split_at_last_rebuild([new]) == ([], [new])
    check_waiting_source(new)
    with pytest.raises(AssertionError, match="nobody1924"):
        check_waiting_source(replace(new, source_keys=["nobody1924"]))


def test_grammar_gate_is_evidence_based_and_only_verified_tagless_units_are_empty(generated):
    units, _ = generated
    assert all(
        unit.source_grammar_evidence_rows == 0
        or unit.compiled_grammar_tagged_rows > 0
        for unit in units
    )
    tagless_units = {
        unit.id: unit for unit in units if unit.compiled_grammar_tagged_rows == 0
    }
    assert tagless_units
    assert all(unit.source_grammar_evidence_rows == 0 for unit in tagless_units.values())

    # A link that is not settled tags its word `uncertain`, which says nothing about grammar.
    bare_units = {
        unit.id for unit in units
        if unit.source_grammar_evidence_rows == 0
        and unit.compiled_grammar_tagged_rows <= len(compiled.unsettled_links(unit.id))
    }
    # Preserve the original regression cases without requiring this list to be updated every
    # time another bare concept-by-site survey matrix is installed.
    assert {
        "20220913-dhivehi",
        "20220913-kvari",
        "20230403-arora",
        "20260825-gondi-beine",
    } <= bare_units
