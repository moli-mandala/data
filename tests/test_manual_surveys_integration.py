"""Integration contracts for the three frozen manual survey packages."""
from __future__ import annotations

import csv
import importlib.util
import io
import shutil
from collections import Counter
from pathlib import Path

import pytest
from pybtex.database import parse_file as parse_bib

import make_cldf
import unify_cldf
import burushaski_comparisons
import form_corrections
import cognate_sets
from assign_form_ids import assign_ids
from dialects import load_dialect_aliases, normalize_dialect
from coordinate_policy import assert_reviewed_or_blank, assert_reviewed_point
from compiled import awaits_letters

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/other/forms/raw_data"
SPEC = importlib.util.spec_from_file_location("manual_surveys_integration", RAW / "integrate_manual_surveys_2026.py")
adapter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(adapter)


def dict_rows(path, delimiter=","):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def test_existing_shared_cldf_preserves_every_survey_record_and_variant():
    from verify_manual_surveys import verify

    evidence = verify()
    assert sum(s["installed_rows"] for s in evidence["sources"].values()) == 5809
    assert evidence["variant_edges"] == 46
    respelled = evidence["respelled"]
    assert not respelled or awaits_letters(
        "The Bhumij survey", *respelled.get("bhumij1989-madhupur-i015-a01", ("", ""))), list(respelled.items())[:5]


@pytest.mark.parametrize("name", adapter.SOURCES)
def test_frozen_records_install_with_canonical_languages_and_stable_keys(name):
    spec = adapter.SOURCES[name]
    prepared, audit = adapter.prepare(name)
    adapter.validate_registry(prepared)
    with (RAW.parent / spec["output"]).open(newline="") as stream:
        installed = list(csv.reader(stream))
    assert installed == [[row[k] for k in adapter.FIELDS] for row in prepared]
    assert len(installed) == spec["count"]
    assert {r[0] for r in installed} == {spec["parent"]}
    assert len({r[10] for r in installed}) == spec["count"]
    assert dict_rows(RAW / f"20260914-sil-{name}-integration-audit.csv") == audit
    assert all(not row[1] and not row[8] and not row[9] and not row[12] and not row[13] for row in installed)


# The words that stand as a second or third answer in a cell of a survey: 'eat!, he ate', 'face' as met? muve, a motʃa.
LATER_ANSWERS = {"ho": 312, "bhumij": 164, "dhurwa": 0}
# Answers that a village of the Bhumij survey gives twice for one meaning. The build keeps one word.
REPEATED_ANSWERS = 16


@pytest.mark.parametrize("name", adapter.SOURCES)
def test_real_compiler_preserves_all_records_and_transcription_layers(name):
    spec = adapter.SOURCES[name]
    original, _ = adapter.prepare(name)
    by_key = {r["Entry_Key"]: r for r in original}
    corrections = form_corrections.load()
    errors = io.StringIO()
    parsed, stats = make_cldf.parse_file(str(RAW.parent / spec["output"]), errors, file_num=spec["output"].removesuffix(".csv"))
    assert not errors.getvalue()
    count = spec["count"] + LATER_ANSWERS[name]
    assert stats == {"converted": count, "for_conversion": count}
    assert len(parsed) == len({r.entry_key for r in parsed}) == count
    assert {r.entry_key.split(":variant:")[0] for r in parsed} == set(by_key)
    for row in parsed:
        key, _, number = row.entry_key.partition(":variant:")
        raw, corrected = by_key[key], corrections.get(key)
        cell = corrected and corrected.new_form or raw["Form"]
        assert raw["Phonemic"] == raw["Form"]
        answer = cell if name == "dhurwa" else make_cldf.expand_comma_alternates(cell)[int(number or 1) - 1]
        assert row.lang == spec["parent"]
        assert row.old_form == cell
        assert row.ipa == answer
        assert row.source == raw["Source"]
        assert number or row.variant_of_key == raw["Variant_Of_Key"]
        assert row.is_lone and not row.param
        assert "�" not in row.form and row.form.strip()
        if name == "ho":
            # the Ho lists are typed in IPA; the display form is the house transcription
            assert row.form == make_cldf.convertors["sil-ho"](answer, column="IPA").replace(" ", "").replace("#", " ")


def test_strokes_of_the_ho_list_are_read_as_the_survey_prints_them():
    """The hand reading typed a stroke for the printed l, for some i and for the line between two answers."""
    errors = io.StringIO()
    parsed, _ = make_cldf.parse_file(str(RAW.parent / adapter.SOURCES["ho"]["output"]), errors, file_num="ho")
    assert not errors.getvalue() and not any("|" in row.old_form or "-" in row.form for row in parsed)
    words = {}
    for row in parsed:
        words.setdefault(row.entry_key.split(":variant:")[0], []).append((row.form, row.gloss))
    assert words["ho2024-hth-i182"] == [("jomlida", "eat"), ("jomame", "eat")]
    assert words["ho2024-hsu-i183"] == [("uvelie", "bite"), ("uveime", "bite")]
    assert words["ho2024-hth-i184"] == [("reŋgelida", "be hungry")]
    assert words["ho2024-hop-i188"] == [("batibalina", "lie down"), ("batibalenam", "lie down")]
    # two verbs, which the survey numbers as different words
    assert words["ho2024-hop-i194"] == [("apirlina", "fly (bird)"), ("odoʔlina", "fly (bird)")]
    assert words["ho2024-hth-i019"] == [("ũr", "skin")]


def test_language_mapping_qualifiers_and_unknown_coordinates():
    dialects = {r["Tag"]: r for r in dict_rows(ROOT / "cldf/dialects.csv")}
    aliases = load_dialect_aliases(ROOT / "cldf/dialects.csv")
    for name, spec in adapter.SOURCES.items():
        rows, _ = adapter.prepare(name)
        for row in rows:
            parent, _ = normalize_dialect(row["Language_ID"], row["Tags"], aliases)
            assert parent == spec["parent"]
            d = dialects[row["Tags"].split()[0]]
            assert d["Language_ID"] == spec["parent"]
            assert not d["Glottocode"]
            assert d["Location"]
            assert_reviewed_or_blank(d)
    rows, audit = adapter.prepare("bhumij")
    udala = [r for r in rows if "1989-udala" in r["Entry_Key"]]
    assert udala and all("uncertain" in r["Tags"].split() for r in udala)
    assert sum(r["Notes"] == "small (source qualifier)" for r in rows) == 2
    marked = next(r for r in rows if r["Entry_Key"] == "bhumij1989-ladhiramsai-i195-a01")
    assert marked["Notes"] == "Source qualifier: (?)"
    assert "uncertain" in marked["Tags"].split()
    assert "source-qualification:" in next(r for r in audit if r["Entry_Key"] == marked["Entry_Key"])["Uncertainty"]
    ho, audit = adapter.prepare("ho")
    corrected = [r for r in ho if r["Entry_Key"].endswith("-i093")]
    assert len(corrected) == 14 and {r["Gloss"] for r in corrected} == {"tail"}
    assert sum(bool(r["Correction"]) for r in audit) == 14


def test_seeded_frozen_ledger_to_installed_audit_has_no_material_errors():
    audit = adapter.sample_audit(20260915)
    assert all(s["sample_size"] == 20 and s["material_errors"] == 0 for s in audit["sources"].values())


def test_references_are_complete_and_authors_match_source_covers():
    bib = parse_bib(ROOT / "cldf/sources.bib")
    formatted = {r["ID"]: r for r in dict_rows(ROOT / "cldf/references.csv")}
    for spec in adapter.SOURCES.values():
        ref = bib.entries[spec["source"]]
        assert ref.fields["ocr"] == "No"
        assert ref.fields["etymology_provenance"] == "none"
        assert "Appendix" in ref.fields["included"]
        assert spec["output"] in ref.fields["provenance"]
        assert "SHA-256" in ref.fields["provenance"]
        rendered = formatted[spec["source"]]
        assert rendered["OCR"] == "No" and rendered["Etymology_Provenance"] == "none"
        assert rendered["Source"] and rendered["Editor"]
        assert "Appendix" in rendered["Progress"]
        assert spec["output"] in rendered["Provenance"]
    authors = bib.entries["josephmichael2021dhurwa"].persons["author"]
    assert [str(p) for p in authors] == ["Joseph, D. Selwyn", "Joseph, Selvi"]


def test_display_profiles_preserve_difficult_source_notation():
    def convert(profile, text):
        return make_cldf.convertors[profile](text, column="IPA").replace(" ", "").replace("#", " ")
    assert convert("sil-ho", "boʔo, bo?o ṯaḏ ɖ ẽ") == "boʔo, boʔo tad ḍ ẽ"
    # the survey underlines its dental stops; a plain t is retroflex, but not at the end of a syllable
    assert convert("sil-ho", "haṯu hato mute met? re?t tʃa?lʌm") == "hatu haṭo muṭe metʔ reʔt caʔlam"
    assert convert("sil-bhumij", "ɖɳʈ tʃ dʒ ʌː") == "ḍṇṭ c j ā"
    # three of the four villages write j where the fourth has dʒ: buj:om, jaʈi, jeta beside budʒ:am, dʒaʈi, dʒeʈa
    assert convert("sil-dhurwa-2021", "ʈɛl dʒ j bom:a") == "ṭɛl j j bommā"


def test_new_sources_do_not_shift_old_input_positions():
    existing = sorted([
        "data/cdial/cdial.csv", "data/munda/forms.csv", "data/dedr/dedr_new.csv", "data/dedr/pdr.csv",
        *[str(p.relative_to(ROOT)) for p in (ROOT / "data/other/forms").glob("*.csv")
          if str(p.relative_to(ROOT)) != make_cldf.MERRIAM_DRAVIDIAN_DB_FILE
          and str(p.relative_to(ROOT)) not in make_cldf.APPENDED_SURVEY_FILES],
    ]) + [make_cldf.MERRIAM_DRAVIDIAN_DB_FILE, "data/dbia/forms.csv", *make_cldf.WESTERN_SURVEY_FILES]
    assert not set(existing) & set(make_cldf.MANUAL_SURVEY_FILES)
    historical = make_cldf.WESTERN_SURVEY_FILES + make_cldf.MANUAL_SURVEY_FILES + (make_cldf.SHETH_FILE, make_cldf.SHETH_SANSKRIT_FILE)
    assert make_cldf.APPENDED_SURVEY_FILES[:len(historical)] == historical
    assert len(make_cldf.APPENDED_SURVEY_FILES) == len(set(make_cldf.APPENDED_SURVEY_FILES))
    from source_files import ordered_source_files, legacy_prefix
    ordered = ordered_source_files(ROOT)
    assert ordered[:len(existing)] == existing
    for file_num, filename in enumerate(ordered):
        if filename in make_cldf.APPENDED_SURVEY_FILES:
            assert legacy_prefix(filename, file_num) == Path(filename).stem


def test_source_only_compilation_retains_homonyms_variants_and_durable_identity(tmp_path, monkeypatch):
    """Exercise real compilation/deduplication on these sources with empty other inputs.

    This is a bounded fixture, not a substitute for the full repository build.
    """
    empty_files = [
        "data/cdial/cdial.csv", "data/munda/forms.csv", "data/dedr/dedr_new.csv", "data/dedr/pdr.csv",
        make_cldf.MERRIAM_DRAVIDIAN_DB_FILE, "data/dbia/forms.csv",
        "data/cdial/params.csv", "data/munda/params.csv", "data/dedr/params.csv", "data/dbia/params.csv",
        "data/etymologies.csv", *make_cldf.WESTERN_SURVEY_FILES, make_cldf.SHETH_FILE,
    ]
    for filename in empty_files:
        target = tmp_path / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (tmp_path / "cldf").mkdir()
    for filename in ["cldf/languages.csv", "cldf/dialects.csv", *make_cldf.MANUAL_SURVEY_FILES]:
        target = tmp_path / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / filename, target)
    (tmp_path / "data/nuristani_cognates.csv").write_text("Ancestor_ID\n")
    for filename in ["data/cross-family-comparisons.csv", "data/manual-cross-family-comparisons.csv", "data/dbia/comparisons.csv"]:
        (tmp_path / filename).write_text(",".join(make_cldf.CROSS_FAMILY_COLUMNS) + "\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cognate_sets, "FOLDER", tmp_path / "data/cognate-sets")
    for name in ["lang_set", "param_set", "included_params"]:
        monkeypatch.setattr(make_cldf, name, set())
    make_cldf.main()
    rows = dict_rows(tmp_path / "cldf/forms.csv")
    total = 5809 + sum(LATER_ANSWERS.values()) - REPEATED_ANSWERS
    assert len(rows) == total
    assert not (tmp_path / "errors.txt").read_text()
    assert Counter(r["Language_ID"] for r in rows) == Counter(
        ho=2900 + LATER_ANSWERS["ho"], mu=2100 + LATER_ANSWERS["bhumij"] - REPEATED_ANSWERS, Parji=809)
    assert len({r["Entry_Key"] for r in rows}) == total
    by_key = {r["Entry_Key"]: r for r in rows}
    variants = [r for r in rows if r["Variant_Of_Key"]]
    # 14 of the repeated answers were variants
    assert sum(":variant:" not in r["Entry_Key"] for r in variants) == 46 - 14
    assert all(by_key[r["Variant_Of_Key"]]["Language_ID"] == r["Language_ID"] for r in variants)
    (tmp_path / "data/strand_oia_redirects.csv").write_text("Strand_ID,CDIAL_ID\n")
    monkeypatch.setattr(unify_cldf, "load_burushaski_catalog", lambda: [])
    monkeypatch.setattr(unify_cldf, "append_burushaski_comparisons", lambda rows: burushaski_comparisons.append_comparisons(rows, tmp_path / "cldf/comparisons.csv"))
    monkeypatch.setattr(unify_cldf, "write_burushaski_comparison_audit", lambda rows: burushaski_comparisons.write_audit(rows, tmp_path / "data/burushaski-audit.csv"))
    unify_cldf.main()
    unified = dict_rows(tmp_path / "cldf/forms.csv")
    edges = dict_rows(tmp_path / "cldf/edges.csv")
    assert len(unified) == total and len(edges) == len(variants)
    assert Counter(r["Status"] for r in unified) == Counter(unlinked=total - len(variants), **{"": len(variants)})
    assert all(e["Kind"] == "variant" and e["Rank"] == "1" for e in edges)
    expected_edges = {(r["ID"], by_key[r["Variant_Of_Key"]]["ID"]) for r in variants}
    assert {(e["Child_ID"], e["Parent_ID"]) for e in edges} == expected_edges
    keys = {r["ID"]: r["Entry_Key"] for r in rows}
    ids, registry = assign_ids(unified, [], keys)
    corrected = [dict(r, Form=r["Form"] + "x", Original=r["Original"] + "x", Gloss=r["Gloss"] + " corrected") for r in reversed(unified)]
    reordered_ids, _ = assign_ids(corrected, registry, keys)
    assert ids == reordered_ids
