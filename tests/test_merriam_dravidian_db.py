import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "data/other/forms/raw_data/merriam_dravidian_db.py"
SPEC = importlib.util.spec_from_file_location("merriam_dravidian_db_importer", SCRIPT)
source = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = source
SPEC.loader.exec_module(source)


def installed_rows():
    with source.OUTPUT.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def audit_rows():
    with gzip.open(source.AUDIT, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_exact_counts_and_complete_audit():
    installed = installed_rows()
    audit = audit_rows()
    assert len(audit) == 6697
    assert len(installed) == 6679
    assert {len(row) for row in installed} == {15}
    statuses = {}
    for row in audit:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    assert statuses == {"ingested": 6673, "ambiguous": 17, "unresolved": 1, "unlinked": 6}


def test_levels_ids_sources_and_transcription_are_preserved():
    installed = installed_rows()
    by_key = {row[10]: row for row in installed}
    assert len(by_key) == len(installed)

    pd = by_key["merriam2026dravidiandb:pdr:1"]
    assert pd[:4] == ["PDr", "d1", "a-", "that; that woman or thing; look there!; that place, there; there; so much, all, whole; that time, then, afterwards; that time, then; thus; that man; those things; adj.that; that woman; those persons; that day; thus, in that way; all; then, at that time; there, in that place; there, thence; that man, those men, that woman, those women, that thing, those things; those men; that (remote); those women or things; there!; then; therefore; this"]
    assert pd[7].startswith("merriam2026dravidiandb[record 1, DEDR 1];starostin2006dravidian")

    km = by_key["merriam2026dravidiandb:pdr:18"]
    assert km[:4] == ["PKMDr", "d17", "āq-", "to know"]

    unlinked = by_key["merriam2026dravidiandb:pdr:5904"]
    assert unlinked[:4] == ["PSD2", "", "nā", "obl of 1sg"]

    assert all("�" not in "".join(row) for row in installed)


def test_ambiguous_and_invalid_dedr_targets_are_not_installed():
    installed_keys = {row[10] for row in installed_rows()}
    audit = {row["id_pdr"]: row for row in audit_rows()}
    assert audit["612"]["status"] == "ambiguous"
    assert audit["612"]["parameter_id"] == "d583"
    assert "merriam2026dravidiandb:pdr:612" not in installed_keys
    unresolved = [row for row in audit.values() if row["status"] == "unresolved"]
    assert [(row["id_pdr"], row["parameter_id"]) for row in unresolved] == [("5128", "d4896")]
    assert "merriam2026dravidiandb:pdr:5128" not in installed_keys
    # DEDR 4453, which the website lacks, is back from the 2013 text.
    assert audit["4681"]["status"] == "ingested"


@pytest.mark.parametrize("meaning, expected", [
    ("n. ‘fear’ SD I, Te.", ("fear", "noun", "reconstructed for South Dravidian I, Telugu")),
    ("v.i. ‘to flee’", ("to flee", "verb intr", "")),
    ("‘that’ (distal)", ("that (distal)", "", "")),
    ("n. 'falsehood' (Pre-Telugu)", ("falsehood", "noun", "reconstructed for Pre-Telugu")),
    ("v.t. ‘to search’; ‘to marry’ ND", ("to search; to marry", "verb tr", "‘to marry’ in North Dravidian")),
    ("'cowdung' (lit. bullock's excrement)", ("cowdung (lit. bullock's excrement)", "", "")),
    ("‘palace, temple’ (King’s/God’s abode) PSD",
     ("palace, temple (King’s/God’s abode)", "", "reconstructed for Proto-South Dravidian")),
    ("3f sg SD I", ("3f sg", "", "reconstructed for South Dravidian I")),
])
def test_krishnamurtis_notation_is_read(meaning, expected):
    assert source.read_meaning(meaning) == expected


def test_only_krishnamurtis_records_are_read_that_way():
    rows = {row[10]: row for row in installed_rows()}
    # “R. Br.” is a botanist here, not Brahui.
    assert rows["merriam2026dravidiandb:pdr:1597"][3].endswith("Br.")
    assert not [row[3] for row in rows.values() if row[3].startswith(("'", "‘", "n. ‘", "v.t. "))]


def test_the_installed_table_is_what_the_audit_gives():
    installed, audit = source.transform(source.load_audit(), source.parameter_ids())
    assert installed == installed_rows()
    assert audit == audit_rows()


def test_corrected_numbers_keep_the_upstream_number_in_the_citation():
    by_key = {row[10]: row for row in installed_rows()}
    audit = {row["id_pdr"]: row for row in audit_rows()}
    for record, number in source.CORRECTED_NUMBERS.items():
        row = by_key[f"merriam2026dravidiandb:pdr:{record}"]
        assert row[1] == f"d{number}"
        assert "krishnamurti" in row[7]
        assert audit[record]["number"] != number
        assert f'DEDR {audit[record]["number"]}]' in row[7]
        assert "corrected against DEDR" in audit[record]["reason"]


def test_manifest_and_compiled_rows():
    manifest = json.loads(source.MANIFEST.read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == source.SOURCE_SHA256
    assert manifest["license"] == "CC BY 4.0"
    assert manifest["installed_rows"] == 6679

    compiled_path = ROOT / "cldf/forms.csv"
    if not compiled_path.exists():
        return
    with compiled_path.open(encoding="utf-8", newline="") as handle:
        compiled = list(csv.DictReader(handle))
    # The entries that one of these forms heads cite its record too, but keep their own number (d…).
    source_rows = [
        row for row in compiled
        if "merriam2026dravidiandb[" in row["Source"] and row["ID"].startswith("f_")
    ]
    # The focused source tests may run before the full CLDF rebuild.
    if not source_rows:
        return
    # The three records whose entries came back into DEDR show after the next rebuild.
    assert len(source_rows) in (6676, 6679)
    assert {row["Language_ID"] for row in source_rows} == set(source.CLASSIFICATION_LANGUAGE.values())
    assert all(row["Form"].startswith("*") for row in source_rows)
    record_one = next(row for row in source_rows if "record 1," in row["Source"])
    assert record_one["Form"] == "*a-"
    assert record_one["Original"] == "a-"

    with (ROOT / "cldf/form-source-keys.csv").open(encoding="utf-8", newline="") as handle:
        keys = [
            row for row in csv.DictReader(handle)
            if row["Source_Key"].startswith("merriam2026dravidiandb:pdr:")
        ]
    assert len(keys) == len(source_rows)
    assert len({row["Source_Key"] for row in keys}) == len(source_rows)


def test_seeded_review_sample():
    with source.SAMPLE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    assert len({row["id_pdr"] for row in rows}) == 20
    assert {row["review_result"] for row in rows} == {"pass"}
    assert {row["status"] for row in rows} == {"ingested"}
    assert len({row["language_id"] for row in rows}) >= 4
