import csv
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DBIA = ROOT / "data" / "dbia"


def load_parser():
    spec = importlib.util.spec_from_file_location("dbia_parse", DBIA / "parse.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dbia_extraction_is_conservative_and_audited():
    parser = load_parser()
    entries = parser.extract_entries((DBIA / "dbia.txt").read_text(encoding="utf-8"))
    numbers = [number for number, _letter, _page, _text in entries]

    assert numbers == sorted(set(numbers))
    assert numbers[0] == 1
    assert numbers[-1] == 337
    assert len(entries) == 337

    with (DBIA / "parse_audit.csv").open(encoding="utf-8") as handle:
        audit = list(csv.DictReader(handle))
    missing = {row["Number"] for row in audit if row["Decision"] == "OCR entry boundary not recoverable"}
    assert not missing
    assert {"dbia18", "dbia22", "dbia40", "dbia43", "dbia51", "dbia300"} <= {
        row["DBIA_ID"] for row in audit
    }


def test_dbia_articles_are_blank_loan_sets_and_only_open_ones_are_compared():
    with (ROOT / "data" / "dravidian-loan-sets.csv").open(encoding="utf-8") as handle:
        sets = {row["Set_ID"]: row for row in csv.DictReader(handle)}
    with (ROOT / "data" / "cdial" / "params.csv").open(encoding="utf-8") as handle:
        cdial_ids = {row[0] for row in csv.reader(handle)}
    with (DBIA / "params.csv").open(encoding="utf-8") as handle:
        params = {row[0]: row for row in csv.reader(handle)}
    with (DBIA / "comparisons.csv").open(encoding="utf-8") as handle:
        comparisons = list(csv.DictReader(handle))

    assert len(params) == 337
    assert {(row[1], row[2]) for row in params.values()} == {("", "PDr")}
    # A set with a settled donor is linked to it as a loan, so it needs no comparison.
    assert {row["Entry_ID"]: row["Compared_Entry_ID"] for row in comparisons} == {
        set_id: row["Donor_ID"] for set_id, row in sets.items()
        if set_id in params and row["Decision"] == "open" and row["Donor_ID"]
    } == {
        "dbia73": "4053", "dbia80": "2740", "dbia104": "3893", "dbia134": "5329",
        "dbia184": "5566", "dbia196": "6215", "dbia336": "12115",
    }
    assert {row["Compared_Entry_ID"] for row in comparisons} <= cdial_ids
    assert {row["Relation"] for row in comparisons} == {"loan"}
    assert {row["Direction"] for row in comparisons} == {"entry-from-compared"}
    assert {row["Confidence"] for row in comparisons} <= {"high", "medium", "low"}
    assert all(row["Evidence"].strip() for row in comparisons)
