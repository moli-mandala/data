"""Words that Turner's CDIAL marks as loans with an arrow ("Md. īṭ ← Ind.") are recorded as such."""
import csv
import re
from pathlib import Path

SIDECAR = Path(__file__).parents[1] / "data/cdial/etymologies.csv"


def turner_loans():
    with SIDECAR.open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["Notes"].startswith("Turner: ")]


def test_turner_loans_borrow_from_the_entry_that_marks_them():
    rows = turner_loans()
    assert len({row["Form_ID"] for row in rows}) == len(rows) > 600
    for row in rows:
        assert (row["Kind"], row["Rank"]) == ("borrowed", "1"), row
        assert re.search(r"←|\blw\.|\bloan\b", row["Notes"]), row
        entry = re.fullmatch(r"CDIAL\[(\d+[a-z]?)\]", row["Source"])[1]
        if re.fullmatch(r"d\d+", row["Etymon_ID"]):  # the Dravidian word has an entry of its own, in DEDR
            assert re.search(r"← (Tam|Drav)\.", row["Notes"]), row
        else:
            assert row["Etymon_ID"].split("-")[0] == entry, row


def test_loans_that_turner_questions_are_uncertain():
    for row in turner_loans():
        if "?" in row["Notes"] or "prob." in row["Notes"]:
            assert row["Status"] == "uncertain", row


def test_reviewed_examples():
    status = {row["Form_ID"]: (row["Etymon_ID"], row["Status"]) for row in turner_loans()}
    assert status["f_wqezet2r4sqna"] == ("1600", "accepted")  # Md. īṭ 'tile' ← Ind.
    assert status["f_cuyyvwoegnkva"] == ("571", "accepted")  # Si. amāva, certainly ← Pa.
    assert status["f_fyg5yin4evne6"] == ("13372", "uncertain")  # M. śālū 'fine red cloth' (← H.?)
    assert status["f_pnndqhe2ttety"] == ("d2535", "accepted")  # Si. sippiya 'oyster shell' ← Tam.
    assert status["f_6q53noep3frcy"] == ("6328", "accepted")  # G. M. din 'day' ← Sk.
    # Or. juāṇa (juān ← Pers.): the arrow is about the word in the bracket
    assert "f_6bt6mb5okdlyy" not in status
