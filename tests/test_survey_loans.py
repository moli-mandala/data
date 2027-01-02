"""Survey words that keep a sound which inherited words have lost are loans from Sanskrit."""
import csv
from pathlib import Path

SIDECARS = Path(__file__).parents[1] / "data/other/forms/etymologies"
MARK = "Loan from Sanskrit, not inherited: the word keeps "
INHERITED = "Inherited, not a loan: "
UNSETTLED = "Marked as a loan from Sanskrit for now, not settled: "


def survey_loans(mark=MARK):
    rows = []
    for path in sorted(SIDECARS.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            rows += [row for row in csv.DictReader(handle) if mark in row["Notes"]]
    return rows


def test_survey_loans_are_borrowed_from_one_entry():
    rows = survey_loans()
    # Two of 916 words stood twice in their list, and Vaagri Boli puja has its origin in the file of its source.
    assert len({row["Form_ID"] for row in rows}) == len(rows) >= 913
    for row in rows:
        assert (row["Kind"], row["Rank"], row["Status"]) == ("borrowed", "1", "accepted"), row


def test_reviewed_examples():
    etymon = {row["Form_ID"]: row["Etymon_ID"] for row in survey_loans()}
    assert etymon["f_3l63l26erjvwi"] == "6943"  # Bundeli nadī 'river', not the inherited naī
    assert etymon["f_66hvf5l5gxctq"] == "6943"  # Mewari nadī


def test_unsettled_survey_loans_stay_findable():
    rows = survey_loans(UNSETTLED)
    assert len({row["Form_ID"] for row in rows}) == len(rows) == 50  # the 51st, Vaagri Boli patar, stands in its source file
    for row in rows:
        assert (row["Kind"], row["Rank"], row["Status"]) == ("borrowed", "1", "uncertain"), row
    assert not {row["Form_ID"] for row in rows} & {row["Form_ID"] for row in survey_loans()}


def test_words_that_the_sound_laws_derive_are_inherited():
    rows = survey_loans(INHERITED)
    assert len(rows) == 5  # āgin and āgun 'fire', through Pali aggini
    for row in rows:
        assert (row["Etymon_ID"], row["Kind"], row["Rank"], row["Status"]) == ("55", "reflex", "1", "accepted"), row
