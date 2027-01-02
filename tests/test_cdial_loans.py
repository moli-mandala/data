"""Words that Turner's CDIAL marks as loans with an arrow ("Md. īṭ ← Ind.") are recorded as such."""
import csv
import re
from pathlib import Path

from assign_form_ids import fingerprint, mint_id
from compiled import article
from dialects import load_dialect_aliases, normalize_dialect
from utils import language_code

ROOT = Path(__file__).parents[1]
SIDECAR = ROOT / "data/cdial/etymologies.csv"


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
            # the build leads the words of an addendum that is joined with its article to the article
            assert row["Etymon_ID"].split("-")[0] in (entry, article(entry).split("-")[0]), row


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


def test_loans_of_new_words_name_the_address_that_the_build_will_give():
    """A word that the tables lack gets its address from its row in cdial.csv, so a row that comes or goes above it
    changes the address. A link to the old one stops the build in assign_form_ids.py."""
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8") as handle:
        addresses = {line.split(",", 1)[0] for line in handle}
    with (ROOT / "cldf/languages.csv").open(encoding="utf-8", newline="") as handle:
        languages = {row["ID"] for row in csv.DictReader(handle)}
    aliases = load_dialect_aliases(ROOT / "cldf/dialects.csv")
    with (ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as handle:
        for place, (label, _, word, gloss, native, _, _, source, *_) in enumerate(csv.reader(handle)):
            language, _ = normalize_dialect(language_code(label), "", aliases, languages)
            row = {"Language_ID": language, "Original": word, "Gloss": gloss, "Native": native, "Source": source}
            addresses.add(mint_id(fingerprint(row), f"0-{place}", set()))
    assert [row for row in turner_loans() if row["Form_ID"] not in addresses] == []
