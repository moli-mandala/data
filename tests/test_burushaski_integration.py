"""Guard source records and grammatical labels through the complete CLDF build."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import form_corrections  # noqa: E402
from compiled import awaits_rebuild  # noqa: E402
from gloss_policy import public_gloss  # noqa: E402
from tags import extract_tags  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BERGER = ("20260726-berger-auto.csv", "20220930-berger.csv")
YOSHIOKA = "20260726-yoshioka-eastern-burushaski.csv"
YASIN = "dialect:Bur:Berger-YS:Yasin"
# Words that the tables show as they stood before a correction, until the next rebuild.
CORRECTED = {"berger-entry-9580:yasin:c47ce3eaf756": "-thógo"}


def rows(filename):
    with (ROOT / "data/other/forms" / filename).open(newline="") as stream:
        return {row[10]: row for row in csv.reader(stream)}


@pytest.fixture(scope="module")
def compiled():
    raw = rows(YOSHIOKA)
    # Berger's dictionary was read again in December 2026; only that reading has Yasin forms of their own.
    dictionary = rows(BERGER[0])
    if not awaits_rebuild("Berger 1998", (key for key in dictionary if ":yasin:" in key)):
        raw |= dictionary | rows(BERGER[1])
    # The only departures from the source files are the listed corrections.
    for key, item in form_corrections.load().items():
        if key in raw and item.action == "drop":
            del raw[key]
        elif key in raw:
            raw[key][2] = item.new_form or raw[key][2]
            raw[key][3] = item.new_gloss or raw[key][3]
    with (ROOT / "data/form-identities.csv").open(newline="") as stream:
        identities = {
            r["Source_Key"]: r["Form_ID"] for r in csv.DictReader(stream)
            if r["Status"] == "active" and r["Source_Key"] in raw
        }
    wanted = set(identities.values())
    with (ROOT / "cldf/forms.csv").open(newline="") as stream:
        forms = {r["ID"]: r for r in csv.DictReader(stream) if r["ID"] in wanted}
    # Quotation marks around a whole meaning and the like do not reach the tables.
    for row in raw.values():
        row[3] = public_gloss(row[3], row[7])
    for form in forms.values():
        form["Gloss"] = public_gloss(form["Gloss"], form["Source"])
    return raw, identities, forms


def test_every_source_record_survives_the_complete_build(compiled):
    raw, identities, forms = compiled
    assert raw.keys() == identities.keys(), sorted(raw.keys() - identities.keys())
    assert len(set(identities.values())) == len(raw)
    assert forms.keys() == set(identities.values())


def test_compiled_source_text_and_all_grammatical_labels_are_preserved(compiled):
    raw, identities, forms = compiled
    for key, source in raw.items():
        form = forms[identities[key]]
        assert form["Original"] in (source[2], CORRECTED.get(key)), key
        assert form["Gloss"] == source[3], key
        assert form["Language_ID"] == source[0], key
        assert set(source[14].split()) <= set(form["Tags"].split()), key
        assert form["Source"] == source[7], key
        # tags.py lifts wholly grammatical ";" fields (e.g. a trailing "; adv.") into Tags; the
        # CLDF writer inserts spaces after punctuation and escapes newlines.
        normalize = lambda s: "".join(s.replace("\\n", "\n").split())
        expected = extract_tags(source[6], attestations=False)[1]
        assert normalize(form["Description"]) == normalize(expected), key


def test_each_yasin_form_is_a_word_of_its_own(compiled):
    """Berger cites the Yasin form in the article of the Hunza word; it hangs on that word as a variant."""
    raw, ids, forms = compiled
    yasin = {key: row for key, row in raw.items() if row[11] and YASIN in row[14].split()}
    for key, row in yasin.items():
        assert ids[key] != ids[row[11]], key
        assert YASIN in forms[ids[key]]["Tags"].split(), key
    berger = any(row[7].startswith("berger") for row in raw.values())
    assert len(yasin) > 1900 if berger else not yasin
