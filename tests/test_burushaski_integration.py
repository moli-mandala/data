"""Guard source records and grammatical labels through the complete CLDF build."""
import csv
import re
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
# Berger's rows of 1 January 2027: new ones, and those whose text was corrected with them.
ADDED = {
    "berger-entry-2639:variant:336b75a1b3f1", "berger-entry-2639:variant:dd0b87385b34",
    "berger-entry-2639:variant:f91be276ca7f", "berger-entry-3489:variant:854ba224d7c9",
    "berger-entry-3489:variant:fd6ec272991a", "berger:p041:c2:y1697", "berger:p055:c2:y1407",
    "berger:p055:c2:y1441", "berger:p055:c2:y1568", "berger:p068:c2:y0629", "berger:p199:c2:y1467",
    "berger:p199:c2:y1467:yasin:dde819bc6fbc", "berger:pdf076:x1750:y784:variant:c5d9843875fc",
}
REVISED = {
    "berger-entry-10140", "berger-entry-10140-dialect-1", "berger-entry-10140:dialect:2",
    "berger-entry-10178-dialect-1", "berger-entry-10353", "berger-entry-10401", "berger-entry-1301",
    "berger-entry-2189", "berger-entry-2639:variant:e470452ac2f9", "berger-entry-3097", "berger-entry-3368",
    "berger-entry-3458", "berger-entry-3488", "berger-entry-3489", "berger-entry-3966",
    "berger-entry-3966-dialect-1", "berger-entry-3966:yasin:ccc7fe97d486", "berger-entry-3988",
    "berger-entry-4584", "berger-entry-754-attached-1407-1", "berger-entry-9297", "berger:pdf076:x1750:y784",
}
# The fixed expressions of 2 January 2027 (also these second forms), and the older words corrected with them.
SECOND_FORMS = {
    "berger-entry-108:variant:04cd0456ded9", "berger-entry-108:variant:44a6004698b0",
    "berger-entry-558:variant:9fde1c6be2c0", "berger-entry-558:variant:ac44fce9f7bc",
    "berger:p103:c2:y2123:variant:c20ba32c27ca",
}
CORRECTED_WITH_EXPRESSIONS = {
    "berger-entry-10443", "berger-entry-1054-dialect-1:variant:a79874ba6bba",
    "berger-entry-1054-dialect-1:yasin:a79874ba6bba", "berger-entry-1216", "berger-entry-1273",
    "berger-entry-1469:variant:6f14e2dea71f", "berger-entry-1992:variant:35e0110f59ed", "berger-entry-230",
    "berger-entry-2329:variant:cda9e712558c", "berger-entry-2352", "berger-entry-2384:variant:64873d434c36",
    "berger-entry-2700", "berger-entry-2820", "berger-entry-2930", "berger-entry-2930:dialect:1",
    "berger-entry-2934", "berger-entry-2935", "berger-entry-2935:variant:cda752982e8c", "berger-entry-2936",
    "berger-entry-3014", "berger-entry-3069", "berger-entry-334:phrase:aya-buki", "berger-entry-3606",
    "berger-entry-384", "berger-entry-3995", "berger-entry-3998", "berger-entry-415", "berger-entry-4308",
    "berger-entry-4609", "berger-entry-4819", "berger-entry-4891", "berger-entry-4945", "berger-entry-5704",
    "berger-entry-581", "berger-entry-5851", "berger-entry-5922", "berger-entry-5922:yasin:bfe7cfd79f13",
    "berger-entry-5974", "berger-entry-6011", "berger-entry-6479", "berger-entry-6479:variant:80989233220e",
    "berger-entry-6554", "berger-entry-6830", "berger-entry-7033", "berger-entry-7320", "berger-entry-7323",
    "berger-entry-7323:variant:7f22ea13235b", "berger-entry-7323:variant:a81243723c8f", "berger-entry-7337",
    "berger-entry-750", "berger-entry-76", "berger-entry-7718", "berger-entry-82", "berger-entry-8379",
    "berger-entry-8380", "berger-entry-8380:variant:e12658bccd9d", "berger-entry-8559", "berger-entry-8652",
    "berger-entry-904", "berger-entry-9552", "berger-entry-967", "berger-entry-9969", "berger:p022:c2:e007",
    "berger:p039:c1:e001", "berger:p056:c1:y0958", "berger:p067:c1:y0856:variant:e3351f6608e9",
    "berger:p124:c2:y0864", "berger:p190:c1:e008", "berger:p236:c2:e014", "berger:p236:c2:e015",
    "berger:p236:c2:e016", "berger:p236:c2:e017", "berger:p236:c2:e019", "berger:p236:c2:e020",
    "berger:p236:c2:e021", "berger:p252:c2:e007", "berger:p388:c2:e005", "berger:p412:c1:e003",
    "berger:p426:c1:e004:dialect:1", "berger:p426:c1:y0755", "berger:pdf031:x1767:y1310",
    "berger:pdf033:x1772:y719", "berger:pdf035:x1777:y2035", "berger:pdf045:x1747:y2012",
    "berger:pdf058:x1746:y1640", "berger:pdf058:x1754:y460", "berger:pdf068:x156:y498",
    "berger:pdf080:x1781:y706", "berger:pdf080:x1781:y706:yasin:548fe8debb0b", "berger:pdf109:x1782:y638",
    "berger:pdf184:x1775:y1065", "berger:pdf184:x1775:y1065:variant:51223430ef34", "berger:pdf198:x1784:y988",
    "berger:pdf229:x1788:y1920:variant:767c83784d20", "berger:pdf234:x161:y1579",
}


def expressions(dictionary):
    """Entry keys of the fixed expressions, such as `bar ét-` ‘to speak’, that the articles give beside their headword."""
    return {key for key in dictionary if re.search(r":y\d+:phrase", key)} | SECOND_FORMS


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
        if awaits_rebuild("Berger 1998, rows of January 2027", ADDED):
            raw = {key: row for key, row in raw.items() if key not in ADDED | REVISED}
        if awaits_rebuild("Berger 1998, fixed expressions", expressions(dictionary)):
            waiting = expressions(dictionary) | CORRECTED_WITH_EXPRESSIONS
            raw = {key: row for key, row in raw.items() if key not in waiting}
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
    # A word whose corrected text waits for the rebuild is not among them, so its Yasin form is left out too.
    yasin = {key: row for key, row in raw.items() if row[11] in raw and YASIN in row[14].split()}
    for key, row in yasin.items():
        assert ids[key] != ids[row[11]], key
        assert YASIN in forms[ids[key]]["Tags"].split(), key
    berger = any(row[7].startswith("berger") for row in raw.values())
    assert len(yasin) > 1900 if berger else not yasin
