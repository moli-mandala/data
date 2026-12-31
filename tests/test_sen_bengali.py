"""Sen, An Etymological Dictionary of Bengali (1971): source package regression tests."""

import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

import _package_modules

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/sen_bengali_1971"
_PACKAGE, (import_source,) = _package_modules.load(PKG, "import_source")
KEY = "sen1971bengali"
sys.path.insert(0, str(ROOT))
import tags as registered_tags  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


with import_source.FORM_OUTPUT.open(encoding="utf-8", newline="") as _handle:
    FORMS = [dict(zip(import_source.FORM_FIELDS, row)) for row in csv.reader(_handle)]
BY_KEY = {form["Entry_Key"]: form for form in FORMS}
RECORDS = {row["Record"]: row for row in read(PKG / "records.csv")}
AUDIT = {row["Record"]: row for row in read(PKG / "audit.csv")}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
LANGUAGES = {row["ID"] for row in read(ROOT / "cldf/languages.csv")}
with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as _handle:
    CDIAL = {row[0]: row for row in csv.reader(_handle)}


def form(record):
    return BY_KEY[f"{KEY}:{record}"]


# ------------------------------------------------------------------ counts, keys, locators


def test_every_printed_entry_is_accounted_for():
    assert list(AUDIT) == list(RECORDS) and len(AUDIT) == 15198
    assert Counter(row["Status"] for row in AUDIT.values()) == {
        "installed": 14937, "installed_no_gloss": 77, "merged_into_main_entry": 182,
        "dropped_repetition": 2}
    assert len(FORMS) == 17881 == MANIFEST["counts"]["form_count"]
    headwords = {key for row in AUDIT.values() for key in row["Entry_Keys"].split()}
    assert headwords == {key for key in BY_KEY if not re.search(r":donor:|:v\d+$", key)}
    for record, row in AUDIT.items():
        assert bool(row["Entry_Keys"]) == row["Status"].startswith("installed"), record
        if row["Status"] == "merged_into_main_entry":  # its page stands in the main entry's locator
            assert RECORDS[row["Link"]]["Addenda_Page"] == row["Page"], record


def test_keys_locators_and_languages():
    assert len(BY_KEY) == len(FORMS)
    for row in FORMS:
        assert re.fullmatch(KEY + r":(\d+\.\d+(:OB)?(:v\d+)?|donor:[A-Z]\w*:\S+)", row["Entry_Key"])
        assert re.fullmatch(KEY + r"\[p\. \d+(, 9\d\d)?\]", row["Source"]), row
        assert row["Language_ID"] in LANGUAGES
    pages = {int(row["Page"]) for row in RECORDS.values()}
    assert pages <= {*range(1, 969)} and max(pages) == 968  # 941–968: Addenda et Corrigenda
    assert sum(1 for row in RECORDS.values() if int(row["Page"]) > 940) == 551


def test_rows_are_clean():
    for row in FORMS:
        text = "".join(row.values())
        assert unicodedata.normalize("NFC", text) == text
        assert row["Form"] == row["Form"].strip() and row["Form"], row
        assert not re.search(r"[\ue000-\uf8ff\ufffd{}%¦]|  ", text), row
        assert not any(re.search(r"<[^>]*>", value) for value in row.values()), row  # no markup
        assert not re.search(r"[\[\],;.0-9ṁ]", row["Form"]), row  # one form, anusvāra as printed
        assert not re.search(r"^[,.;:]|,\.|\.\.(?!\.)|;;| ,", row["Gloss"]), row
        assert len(row["Gloss"]) < 400, row  # short meanings, no quotations


def test_tags_are_registered():
    known = registered_tags.GRAMMATICAL_TAGS | registered_tags.GENDER_TAGS
    assert {tag for row in FORMS for tag in row["Tags"].split()} <= known


# ------------------------------------------------------------------ representative rows


def test_plain_entry_and_addenda():
    walnut = form("24.18")
    assert (walnut["Language_ID"], walnut["Form"], walnut["Gloss"]) == (
        "MB", "āk(a)rol(a)", "the walnut (tree and nut)")
    assert (walnut["Parameter_ID"], walnut["Etymology"]) == ("48", "Tadbhava: *akṣoṭaka.")
    assert form("24.18:v2")["Form"] == "ākrol(a)"
    # a new etymology of the Addenda stands first, the one it replaces in square brackets
    fall = form("33.1")
    assert fall["Source"] == f"{KEY}[p. 33, 942]"
    assert re.match(r"acchā-pata- .*\[Main entry: Tadbhava: \*āccharda ", fall["Etymology"])


def test_entries_that_the_reading_had_missed():
    # the headword is cut off at the edge of one scan
    assert (form("103.16")["Form"], form("103.16")["Gloss"]) == ("odā", "wet")
    # a statement in prose, without a label
    assert form("116.13")["Etymology"].startswith("OIA root kṛ-, through the passive base *karya-")
    # "v." printed for "Td." before an etymon
    assert form("328.9")["Etymology"] == "Tadbhava: *jinanika."


def test_period_of_the_texts():
    assert form("1.7")["Language_ID"] == "OB"  # Caryā song 41
    assert (form("908.0")["Language_ID"], form("908.0:OB")["Language_ID"]) == ("MB", "OB")
    stages = {row["Siglum"]: row["Stage"] for row in read(PKG / "texts.csv")}
    assert (stages["C"], stages["Ccm"], stages["Bhār"], stages["Sarva"]) == ("OB", "MB", "MB", "OB")


def test_kinds_of_links():
    assert form("21.4")["Parameter_ID"] == "1288"  # inherited: āyāta
    assert form("21.4")["Etymology"].startswith("Preterite of ā(a)-.")  # and no second link
    assert form("564.1")["Derivation_Parent_Keys"] == f"{KEY}:563.15"  # pāsarā- from pāsara-
    assert form("2.9")["Borrowed_From_Key"] == "id:49"  # semi-tatsama: aguru
    assert form("4.14")["Borrowed_From_Key"] == f"{KEY}:donor:Ar:wazuʾ"
    assert form("1.9")["Variant_Of_Key"] == f"{KEY}:1.8"  # “v. aisana”
    assert form("1.9")["Gloss"] == form("1.8")["Gloss"] == "such"  # and its meaning
    # the same Persian spelling for two words
    assert {"bār:court", "bār:fruit"} == {
        key.split(":", 3)[3] for key in BY_KEY if key.startswith(f"{KEY}:donor:Pers:bār:")}


def test_misprints_are_corrected_in_the_table():
    fields = ("Headword", "Forms", "Gloss", "Etymology", "See", "Note")
    for row in read(PKG / "corrections.csv"):
        record = RECORDS[row["Record"]]
        text = " ".join(record[field] for field in fields)
        assert row["Read"].lower().replace(" ", "") in text.lower().replace(" ", ""), row


# ------------------------------------------------------------------ links


def test_link_targets_exist():
    for row in FORMS:
        assert not row["Parameter_ID"] or row["Parameter_ID"] in CDIAL, row
        for target in filter(None, [row["Variant_Of_Key"], row["Derivation_Parent_Keys"]]):
            assert target in BY_KEY and target != row["Entry_Key"], row
        donor = row["Borrowed_From_Key"]
        assert not donor or donor in BY_KEY or donor[3:] in CDIAL, row
        # one origin: inherited, borrowed, another form of an entry, or derived from one
        assert not (donor and (row["Parameter_ID"] or row["Variant_Of_Key"])), row
        assert not row["Derivation_Parent_Keys"] or not any(
            (donor, row["Parameter_ID"], row["Variant_Of_Key"])), row
        if row["Parameter_ID"] and row["Variant_Of_Key"]:  # both lead to the same etymon
            target = row
            while target["Variant_Of_Key"] and target["Parameter_ID"] in ("", row["Parameter_ID"]):
                target = BY_KEY[target["Variant_Of_Key"]]
            assert target["Parameter_ID"] == row["Parameter_ID"], row


@pytest.mark.parametrize("column", ["Variant_Of_Key", "Derivation_Parent_Keys"])
def test_no_entry_leads_back_to_itself(column):
    for row in FORMS:
        seen = {row["Entry_Key"]}
        while target := BY_KEY[row["Entry_Key"]][column]:
            assert target not in seen, target
            seen.add(target)
            row = BY_KEY[target]


def test_cdial_headword_is_the_etymon_that_sen_names():
    """The entries matched by the form of the etymon still point at a headword of that form."""

    def skeleton(word):
        word = unicodedata.normalize("NFD", word.lower().replace("ŋ", "n").replace("ʰ", "h"))
        word = "".join(char for char in word if char.isalpha() and char.isascii())
        return re.sub(r"[mn](?=[kgcjtdpb])", "n", word)

    checked = 0
    for record in RECORDS.values():
        if record["CDIAL_Basis"] == "same form":
            heads = filter(None, map(skeleton, re.split(
                r"[,/;~ ]+", CDIAL[record["CDIAL"]][1])))
            etymology = record["Etymology"]  # "s(v)arūpa": svarūpa or sarūpa
            text = skeleton(etymology) + " " + skeleton(re.sub(r"\(\w+\)(?=\w)", "", etymology))
            assert any(head in text for head in heads), record
            checked += 1
    assert checked > 1500


def test_links_assigned_by_hand():
    for key, number, relation, basis in (
            ("549.16", "8082", "reflex", "another form of the headword"),  # pāniya, Turner pānīya
            ("868.4", "13091", "reflex", "derived from the headword"),  # *sajjāpaya- at sajjayati
            ("682.15", "9238", "reflex", "etymon not printed"),  # beṭā 'son', "Td." and no more
            ("330.1", "5241", "borrowed", "headword")):  # jība-, "Sts." and no more
        record = RECORDS[key]
        assert (record["CDIAL"], record["CDIAL_Relation"]) == (number, relation)
        assert record["CDIAL_Basis"].startswith(basis)
        assert record["CDIAL_Basis"].endswith("assigned by hand")


def test_rejected_candidates_are_listed_and_not_linked():
    listed = [record for record in RECORDS.values() if record["CDIAL_Candidates"]]
    assert len(listed) == MANIFEST["counts"]["unlinked_with_candidates"]
    for record in listed:
        assert not record["CDIAL"]
        assert record["CDIAL_Candidates"] == AUDIT[record["Record"]]["Candidates"]
        assert set(record["CDIAL_Candidates"].split("; ")) <= set(CDIAL)
    # ṭhoṭ(a) 'beak' < *troṭa: Turner's *trōṭa is another word, 'breaking'
    assert RECORDS["366.10"]["CDIAL_Candidates"] == "6077"


# ------------------------------------------------------------------ meanings, spellings, statements


def test_meaning_and_statement():
    assert import_source.statement("Caus. of avatara-. Ts. avatāra, denom.") == (
        "causative of avatara-")
    assert import_source.statement("Td. karaṇa.") == ""
    assert form("11.6")["Gloss"] == "causative of avatara-"
    # sense numbers stay only where the etymology refers to them
    assert form("855.1")["Gloss"] == "journey, travel; a port"
    numbered = [row for row in FORMS if "(ii)" in row["Gloss"]]
    assert numbered and all("(i" in form(row["Entry_Key"].split(":")[1])["Etymology"]
                            for row in numbered)


def test_spellings():
    assert import_source.spellings("ar(a)gajā") == ["ar(a)gajā", "argajā"]
    assert import_source.spellings("āchāṛ(a)") == ["āchāṛ(a)"]  # a final sound: one form
    assert import_source.spellings("ek(a)hārā") == ["ek(a)hārā"]  # “ekhārā” would read as kh
    assert import_source.spellings("kṛttā; karatā") == ["kr̥ttā", "karatā"]
    assert import_source.vocalic("kaṛā") == "kaṛā" and import_source.vocalic("ṛṣi") == "r̥ṣi"


def test_abbreviations_are_written_out():
    assert import_source.expand("Td. *akṣoṭaka.") == "Tadbhava: *akṣoṭaka."
    assert import_source.expand("Sts. fr Skt. ‘Td. x’") == "Semi-tatsama from Sanskrit ‘Td. x’"
    assert import_source.expand("Fut. 3 pers. of kara-") == "Future third person of kara-"
    left = re.compile(r"(?<![\w.])(?:Td|Sts|Ts|Caus|Denom|Fm|Skt|Ava|Onom|Perso-Arab)\b")
    for row in FORMS:
        assert not left.search(re.sub(r"‘[^‘’]*’", "", row["Etymology"])), row


# ------------------------------------------------------------------ transcription


def test_profiles_cover_every_installed_form():
    bengali = Tokenizer(str(ROOT / "conversion/sen-bengali.txt"))
    donors = Tokenizer(str(ROOT / "conversion/sen-bengali-donors.txt"))
    for row in FORMS:
        if row["Language_ID"] in {"Port", "Fr", "Eng"}:
            continue  # keep their own spelling
        profile = donors if row["Language_ID"] in {"Pers", "Ar", "Tr"} else bengali
        assert "\ufffd" not in profile(row["Form"], column="IPA"), row["Form"]


def test_house_transcription():
    def convert(profile, word):
        return Tokenizer(str(ROOT / f"conversion/{profile}.txt"))(
            word, column="IPA", segment_separator="")

    assert convert("sen-bengali", "āchāṛ(a)") == "ācʰāṛa"
    assert convert("sen-bengali", "kr̥ttā") == "kr̩ttā"
    assert convert("sen-bengali-donors", "āchār") == "ācār"
    assert convert("sen-bengali-donors", "auliyāʾ") == "auliyāʔ"


# ------------------------------------------------------------------ audit and reproduction


def test_seeded_sample_has_no_material_errors():
    sample = read(PKG / "sample.csv")
    assert len(sample) == 20
    assert {row["Material_Error"] for row in sample} == {"no"}
    assert [row["Record"] for row in sample] == MANIFEST["seeded_sample"]["records"]
    assert MANIFEST["seeded_sample"]["material_errors"] == 0


def test_readme_counts_match_the_manifest():
    text = (PKG / "README.md").read_text(encoding="utf-8").replace(",", "")
    counts = MANIFEST["counts"]
    for number in (counts["printed_entries"], counts["form_count"], counts["headword_rows"],
                   counts["spelling_rows"], counts["donor_rows"], *counts["links"].values(),
                   counts["rows_by_language"]["MB"], counts["rows_by_language"]["OB"],
                   *counts["audit_statuses"].values(), counts["unlinked_with_candidates"],
                   sum(counts["link_bases"].values()), len(read(PKG / "corrections.csv")),
                   len(read(PKG / "texts.csv"))):
        assert re.search(rf"\b{number}\b", text), number


def test_importer_reproduces_the_installed_rows():
    forms, audit = import_source.build(import_source.Dictionary())
    assert forms == FORMS
    assert [{key: str(value) for key, value in row.items()} for row in audit] == [*AUDIT.values()]
