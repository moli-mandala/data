"""Regression tests for the Aaley--Bodt Kusunda 250-concept dataset."""

import csv
import hashlib
import importlib.util
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from segments import Tokenizer

import compiled

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/aaley_bodt_kusunda_2020"
SNAPSHOT = PACKAGE / "snapshot"
IMPORTER = PACKAGE / "import_kusunda.py"
INSTALLED = ROOT / "data/other/forms/20260901-aaley-bodt-kusunda.csv"
ENTRIES = ROOT / "data/other/params/20260901-aaley-bodt-kusunda.csv"
TEXTS = ROOT / "data/other/entry_texts/20260901-aaley-bodt-kusunda.csv"
REDIRECTS = ROOT / "data/other/form_aliases/20261231-kusunda-ground-forms.csv"
AUDIT = PACKAGE / "20260901-aaley-bodt-kusunda-audit.csv"
SOURCE_KEY = "aaley-bodt2020kusunda"

SPEC = importlib.util.spec_from_file_location("aaley_bodt_kusunda", IMPORTER)
assert SPEC and SPEC.loader
source = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(source)


def dicts(path: Path, *, delimiter=","):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def test_pinned_v21_release_and_checksums():
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["upstream_release"] == "lexibank/aaleykusunda v2.1"
    assert manifest["upstream_release_doi"] == "10.5281/zenodo.13149034"
    assert manifest["upstream_commit"] == "09b1e8d0c19e4f9c69352e4abee500212830f396"
    assert manifest["license"] == "CC-BY-4.0"
    source.verify_snapshot()
    for filename, expected in manifest["files"].items():
        assert hashlib.sha256((SNAPSHOT / filename).read_bytes()).hexdigest() == expected


def test_all_prompts_cells_and_released_lexemes_are_accounted_for():
    raw = dicts(SNAPSHOT / "Kusunda_2019_250_lexical_items.tsv", delimiter="\t")
    upstream = dicts(SNAPSHOT / "forms.csv")
    audit = dicts(AUDIT)
    installed = rows(INSTALLED)

    assert len(raw) == 250
    assert [row["ID"] for row in raw] == [str(i) for i in range(1, 251)]
    assert len(upstream) == 662
    assert len(audit) == 750
    assert Counter(row["Status"] for row in audit) == Counter(ingested=662, skipped=88)
    assert Counter(row["Source_Lect"] for row in audit) == Counter(
        ProtoKusunda=250, KusundaGM=250, KusundaK=250
    )
    assert Counter(row["Source_Lect"] for row in audit if row["Status"] == "ingested") == Counter(
        ProtoKusunda=211, KusundaGM=224, KusundaK=227
    )
    # The words of the two speakers stand among the forms; the ground forms are entries, and the
    # addresses that they had among the forms lead there.
    redirects = dicts(REDIRECTS)
    assert (len(installed), len(redirects), len(rows(ENTRIES))) == (451, 211, 203)
    assert {row[10] for row in installed} | {row["Retired_Source_Key"] for row in redirects} == {
        row["ID"] for row in upstream}
    assert {row["Target_ID"] for row in redirects} == {row[0] for row in rows(ENTRIES)}


def test_importer_reproduces_the_installed_files():
    raw = dicts(SNAPSHOT / "Kusunda_2019_250_lexical_items.tsv", delimiter="\t")
    glosses = {row["ID"].split("_", 1)[0]: row["Name"] for row in dicts(SNAPSHOT / "parameters.csv")}
    installed, audit = source.build()
    assert installed == rows(INSTALLED)
    assert audit == dicts(AUDIT)
    assert source.ground_form_entries(raw, glosses) == rows(ENTRIES)
    assert source.entry_texts(raw) == rows(TEXTS)[1:]
    assert source.redirects(dicts(SNAPSHOT / "forms.csv")) == rows(REDIRECTS)[1:]


def test_ground_forms_are_entries_of_proto_kusunda():
    entries = {row[0]: row for row in rows(ENTRIES)}
    assert all(row[1] == "PKus" and row[2].startswith("*") for row in entries.values())
    # One word with two meanings of the list is one entry: *tɐŋ ‘rain’ (156) and ‘water’ (229).
    assert entries["pkus-229"][2:4] == ["*tɐŋ", "water, rain"]
    assert "pkus-156" not in entries
    assert entries["pkus-229"][4].startswith(f"{SOURCE_KEY}[concepts 156 and 229, ")
    # The entry is written like the words under it: Aaley & Bodt’s wu.hi is vuhi, ʣo.ɴok is ʣoɴok.
    assert entries["pkus-97"][2:4] == ["*vuhi", "house"]
    assert entries["pkus-144"][2:4] == ["*ʣoɴok", "nit"]
    assert not [row for row in entries.values() if "." in row[2] or "�" in row[2]]


def test_speakers_words_lead_to_the_ground_form_unless_they_are_nepali():
    entries = {row[0] for row in rows(ENTRIES)}
    by_key = {row[10]: row for row in rows(INSTALLED)}
    assert {row[1] for row in by_key.values()} <= entries | {""}
    assert sum(bool(row[1]) for row in by_key.values()) == 397
    assert by_key["KusundaGM-49_theeye-1"][1] == by_key["KusundaK-49_theeye-1"][1] == "pkus-49"
    # K’s word for ‘rain’ is the ground form that is filed under ‘water’.
    assert by_key["KusundaK-156_therain-1"][1] == "pkus-229"
    assert by_key["KusundaK-27_tocome-1"][1] == ""  # another word, ɐ.ga
    for row in by_key.values():
        assert not (row[1] and "loan:Nepali" in row[14].split()), row


def test_audit_preserves_raw_evidence_and_seeded_review():
    audit = {row["Audit_ID"]: row for row in dicts(AUDIT)}
    above = audit["1:KusundaGM"]
    assert above["Raw_Value"] == "nɔŋ.ʣeː ɐŋ.ʣeː"
    assert above["Upstream_Value"] == "nɔŋ.ʣeː ɐŋ.ʣeː"
    assert above["Upstream_Form"] == "ɐŋ.ʣeː"
    assert above["Upstream_Segments"] == "ɐ ŋ + dz eː"
    assert above["Entry_Key"] == "KusundaGM-1_above-1"
    assert audit["59:ProtoKusunda"]["Status"] == "skipped"
    assert audit["59:ProtoKusunda"]["Raw_Value"] == "∅"
    reviewed = [row for row in audit.values() if row["Review_State"] == "verified-no-material-error"]
    assert len(reviewed) == 20
    assert all(row["Status"] == "ingested" for row in reviewed)


def test_installed_rows_use_one_canonical_language_and_stable_keys():
    installed = rows(INSTALLED)
    assert all(len(row) == 15 for row in installed)
    assert {row[0] for row in installed} == {"Kusunda"}
    assert len({row[10] for row in installed}) == len(installed)
    assert all(row[7].startswith(f"{SOURCE_KEY}[") for row in installed)
    assert all("dialect:" not in row[14] for row in installed)
    assert all(unicodedata.normalize("NFC", value) == value for row in installed for value in row)

    by_key = {row[10]: row for row in installed}
    assert by_key["KusundaGM-1_above-1"][2] == "ɐŋ.ʣeː"
    assert by_key["KusundaGM-1_above-1"][5] == "ɐŋ.ʣeː"
    assert "Full source value: nɔŋ.ʣeː ɐŋ.ʣeː" in by_key["KusundaGM-1_above-1"][6]
    assert "speaker Gyani Maiya Sen Kusunda" in by_key["KusundaGM-1_above-1"][7]
    assert set(by_key["KusundaGM-21_toburnintransitive-1"][14].split()) >= {"verb", "intr"}
    assert set(by_key["KusundaGM-48_eight-1"][14].split()) >= {
        "num", "loanword", "loan:Nepali"
    }
    assert set(by_key["KusundaGM-101_ifirstpersonsingular-1"][14].split()) >= {"pron", "1sg"}


def test_profile_covers_every_released_form_and_difficult_mappings():
    tokenizer = Tokenizer(str(ROOT / "conversion/kusunda-aaley-bodt.txt"))
    upstream = dicts(SNAPSHOT / "forms.csv")

    def convert(value):
        return unicodedata.normalize(
            "NFC", tokenizer(unicodedata.normalize("NFC", value), column="IPA")
            .replace(" ", "")
            .replace("#", " ")
        )

    converted = [(row["Form"], convert(row["Form"])) for row in upstream]
    assert not [(original, display) for original, display in converted if "�" in display]
    assert convert("ɐ̃ː.ʤi") == "ɐ̄̃ji"
    assert convert("mʲɛ̰kʰ") == "mʸɛ̰kʰ"
    assert convert("d̪əj.ʤiː") == "dəyjī"
    assert convert("ɐɴ.ʣe") == "ɐɴʣe"


def test_language_metadata_and_speaker_modeling():
    languages = {row["ID"]: row for row in dicts(ROOT / "cldf/languages.csv")}
    kusunda = languages["Kusunda"]
    assert kusunda["Glottocode"] == "kusu1250"
    assert (kusunda["Latitude"], kusunda["Longitude"]) == ("28.0", "82.26")
    assert kusunda["Clade"] == "Other"
    assert kusunda["Quality"] == "B"
    assert languages["PKus"]["Name"] == "Proto-Kusunda"
    historical = {row["ID"]: row for row in dicts(ROOT / "cldf/historical-languages.csv")}
    assert historical["PKus"]["Basis"] == "reconstructed"
    dialects = dicts(ROOT / "cldf/dialects.csv")
    assert not any(row["Language_ID"] == "Kusunda" for row in dialects)


def test_compiled_words_hang_on_their_entries():
    entries = [row[0] for row in rows(ENTRIES)]
    if compiled.awaits_rebuild("Aaley & Bodt's ground forms", entries):
        return
    heads = compiled.by_entry_key(entries)
    words = compiled.by_entry_key(row[10] for row in rows(INSTALLED))
    assert {row["Language_ID"] for row in heads.values()} == {"PKus"}
    assert {row["Language_ID"] for row in words.values()} == {"Kusunda"}
    assert {row["ID"] for row in dicts(ROOT / "cldf/forms.csv") if SOURCE_KEY in row["Source"]} == {
        row["ID"] for row in [*heads.values(), *words.values()]}
    assert {name: row["Form"] for name, row in heads.items()} == {row[0]: row[2] for row in rows(ENTRIES)}
    assert all(row["Original"] == row["Phonemic"] for row in words.values())
    for row in rows(INSTALLED):
        word = words[row[10]]
        links = {(link["Parent_ID"], link["Kind"]) for link in compiled.links_of(word["ID"])}
        own = {(heads[row[1]]["ID"], "reflex")} if row[1] else set()
        assert links == own | compiled.curated_links(word["ID"]), row[10]
        assert (word["Status"] == "unlinked") == (not links), row[10]
    # The old address of each ground form still leads to its entry.
    retired = {row["Source_Key"]: row["Form_ID"] for row in dicts(ROOT / "data/form-identities.csv")
               if row["Source_Key"].startswith("ProtoKusunda-")}
    addresses = {row["Legacy_ID"]: row["Form_ID"] for row in dicts(ROOT / "cldf/form-id-aliases.csv")}
    for row in dicts(REDIRECTS):
        assert addresses[retired[row["Retired_Source_Key"]]] == heads[row["Target_ID"]]["ID"], row


def test_reference_metadata_is_complete_after_build():
    references_path = ROOT / "cldf/references.csv"
    if not references_path.exists():
        pytest.skip("Run make all to exercise compiled reference assertions")
    references = {row["ID"]: row for row in dicts(references_path)}
    if SOURCE_KEY not in references:
        pytest.skip("Run make all to refresh compiled references")
    ref = references[SOURCE_KEY]
    assert "Aaley" in ref["Source"] and "Bodt" in ref["Source"]
    assert ref["Progress"]
    assert "20260901-aaley-bodt-kusunda.csv" in ref["Provenance"]
    assert ref["OCR"] == "No"
    if not compiled.awaits_rebuild("Aaley & Bodt's ground forms", [row[0] for row in rows(ENTRIES)]):
        assert ref["Etymology_Provenance"] == "source"
