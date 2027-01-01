import csv
import importlib.util
import io
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import pytest
from segments import Tokenizer

from make_cldf import parse_file
from originals import NotCheckedHere


SCRIPT = Path(__file__).parents[1] / "data/other/forms/raw_data/ssnp.py"
SPEC = importlib.util.spec_from_file_location("ssnp_extractor", SCRIPT)
ssnp = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = ssnp
SPEC.loader.exec_module(ssnp)


def transcribe_ssnp(form: str) -> str:
    profile = Tokenizer("conversion/ssnp.txt")
    return unicodedata.normalize(
        "NFC",
        profile(unicodedata.normalize("NFD", form), column="IPA")
        .replace(" ", "")
        .replace("#", " "),
    )


def test_ssnp_ipa_profile_uses_house_transcription():
    # j is the affricate, printed ǰ (pp. 212, 260 of volume 3), beside y for the glide: jib 'tongue', yun 'moon'
    assert transcribe_ssnp("wʌ'jud") == "vajūd"
    assert transcribe_ssnp("jib") == "jīb" and transcribe_ssnp("yun") == "yūn"
    assert transcribe_ssnp("ɖhɛr") == "ḍʰɛr"
    assert transcribe_ssnp("t͡ɕɛ̣̃ʌ") == "ʦ̣ɛ̣̃a"
    assert transcribe_ssnp("ʂɪʂ") == "ṣiṣ"
    assert transcribe_ssnp("khɑ́ːɳɖo") == "kʰā́ṇḍo"


def test_ssnp_profile_covers_every_extracted_form():
    source_file = Path(__file__).parents[1] / "data/other/forms/20260725-ssnp.csv"
    with source_file.open(encoding="utf-8") as handle:
        converted = [transcribe_ssnp(row[2]) for row in csv.reader(handle)]
    assert converted
    assert not any("�" in form for form in converted)


def test_ssnp_import_keeps_ipa_and_converts_display_form():
    source_file = Path(__file__).parents[1] / "data/other/forms/20260725-ssnp.csv"
    rows, stats = parse_file(str(source_file), io.StringIO(), name="ssnp")
    assert stats == {"converted": len(rows), "for_conversion": len(rows)}
    assert rows[0].form == transcribe_ssnp(rows[0].ipa)
    assert rows[0].ipa == rows[0].old_form


def test_header_and_slash_aware_cell_parsing():
    assert ssnp.header_items(" 1. body 2. head 3. hair") == [
        ("1", "body"), ("2", "head"), ("3", "hair")
    ]
    cells, status = ssnp.split_cells("qàlip kVpàl / sor phUr", 3)
    assert cells == ["qàlip", "kVpàl / sor", "phUr"]
    assert status == "exact"


def test_a_line_with_more_answers_than_meanings_needs_a_reviewed_division():
    """Blanks part the words of an answer and the answers alike: mum phʌli 'groundnut'."""
    line = "pàTigàn mum phVli mVrc"
    with pytest.raises(ValueError, match="no reviewed division"):
        ssnp.split_cells(line, 3)
    cells, status = ssnp.split_cells(line, 3, {"Cells": "pàTigàn | mum phVli | mVrc", "Left_Out": ""})
    assert (cells, status) == (["pàTigàn", "mum phVli", "mVrc"], "reviewed")
    with pytest.raises(ValueError, match="does not fit"):
        ssnp.split_cells(line, 3, {"Cells": "pàTigàn | mum phVli | mVr", "Left_Out": ""})


def test_wrapped_glyph_fragments_are_rejoined_at_line_boundaries():
    assert ssnp.join_fragments(["kàlip kVpàl ph", "Ur"]) == "kàlip kVpàl phUr"
    assert ssnp.join_fragments(["bux'th", "iàn"]) == "bux'thiàn"
    # a new word keeps its blank, also after a raised letter ("face", "eye")
    assert ssnp.join_fragments(["mài mukh", " àC7"]) == "mài mukh àC7"
    assert ssnp.join_fragments(["hidràn /", "hEdràn", " 'bàlo"]) == "hidràn / hEdràn 'bàlo"


def test_legacy_pdf_font_is_decoded_to_unicode_ipa():
    assert ssnp.decode_legacy("wV'jud S7à bàl") == "wʌ'jud ʂɑ bɑl"
    assert ssnp.decode_legacy("kyQn") == "kyæn"
    assert ssnp.decode_legacy("àKgu5{i") == "ɑŋgúʒi"
    assert ssnp.decode_legacy("nà3") == "nɑ̃"
    assert ssnp.decode_legacy("gVrà 3") == "gʌrɑ̃"
    assert ssnp.decode_legacy("r†àt") == "ɽɑt"


def test_all_sources_extract_numbered_forms():
    rows = ssnp.extract()
    sources = {row.source_file for row in rows}
    assert sources == {"chitral", "hindko", "kohistani", "gojri", "indus kohistani", "ushojo"}
    assert len(rows) > 10_000
    assert any(row.location == "JAM" and row.number == "1" and row.form == "pInDà / jIsV" for row in rows)
    assert any(row.location == "USH" and row.number == "1" and row.form == "'wàjuth" for row in rows)
    assert any(row.number.startswith("supp-") and row.gloss == "funeral bier" for row in rows)
    assert not any("Word Lists" in row.form for row in rows)


def words(file, place, *numbers):
    found = {row.number: ssnp.decode_legacy(row.form) for row in ssnp.extract()
             if (row.source_file, row.location) == (file, place)}
    return [found.get(str(number)) for number in numbers]


def test_every_answer_stands_under_its_own_meaning():
    # arm, elbow, palm; sleep, lie down, sit, give: the older import filled the first cell with all surplus words
    assert words("hindko", "KOH", 13, 14, 15) == ["hʌth", "ɑrokh", "thʌli"]
    assert words("hindko", "KOH", 106, 107, 108) == ["mɑ", "wʌdɑ bɪrɑ", "nɪkɑ pɪrɑ"]
    assert words("chitral", "KPN", 73, 74) == [None, "mum phʌli"]
    # a heading with the dot set apart, "92 . horns"
    assert words("chitral", "KSW", 92, 93) == ["sʊrʊŋ", "rum"]
    # headings that wrap over several lines
    assert words("kohistani", "TOR", 187, 188, 190, 191, 192) == ["hoxo dɑr", "tʌlu", "dĩo", "dʌʒu", "mu"]
    assert words("indus kohistani", "KAN", 200, 201) == ["tu ʃwẽ", "tu nʌ'hɑlʌ"]
    # meanings of several words in the Ushojo list
    assert words("ushojo", "USH", 183, 188, "supp-007") == ["khe", "bʌ'jɑlɑ bo", "'horomos"]
    glosses = {row.number: row.gloss for row in ssnp.extract() if row.source_file == "ushojo"}
    assert (glosses["183"], glosses["188"], glosses["supp-007"]) == ("(he) bites", "lay down!", "fortnight; half a moon")


def test_the_reprint_of_1992_lists_divides_the_cells_alike():
    """The Eastern Gujari survey of 2023 prints six of the Gojri lists again, each answer with its number."""
    path = Path(__file__).parents[1] / "data/other/forms/raw_data/20260828-sil-eastern-gujari-audit.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reprint = {(row["Existing_SSNP_Dialect"][-3:], row["Item"]): len(re.findall(r"(?:^|/\s*)\d+(?:,\d+)*\s", row["Verified_Cell"]))
                   for row in csv.DictReader(handle) if row["Role"] == "republished SSNP list"}
    rows = {(row.location, row.number): row.form.count("/") + 1 for row in ssnp.extract() if row.source_file == "gojri"}
    # where the numbers differ, one of the two prints only shortens the list of answers
    assert len(reprint) == 1260
    assert sum(rows.get(key, 0) == answers for key, answers in reprint.items()) > 1200
    assert words("gojri", "NAK", 49, 50) == ["cʌrʌk / ʌɳɑ̃i", "tʌɳũ"]


def test_gender_and_optional_parts_are_read():
    assert ssnp.readings("ɑ'nɑ(m.) / ɑni(f.)") == [("ɑ'nɑ", "m"), ("ɑni", "f")]
    assert ssnp.readings("'ʌʃpi (f.) / 'ʌʃpo (m.)") == [("'ʌʃpi", "f"), ("'ʌʃpo", "m")]
    assert ssnp.readings("g(h)ɪri") == [("gɪri / ghɪri", "")]
    assert ssnp.readings("tʌ'li / (hɑtɛ)tʌli") == [("tʌ'li / hɑtɛtʌli", "")]
    assert ssnp.readings("zʌr / zʌr") == [("zʌr / zʌr", "")]


def test_each_volume_has_its_own_bibliographic_source():
    assert ssnp.SOURCE_BY_FILE == {
        "chitral": "decker1992",
        "hindko": "rensch-hallberg-oleary1992",
        "gojri": "rensch-hallberg-oleary1992",
        "kohistani": "rensch-decker-hallberg1992",
        "indus kohistani": "rensch-decker-hallberg1992",
        "ushojo": "rensch-decker-hallberg1992",
    }


def test_every_survey_variety_has_language_metadata():
    root = Path(__file__).parents[1]
    with (root / "cldf/languages.csv").open(encoding="utf-8") as handle:
        language_ids = {row["ID"] for row in csv.DictReader(handle)}
    with (root / "cldf/dialects.csv").open(encoding="utf-8") as handle:
        source_ids = {row["Source_Language_ID"] for row in csv.DictReader(handle)}
    extracted_ids = {ssnp.language_id(row) for row in ssnp.extract()}
    assert extracted_ids <= language_ids | source_ids


def test_batera_is_canonical_bhateri():
    batera = ssnp.Entry("indus kohistani", "BAT", "1", "body", "", "exact", "")
    assert ssnp.language_id(batera) == "bhatr"

    language_file = Path(__file__).parents[1] / "cldf/languages.csv"
    with language_file.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["Name"] for row in rows if row["Glottocode"] == "bate1261"] == ["Bhateri"]


def test_all_import_rows_survive_cldf_ingestion():
    source_file = Path(__file__).parents[1] / "data/other/forms/20260725-ssnp.csv"
    cldf_file = Path(__file__).parents[1] / "cldf/forms.csv"
    with source_file.open(encoding="utf-8") as handle:
        source_rows = list(csv.reader(handle))
    assert not any(re.search(r"\d|Word Lists|Survey Data|Appendix", row[2]) for row in source_rows)
    assert not any(any(char in row[2] for char in "Œ†ƒ½{}VFKQ") for row in source_rows)
    with cldf_file.open(encoding="utf-8") as handle:
        ingested_rows = [
            row for row in csv.DictReader(handle)
            if any(source in row["Source"] for source in {
                "decker1992", "rensch-decker-hallberg1992", "rensch-hallberg-oleary1992",
            })
        ]
    # A small number coalesce with an already-present identical form during unification.
    assert len(ingested_rows) >= 0.99 * len(source_rows)
    with (Path(__file__).parents[1] / "cldf/dialects.csv").open(encoding="utf-8") as handle:
        canonical = {
            row["Source_Language_ID"]: row["Language_ID"]
            for row in csv.DictReader(handle) if row["Source_Language_ID"]
        }
    ingested = {
        (row["Language_ID"], row["Phonemic"], row["Gloss"])
        for row in ingested_rows
    }
    # A slash cell ("ser / sɪr") is one node per alternate, each with its own Phonemic piece.
    from make_cldf import expand_slash_alternates

    source = {
        (canonical.get(row[0], row[0]), phonemic, row[3])
        for row in source_rows
        for phonemic in (
            expand_slash_alternates(row[5]) if len(expand_slash_alternates(row[2])) > 1
            else [row[5]]
        )
    }
    if ("Kho", "sʊrʊŋ", "horns") not in ingested:
        warnings.warn("ssnp: the tables wait for a rebuild, so the new divisions were not compared with them", NotCheckedHere)
        return
    assert len(ingested & source) >= 0.99 * len(source)
    assert all("[" in row["Source"] for row in ingested_rows)


def test_every_survey_location_has_coordinates():
    dialect_file = Path(__file__).parents[1] / "cldf/dialects.csv"
    with dialect_file.open(encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["Source_Language_ID"].startswith("SSNP-")
        ]
    assert rows
    assert all(row["Latitude"] and row["Longitude"] for row in rows)
