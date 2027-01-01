import csv
import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[1]
RAW_DATA = ROOT / "data/other/forms/raw_data"
FORMS = ROOT / "data/other/forms/20260818-hockings-badaga.csv"
AUDIT = RAW_DATA / "20260818-hockings-badaga-audit.csv"
SCRIPT = RAW_DATA / "hockings_badaga.py"
sys.path.insert(0, str(RAW_DATA))
SPEC = importlib.util.spec_from_file_location("hockings_badaga_extractor", SCRIPT)
badaga = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = badaga
SPEC.loader.exec_module(badaga)

VALID = {number: number for number in ("215", "448", "480", "2559", "2826", "3868", "4694", "4797", "196a")}


def article(top, *lines, column=1):
    """An article of page 1 (PDF page 21) as the OCR gives it, line by line."""
    result = badaga.Entry(21, 1, column, top, [
        badaga.OCRLine(1, 1, number, text, 225, top + 40 * number, 1200, top + 40 * number + 40, 95.0)
        for number, text in enumerate(lines)
    ])
    result.head, result.label = badaga.head_and_label(result.lines)
    return result


def words(*entries, valid=VALID):
    rows, audit = badaga.build_rows(entries, valid)
    return rows, audit


@pytest.fixture(scope="module")
def forms():
    with FORMS.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@pytest.fixture(scope="module")
def audit():
    with AUDIT.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(place):
    return "hockings-pilotraichoor1992:" + place


def test_scan_leaf_mapping_excludes_two_inserted_blanks():
    assert badaga.printed_page_for(21) == 1
    assert badaga.printed_page_for(442) == 422
    assert badaga.printed_page_for(445) == 423
    assert badaga.printed_page_for(643) == 621
    assert badaga.parse_page_spec(None)[-1] == 643
    assert 443 not in badaga.parse_page_spec(None)
    assert 444 not in badaga.parse_page_spec(None)


def test_head_parser_prefers_the_first_grammatical_label():
    line = badaga.OCRLine(
        1, 1, 1,
        "betta n. 1. country, surrounding countryside; 2. mountain, sfx in names",
        225, 300, 1200, 340, 95.0,
    )
    assert badaga.head_and_label([line]) == ("betta", "n.")

    line.text = "-a infinitive sfx (vb. stem 0 +a)"
    assert badaga.head_and_label([line]) == ("-a", "sfx.")


@pytest.mark.parametrize("printed, read", [
    ("taṭtu", "taṭṭu"),       # an underdot turns the second letter of a pair into something else
    ("naďdu", "naḍu"),
    ("haṇnu", "haṇu"),
    ("haṇnṇu", "haṇṇu"),
    ("paḷlḷa", "paḷḷa"),
    ("kaṇdi", "kaṇḍi"),
    ("Kadehatti", "Kadehaṭṭi"),
    ("Are Bettu", "Are Beṭṭu"),
    ("Uli Halla", "Uli Haḷḷa"),
    ("(coffee)", "coffee"),
    ("atti mora", "atti mora"),  # a plain pair is not guessed to be retroflex
])
def test_the_dotted_letters_of_a_head_are_restored(printed, read):
    assert badaga.read_head(printed) == read


def test_dedr_parser_links_only_existing_targets():
    valid = {"7": "7", "2826": "2826", "196a": "196a"}
    links, second, invalid, uncertain = badaga.dedr_links("? DEDR 7, 2826, 196a; DEDR App. 6", valid)
    assert links == ["7", "2826", "196a"]
    assert second == []
    assert invalid == ["App. 6"]
    assert uncertain


def test_a_number_after_or_or_a_slash_is_a_second_choice():
    valid = {number: number for number in ("901", "752", "916", "212", "4027")}
    assert badaga.dedr_links("DEDR 901, 752 or 916, 752", valid)[:2] == (["901", "752", "916"], ["916"])
    assert badaga.dedr_links("DEDR 212/4027", valid)[:2] == (["212", "4027"], ["4027"])


def test_cf_above_copies_the_named_preceding_definition():
    entries = [
        article(100, "akki n. bird, avifauna"),
        article(200, "akki ganje n. barley"),
        article(300, "akkilu/hakkilu/hakki/akki cf. above, akki/akkilu/hakki/hakkilu"),
        article(400, "me:l ole n. above the hearth"),
    ]
    rows, audit = words(*entries)
    by_key = {row[10]: row for row in rows}

    assert audit[2]["Gloss"] == "bird, avifauna"
    assert audit[3]["Gloss"] == "above the hearth"
    assert by_key[entries[3].key][3] == "above the hearth"
    # The reference is no word of its own: it only adds alternate forms to the first article.
    assert [(row[2], row[11]) for row in rows if row[3] == "bird, avifauna"] == [
        ("akki", ""), ("akkilu", entries[0].key), ("hakkilu", entries[0].key), ("hakki", entries[0].key),
    ]


def test_a_word_printed_under_each_of_its_forms_is_stored_once():
    first = article(100, "akki/hakki n. rice, husked rice DEDR 215")
    second = article(900, "hakki/akki n. rice, husked rice DEDR 215")
    rows, audit = words(first, second)
    assert [(row[1], row[2], row[11]) for row in rows] == [
        ("d215", "akki", ""), ("", "hakki", first.key),
    ]
    assert [row["Reason"] for row in audit] == ["", f"repeats {first.key}:variant:1"]


def test_homonyms_stay_apart():
    rows, _ = words(
        article(100, "adda n. objection, obstruction"),
        article(200, "adda n. old coin worth two annas"),
        article(300, "are/ari n. rock, stone, slab"),
        article(400, "ari/are vt. to cut, rend, tear"),
    )
    assert len([row for row in rows if not row[11]]) == 4


def test_the_bracket_of_an_article_is_divided_into_origin_notes_and_meaning():
    rows, _ = words(article(
        100, "kottimullu n. meadow rue (Thalictrum", "javanicum; cf. mullu, Hooker 1872-97:",
        "I, 13; < kotti+muḷḷu, ‘crest+thorn’) DEDR 448, 2826",
    ))
    row, = rows
    assert row[3] == "meadow rue (Thalictrum javanicum)"
    assert row[6] == "cf. mullu; Hooker 1872-97: I, 13"
    assert row[9] == "< kotti+muḷḷu, ‘crest+thorn’; Hockings and Pilot-Raichoor cite DEDR 448, 2826"


def test_a_compound_points_to_its_parts_and_a_name_to_nothing():
    rows, _ = words(
        article(100, "maduve ma:du idiom. to get married (< maduve+ma:du, ‘marriage+make’)", "DEDR 4694, 4797"),
        article(300, "Ettaratti np. name of a hamlet (< ettara+hatti, ‘high+hamlet’)", "DEDR 448, 3868"),
        article(500, "illa vi. no, not, it is not DEDR 480/2559"),
    )
    assert [(row[1], row[13]) for row in rows] == [
        ("", "id:d4694|id:d4797"), ("", ""), ("d480", "id:d2559"),
    ]
    assert "Hockings and Pilot-Raichoor cite DEDR 448, 3868" in rows[1][9]


@pytest.mark.parametrize("scanned, printed", [
    ("< a:nethafti+beffu, ‘elephanttmountain’", "< a:ne+haṭṭi+beṭṭu, ‘elephant+mountain’"),
    ("< mudutka:du+tmandu, ‘old+woodlandtToda hamlet", "< mudu+ka:du+mandu, ‘old+woodland+Toda hamlet’"),
    ("< ede+hatti, ‘middlethamler", "< ede+haṭṭi, ‘middle+hamlet’"),
    ("cf. Skt. ātman, ‘breath, soul", "cf. Skt. ātman, ‘breath, soul’"),
])
def test_the_plus_signs_of_an_analysis_that_the_ocr_read_as_t(scanned, printed):
    vocabulary = badaga.Counter(dict.fromkeys(
        ("elephant", "mountain", "old", "woodland", "toda", "hamlet", "middle", "breath", "soul"), 2,
    ))
    assert badaga.mend_analysis(scanned, vocabulary) == printed


def test_an_article_run_into_the_one_before_it_becomes_an_article_of_its_own(tmp_path):
    source = article(100, "kannu eme n. eyebrows DEDR 448", "kannu bottu n. spot on the", "forehead", "stray line")
    table = tmp_path / "missed.csv"
    table.write_text(
        "Entry_Key,Part,Lines,Head,Label,Column,Text\n"
        f"{source.key},2,2-3,kaṇṇu bottu,n.,,\n"
        f"{source.key},-,4,,,,\n",
        encoding="utf-8",
    )
    first, second = badaga.place_missed_heads([source], table)
    assert (first.key, first.raw_entry) == (source.key, "kannu eme n. eyebrows DEDR 448")
    assert (second.key, second.head, second.label) == (f"{source.key}:part:2", "kaṇṇu bottu", "n.")
    rows, _ = words(first, second)
    assert [(row[2], row[3]) for row in rows] == [("kannu eme", "eyebrows"), ("kaṇṇu bottu", "spot on the forehead")]


def test_checked_in_dictionary_is_fully_accounted_and_review_marked(forms, audit):
    assert len(audit) == 10099
    assert len(forms) == 10246
    assert all(len(row) == badaga.RICH_COLUMNS for row in forms)
    assert {row[0] for row in forms} == {"Badaga"}
    assert all(row[7].startswith("hockings-pilotraichoor1992[p. ") for row in forms)
    assert len({row["Entry_Key"] for row in audit}) == len(audit)
    assert len({row[10] for row in forms}) == len(forms)
    # Six notes on a sound stand among the articles; they are no words.
    assert [row["Status"] for row in audit].count("remark") == 6
    assert {row["Status"] for row in audit} == {"ingested", "remark"}
    assert {row["Review_State"] for row in audit} == {"needs_transcription_review"}
    corrections_path = RAW_DATA / "20260818-hockings-badaga-corrections.csv"
    with corrections_path.open(encoding="utf-8", newline="") as stream:
        corrections = list(csv.DictReader(stream))
    reviewed_keys = {row["Entry_Key"] for row in corrections}
    assert len(reviewed_keys) == 20
    for row in forms:
        # An alternate has the state of review of the article that leads its word.
        if (row[11] or row[10]) not in reviewed_keys:
            assert "uncertain" in row[14].split()
    assert sum(bool(row["DEDR_IDs"]) for row in audit) == 6572
    assert not any(row["Unresolved_DEDR_IDs"] for row in audit)
    assert not any("�" in row[2] for row in forms)
    assert not any(tag.startswith("dialect:") for row in forms for tag in row[14].split())


def test_every_article_is_a_word_or_repeats_one(forms, audit):
    keys = {row[10] for row in forms}
    repeated = 0
    for row in audit:
        if row["Reason"].startswith("repeats "):
            repeated += 1
            assert row["Entry_Key"] not in keys
            assert row["Reason"].removeprefix("repeats ") in keys
        else:
            assert (row["Entry_Key"] in keys) == (row["Status"] == "ingested")
    assert repeated == 1387


def test_retired_rows_lead_to_the_row_that_holds_their_word(forms):
    keys = {row[10] for row in forms}
    with (ROOT / "data/other/form_aliases/20261231-hockings-badaga.csv").open(encoding="utf-8", newline="") as stream:
        aliases = list(csv.DictReader(stream))
    assert len(aliases) == 6575
    assert all(row["Target_Source_Key"] in keys and row["Retired_Source_Key"] not in keys for row in aliases)


def test_known_articles(forms, audit):
    by_key = {row["Entry_Key"]: row for row in audit}
    assert by_key[key("p5:c2:y0097")]["Form"] == "akkurama"
    # Its dots are lost in the scan, so the head stays as read, for the review of the page images.
    assert by_key[key("p80:c1:y0193")]["Form"] == "Edeka:du"
    assert by_key[key("p5:c1:y0368")]["Gloss"] == "bird, avifauna"

    installed = {row[10]: row for row in forms}
    assert installed[key("p5:c2:y0229")][2] == "agaṭu madilu"
    assert installed[key("p5:c2:y0404")][2] == "agaṇḍam"
    # tavudu 'bran': the scan gives the number once as 311, once as 3111.
    assert installed[key("p276:c1:y0235")][1] == "d3111"
    assert installed[key("p276:c1:y0235:variant:1")][2] == "tavuḍu"
    assert installed[key("p111:c1:y0444")][1] == "d1041"
    # "above" is the meaning here, not a reference to another article.
    assert {
        row[10].split(":variant:", 1)[0] for row in forms if row[3].casefold().startswith("above,")
    } == {key("p108:c1:y0267"), key("p476:c1:y0071"), key("p493:c2:y0257")}
    # Page 58 was read across its two columns; its articles are set apart again.
    assert installed[key("p58:c1:y0074")][2] == "illa"
    assert installed[key("p58:c1:y0074")][1] == "d2559"


def test_the_audit_alone_reproduces_the_word_list(forms, audit):
    entries = badaga.entries_from_audit(AUDIT)
    corrections = badaga.load_corrections(RAW_DATA / "20260818-hockings-badaga-corrections.csv", AUDIT)
    rows, records = badaga.build_rows(
        entries, badaga.read_valid_dedr(ROOT / "data/dedr/params.csv"), corrections,
    )
    assert rows == forms
    assert [{name: str(value) for name, value in record.items()} for record in records] == audit


def test_scan_backed_calibration_has_twenty_final_passes():
    path = RAW_DATA / "20260818-hockings-badaga-calibration.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    assert {row["Structural_Parse"] for row in rows} == {"PASS"}
    assert {row["Final_Result"] for row in rows} == {"PASS"}
    assert sum(row["Transcription_Decision"] == "corrected" for row in rows) == 4
