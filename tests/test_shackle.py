import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "data/other/forms/raw_data/shackle.py"
SPEC = importlib.util.spec_from_file_location("shackle_extractor", SCRIPT)
shackle = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = shackle
SPEC.loader.exec_module(shackle)


def test_entry_start_recognizes_pos_crossref_and_posless_entry():
    assert shackle.start_of_entry("usaṭṭi, v.t. ‘throw, cast away’. 1.") == ("usaṭṭi", "vt")
    assert shackle.start_of_entry("akka: see AKKU") == ("akka", "xref")
    assert shackle.start_of_entry("āratī, ‘ceremony of waving lamp’. 3.") == ("āratī", "")
    assert shackle.start_of_entry("compound verbs. 470. [1200 āpayati]") is None


def test_clean_form_removes_inflection_and_ocr_homonym_marker():
    assert shackle.clean_form("ujjalā (-u)") == "ujjalā"
    assert shackle.clean_form('atītu [-a")') == "atītu"
    assert shackle.clean_form("uta?") == "uta"


def test_etymology_survives_missing_close_and_nested_comparison_brace():
    assert shackle.extract_bracket("usaṭṭi ... [< 1890 utsṛṣṭa-j") == "< 1890 utsṛṣṭa-j"
    assert shackle.extract_bracket("ujiālā ... [1673 *ujjvālaka- [x 386 andhakāra-]").startswith(
        "1673"
    )


def test_cdial_id_recovers_one_read_as_e():
    valid = {"1661", "661", "1673"}
    assert shackle.extract_ids("E661 *ujjaṭati", valid) == ["1661"]
    assert shackle.extract_ids("1673 *ujjvālaka-", valid) == ["1673"]


def test_unknown_etymology_question_marks_are_not_cdial_22():
    valid = {"2", "22", "188", "2189"}
    assert shackle.extract_ids("22", valid) == []
    assert shackle.extract_ids("< 188 *aḍḍ- 22", valid) == ["188"]
    assert shackle.extract_ids("22 : ef. Rj. vyupāi ?", valid) == []
    merged = "vāṛā ... [< 2189 upapātayati (with MIA. -t-) †viupāi ... [22 : ef. Rj.]"
    etymology = shackle.restore_unknown_markers(shackle.extract_bracket(merged))
    assert "[?? : cf." in etymology
    assert shackle.extract_ids(etymology + " Sr5.2", valid) == ["2189"]


def test_cdial_number_requires_matching_adjacent_ia_etymon():
    valid = {"7", "2985", "7627", "12225", "13096", "13906"}
    etyma = {
        "7": {"áṁsiya", "áṁsya"},
        "2985": {"kastūrī"},
        "7627": {"pakṣá"},
        "12225": {"vrájati", "vrájant"},
        "13096": {"sañcaka"},
        "13906": {"svayám"},
    }
    assert shackle.extract_ids("7?; sense confirmed elsewhere", valid, etyma) == []
    assert shackle.extract_ids("7627 paksa- + ?", valid, etyma) == ["7627"]
    assert shackle.extract_ids("12225 vrajant-", valid, etyma) == ["12225"]
    # Even an obvious-looking digit error is not silently reassigned: it is held
    # unlinked until reviewed.
    assert shackle.extract_ids("13906 sañcaka-", valid, etyma) == []
    assert shackle.extract_ids("2895 kastūrī-", valid, etyma) == []


def test_native_column_removes_dagger_and_restores_retroflex():
    assert shackle.restore_retroflex("tupakaru", "ਉਪਕਾਰੁ") == "upakaru"
    assert shackle.restore_retroflex("uthai", "ਉਠਾਇ") == "uṭhai"
    assert shackle.restore_retroflex(shackle.canonical_ocr("saùgu"), "ਸੰਗੁ") == "saṅgu"
    assert shackle.canonical_ocr("jħagari") == "jhagari"


def test_shackle_pos_features_become_structured_tags():
    assert shackle.tags_for_pos("vt") == ["verb", "tr"]
    assert shackle.tags_for_pos("vi; m; pp") == ["verb", "intr", "m", "pp"]
    assert shackle.tags_for_pos("poss pr") == ["pron", "poss"]
    assert shackle.tagged_notes("fut 3s", "source note") == "verb fut 3sg; source note"


def test_repaired_letters():
    assert shackle.repair_form("samhgarāmu") == "saṃgarāmu"
    assert shackle.repair_form("jahārh") == "jahāṃ"
    assert shackle.repair_form("bankurā") == "baṅkurā"
    assert shackle.repair_form("bihanggu") == "bihaṅgu"
    assert shackle.repair_form("dandakhanḍu") == "dandakhaṇḍu"
    assert shackle.repair_form("ugāhiī, or ugāhī, etc") == "ugāhī, ugāhī"
    # an m before b or p, a real mh and a real r before a vowel stay
    for word in ("ambu", "campā", "tumhārā", "maharā"):
        assert shackle.repair_form(word, "ਤੁਮ੍ਹਾਰਾ" if "mh" in word else "") == word


def test_repaired_meanings():
    for read, printed in {
        "be successful, succeeď": "be successful, succeed",
        "servanť": "servant",
        "love °.": "love",
        "trust ° (+ kari)": "trust (+ kari)",
        "imperishable, undecaying (of GodY": "imperishable, undecaying (of God)",
        "rising (of the sun": "rising (of the sun)",
        "blood (of a goat]: of two kinds": "blood (of a goat): of two kinds",
        "set, studded [with jewels)": "set, studded (with jewels)",
        "aim, purpose ; selfish end": "aim, purpose; selfish end",
    }.items():
        assert shackle.repair_meaning(read) == printed
    # a word that ends in y keeps it, and a closed bracket is left alone
    for meaning in ("perish (esp. of the body)", "god, goddess (of a village)", "self-existent (of God), if not ‘benevolent"):
        assert shackle.repair_meaning(meaning) == meaning


def test_one_of_two_homonyms_on_a_page_is_named_by_its_meaning():
    notes = "m; Shackle PDF p. 271 (printed p. 236); etym. [Ar. malik]"
    angel, prince = (
        ["OP", "", "malaku", meaning, "", "", notes, "shackle-auto"]
        for meaning in ("the angel (of death), Azrael", "prince, chief, in mīra malaka salāra SaV 5.1")
    )
    assert [row[3] for row in shackle.corrected_rows([angel, prince])] == [
        "the angel (of death), Azrael", "prince, chief",
    ]


def test_first_letter_follows_the_alphabetical_order_of_the_glossary():
    assert shackle.repair_first_letter("intā", "c") == "cintā"
    assert shackle.repair_first_letter("daru", "ḍ") == "ḍaru"
    assert shackle.repair_first_letter("fkaru", "k") == "karu"
    assert shackle.repair_first_letter("oḍā", "u") == "oḍā"
    words = ["kala", "karu", "caru", "intā", "citu", "chala", "jagu", "jalu"]
    assert shackle.section_letters(words)[3] == "c"


def test_an_origin_that_the_article_doubts_is_uncertain_and_one_that_it_rejects_is_none():
    def judged(origin, number, small=()):
        return shackle.hedge(number, f"m; Shackle PDF p. 50 (printed p. 15); etym. [{origin}]", set(small))

    assert judged("6515 dṛśya-?", "6515") == "uncertain"
    assert judged("cf. 6515 dṛśya-", "6515") == "uncertain"
    assert judged("perh. < 6515 dṛśya-", "6515") == "uncertain"
    assert judged("< chabi (rather than 5022 chādmika-)", "5022") == "rejected"
    assert judged("< 6515 dṛśya-", "6515") == ""
    # Turner's small ² or ³ is mostly read as a question mark
    assert judged("11592 vāsa-?", "11592", ["11592"]) == ""


def test_installed_glossary_agrees_with_the_table_of_corrections():
    import csv
    import unicodedata

    root = SCRIPT.parents[1]
    with (root / "20260724-old-punjabi-shackle-auto.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    with shackle.CORRECTIONS.open(encoding="utf-8", newline="") as stream:
        table = list(csv.DictReader(stream))
    assert shackle.corrected_rows(rows) == rows

    page = lambda row: shackle.re.search(r"PDF p\. (\d+)", row[6])[1]
    words = {(page(row), row[2]) for row in rows}
    linked = {(page(row), row[2], row[1]) for row in rows}
    for row in table:
        assert row["Reason"]
        assert unicodedata.is_normalized("NFC", row["New_Form"])
        if row["New_Form"] not in ("=", "-", "+"):
            assert (row["Page"], row["New_Form"]) in words, row
            if row["New_Parameter_ID"] not in ("", "="):
                assert (row["Page"], row["New_Form"], row["New_Parameter_ID"]) in linked, row
    meanings = {(page(row), row[3]) for row in rows}
    assert not [row for row in table if row["New_Gloss"] not in ("", "=") and (row["Page"], row["New_Gloss"]) not in meanings]
    assert not [row[3] for row in rows if shackle.re.search(r"[ďť°*`]|\([^)]*$|\[[^\]]*$", row[3])]
    assert not [row[2] for row in rows if shackle.re.search("n[kgṭḍ]|[^\\W\\d_a-zāīūüïṭḍṇṛṅñṃ]", row[2])]
    assert ("315", "ucāri", "1641") in linked
    assert ("316", "aṭaka") in words
