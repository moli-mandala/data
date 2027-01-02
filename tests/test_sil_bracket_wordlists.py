"""Regression tests for the SIL Bangladesh bracketed-site-code wordlist ingests."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pytest
from compiled import assert_linked_only_by_curation, awaits_rebuild, form_ids, word_ids, words_of
from coordinate_policy import assert_reviewed_or_blank, assert_reviewed_point

ROOT = Path(__file__).parents[1]
COMPILED = ROOT / "cldf/forms.csv"
sys.path.append(str(ROOT / "data/other/forms/raw_data"))

import sil_bracket_wordlists as importer  # noqa: E402
import sil_kochbd_unreleased  # noqa: E402

FORM_FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes",
    "Source", "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key",
    "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags",
]

# report -> (installed, audit, source key, sites per language, item count)
REPORTS = {
    "tripura": (
        "20260826-sil-tripura.csv", "20260826-sil-tripura-audit.csv",
        "kim-kim-sangma-ahmad2011tripura",
        {"Kokborok": 20, "Garo": 3, "B": 1},
        306,
    ),
    "kochbd": (
        "20260826-sil-kochbd.csv", "sil_kochbd_2011_manual/staging_audit.tsv",
        "kim-ahmad-kim-sangma2011kochbd",
        {"Koch": 4},
        307,
    ),
    "garobd": (
        "20260826-sil-garobd.csv", "20260826-sil-garobd-audit.csv",
        "kim-kim-sangma2012garo",
        {"Garo": 11, "Koch": 2, "Megam": 2, "Lyngngam": 1, "B": 1},
        307,
    ),
}

# words that the tables get with the next rebuild: readings of January 2027 and second answers of a cell
ADDED_SINCE = {
    "tripura": {"siltripura2011:i011:0:1:variant:2"},
    "kochbd": {"silkochbd2011:i085:q:1"},
    "garobd": {"silgarobd2012:i165:j:1"},
}


def installed(name):
    with (ROOT / "data/other/forms" / REPORTS[name][0]).open(encoding="utf-8", newline="") as s:
        return [dict(zip(FORM_FIELDS, r)) for r in csv.reader(s)]


def audited(name):
    with (ROOT / "data/other/forms/raw_data" / REPORTS[name][1]).open(
            encoding="utf-8", newline="") as s:
        if name == "kochbd":
            read_later = {
                row[10] for row in sil_kochbd_unreleased.recover()[0]
            }
            return [
                {
                    **row,
                    "Status": (
                        "installed" if row["disposition"] == "staged_target" or row["entry_key"] in read_later
                        else "excluded"
                    ),
                    "Item": row["item"],
                }
                for row in csv.DictReader(s, delimiter="\t")
            ]
        return list(csv.DictReader(s))


@pytest.mark.parametrize("name", sorted(REPORTS))
def test_rows_are_survey_lects_with_one_site_tag(name):
    for row in installed(name):
        assert row["Language_ID"] in REPORTS[name][3]
        tags = row["Tags"].split()
        assert len(tags) == 1 and tags[0].startswith(f"dialect:{row['Language_ID']}:")
        assert row["Parameter_ID"] == row["Cognateset"] == row["Etymology"] == ""
        assert row["Form"] and row["Form"] == row["Phonemic"] and row["Native"] == ""


@pytest.mark.parametrize("name", sorted(REPORTS))
def test_site_counts_match_the_printed_key(name):
    sites = {language: set() for language in REPORTS[name][3]}
    for row in installed(name):
        sites[row["Language_ID"]].add(row["Tags"].split(":")[2])
    assert {k: len(v) for k, v in sites.items()} == REPORTS[name][3]


@pytest.mark.parametrize("name", sorted(REPORTS))
def test_every_line_is_accounted_for(name):
    status = Counter(row["Status"] for row in audited(name))
    assert status["unparsed"] == 0
    assert status["unmapped"] == 0
    assert status["installed"] == len(installed(name))
    # the printed "no entry" gaps are excluded, not installed
    assert status["excluded"] > 0


def test_every_printed_line_of_the_garo_survey_has_a_reading():
    """The text layer loses glottal stops and the mark under a vowel; a table gives every line its reading."""
    report = importer.REPORTS["garobd"]
    with (importer.HERE / report.readings).open(encoding="utf-8", newline="") as s:
        readings = list(csv.DictReader(s))
    assert len(readings) == 2327
    by_line = {(row["Item"], row["Group"], row["Codes"], row["Text_Layer"]): row["Reading"] for row in readings}
    assert by_line["80", "1", "bcdhilm", "ma su"] == "maʔsu"                   # 'cow'
    assert by_line["6", "4", "0", "br#ʃti"] == "brɪʃʈi"                         # 'rain' in Bangla
    assert by_line["165", "2", "jkp", "doin\ufffd"] == "doi̯n"                  # 'fire', was left out at first
    assert by_line["2", "3", "jk", "jao \ufffd bɾi"] == "jao̯ bɾi"              # 'sun': in Megam a real space
    for row in readings:
        assert row["Reading"] and not importer.unread(row["Reading"]), row
        assert not set("#+'") & set(row["Reading"]), row
    # what a line rests on
    basis = Counter(row["Basis"].split(", village")[0] for row in readings)
    assert basis == {
        "page image": 1147, "page image, letters of the text layer": 53, "Tripura survey": 445,
        "Koch survey": 143, "text layer": 518, "text layer and the other villages": 21,
    }


def test_the_garo_list_is_what_the_importer_makes_of_its_audit_and_its_readings():
    report = importer.REPORTS["garobd"]
    rows, audit = importer.build(report, *importer.records_from_audit(report))
    assert rows == installed("garobd")
    assert [{k: str(v) for k, v in row.items()} for row in audit] == audited("garobd")
    # A line that could not be read at first is numbered after the others of its item and village, so that
    # their keys, and with them the addresses of their words, stay as they were.
    turtle = {row["Entry_Key"]: row["Form"] for row in rows if row["Entry_Key"].startswith("silgarobd2012:i076:k:")}
    assert turtle == {"silgarobd2012:i076:k:1": "dkar", "silgarobd2012:i076:k:2": "katʰua̯"}


def test_the_koch_list_gets_the_words_with_the_unreleased_stop():
    """The hand reading left 138 Koch words out, because it did not want to guess what one sign means."""
    rows, audit = sil_kochbd_unreleased.recover()
    assert Counter(row["Status"] for row in audit) == {"installed": 136, "excluded": 2}
    assert sum(bool(row["Text_Layer"]) for row in audit) == 133
    assert sum(bool(row["Text_Layer"] and row["Garo_Survey"]) for row in audit) == 82   # two copies, one reading
    assert {row["Gloss"] for row in audit if row["Status"] == "excluded"} == {"snake"}
    forms = {row[10]: row[2] for row in rows}
    assert forms["silkochbd2011:i085:q:1"] == "wak̚"                            # 'pig'
    assert forms["silkochbd2011:i112:b:1"] == "tʃak̚aprak̚"                      # 'hand'
    assert forms["silkochbd2011:i003:c:1"] == "raŋgrɛk̚"                         # 'moon', only in the Garo survey
    for row in audit:
        assert row["Form"].replace("\u031a", "") == (row["Visible_Base"] if row["Form"] else "")


def test_what_the_reports_say_about_the_state_of_the_bangladesh_surveys():
    dispositions = Counter()
    for row in audited("garobd"):
        if row["Status"] == "installed":
            dispositions["installed"] += 1
        elif "glyph with no verified reading" in row["Reason"]:
            dispositions["unverified_glyph"] += 1
        elif "at this site" in row["Reason"]:
            dispositions["site_gap"] += 1
        elif "at any site" in row["Reason"]:
            dispositions["global_gap"] += 1
        else:
            dispositions["other"] += 1
    assert dispositions == {"installed": 5157, "site_gap": 91, "global_gap": 17}

    census = (ROOT / "data/other/forms/raw_data/sil_survey_sources.md").read_text(
        encoding="utf-8"
    )
    queue = (ROOT / "data/other/forms/raw_data/sil_bangladesh_legacy_manual_queue.md").read_text(
        encoding="utf-8"
    )
    acquisition = json.loads(
        (ROOT / "data/other/forms/raw_data/sil_bangladesh_legacy_acquisition_manifest.json")
        .read_text(encoding="utf-8")
    )
    queue_flat = " ".join(queue.split())
    assert "exclude 1,514 attested cells" in census
    assert "Together they expose 1,514 attested records" in queue
    assert "all three page-image sets are now ready" in queue_flat
    assert "not permission to fall back to OCR, raw legacy glyphs" in queue_flat
    assert (
        "2,149 conceptual cells / 2,159 expanded rows = 1,780 attested, "
        "25 printed blanks, 225 unresolved legacy-modifier cells, and 119 "
        "globally unused cells"
    ) in queue_flat
    assert "sil_kochbd_2011_manual/" in queue
    koch_acquisition = acquisition["reports"]["silesr2011_023"]
    assert koch_acquisition["replay_retrieved"] is True
    assert koch_acquisition["canonical_sha256"] == (
        "d1b2d597c16fd0338ad47d2bf031566192c5ff4e26a6651de14a228df681fc10"
    )
    assert len(koch_acquisition["wayback_captures"]) == 2
    assert koch_acquisition["wayback_captures"][1] == {
        "cdx_digest": "OMJBRTPWF6NJBMQ6EG22V3IEOGDFTWB2",
        "cdx_length": 909321,
        "mimetype": "application/pdf",
        "original": "http://www-01.sil.org/silesr/2011/silesr2011-023.pdf",
        "timestamp": "20170809124914",
    }
    assert koch_acquisition["wordlist_render"]["rendered_page_count"] == 20
    assert koch_acquisition["wordlist_render"]["physical_pages"] == [43, 62]
    assert "manual review and shared source integration complete; consolidated build pending" in queue
    kurux_acquisition = acquisition["reports"]["silesr2011_040"]
    assert kurux_acquisition["archive_entry_number"] == 41654
    assert kurux_acquisition["archive_entry_url"] == (
        "https://www.silbangladesh.org/resources/archives/41654"
    )
    assert kurux_acquisition["official_extent"] == "89 pages"
    assert "wordlist comparisons" in kurux_acquisition["official_lexical_evidence"]
    assert kurux_acquisition["publisher_link_result"].startswith("HTTP 403 Forbidden")
    assert kurux_acquisition["replay_retrieved"] is True
    assert kurux_acquisition["canonical_sha256"] == (
        "f2f06c25ac55462d6a40843539d8417e24a647bd1eb0bbe3f24ea3e45f0b9e4b"
    )
    assert kurux_acquisition["wayback_captures"] == [{
        "cdx_digest": "UIINJZKVE4OZCJ4SGUQNU5ZSQUPERV6X",
        "cdx_length": 905546,
        "mimetype": "application/pdf",
        "original": "http://www-01.sil.org/silesr/2011/silesr2011-040.pdf",
        "timestamp": "20170809124903",
    }]
    assert kurux_acquisition["wordlist_render"]["rendered_page_count"] == 19
    assert kurux_acquisition["wordlist_render"]["physical_pages"] == [39, 57]
    assert "archive entry `41654`" in queue
    assert "verified historical replay now provides the required page-image evidence" in queue_flat

    garo_acquisition = acquisition["reports"]["silesr2012_007"]
    assert garo_acquisition["replay_retrieved"] is True
    assert garo_acquisition["canonical_sha256"] == (
        "4248b409d816c153f95c09e50bf51f9e5ff90d456e3c8d9d13dc2eca6f8c4359"
    )
    assert garo_acquisition["wayback_captures"] == [{
        "cdx_digest": "APUVX37LNZW2S56DZXITNJHIPRSBHIUX",
        "cdx_length": 1616418,
        "mimetype": "application/pdf",
        "original": "http://www-01.sil.org/silesr/2012/silesr2012-007.pdf",
        "timestamp": "20170810011246",
    }]
    assert garo_acquisition["wordlist_render"]["rendered_page_count"] == 42
    assert garo_acquisition["wordlist_render"]["physical_pages"] == [52, 93]

    for package, expected_sha, expected_pages in (
        (
            "sil_kurux_2011_manual",
            "f2f06c25ac55462d6a40843539d8417e24a647bd1eb0bbe3f24ea3e45f0b9e4b",
            19,
        ),
        (
            "sil_garobd_2012_manual",
            "4248b409d816c153f95c09e50bf51f9e5ff90d456e3c8d9d13dc2eca6f8c4359",
            42,
        ),
    ):
        source = json.loads(
            (ROOT / "data/other/forms/raw_data" / package / "source_manifest.json")
            .read_text(encoding="utf-8")
        )
        assert source["state"] in {
            "source_acquired_awaiting_manual_review",
            "manual_review_in_progress",
            "partial_manual_review",
            "manual_review_complete",
        } or source["state"].startswith("manual_checkpoint_")
        assert source["source_pdf_sha256"] == expected_sha
        assert source["rendered_page_count"] == expected_pages
        assert source.get("conceptual_cells", source.get("cells_reviewed", 0)) >= 0
    for count in (239, 563, 712):
        assert f"{count} legacy-excluded" in census

    garo_checklist = (ROOT / "source_checklists/20260826-sil-garobd.md").read_text(encoding="utf-8")
    assert "Survey wordlists or comparative tables" in garo_checklist
    assert "Installed rows: 5157" in garo_checklist
    assert "every printed line has a reading" in garo_checklist
    for gate in ("2. Choose the extraction path", "5. Emit the rich import schema",
                 "7. Build and verify the sound profile", "10. Produce a complete audit trail"):
        assert f"[x] {gate}" in garo_checklist

    koch_checklist = (ROOT / "source_checklists/20260826-sil-kochbd.md").read_text(
        encoding="utf-8"
    )
    assert "Installed rows: 1153" in koch_checklist
    assert "225 ambiguity-only conceptual cells" in koch_checklist
    assert "226 coordinates and 226 expanded rows" in koch_checklist
    assert "shared source-specific integration complete" in koch_checklist

    kurux_checklist = (ROOT / "source_checklists/20260826-sil-kurux.md").read_text(
        encoding="utf-8"
    )
    assert "1365 installed records" in kurux_checklist
    assert "the 239 legacy-decoder omissions were independently recovered by hand" in kurux_checklist
    assert "[x] 10. Produce a complete audit trail" in kurux_checklist


@pytest.mark.parametrize("name", sorted(REPORTS))
def test_the_whole_item_list_is_covered_and_keys_are_unique(name):
    rows = installed(name)
    keys = Counter(row["Entry_Key"] for row in rows)
    assert not [key for key, n in keys.items() if n > 1]
    items = {int(row["Item"]) for row in audited(name) if row["Item"]}
    assert items == set(range(1, REPORTS[name][4] + 1))


def test_kurux_manual_install_has_no_legacy_glyph_placeholders():
    """The complete manual install supersedes the partial legacy-font decoder."""
    with (ROOT / "data/other/forms/20260826-sil-kurux.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = [dict(zip(FORM_FIELDS, row)) for row in csv.reader(stream)]
    assert len(rows) == 1365
    assert {row["Language_ID"] for row in rows} == {"Kurux"}
    assert all("\ufffd" not in row["Form"] for row in rows)
    assert all(not any(char in row["Form"] for char in "!%*$") for row in rows)


def test_one_printed_line_becomes_one_row_per_site_code():
    # "2 haphɔŋ [ abjkl ]" is a single printed line standing for five attestations
    rows = [r for r in installed("tripura")
            if r["Gloss"] == "mountain" and r["Form"] == "haphɔŋ"]
    assert len(rows) == 5
    assert len({r["Tags"] for r in rows}) == 5


@pytest.mark.parametrize("name", sorted(REPORTS))
def test_languages_and_sites_are_registered(name):
    with (ROOT / "cldf/languages.csv").open(encoding="utf-8", newline="") as s:
        languages = {row["ID"]: row for row in csv.DictReader(s)}
    with (ROOT / "cldf/dialects.csv").open(encoding="utf-8", newline="") as s:
        dialects = {row["ID"]: row for row in csv.DictReader(s)}
    for language in REPORTS[name][3]:
        assert language in languages and languages[language]["Glottocode"]
    for site in {row["Tags"].split(":")[2] for row in installed(name)}:
        assert site in dialects, site
        # every site now carries a reviewed point (village or upazila) or is honestly blank
        if name == "kochbd":
            assert_reviewed_or_blank(dialects[site])
        else:
            # Tripura/Garo/Kurux sites resolved from the reports' site tables (village or upazila)
            assert_reviewed_point(dialects[site])


@pytest.mark.parametrize("name", sorted(REPORTS))
@pytest.mark.skipif(not COMPILED.exists(), reason="cldf/forms.csv has not been built")
def test_every_installed_row_survives_the_full_build(name):
    key = REPORTS[name][2]
    with COMPILED.open(encoding="utf-8", newline="") as s:
        compiled = [
            row for row in csv.DictReader(s)
            if key in {p.split("[", 1)[0].strip() for p in row["Source"].split(";")}
        ]
    def answer(row):
        return row["Form"], row["Gloss"], row["Tags"].split()[0]

    keys = {row["Entry_Key"] for row in installed(name)}
    if awaits_rebuild(f"SIL survey {name}", ADDED_SINCE[name]):
        keys &= form_ids().keys()
    else:
        # Two similarity groups of an item can list one word of one village. The second of two new rows was joined
        # with the first before it got an address of its own.
        given = {answer(row) for row in installed(name) if row["Entry_Key"] in word_ids()}
        keys -= {row["Entry_Key"] for row in installed(name)
                 if row["Entry_Key"] not in word_ids() and answer(row) in given}
    assert {row["ID"] for row in compiled} == words_of(keys)
    assert {row["Language_ID"] for row in compiled} == set(REPORTS[name][3])
    # The source itself asserts no etymologies, but it gives a second word for some answers, and later
    # etymology review may link a word through the per-source sidecar.
    assert_linked_only_by_curation(compiled)
