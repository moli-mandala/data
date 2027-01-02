import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest
from pycldf import Dataset
from segments.tokenizer import Tokenizer

import compiled
from data.dedr.cleanup import is_footer_misparse
from edges_util import DRAVIDIAN_BRANCHES


def form_aliases():
    with open("cldf/form-id-aliases.csv", encoding="utf-8") as f:
        return {row["Legacy_ID"]: row["Form_ID"] for row in csv.DictReader(f)}


def unified_forms():
    """forms.csv rows with the legacy graph fields synthesized from cldf/edges.csv."""
    import sys as _sys
    _sys.path.insert(0, ".")
    from edges_util import attach_legacy_graph

    with open("cldf/forms.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    attach_legacy_graph(rows)
    return {row["ID"]: row for row in rows}


def derivation_like_edges():
    """(child, parent) pairs of the non-attestation graph (component/derived + alternates) —
    the closest analogue of the retired derivation.csv."""
    import sys as _sys
    _sys.path.insert(0, ".")
    from edges_util import load_edges

    return {
        (e["Child_ID"], e["Parent_ID"])
        for e in load_edges()
        if e["Kind"] in ("component", "derived") or e["Rank"] != "1"
    }


def test_bashir_khowar_sound_profile():
    profile = Tokenizer("conversion/khowar.txt")
    cases = {
        "bac̣hóɫ": ("baʦ̣ʰóḷ", "bɑʈ͡ʂʰɔ́ɫ"),
        "baɫéik": ("baḷéik", "bɑɫɛ́ik"),
        "aáγ": ("ā̌ɣ", "ɑ̌ːɣ"),
        "a̍tešxaná": ("a̍teśxaná", "ɑ̍t̪ɛɕxɑnɑ́"),
    }
    for source, (form, phonemic) in cases.items():
        source = unicodedata.normalize("NFD", source)
        parsed_form = profile(source, column="IPA").replace(" ", "").replace("#", " ")
        parsed_phon = profile(source, column="Phon").replace(" ", "").replace("#", " ")
        assert unicodedata.normalize("NFC", parsed_form) == form
        assert unicodedata.normalize("NFC", parsed_phon) == phonemic


def test_bashir_homonyms_stay_distinct():
    # Identical unlinked forms in one dialect merge, so Form must keep Bashir's homonym
    # numbers: baṣ¹ 'share' and baṣ³ 'place in a river where it divides' are different words.
    with open("cldf/forms.csv", encoding="utf-8") as handle:
        bas = [r for r in csv.DictReader(handle)
               if r["Language_ID"] == "Kho" and "bashir2023" in r["Source"]
               and r["Original"].startswith(("baṣ¹", "baṣ³"))]
    assert bas
    assert not [r for r in bas if "share" in r["Gloss"] and "river" in r["Gloss"]]
    assert {"baṣ¹", "baṣ³"} <= {r["Form"] for r in bas}


def test_validate():
    if not Path("cldf/parameters.csv").exists():
        pytest.skip("Wordlist metadata validates the pre-unification CLDF stage")
    d = Dataset.from_metadata("cldf/Wordlist-metadata.json")
    assert d.validate()


def test_every_used_reference_has_provenance():
    with open("cldf/forms.csv", encoding="utf-8") as f:
        used = {
            token.split("[", 1)[0].strip()
            for row in csv.DictReader(f)
            for token in row["Source"].split(";")
            if token
        }
    with open("cldf/references.csv", encoding="utf-8") as f:
        references = {row["ID"]: row for row in csv.DictReader(f)}

    assert used <= references.keys()
    assert all(references[key]["Provenance"].strip() for key in used)
    assert all(references[key]["Editor"].strip() for key in used)


def test_dedr_attached_parenthetical_is_a_variant():
    forms = unified_forms()

    aliases = form_aliases()
    main, variant = aliases["d4993-33"], aliases["d4993-34"]
    assert forms[main]["Form"] == "muṛ̆ku"
    assert forms[main]["Relation"] == "reflex"
    assert forms[variant]["Form"] == "muṛ̆uku"
    assert forms[variant]["Relation"] == "variant"
    assert forms[variant]["Variant_Of"] == main
    assert forms[main]["Original"] == "mur̤(u)ku"
    assert forms[variant]["Original"] == "mur̤(u)ku"


def test_dedr_footer_references_are_not_forms():
    with open("cldf/forms.csv", encoding="utf-8") as f:
        forms = csv.DictReader(f)
        leaked = [row["Form"] for row in forms if is_footer_misparse(row["Form"])]

    assert leaked == []


def test_dedr_old_edition_references_are_structured_on_entry():
    with open("cldf/forms.csv", encoding="utf-8") as f:
        rows = {row["ID"]: row for row in csv.DictReader(f)}

    assert rows["d4229"]["Etymology"] == ""
    # A headword that DEDR does not give also cites the sources of its words.
    assert rows["d4229"]["Source"].split(";")[0] == "dedr[entry 4229, DEDS 687]"


def test_cdial_headword_references_are_structured_on_entry_not_only_reflexes():
    with open("cldf/forms.csv", encoding="utf-8") as f:
        rows = {row["ID"]: row for row in csv.DictReader(f)}

    assert rows["49"]["Source"] == "CDIAL;EWA[i 17]"
    assert rows["1111"]["Source"] == "CDIAL;EWA[i 26];Kuiper PMWS[76]"


def test_curated_borrowings_are_applied():
    with open("data/borrowings.csv", encoding="utf-8") as f:
        borrowings = {r["Borrower_ID"]: r["Source_ID"] for r in csv.DictReader(f)}
    forms = unified_forms()
    aliases = form_aliases()
    borrowings = {
        aliases.get(borrower, borrower): aliases.get(source, source)
        for borrower, source in borrowings.items()
    }

    assert borrowings
    assert all(source in forms for source in borrowings.values())
    for borrower, source in borrowings.items():
        assert forms[borrower]["Origin_ID"] == source
        assert forms[borrower]["Relation"] == "borrowed"
        assert forms[borrower]["Borrowed_From"] == source


def test_nuristani_reconstructions_and_attestations_share_cdial_groups():
    from nuristani_grouping import GROUP_TAG, read_catalog
    groups, redirects = read_catalog()
    forms = unified_forms()
    aliases = form_aliases()

    def canonical(i):
        i = aliases.get(i, i)
        while forms[i]["Redirect"]:
            i = forms[i]["Redirect"]
        return i

    mapped = {aliases.get(child, child): canonical(parent) for child, parent in groups.items()}
    for child, parent in mapped.items():
        assert forms[child]["Origin_ID"] == parent
        assert forms[child]["Relation"] == "reflex"
        assert GROUP_TAG in forms[child]["Tags"].split()
    for legacy, parent in redirects.items():
        stub = forms[aliases.get(legacy, legacy)]
        assert stub["Redirect"] == canonical(parent)
        assert not stub["Origin_ID"]
    with open("cldf/languages.csv", encoding="utf-8") as f:
        nuristani = {r["ID"] for r in csv.DictReader(f) if r["Clade"] == "Nuristani"}
    assert not any(r["Language_ID"] in nuristani and r["Origin_ID"] in mapped for r in forms.values())
    # Both source spellings for 'twelve' and their reconstruction occur together.
    twelve = [forms[i] for i in ("f_bkkvy5zkipp54", "f_rn5radwepaqv2")]
    assert {r["Origin_ID"] for r in twelve[:2]} == {"6658"}


def test_former_strand_loan_branches_are_neutral_cdial_groups():
    with open("data/nuristani_borrowings.csv", encoding="utf-8") as f:
        borrowings = list(csv.DictReader(f))
    forms = unified_forms()
    aliases = form_aliases()

    descendants_by_head = {}
    for legacy, canonical in aliases.items():
        if legacy.startswith("n") and "-" in legacy and canonical in forms:
            descendants_by_head.setdefault(legacy.rsplit("-", 1)[0], set()).add(canonical)

    assert borrowings
    assert len({r["Proto_Nuristani_ID"] for r in borrowings}) == len(borrowings)
    for row in borrowings:
        legacy_nuristani = row["Proto_Nuristani_ID"]
        nuristani = aliases.get(legacy_nuristani, legacy_nuristani)
        indo_aryan = aliases.get(row["Indo_Aryan_ID"], row["Indo_Aryan_ID"])
        while forms[indo_aryan]["Redirect"]:
            indo_aryan = forms[indo_aryan]["Redirect"]
        descendants = [forms[i] for i in descendants_by_head.get(legacy_nuristani, ())]
        assert forms[nuristani]["Language_ID"] == "PNur"
        assert forms[indo_aryan]["Language_ID"] == "Indo-Aryan"
        assert forms[nuristani]["Origin_ID"] == indo_aryan
        assert forms[nuristani]["Relation"] == "reflex"
        assert not forms[nuristani]["Borrowed_From"]
        assert descendants
        descendant_ids = {form["ID"] for form in descendants}
        assert any(form["Relation"] == "reflex" for form in descendants)
        assert all(form["Relation"] in {"reflex", "variant"} for form in descendants)
        assert all(
            form["Origin_ID"] == indo_aryan
            if form["Relation"] == "reflex"
            else form["Origin_ID"] in descendant_ids
            for form in descendants
        )
        assert all(not form["Borrowed_From"] for form in descendants)

    yamaraja = next(r for r in borrowings if r["Proto_Nuristani_ID"] == "n2571")
    assert yamaraja["Indo_Aryan_ID"] == "10425"


def test_marked_origins_are_borrowings_with_valid_targets():
    forms = unified_forms()

    marked = [
        row for row in forms.values()
        if (
            {"marked", "borrowing"} <= set(row["Tags"].split())
            or "semi-tatsama" in row["Tags"].split()
        )
    ]
    # Markodi's 36 Indo-Aryan loans moved from `~`-marked Parameter_IDs into the per-source
    # etymology sidecar (Kind=borrowed), so they no longer carry the marker-derived tag.
    # Nagaraja's explicitly optional he(ː)la now preserves both source forms;
    # the short hela retains the same accepted borrowing as long hēla.
    hela = forms["f_j4mz5kstxb6qg"]
    assert (hela["Original"], hela["Gloss"], hela["Origin_ID"]) == ("hela", "all", "14158")
    # Nagaraja's "oːḍow/oḍaw" 'buffalo' gives two words, both marked, from the next rebuild on.
    second_word = "nagaraja2014-wiktionary:1285:variant:2" in compiled.form_ids()
    assert len(marked) == 562 + second_word
    assert sum({"marked", "borrowing"} <= set(row["Tags"].split()) for row in marked) == 550 + second_word
    assert sum("semi-tatsama" in row["Tags"].split() for row in marked) == 12
    assert sum(row["Language_ID"] == "Ni" for row in marked) == 139 + second_word
    for row in marked:
        assert row["Origin_ID"] in forms
        assert row["Relation"] == "borrowed"
        assert row["Borrowed_From"] == row["Origin_ID"]
        assert row["Origin_ID"][:1] not in {">", "~"}


def test_cross_family_descendants_are_borrowings():
    with open("cldf/languages.csv", encoding="utf-8") as f:
        clades = {row["ID"]: row["Clade"] for row in csv.DictReader(f)}
    forms = unified_forms()

    dravidian = {
        "Old Dravidian", "S. Dravidian I", "S. Dravidian II", "C. Dravidian",
        "N. Dravidian", "Brahui",
    }
    indo_aryan = {
        "OIA", "MIA", "Early NIA", "Nuristani", "Pashai", "Chitrali", "Shinaic",
        "Kohistani", "Kunar", "Kashmiric", "Sindhic", "Lahndic", "Punjabic",
        "W. Pahari", "C. Pahari", "E. Pahari", "Eastern", "Bihari", "E. Hindi",
        "W. Hindi", "Rajasthanic", "Gujaratic", "Bhil", "Khandeshi",
        "Marathi-Konkani", "Halbic", "Insular", "Migratory",
    }
    # Page (2024), §1.2, printed pp.2–3 explicitly identifies Bote [bmj]
    # as Indo-Aryan. "Other" is its unresolved display subgroup, not its family.
    # See source_checklists/audits/20260926-bote-family-predicate-evidence.json.
    evidenced_indo_aryan_languages = {"Bote"}
    matched = []
    for row in forms.values():
        # a variant inherits its loan status from its chain target (asserted independently);
        # its own origin is now the sibling/parent, so the cross-family predicate is evaluated
        # only on non-variant rows
        if row["Relation"] == "variant":
            continue
        origin = forms.get(row["Origin_ID"])
        if not origin:
            continue
        child_clade = clades.get(row["Language_ID"])
        origin_clade = clades.get(origin["Language_ID"])
        # a word can come from Proto-Dravidian or from the reconstruction of its own branch
        dravidian_loan = child_clade in dravidian and origin["Language_ID"] != "PDr" and (
            child_clade not in DRAVIDIAN_BRANCHES.get(origin["Language_ID"], ()))
        # Proto-Indo-Iranian is shown with Old Indo-Aryan, but it is the common ancestor of both
        # branches: an Iranian word under it is inherited.
        ia_loan = (
            origin["Language_ID"] != "Indo-ir"
            and (origin_clade in indo_aryan or origin["Language_ID"] in evidenced_indo_aryan_languages)
            and child_clade not in indo_aryan
            and row["Language_ID"] not in evidenced_indo_aryan_languages
        )
        if dravidian_loan or ia_loan:
            matched.append(row)
            assert row["Relation"] == "borrowed"
            assert row["Borrowed_From"] == row["Origin_ID"]

    assert matched


def test_backstrom_control_wordlists_are_excluded():
    with open("cldf/forms.csv", encoding="utf-8") as f:
        controls = [
            row for row in csv.DictReader(f)
            if "backstrom1992" in row["Source"].split(";")
            and row["Language_ID"] in {"H", "Psht"}
        ]
    assert not controls


def test_backstrom_poc_cloth_forms_link_to_pota_not_avajjharati():
    forms = list(unified_forms().values())

    cloth = [
        row for row in forms
        if "backstrom1992" in row["Source"].split(";")
        and "cloth" in row["Gloss"].split(";")
        and row["Origin_ID"] in {"770", "8400"}
    ]
    assert len(cloth) == 14
    assert {row["Origin_ID"] for row in cloth} == {"8400"}

    # The five Burushaski words are compared with the same entry, not derived from it.
    burushaski = {
        row["Origin_ID"] for row in forms
        if "backstrom1992" in row["Source"].split(";")
        and "cloth" in row["Gloss"].split(";") and row["Form"] == "pacī" and row["Language_ID"] == "Bur"
    }
    with open("cldf/comparisons.csv", encoding="utf-8") as f:
        compared = {row["Entry_ID"]: row["Compared_Entry_ID"] for row in csv.DictReader(f)}
    assert {compared[head] for head in burushaski} == {"8400"}


def test_audited_schmidt_assignments_are_applied_to_source_rows():
    with open(
        "data/other/forms/raw_data/schmidt_shina_database_etymologies.csv",
        encoding="utf-8",
    ) as f:
        review = list(csv.DictReader(f))
    with open("data/other/forms/20230621-shina.csv", encoding="utf-8") as f:
        source = list(csv.reader(f))

    accepted = [row for row in review if row["Decision"] == "yes"]
    held = [row for row in review if row["Decision"] == "no"]
    assert len(accepted) == 314
    assert len(held) == 5
    for row in accepted:
        assert source[int(row["Row"]) - 1][1] == row["Parameter_ID"]
    for row in held:
        assert not source[int(row["Row"]) - 1][1]


def test_schmidt_table_includes_drasi_and_brokskat_columns():
    with open("data/other/forms/20230621-shina.csv", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    assert len(rows) == 2050
    by_language = Counter(row[0] for row in rows)
    assert by_language["dr"] == 321
    assert by_language["bro"] == 287
    assert any(row[0] == "dr" and row[3] == "to write" for row in rows)
    assert any(row[0] == "bro" and row[3] == "you (pl.)" for row in rows)

    with open(
        "data/other/forms/raw_data/schmidt_missing_dialects.csv",
        encoding="utf-8",
    ) as f:
        supplement = list(csv.DictReader(f))
    assert len(supplement) == 607
    assert not any("no data" in row["Form"].lower() for row in supplement)
    assert not any(re.search(r"[A-Z0-9\[\]*]", row["Form"]) for row in supplement)


def test_schmidt_table_includes_all_four_kashmiri_related_columns():
    with open(
        "data/other/forms/raw_data/schmidt_kashmiri.csv", encoding="utf-8"
    ) as f:
        source = list(csv.DictReader(f))
    with open(
        "data/other/forms/20260725-schmidt-kashmiri.csv", encoding="utf-8"
    ) as f:
        rows = list(csv.reader(f))

    assert len(source) == 285
    assert {row["Item"] for row in source} >= {"1", "97", "97g", "102l", "267"}
    assert len(rows) == 1149
    assert Counter(row[0] for row in rows) == {
        "K": 303,
        "kash": 285,
        "pog": 273,
        "sir": 288,
    }
    assert all(row[7] == "schmidt" for row in rows)
    assert not any("no data" in row[2].casefold() for row in rows)
    assert any(row[0] == "K" and row[3] == "armpit" for row in rows)
    assert any(row[0] == "sir" and row[3] == "you pl." for row in rows)


def test_unified_form_ids_are_unique():
    with open("cldf/forms.csv", encoding="utf-8") as f:
        ids = [row["ID"] for row in csv.DictReader(f)]
    assert len(ids) == len(set(ids))


def test_reference_metadata_is_complete():
    with open("cldf/references.csv", encoding="utf-8") as f:
        references = list(csv.DictReader(f))

    required_fields = {
        "ID", "Short", "Source", "Progress", "Provenance", "Editor", "OCR",
    }
    assert all(
        row[field].strip()
        for row in references
        for field in required_fields
    )
    assert not any(
        "full citation not yet catalogued" in row["Source"].casefold()
        for row in references
    )

    from pybtex.database import parse_file

    bibliography = parse_file("cldf/sources.bib")
    required_by_type = {
        "article": ("journal",),
        "book": ("publisher",),
        "incollection": ("booktitle", "publisher"),
        "inproceedings": ("booktitle",),
        "mastersthesis": ("school",),
        "phdthesis": ("school",),
        "techreport": ("institution",),
    }
    for key, entry in bibliography.entries.items():
        assert entry.persons.get("author") or entry.persons.get("editor"), key
        # Nair 2013 prints this one without a year, and tests/test_nair_kani_2013.py checks that
        # none is added.
        if key != "somasekharannairkanikkarude":
            assert entry.fields.get("year", "").strip(), key
        assert (
            entry.fields.get("title", "").strip()
            or entry.fields.get("howpublished", "").strip()
        ), key
        for field in required_by_type.get(entry.type, ()):
            assert entry.fields.get(field, "").strip(), f"{key}: {field}"

    assert not [
        key
        for key, entry in bibliography.entries.items()
        if entry.fields.get("title", "").strip().casefold() == key.casefold()
        and not entry.persons
    ]


def test_reference_editor_credits_for_assisted_sources():
    with open("cldf/references.csv", encoding="utf-8") as f:
        references = {row["ID"]: row for row in csv.DictReader(f)}

    def editors(key):  # names are joined with ";" or "and"
        return re.split(r"; |, | and ", references[key]["Editor"])

    assert editors("backstrom1992") == ["Aryaman Arora", "OpenAI Codex"]
    assert editors("schmidt") == ["Aryaman Arora", "OpenAI Codex"]
    assert editors("lehr") == ["Aryaman Arora", "OpenAI Codex"]
    assert editors("shackle-auto") == ["OpenAI Codex"]
    assert editors("canvin2025") == ["Aryaman Arora", "OpenAI Codex", "Claude Opus 4.8"]


def test_ocr_provenance_is_explicit_on_references():
    with open("cldf/references.csv", encoding="utf-8") as f:
        references = {row["ID"]: row for row in csv.DictReader(f)}
    # Bhaduri's Mundari and Ramamurti's Sora dictionary: the next rebuild turns their OCR field to "Yes".
    references.pop("BMED")
    references.pop("RSED")
    # The Ho vocabularies of Burrows and Tickell have a row from the next rebuild on.
    references.pop("burrows1915ho", None)
    references.pop("tickell1840ho", None)

    # Until 2026 only DEDR cited VPK-Telugu, and only Rau cited CSED (Campbell's Santali dictionary). Their
    # rows say "Yes" from the first rebuild with the books themselves, and the later volumes of the VPK series have a row from
    # then on.
    later = {"VPK-Telugu", "VPK3-Telugu", "VPK6-Telugu", "VPK15-Telugu", "CSED"}
    assert {key for key, row in references.items() if row["OCR"] == "Yes"} - later == {
        "adimathara2019mudhili",
        "andersen1990",
        "bailey1920baghi",
        "bailey1920bilaspuri",
        "bailey1920kagani",
        "bailey1920northjubbal",
        "bailey1920rampur",
        "bailey1920rohru",
        "bailey1920surkhuli",
        "berger",
        "berger-auto",
        "bhat1971koraga",
        "bhattacharya1957ollari",
        "census2002orissa",
        "cust1884korku",
        "dalton1872haldarjuang",
        "das1987yerava",
        "dbia",
        "devagnanavaram-et-al2021koya",
        "ernest-oleary-kelsall2018irula",
        "fick1890vwis",
        "friendpereira1902khonds",
        "frye1851kondh",
        "ghatage-kasargod1970",
        "ghatage-konkani1963",
        "ghatage-kudali1965",
        "grierson1903haijong",
        "grierson1906kolamibasim",
        "grierson1906kui",
        "grierson1906lsi4",
        "grierson1906naiki",
        "grierson1922lsi11",
        "hahn1900asur",
        "hockings-pilotraichoor1992",
        "kamioka-yamada1979lari",
        "letchmajee1902kui",
        "niranjan2010chakma",
        "paranavitana",
        "pradhan-tripathi2022koda",
        "pradhan-tripathi2022koda-native",
        "rastorgueva2000esija",
        "seligmann1911vedda",
        "sen1971bengali",
        "shackle-auto",
        "smith1876khond",
        "southworth2005m",
        "srinivasa",
        # These are in references.csv from the next rebuild of the tables on.
    } | ({"grierson1885bihar", "gustafsson1989adiwasi", "jukes1900jatki"} & references.keys())
    assert set(row["OCR"] for row in references.values()) <= {"Yes", "No"}


def test_etymology_provenance_is_explicit_for_audited_reference_types():
    with open("cldf/references.csv", encoding="utf-8") as f:
        references = {row["ID"]: row for row in csv.DictReader(f)}

    assert references["bashir2023"]["Etymology_Provenance"] == "source"
    assert references["gandhari"]["Etymology_Provenance"] == "source-mapped"
    assert references["backstrom1992"]["Etymology_Provenance"] == "jambu"
    assert references["chattisgarhi"]["Etymology_Provenance"] == "jambu"
    assert references["kannauji"]["Etymology_Provenance"] == "jambu"
    for reference in {"mewari", "hadothi", "dhundari", "marwari", "mewati", "bagri"}:
        assert references[reference]["Etymology_Provenance"] == "jambu"
    for reference in {"krishnamurti", "pfeiffer2018", "rau", "southworth2006proto", "kobayashi2022"}:
        assert references[reference]["Etymology_Provenance"] == "source"
    assert references["strand"]["Etymology_Provenance"] == "mixed"
    assert set(row["Etymology_Provenance"] for row in references.values()) <= {
        "", "source", "source-mapped", "jambu", "mixed", "none",
    }


def test_both_shackle_sources_use_cdial_phonetic_conversion_and_tags():
    with open("cldf/forms.csv", encoding="utf-8") as f:
        rows = [
            row for row in csv.DictReader(f)
            if row["Source"].split("[")[0] in {"shackle", "shackle-auto"}
        ]

    # The automatic reading now cites its pages: shackle-auto[p. 301].
    for row in rows:
        row["Source"] = row["Source"].split("[")[0]
    assert {row["Source"] for row in rows} == {"shackle", "shackle-auto"}
    pos_prefix = re.compile(
        r"^\((?:vt|vi|vs|m|f|n|adj|adv|pr|pron|ppn|pp|num|cj|conj|intj|ger|inf)\)\s"
    )
    assert all(not pos_prefix.match(row["Gloss"]) for row in rows)
    assert any("ʰ" in row["Form"] for row in rows if row["Source"] == "shackle")
    assert any("ʰ" in row["Form"] for row in rows if row["Source"] == "shackle-auto")
    assert not any("ħ" in row["Form"] for row in rows)


def test_shina_etymologisers_target_indo_aryan_not_indo_iranian():
    reviews = [
        "data/other/forms/raw_data/northern_shina_database_etymologies.csv",
        "data/other/forms/raw_data/schmidt_shina_database_etymologies.csv",
    ]
    for filename in reviews:
        with open(filename, encoding="utf-8") as f:
            accepted = [
                row for row in csv.DictReader(f) if row["Decision"] == "yes"
            ]
        assert accepted
        assert not any(row["Parameter_ID"].startswith("pii-") for row in accepted)

    with open("cldf/forms.csv", encoding="utf-8") as f:
        languages = {row["ID"]: row["Language_ID"] for row in csv.DictReader(f)}
    with open(reviews[1], encoding="utf-8") as f:
        schmidt = [row for row in csv.DictReader(f) if row["Decision"] == "yes"]
    aliases = form_aliases()
    assert {languages[aliases.get(row["Parameter_ID"], row["Parameter_ID"])] for row in schmidt} == {"Indo-Aryan"}


def test_duplicate_strand_oia_heads_are_merged_into_cdial():
    with open("data/strand_oia_redirects.csv", encoding="utf-8") as f:
        redirects = {
            row["Strand_ID"]: row["CDIAL_ID"]
            for row in csv.DictReader(f)
        }
    forms = unified_forms()

    assert redirects
    assert not set(redirects) & set(forms)
    assert set(redirects.values()) <= set(forms)
    for row in forms.values():
        assert row["Origin_ID"] not in redirects
        assert row["Borrowed_From"] not in redirects
        assert row["Variant_Of"] not in redirects
        assert row["Redirect"] not in redirects


def test_nuristani_group_heads_and_attestations_stand_under_cdial():
    from edges_util import aligned_parent, load_edges, rank1_map

    with open("data/nuristani_borrowings.csv", encoding="utf-8") as f:
        borrowings = {
            row["Proto_Nuristani_ID"]: row["Indo_Aryan_ID"]
            for row in csv.DictReader(f)
        }
    forms = unified_forms()
    aliases = form_aliases()
    def canonical(i):
        i = aliases.get(i, i)
        while forms[i]["Redirect"]:
            i = forms[i]["Redirect"]
        return i

    borrowings = {aliases.get(n, n): canonical(ia) for n, ia in borrowings.items()}

    wanted = set(borrowings)
    wanted.update(
        canonical for legacy, canonical in aliases.items()
        if legacy.startswith("n2571-") and canonical in forms
    )
    rank1 = rank1_map(load_edges())
    language = {entry_id: row["Language_ID"] for entry_id, row in forms.items()}
    origin = {entry_id: aligned_parent(rank1, language, entry_id) for entry_id in wanted}

    for nuristani, indo_aryan in borrowings.items():
        assert origin[nuristani] == indo_aryan
    for descendant in wanted - set(borrowings):
        assert origin[descendant] == borrowings[aliases.get("n2571", "n2571")]
