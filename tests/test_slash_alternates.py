"""Slash-listed alternates become separate forms (YAML `forms.slash_alternates`).

SSNP survey cells such as ``ser / sɪr`` or ``kʌpɑl / sor`` give two responses for one prompt, and
nured writes word-level alternates (``vr̆ẽč ku-/bu-``). make_cldf.py expands them into one row
per alternate; Original keeps the whole source cell, the first alternate keeps the cell's
positional id, and later alternates take non-consuming ``<id>.<n>`` ids (plus a stable
``:variant:<n>`` child key when the source has record keys).
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

import form_corrections
from alternates import look_alike

ROOT = Path(__file__).resolve().parents[1]
SSNP = "data/other/forms/20260725-ssnp.csv"
BUNDELI = "data/other/forms/20230522-bundeli.csv"
NURED = "data/other/forms/20260818-nured-org.csv"


@pytest.fixture(scope="module")
def make_cldf():
    import make_cldf as module

    return module


def test_expansion_rules(make_cldf):
    expand = make_cldf.expand_slash_alternates
    assert expand("ser / sɪr") == ["ser", "sɪr"]
    assert expand("ʌŋgui k / ɑŋguɽ") == ["ʌŋgui k", "ɑŋguɽ"]
    assert expand("a / b / c") == ["a", "b", "c"]
    assert expand("wʌr / dʌrwɑzʌ / wʌr") == ["wʌr", "dʌrwɑzʌ"]
    assert expand("tʌpeo /gʌrʌm") == ["tʌpeo", "gʌrʌm"]
    # an unspaced slash alternates the one word that carries it
    assert expand("jʌɳɑ/gʌriɑlɑ") == ["jʌɳɑ", "gʌriɑlɑ"]
    assert expand("vr̆ẽč ku-/bu-") == ["vr̆ẽč ku-", "vr̆ẽč bu-"]
    assert expand("púċën̆ tẽ/tavë̃") == ["púċën̆ tẽ", "púċën̆ tavë̃"]
    # an ending-only alternative (nured's feminine -i) cannot be spelled out: no extra row
    assert expand("malín̆/-i") == ["malín̆"]
    assert expand("puṇḍrë́/-í") == ["puṇḍrë́"]
    # a dangling separator is dropped; slash-free forms are untouched
    assert expand("ke kʊder/") == ["ke kʊder"]
    assert expand("kʌpɑl") == ["kʌpɑl"]


def test_a_slash_between_whole_forms(make_cldf):
    """`slash_alternates: whole`: the principal parts of Cheung's Iranian verbs"""
    def expand(form):
        return make_cldf.expand_slash_alternates(form, whole=True)

    assert expand("bastan/band-") == ["bastan", "band-"]
    assert expand("poy-/poyta/póyna/póyak") == ["poy-", "poyta", "póyna", "póyak"]
    # the second stem takes a prefix; it is no ending of the first
    assert expand("bärd-/-bär") == ["bärd-", "-bär"]
    # a phrase on each side, not two words for one place in a phrase
    assert expand("å:rɛm tʃi:n/å:r ɛtʃi:n-") == ["å:rɛm tʃi:n", "å:r ɛtʃi:n-"]
    assert expand("pez-/pez-") == ["pez-"]
    assert expand("band-") == ["band-"]


def test_a_mistyped_setting_stops_the_build(tmp_path):
    import source_meta

    path = tmp_path / "20990101-x.yaml"
    path.write_text("sources: {x: {forms: {slash_alternates: hole}}}\n", encoding="utf-8")
    with pytest.raises(source_meta.SourceMetaError, match="slash_alternates"):
        source_meta.SourceMeta([path])


def test_only_declared_sources_split_slashes():
    import source_meta

    meta = source_meta.load()
    assert meta.file_flag(SSNP, "forms", "slash_alternates") is True
    assert meta.flag("nured", "forms", "slash_alternates") is True
    declared = {stem for stem, block in meta.files.items()
                if block.get("forms", {}).get("slash_alternates")}
    declared |= {key for key, block in meta.sources.items()
                 if block.get("forms", {}).get("slash_alternates")}
    assert declared == {
        "20260725-ssnp", "nured", "cheung2007ediv", "20230522-bundeli", "hallberg1992pashto",
        "kim-kim-ahmad-sangma2010santali-cluster", "kim-kim-sangma-ahmad2011tripura", "kim-kim2008meitei",
        "kim-kim-sangma2012garo", "kim-ahmad-kim-sangma2011kurux", "brightbill-kim-kim2007warjaintia",
        "kim-ahmad-kim-sangma2011kochbd", "koshy2022bagheli", "varkey-vunnamatla2018bareli",
        "kim-kim2008bishnupriya", "kim-roy-sangma2011kukichin", "webster2022north-gorkha",
        "bhattacharya1957", "mundlay1996", "nagaraja2014", "vunnamatla-john-samuvel2012nimadi",
        "census2023himachal", "census2011rajasthan", "census2023jharkhand", "census2020bihar", "census2012sikkim2",
    }
    assert meta.flag("cheung2007ediv", "forms", "slash_alternates") == "whole"


def test_ssnp_alternates_are_rows_and_keep_positional_ids(make_cldf):
    with (ROOT / SSNP).open(encoding="utf-8", newline="") as stream:
        raw = list(csv.reader(stream))
    rows, _ = make_cldf.parse_file(SSNP, errors=io.StringIO(), file_num="F", param_counter={})
    expected_extra = sum(len(make_cldf.expand_slash_alternates(r[2])) - 1 for r in raw)
    assert sum("/" in r[2] for r in raw) == 936
    assert expected_extra == 965
    assert len(rows) == len(raw) + expected_extra
    assert len({row.id for row in rows}) == len(rows)
    # every source record keeps the positional id it had before alternates were split
    mains = [row for row in rows if "." not in row.id]
    assert [row.id for row in mains] == [f"F-{n}" for n in range(len(raw))]
    assert [row.old_form for row in mains] == [r[2] for r in raw]
    # later alternates come after the file's ordinary rows and point at their first alternate
    assert all("." not in row.id for row in rows[: len(raw)])
    by_id = {row.id: row for row in rows}
    alternates = rows[len(raw):]
    for row in alternates:
        main_id, number = row.id.rsplit(".", 1)
        main = by_id[main_id]
        answers = make_cldf.expand_slash_alternates(main.old_form)
        # "kʌpɑl / sor" 'head' are two words, and only a spelling of the first may share its origin
        assert row.variant_of == (main.id if look_alike(answers[0], answers[int(number) - 1]) else "")
        assert row.old_form == main.old_form and row.source == main.source
        assert row.gloss == main.gloss and row.lang == main.lang
    # the cell from analysis.md: Goj 'ser / sɪr' at TSW, item 2
    cell = [row for row in rows if row.old_form == "ser / sɪr" and "location TSW, item 2]" in row.source]
    assert [(row.form, row.ipa) for row in cell] == [("ser", "ser"), ("sir", "sɪr")]
    assert cell[1].variant_of == cell[0].id
    kho = [row for row in rows if row.old_form == "kʌpɑl / sor" and "location KTR" in row.source]
    assert [(row.form, row.variant_of) for row in kho] == [("kapāl", ""), ("sor", "")]
    assert sum(bool(row.variant_of) for row in alternates) == 416


def test_meanings_in_the_order_of_the_forms_are_given_out_one_by_one(make_cldf):
    """The Bundeli prompts name two forms, "he hears / he heard", and so do the answers (`gloss.parallel`)."""
    with (ROOT / BUNDELI).open(encoding="utf-8", newline="") as stream:
        raw = list(csv.reader(stream))
    rows, _ = make_cldf.parse_file(BUNDELI, errors=io.StringIO(), file_num="F", param_counter={})
    pairs = [r for r in raw if "/" in r[2]]
    assert all(len(r[2].split(" / ")) == len(r[3].split(" / ")) for r in pairs)
    # eight cells print the same form for both meanings, which stays one word, and two cells have three forms
    assert len(pairs) == 506 and len(rows) == len(raw) + 506 - 8 + 2
    assert [row.gloss for row in rows if row.old_form == "bʰukʰosɛ / bʰukʰosɛ"] == ["he is hungry / he was hungry"]
    assert not any("/" in row.form for row in rows)
    hear = {row.gloss: row for row in rows if row.lang == "bundeli_kaliputra" and row.gloss in {"he hears", "he heard"}}
    assert (hear["he hears"].form, hear["he heard"].form) == ("sūnrao", "sūnlav")
    # a form of the past is no variant of the present, and no other word spelled like it is folded with it
    assert not any(row.variant_of for row in hear.values()) and all(row.separated for row in hear.values())
    assert hear["he heard"].id == hear["he hears"].id + ".2"
    # three forms: two for the present and one for the past
    burn = [(row.form, row.gloss) for row in rows if row.lang == "bundeli_sakera" and "burn" in row.gloss]
    assert burn == [("barat", "it burns"), ("barao", "it burns"), ("bargav", "it burned")]
    # an answer without a second form keeps the whole prompt
    assert any(row.gloss == "evening/afternoon" for row in rows)


@pytest.mark.parametrize("stem, cells, more, variants", [
    ("20260828-ssnp04", 637, 672, 246),
    ("20260813-santali-cluster", 63, 63, 0),
    ("20260826-sil-tripura", 38, 38, 13),
    ("20260826-sil-garobd", 32, 32, 20),
    ("20260828-sil-meitei", 35, 35, 12),
    ("20260813-north-gorkha", 45, 45, 6),
])
def test_two_answers_in_one_cell_are_two_words(make_cldf, stem, cells, more, variants):
    path = ROOT / f"data/other/forms/{stem}.csv"
    left_out = {key for key, item in form_corrections.load().items() if item.action == "drop"}
    with path.open(encoding="utf-8", newline="") as stream:
        raw = [row for row in csv.reader(stream) if row[10] not in left_out]
    assert sum("/" in r[2] for r in raw) == cells
    rows, _ = make_cldf.parse_file(str(path.relative_to(ROOT)), errors=io.StringIO(), file_num="F", param_counter={})
    assert len(rows) == len(raw) + more and not any("/" in row.form for row in rows)
    assert sum(bool(row.variant_of) for row in rows if "." in row.id) == variants


def test_nured_word_alternates_get_stable_child_keys(make_cldf):
    rows, _ = make_cldf.parse_file(NURED, errors=io.StringIO(), file_num="N", param_counter={})
    by_key = {row.entry_key: row for row in rows}
    assert len(by_key) == len(rows) == 265
    sell = by_key["nured:1318:form:2"]
    sold = by_key["nured:1318:form:2:variant:2"]
    assert (sell.form, sold.form) == ("vr̆ẽc ku-", "vr̆ẽc bu-")
    assert sold.variant_of_key == "nured:1318:form:2" and sold.variant_of == sell.id
    assert sold.id == f"{sell.id}.2" and sold.old_form == sell.old_form == "vr̆ẽč ku-/bu-"
    assert by_key["nured:1403:form:4:variant:2"].form == "púċën̆ tavë̃"
    # ending-only alternatives: the masculine citation form only, Original intact
    white_faced = by_key["nured:263:form:11"]
    assert (white_faced.form, white_faced.old_form) == ("malín̆", "malín̆/-i")
    assert not any("/" in row.form for row in rows)


def test_compiled_alternates_keep_the_cell_identity():
    """After the build the first alternate keeps the cell's durable id (and its curated
    etymology); the later alternate is a new node with the same Original and site tag."""
    from compiled import curated_links, links_of

    csv.field_size_limit(2**31 - 1)
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as stream:
        cell = [row for row in csv.DictReader(stream)
                if row["Original"] == "ser / sɪr" and "location TSW, item 2]" in row["Source"]]
    assert [(row["ID"], row["Form"]) for row in cell] == [
        ("f_5ms6sn2vha7tg", "ser"), (cell[1]["ID"], "sir")]
    # The second word does not take the origin of the first. It has one only where it was given one of its own.
    links = {(link["Parent_ID"], link["Kind"]) for link in links_of(cell[1]["ID"])}
    assert links <= curated_links(cell[1]["ID"])
    assert cell[0]["Status"] == "" and cell[1]["Status"] == ("" if links else "unlinked")
    assert cell[0]["Tags"] == cell[1]["Tags"] == "dialect:Goj:SSNP-gojri-TSW:Ragushu"
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as stream:
        parents = [row for row in csv.DictReader(stream) if row["Child_ID"] == "f_5ms6sn2vha7tg"]
    assert [(row["Kind"], row["Rank"]) for row in parents] == [("reflex", "1")]
