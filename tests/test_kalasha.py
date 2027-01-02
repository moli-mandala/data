import csv
import importlib.util
import sys
import unicodedata
from pathlib import Path

from segments import Tokenizer

from compiled import home, word_ids

DATA_DIR = Path(__file__).parents[1]
sys.path.insert(0, str(DATA_DIR))
from utils import mapping  # noqa: E402


SCRIPT = DATA_DIR / "data/other/forms/raw_data/kalasha.py"
PROFILE = DATA_DIR / "conversion/kalasha.txt"
SPEC = importlib.util.spec_from_file_location("kalasha_extractor", SCRIPT)
kalasha = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = kalasha
SPEC.loader.exec_module(kalasha)


def test_legacy_sil_headword_decoding():
    assert kalasha.decode_legacy("a5stru") == "ástru"
    assert kalasha.decode_legacy("a}i") == "aši"
    assert kalasha.decode_legacy("a}raphŒ‡") == "ašraphí"
    assert kalasha.decode_legacy("aST") == "aṣṭ"
    assert kalasha.decode_legacy("a43%") == "ạ̃́"
    assert kalasha.decode_legacy("c4hir") == "čhir"
    assert kalasha.decode_legacy("Jac4") == "j̣ač"
    assert kalasha.decode_legacy("ch4et") == "čhet"


def test_legacy_sound_values_and_displaced_vowel_marks():
    assert kalasha.decode_legacy("aKgu5{i") == "aŋgúži"
    assert kalasha.decode_legacy("atik5") == "atík"
    assert kalasha.decode_legacy("citroy54ak") == "citrọ́yak"
    assert kalasha.decode_legacy("h|a54") == "hrạ́"


def test_kalasha_sound_profile_and_filename_routing():
    tokenizer = Tokenizer(PROFILE)
    converted = tokenizer("aŋgúži bačhọ́a j̣ač", column="IPA")
    assert converted.replace(" ", "").replace("#", " ") == "aŋgúźi baʦ̣ʰọ́a ʣ̣aʦ̣"
    assert mapping["kalasha"] == "kalasha"


def test_cdial_reference_pattern_rejects_uncertain_number():
    text = "Etym: aKkusa- ‘hook’ T-111?. Etym: astru- ‘tear’ T-919."
    assert kalasha.TURNER_REFERENCE.findall(text) == ["919"]
    assert kalasha.UNCERTAIN_TURNER_REFERENCE.findall(text) == ["111"]


def test_finish_keeps_linked_unlinked_and_uncertain_entries():
    linked = kalasha.Entry("ástru", "N", 41, 11, gloss=["Tears"])
    linked.text = ["Etym:", "asru-", "T-919."]
    rows = []
    kalasha._finish(linked, rows, {"919"})
    assert rows[0][:8] == [
        "bumb", "919", "ástru", "Tears", "", "",
        "",
        "trail-cooper1999[p. 41 (printed p. 11)]",
    ]
    assert len(rows[0]) == 15

    uncertain = kalasha.Entry("aŋgúži", "N", 38, 8, gloss=["Spatula"])
    uncertain.text = ["Etym:", "ankusa-", "T-111?."]
    kalasha._finish(uncertain, rows, {"111"})
    assert rows[-1][1] == "111"
    assert rows[-1][6] == ""
    assert "uncertain" in rows[-1][14]

    unlinked = kalasha.Entry("ajáp", "Adj", 31, 1, gloss=["Remarkable"])
    kalasha._finish(unlinked, rows, {"111", "919"})
    assert rows[-1][1] == ""
    assert not rows[-1][6].startswith("uncertain;")


def test_a_word_with_several_numbers_is_one_word():
    def finish(form, text, **metadata):
        entry, rows = kalasha.Entry(form, "N", 46, 16, gloss=["x"]), []
        entry.text = [text]
        kalasha._finish(entry, rows, {"997", "1351", "6970", "3208", "4857", "3717", "4008", "7914"}, metadata)
        return [(row[1], row[13], row[14]) for row in rows]

    assert finish("áya", "Etym: *aī- T-997; āryikā- T-1351.", parents=["e1"]) == [("997", "id:1351|e1", "")]
    # The parts of a compound.
    assert finish("narkụ̃́ku", "Etym: nára- T-6970; kukkuṭá- T- 3208.") == [("", "id:6970|id:3208", "compound")]
    # Only the second origin is doubtful, so the word is not.
    assert finish("cúnḍik", "Etym: cúṇṭati T-4857.3; *kṣundati T-3717?.") == [("4857", "id:3717", "")]
    # gatá- 'gone' is the origin of the past gáḷa, which has an article of its own.
    assert finish("parík", "Etym: gatá- T- 4008; páraiti T-7914.") == [("7914", "", "")]

    with (DATA_DIR / "data/other/forms/20260725-kalasha-trail-cooper.csv").open(encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    assert len({row[10] for row in rows}) == len(rows) == 6050
    installed = {(row[2], row[1]) for row in rows}
    for (form, number), right in kalasha.TURNER_CORRECTIONS.items():
        assert (form, number) not in installed and (not right or (form, right) in installed)
    compounds = {row[2]: row for row in rows if row[2] in kalasha.COMPOUNDS}
    assert set(compounds) == kalasha.COMPOUNDS
    assert all(not row[1] and row[13].count("id:") == 2 for row in compounds.values())


def test_structured_morphology_causative_loan_and_etymology():
    base = kalasha.Entry("dik", "V", 100, 70, key="e1")
    base.text = [
        "Caus: dek. Morph: di-k. From: Khowar. "
        "Etym: *dadāti ‘gives’ T-6152. Prdm: Class 1 (kárik)."
    ]
    causative = kalasha.Entry("dek", "V", 101, 71, key="e2")
    causative.text = []
    metadata = kalasha._metadata([base, causative])

    assert metadata["e1"]["borrowed_from_key"] == "tc-loan-Khowar"
    assert metadata["e1"]["etymology"].startswith("Trail & Cooper Etym: *dadāti")
    assert "Kalasha-class-1" in metadata["e1"]["tags"]
    assert metadata["e2"]["parents"] == ["e1"]
    assert "causative" in metadata["e2"]["tags"]


def test_explicit_dialect_variants_get_language_and_parent_keys():
    entry = kalasha.Entry("dur", "N", 200, 170, key="house", gloss=["House"])
    entry.text = ["Variant: han (Birir); grom (Urtsun)."]
    rows = kalasha._dialect_variants(entry, set(), {})

    assert [(row[0], row[2], row[11]) for row in rows] == [
        ("bir", "han", "house"),
        ("urt", "grom", "house"),
    ]
    assert all("dialect-variant" in row[14] for row in rows)


def test_posless_cross_reference_is_an_entry():
    line = [
        {"x0": 108.0, "x1": 137.0, "fontname": "X+SILDoulosNPBold", "size": 10,
         "text": "ane5na"},
        {"x0": 141.0, "x1": 170.0, "fontname": "X+RamnaKLS", "size": 14,
         "text": "urdu"},
        {"x0": 174.0, "x1": 188.0, "fontname": "X+TimesNewRoman,Italic", "size": 10,
         "text": "See"},
    ]
    assert kalasha._entry_start(line, 108) == ("anéna", "", 1)


def test_enriched_kalasha_cldf_graph_is_resolved():
    with (DATA_DIR / "cldf/forms.csv").open(encoding="utf-8") as stream:
        all_rows = list(csv.DictReader(stream))
    import sys as _sys
    _sys.path.insert(0, str(DATA_DIR))
    from edges_util import attach_legacy_graph
    attach_legacy_graph(all_rows, str(DATA_DIR / "cldf/edges.csv"))
    rows = [
        row for row in all_rows
        if any(source.strip().startswith("trail-cooper1999") for source in row["Source"].split(";"))
    ]
    by_id = {row["ID"]: row for row in all_rows}

    # These three tags were already explicit in the installed source, but were
    # discarded when attestations merged. Pin source witnesses and durable IDs.
    with (DATA_DIR / "data/other/forms/20260725-kalasha-trail-cooper.csv").open() as stream:
        raw_rows = list(csv.reader(stream))
    # What a row says arrives at its word. A cell with two forms ("bon, bond") gives two words, and neither has the
    # key of the row; a row that the tables do not know yet comes with the next build.
    words = word_ids()
    known = [raw for raw in raw_rows if raw[10] in words]
    assert len(known) > 5800
    for tag in ("dialect-variant", "loan-source", "morphology", "causative"):
        marked = {words[raw[10]] for raw in known if tag in raw[14].split()}
        assert marked and all(tag in by_id[word]["Tags"].split() for word in marked), tag
    assert all(by_id[words[raw[10]]]["Relation"] == "borrowed" for raw in known if raw[12])
    assert all(by_id[words[raw[10]]]["Etymology"] for raw in known if raw[9])
    restored = {
        "tc-entry-4881-variant-1": ("f_ceth7b4fie2qq", "šaŋ", "dialect-variant"),
        "tc-entry-4841-variant-1": ("f_junqvljh6sslg", "šel", "dialect-variant"),
        # 'Garden' is one word with "suddenly, quickly" in the tables until the rebuild that tells the two apart.
        "tc-entry-355": (words.get("tc-entry-355", "f_46hjyhky4llba"), "bak", "morphology"),
    }
    tokenizer = Tokenizer(PROFILE)
    normalize = lambda value: unicodedata.normalize("NFC", value)
    for key, (form_id, original, tag) in restored.items():
        witnesses = [raw for raw in raw_rows if raw[10] == key]
        assert len(witnesses) == 1
        raw = witnesses[0]
        assert raw[2] == original and tag in raw[14].split()
        actual = by_id[form_id]
        assert raw[7] in actual["Source"].split(";")
        assert normalize(original) in {normalize(value.strip()) for value in actual["Original"].split(";")}
        assert actual["Form"] == normalize(tokenizer(original, column="IPA").replace(" ", "").replace("#", " "))
        assert tag in actual["Tags"].split()
    assert {"dialect:Kal:bumb:Bumburet", "dialect:Kal:rumb:Rambur",
            "dialect:Kal:bir:Birir", "dialect:Kal:urt:Urtsun"} <= {
        tag for row in rows for tag in row["Tags"].split()
    }
    assert all(not row["Origin_ID"] or row["Origin_ID"] in by_id for row in rows)
    assert all(not row["Variant_Of"] or row["Variant_Of"] in by_id for row in rows)
    assert all(not row["Borrowed_From"] or row["Borrowed_From"] in by_id for row in rows)

    import sys as _sys
    _sys.path.insert(0, str(DATA_DIR))
    from edges_util import load_edges
    edges = [
        {"Child_ID": e["Child_ID"], "Parent_ID": e["Parent_ID"]}
        for e in load_edges(str(DATA_DIR / "cldf/edges.csv"))
        if e["Kind"] in ("component", "derived") or e["Rank"] != "1"
    ]
    source_ids = {row["ID"] for row in rows}
    source_edges = [
        edge for edge in edges
        if edge["Child_ID"] in source_ids or edge["Parent_ID"] in source_ids
    ]
    # The parts of compounds and derived words, and the second of two possible origins. An addendum of Turner's
    # that is joined with its article is no second origin beside it.
    stated = {(words[raw[10]], words.get(parent, home(parent.removeprefix("id:"))))
              for raw in known for parent in raw[13].split("|")
              if parent in words or parent.startswith("id:") and home(parent.removeprefix("id:")) != home(raw[1])}
    assert len(stated) > 200 and stated <= {(edge["Child_ID"], home(edge["Parent_ID"])) for edge in source_edges}
    assert all(edge["Child_ID"] in by_id and edge["Parent_ID"] in by_id for edge in source_edges)
