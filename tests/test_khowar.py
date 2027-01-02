import csv
import importlib.util
import sys
from collections import Counter
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "data/other/forms/raw_data/khowar.py"
SPEC = importlib.util.spec_from_file_location("khowar_extractor", SCRIPT)
khowar = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = khowar
SPEC.loader.exec_module(khowar)


def test_turner_reference_pattern_handles_dictionary_notation():
    text = "[< Skt. (M:1973) (T9170) (T11334)] and (< Skt. T9360 √BHAJ2)"
    assert khowar.TURNER_REFERENCE.findall(text) == ["9170", "11334", "9360"]


def test_headword_preserves_spaces_and_homonym_number():
    line = {
        "x0": 54.0,
        "text": "bar1 (n) ‘load’",
        "chars": [
            {"fontname": "ABC+Arial-BoldMT", "text": char}
            for char in "bar1"
        ]
        + [{"fontname": "ABC+Arial-ItalicMT", "text": "("}],
    }
    assert khowar._headword(line, 54) == "bar¹"

    line["text"] = "azgará korík (vtr) ‘to clear the throat’"
    line["chars"] = [
        {"fontname": "ABC+Arial-BoldMT", "text": char}
        for char in "azgarákorík"
    ] + [{"fontname": "ABC+Arial-ItalicMT", "text": "("}]
    assert khowar._headword(line, 54) == "azgará korík"


def test_headword_repairs_displaced_retroflex_dot_and_false_spaces():
    assert khowar._normalize_headword("acḥú") == "ac̣hú"
    assert khowar._normalize_headword("cọ cḥ ík") == "c̣oc̣hík"
    assert khowar._normalize_headword("bacạ́ c ̣") == "bac̣ác̣"
    assert khowar._normalize_headword("mucḳ") == "muc̣"
    assert khowar._normalize_headword("c̣enȷ̌ị́k") == "c̣enǰík"
    assert khowar._normalize_headword("ɫup korIk") == "ɫup korík"
    assert khowar._normalize_headword("pracγ̣ár") == "prac̣yár"


def test_gloss_accepts_source_typographical_quote_errors():
    assert khowar._gloss("x (n) ‘large falcon‘ {MAK}", "x") == "large falcon"
    assert khowar._gloss("x (vt) 'to lose something' {ZHD}", "x") == "to lose something"


def test_a_word_with_two_possible_origins_is_one_word():
    entry = khowar.Entry("baɫéik", 23, 10)
    entry.lines = [
        "baɫéik (vtr) ‘to overcome by force’ [< Skt. (T9170) (T11334)]"
    ]
    rows = []
    khowar._finish(entry, rows, {"9170", "11334"})
    # The first number is the origin, the second a parent, which the build gives the second rank.
    assert [(row[1], row[13]) for row in rows] == [("9170", "id:11334")]
    assert all(row[0] == "Kho" for row in rows)
    assert all(row[3] == "to overcome by force" for row in rows)
    assert all(not row[6] for row in rows)
    assert all(row[7] == "bashir2023[p. 23 (printed p. 10)]" for row in rows)
    assert all(len(row) == khowar.RICH_COLUMNS for row in rows)


def test_direct_donor_requires_a_form_and_unambiguous_language():
    assert khowar._direct_donor("x [< Ur. ghaṛī ‘watch, clock’]") == (
        "H", "ghaṛī", "watch, clock"
    )
    assert khowar._direct_donor("x [< Eng. ‘beam’]") == ("Eng", "beam", "")
    assert khowar._direct_donor("x [< Ar. ‘devil’]") is None
    assert khowar._direct_donor("x [< Ar., Prs., Ur. hukm ‘order’]") is None


def test_rich_rows_create_regional_variant_donor_and_derivation():
    entry = khowar.Entry("aldú", 20, 7, sequence=1)
    entry.lines = [
        "aldú /Other pronunc: aʋdú (in Laspur, IF)/ (adj) ‘taken’ "
        "[< Ur. aldū ‘taken’] {IF}"
    ]
    entry.bold_spans = [("aldú", False), ("aʋdú", True)]
    rows, dialects, audit = khowar.build_rows([entry], set())

    assert {item["Role"] for item in audit} == {"head", "variant"}
    assert "Kho-Bashir-place-laspur" in dialects
    assert "Kho-Bashir-place-balim" in dialects
    assert not any("src-if" in dialect for dialect in dialects)
    assert any(row[0] == "H" and row[14] == "source-form" for row in rows)
    assert any(row[11] and row[13] for row in rows)  # variant + derivation-parent keys
    assert any(row[12] for row in rows if row[2] == "aldú")  # donor key
    head = next(row for row in rows if row[2] == "aldú")
    assert "Inayatullah Faizi (IF)" in head[6]
    variant = next(row for row in rows if row[2] == "aʋdú")
    assert variant[0] in {"Kho-Bashir-place-laspur", "Kho-Bashir-place-balim"}


def test_speakers_share_place_dialects_and_remain_provenance():
    entry = khowar.Entry("x", 20, 7, sequence=1)
    entry.lines = ["x (n) ‘example’ {MNN, RKB, ZHD, TMF, TMFW}"]
    rows, dialects, audit = khowar.build_rows([entry], set())

    assert {row[0] for row in rows} == {
        "Kho-Bashir-place-zondrangram", "Kho-Bashir-place-zargarandeh"
    }
    assert set(dialects) == {
        "Kho-Bashir-place-zondrangram", "Kho-Bashir-place-zargarandeh"
    }
    assert all("Maula Nigah Nigah (MNN)" in row[6] for row in rows)
    assert all("Rahmat Karim Baig (RKB)" in row[6] for row in rows)
    assert all("Taj Muhammad Figar's wife (TMFW)" in row[6] for row in rows)
    assert audit[0]["Contributor_Codes"] == "MNN|RKB|ZHD|TMF|TMFW"


def test_generated_khowar_source_has_linked_and_unlinked_entries():
    source = Path(__file__).parents[1] / "data/other/forms/20260725-bashir-khowar.csv"
    if not source.exists():
        return
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert len(rows) > 3000
    assert sum(bool(row[1]) for row in rows) > 200
    assert any(not row[1] for row in rows)
    assert all(row[7].split("[", 1)[0] == "bashir2023" for row in rows)
    assert all(len(row) == khowar.RICH_COLUMNS for row in rows)
    assert sum("[p. " in row[7] for row in rows) > 3000
    assert any(row[0].startswith("Kho-Bashir-place-") for row in rows)
    assert not any(row[0].startswith("Kho-Bashir-src-") for row in rows)
    assert any(row[11] for row in rows)  # alternate pronunciations
    assert any(row[13] for row in rows)  # derivational parents
    assert not any("unresolved Turner" in row[6] for row in rows)

    source_keys = Path(__file__).parents[1] / "cldf/form-source-keys.csv"
    if source_keys.exists():
        with source_keys.open(encoding="utf-8", newline="") as stream:
            keys = [row["Source_Key"] for row in csv.DictReader(stream)]
        assert sum(
            ":attestation:dialect:Kho:Kho-Bashir-place-" in key for key in keys
        ) > 10000


def test_no_article_is_installed_once_per_origin():
    source = Path(__file__).parents[1] / "data/other/forms/20260725-bashir-khowar.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    words = Counter((row[0], row[2], row[3], row[10]) for row in rows)
    assert max(words.values()) == 1
    second = {row[2]: (row[1], row[13]) for row in rows
              if row[1] and not row[12] and row[13].startswith("id:")}
    assert second["aɫók"] == ("711", "id:1388") and second["ǰu"] == ("10489", "id:6648")
    assert second["puluík"] == ("8126", "id:8397|id:8761")
    assert len(second) == 43


def test_numbers_of_compounds_and_misprinted_numbers_do_not_reach_the_headword():
    def numbers(form, text):
        entry = khowar.Entry(form, 23, 10)
        entry.lines = [text]
        return khowar.turner_numbers(entry)

    assert numbers("brik", "brik (vi) ‘to die’ [< Skt. (T10383)] bríu ‘dead’ [< Skt. (T10278)]") == ["10383"]
    assert numbers("phyu", "phyu (n) ‘shoulder blade’ [< Skt. (T12839)]") == ["13839"]
    assert numbers("huy", "huy (n) ‘a call to someone’ [< Skt. (T2468)]") == []
    assert numbers("gal", "gal (n) ‘x’ [< Skt. (T12839)]") == ["12839"]

    source = Path(__file__).parents[1] / "data/other/forms/20260725-bashir-khowar.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        installed = {(row[2], row[1]) for row in csv.reader(stream)}
    headwords = {form for form, _ in installed}
    for (form, number), right in khowar.TURNER_CORRECTIONS.items():
        assert form in headwords and (form, number) not in installed
        assert not right or (form, right) in installed


def test_a_base_is_a_whole_word_of_the_note_on_the_formation():
    heads = {"par": "sound", "alík": "take", "nam": "name", "har": "each", "nan": "mother", "tat": "father", "kan": "tree"}

    def bases(note, word=""):
        return khowar._resolved_morph_parents([note], heads, "own", word)

    assert bases("perfective participle of alík ‘to take’", "aldú") == ["take"]
    assert bases("number name + suffix -ín", "čhor") == []
    assert bases("goóm ‘wheat’ + le- ‘harvest’", "goóm¹") == []
    # The note under 'mother' is about a compound further down, "parents", which names both parts.
    assert bases("compound: nan ‘mother’ + tat ‘father’", "nan") == []
    assert bases("compound: nan ‘mother’ + tat ‘father’") == ["mother", "father"]
    assert bases("kan ‘tree’ + cọ c-̣ ‘gnaw’", "c̣oc̣hík") == []


def test_homonyms_with_one_key_are_told_apart_by_the_word():
    first, second = khowar.Entry("nar¹", 101, 88, sequence=1), khowar.Entry("nar²", 101, 88, sequence=2)
    assert khowar._entry_key(first) == khowar._entry_key(second)
    assert khowar._references([first, second]) == [khowar._entry_key(first), f"{khowar._entry_key(first)}#nar²"]

    source = Path(__file__).parents[1] / "data/other/forms/20260725-bashir-khowar.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    first_word, meaning = {}, {}
    for row in rows:
        first_word.setdefault(row[10], row[2])
        meaning.setdefault((row[10], row[2]), row[3])

    def parents(word):
        keys = {row[13] for row in rows if row[2] == word}
        assert len(keys) == 1
        return [(name.partition("#")[2] or first_word[name.partition("#")[0]]) for name in keys.pop().split("|") if name]

    assert parents("narí") == parents("narkóku") == ["nar²"]  # 'male', 'rooster': not nar¹ 'mouth'
    assert parents("ǰoš dreék") == ["ǰoš²"]  # 'to feed livestock': 'fodder', not 'ten'
    assert parents("čhorín") == ["čhor"] and parents("čhor") == []  # 'set of four', "number name + suffix -ín"
    assert parents("γečodyák") == ["γeč", "dik"]  # 'dragonfly': 'eye' + 'strike'
    for row in rows:
        for name in [row[11], row[12], *row[13].split("|")]:
            key, _, word = name.partition("#")
            assert not name or name.startswith("id:") or (key in first_word and (not word or (key, word) in meaning))
