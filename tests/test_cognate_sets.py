"""Jambu's own cognate sets (data/cognate-sets, cognate_sets.py)."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sound_changes")]
import cognate_sets as C  # noqa: E402
import derive  # noqa: E402
import etymology_assignments as links  # noqa: E402
from tests.test_assign_form_ids import form, whole_step  # noqa: E402


def write(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


PARROT = dict(ID="j1", Language_ID="Indo-Aryan", Word="popaṭ", Word_Language="M", Gloss="parrot",
              Source="claude-opus-5-6", Reason="The same word in three languages.")
WORDS = {"f_m": ("M", "popaṭ"), "f_g": ("G", "popaṭ"), "f_k": ("K", "pōpaṭu")}
TABLE = [{"ID": word, "Language_ID": language, "Form": original, "Original": original}
         for word, (language, original) in WORDS.items()] + [
    {"ID": "f_e", "Language_ID": "Indo-Aryan", "Form": "lahaṁgā", "Status": "entry"},  # a set that Jambu had before
    {"ID": "f_h", "Language_ID": "H", "Form": "lahaṅgā"}]
LINKS = [{"Child_ID": "f_m", "Parent_ID": "j1", "Kind": "reflex", "Rank": "1"},
         {"Child_ID": "f_g", "Parent_ID": "f_base", "Kind": "variant", "Rank": "1"},
         {"Child_ID": "f_k", "Parent_ID": "7748", "Kind": "reflex", "Rank": "2"},
         {"Child_ID": "f_else", "Parent_ID": "7748", "Kind": "reflex", "Rank": "1"}]


def link(word, **other):
    return {"Form_ID": word, "Etymon_ID": "j1", "Kind": "reflex", "Rank": "1", "Status": "accepted",
            "Source": "claude-opus-5-6", "Notes": " ".join(WORDS[word]), **other}


def write_forms(rows):
    write(C.ROOT / "cldf/forms.csv", ["ID", "Language_ID", "Form", "Original", "Status"], rows)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A folder with one sound batch, and a function that writes another one over it."""
    def batch(sets=(PARROT,), words=tuple(map(link, WORDS)), name="birds"):
        write(tmp_path / f"{name}.csv", C.FIELDS, sets)
        write(tmp_path / f"{name}-words.csv", links.FIELDS, words)

    (tmp_path / "cldf").mkdir()
    write(tmp_path / "cldf/edges.csv", ["Child_ID", "Parent_ID", "Kind", "Rank"], LINKS)
    (tmp_path / "cldf/sources.bib").write_text("@misc{claude-opus-5-6,\n}\n", encoding="utf-8")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(C, "FOLDER", tmp_path)
    write_forms(TABLE)
    monkeypatch.setattr(links, "assignment_files", C.word_files)
    batch()
    return batch


def test_the_files_are_sound():
    assert C.problems() == []


def test_a_sound_batch(folder):
    assert C.problems() == []


@pytest.mark.parametrize("change, tag, name", [
    ({}, "not-reconstructed", "popaṭ"),
    ({"Form": "*poppaṭṭa"}, "not-reconstructed", "popaṭ"),
    ({"Form": "*poppaṭṭa", "Decision": "rejected"}, "not-reconstructed", "popaṭ"),
    ({"Form": "*poppaṭṭa", "Decision": "accepted"}, "jambu-reconstruction", "*poppaṭṭa"),
    ({"Word": "khaṭṭana", "Word_Language": "Sk"}, "", "khaṭṭana"),
])
def test_a_word_heads_a_set_until_an_old_form_is_accepted(folder, change, tag, name):
    folder([PARROT | change])
    assert [(entry["Name"], entry["Tags"]) for entry in C.entries()] == [(name, tag)]


def test_the_page_shows_the_reason_and_an_old_form_that_awaits_a_decision(folder):
    folder([PARROT | {"ID": "j10", "Form": "*poppaṭṭa", "Decision": "rejected"}, PARROT | {"ID": "j2", "Form": "*poppaṭṭa"}])
    assert C.texts() == [
        ["j2", 0, "etymology", "markdown", "Proposed old form: *\\*poppaṭṭa*. The same word in three languages.", "claude-opus-5-6"],
        ["j10", 0, "etymology", "markdown", "The same word in three languages.", "claude-opus-5-6"],
    ]


@pytest.mark.parametrize("found, sets, words", [
    ("j1: given 2 times", [PARROT, PARROT], None),
    ("no number like j12", [PARROT | {"ID": "j01"}], None),
    ("Language_ID is neither", [PARROT | {"Language_ID": "M"}], None),
    ("is empty", [PARROT | {"Reason": ""}], None),
    ("has no partner", [PARROT | {"Reason": "From *\\*poppaṭṭa."}], None),
    ("no star", [PARROT | {"Form": "poppaṭṭa"}], None),
    ("no such decision", [PARROT | {"Form": "*poppaṭṭa", "Decision": "yes"}], None),
    ("a decision without an old form", [PARROT | {"Decision": "accepted"}], None),
    ("j1: not in cldf/sources.bib", [PARROT | {"Source": "claude-opus-0"}], None),
    ("merged into a set that is merged itself",
     [PARROT, PARROT | {"ID": "j2", "Merged_Into": "j3"}, PARROT | {"ID": "j3", "Merged_Into": "j1"}], None),
    ("heads the set and is none of its words", [PARROT | {"Word_Language": "H"}], None),
    ("f_k names no set", None, [link("f_m"), link("f_g"), link("f_k", Etymon_ID="j2")]),
    ("f_k names no set", None, [link("f_m"), link("f_g"), link("f_k", Etymon_ID="f_h")]),
    ("f_k names no set", None, [link("f_m"), link("f_g"), link("f_k", Etymon_ID="7748")]),
    ("is M popaṭ, and the note says", None, [link("f_m", Notes="G popaṭ"), link("f_g"), link("f_k")]),
    ("f_k: not in cldf/sources.bib", None, [link("f_m"), link("f_g"), link("f_k", Source="")]),
    ("words of 1 language", None, [link("f_m"), link("f_g", Status="rejected"), link("f_k", Rank="2")]),
    ("f_g: 2 links of rank 1", None, [link("f_m"), link("f_g"), link("f_g"), link("f_k")]),
])
def test_the_check_finds_every_mistake(folder, found, sets, words):
    folder(sets or [PARROT], words or [link(word) for word in WORDS])
    assert any(found in problem for problem in C.problems()), C.problems()


def test_the_build_takes_the_head_as_it_is_so_it_needs_the_spelling_of_jambu(folder):
    write_forms([{**row, "Form": row["Form"].replace("ṭ", "t")} for row in TABLE])
    assert C.problems() == ["j1: M popaṭ heads the set and is none of its words"]


def test_a_word_joins_a_set_that_jambu_had_before(folder):
    joined = {"Form_ID": "f_h", "Etymon_ID": "f_e", "Kind": "reflex", "Rank": "1", "Status": "accepted",
              "Source": "claude-opus-5-6", "Notes": "H lahaṅgā"}
    folder(words=[*map(link, WORDS), joined])
    assert C.problems() == []


def test_a_word_that_has_left_the_tables_is_found(folder):
    write_forms([])
    assert "j1: f_m is no word of the tables" in C.problems()


def test_a_set_that_takes_a_word_from_its_base_word_says_so(folder):
    assert C.replaced() == ["f_g leaves f_base (variant) for j1"]


def test_a_word_stays_in_the_file_of_its_set(folder, monkeypatch):
    resolver = type("Resolver", (), {"path_for": lambda self, word: links.CDIAL_SIDECAR})()
    rows = links.read_assignments()
    assert len(rows) == 3 and links._misfiled(rows, resolver) == []


def test_the_number_of_a_merged_set_leads_to_the_entry_that_has_its_words(folder, tmp_path, monkeypatch):
    sets = [PARROT | {"Merged_Into": "d4"}, PARROT | {"ID": "j2"}]
    folder(sets)
    assert ([entry["ID"] for entry in C.entries()], len(C.texts())) == (["j2"], 1)

    rows = [form(number, "popaṭ", relation="") | dict(Language_ID=language, Status="entry", Source=source, Redirect="")
            for number, language, source in (("d4", "PDr", "dedr"), ("j2", "Indo-Aryan", "claude-opus-5-6"))]
    build = tmp_path / "build"
    build.mkdir()
    run = whole_step(build, monkeypatch, rows, [], {})
    assert run() == (["d4", "j2"], {"j1": "d4"})


def test_no_sound_law_is_tried_on_a_cited_word(tmp_path):
    words, edges = tmp_path / "forms.csv", tmp_path / "edges.csv"
    write(words, ["ID", "Language_ID", "Form", "Gloss", "Tags", "Source"], [
        {"ID": "j1", "Language_ID": "Indo-Aryan", "Form": "popaṭ", "Tags": "not-reconstructed"},
        {"ID": "14024", "Language_ID": "Indo-Aryan", "Form": "hásta"},
        {"ID": "parrot", "Language_ID": "G", "Form": "popaṭ"}, {"ID": "hand", "Language_ID": "G", "Form": "hāth"}])
    write(edges, ["Child_ID", "Parent_ID", "Kind", "Rank"], [
        {"Child_ID": "parrot", "Parent_ID": "j1", "Kind": "reflex", "Rank": "1"},
        {"Child_ID": "hand", "Parent_ID": "14024", "Kind": "reflex", "Rank": "1"}])
    assert [word[0] for word in derive.load_inputs(words, edges)[0]] == ["hand"]
