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
from assign_form_ids import fingerprint, mint_id  # noqa: E402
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
OLD = PARROT | {"Form": "*pōppaṭṭa", "Stage": "MIA"}  # with a reconstructed ancestor
LINKS = [{"Child_ID": "f_m", "Parent_ID": "j1", "Kind": "reflex", "Rank": "1"},
         {"Child_ID": "f_g", "Parent_ID": "f_base", "Kind": "variant", "Rank": "1"},
         {"Child_ID": "f_k", "Parent_ID": "7748", "Kind": "reflex", "Rank": "2"},
         {"Child_ID": "f_else", "Parent_ID": "7748", "Kind": "reflex", "Rank": "1"}]


def link(word, **other):
    return {"Form_ID": word, "Etymon_ID": "j1", "Kind": "reflex", "Rank": "1", "Status": "accepted",
            "Source": "claude-opus-5-6", "Notes": " ".join(WORDS[word]), **other}


def write_forms(rows):
    write(C.ROOT / "cldf/forms.csv", ["ID", "Language_ID", "Form", "Original", "Status"], rows)


def write_links(rows):
    write(C.ROOT / "cldf/edges.csv", ["Child_ID", "Parent_ID", "Kind", "Rank"], rows)


def write_registry(rows=()):
    write(C.ROOT / "data/form-identities.csv", ["Form_ID", "Source_Key", "Language_ID"], rows)


def write_source(name, *rows):
    """A file in data/other, which has no line of column names."""
    path = C.ROOT / "data/other" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def parrot_of(language, original, key):
    return [language, "", original, "parrot", "", "", "", "birds2027[p. 1]", "", "", key, "", "", "", ""]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A folder with one sound batch, and a function that writes another one over it."""
    def batch(sets=(PARROT,), words=tuple(map(link, WORDS)), name="birds"):
        write(tmp_path / f"{name}.csv", C.FIELDS, sets)
        write(tmp_path / f"{name}-words.csv", links.FIELDS, words)

    (tmp_path / "cldf").mkdir()
    (tmp_path / "cldf/sources.bib").write_text("@misc{claude-opus-5-6,\n}\n", encoding="utf-8")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.setattr(C, "FOLDER", tmp_path)
    (tmp_path / "data").mkdir()
    write_forms(TABLE)
    write_links(LINKS)
    write_registry()
    monkeypatch.setattr(links, "assignment_files", C.word_files)
    batch()
    return batch


def test_the_files_are_sound():
    assert C.problems() == []


def test_a_sound_batch(folder):
    assert C.problems() == []


@pytest.mark.parametrize("row, name, tag, begins", [
    (PARROT, "popaṭ", "not-reconstructed", "The same"),
    (OLD, "*pōppaṭṭa", "jambu-reconstruction", "Reconstructed for Middle Indo-Aryan with Jambu's sound laws. The same"),
    (OLD | {"Stage": "OIA"}, "*pōppaṭṭa", "jambu-reconstruction", "Reconstructed for Old Indo-Aryan with"),
    (OLD | {"Decision": "accepted"}, "*pōppaṭṭa", "jambu-reconstruction", "Reconstructed"),
    (OLD | {"Decision": "rejected"}, "popaṭ", "not-reconstructed", "The same"),
    (PARROT | {"Word": "khaṭṭana", "Word_Language": "Sk"}, "khaṭṭana", "not-reconstructed", "The same"),
    (PARROT | {"Word": "khaṭṭana", "Word_Language": "Sk", "Form": "khaṭṭana", "Stage": "OIA"}, "khaṭṭana", "",
     "Attested in Sanskrit. The same"),
    (PARROT | {"Language_ID": "PDr", "Form": "*pōpaṭ"}, "*pōpaṭ", "jambu-reconstruction", "The same"),
])
def test_the_ancestor_heads_the_set_and_its_page_names_the_stage(folder, row, name, tag, begins):
    folder([row])
    assert [(entry["Name"], entry["Tags"]) for entry in C.entries()] == [(name, tag)]
    [(number, _, kind, markup, text, source)] = C.texts()
    assert (number, kind, markup, source) == ("j1", "etymology", "markdown", "claude-opus-5-6")
    assert text.startswith(begins) and text.endswith("The same word in three languages.")


def test_the_sets_stand_in_the_order_of_their_numbers(folder):
    folder([PARROT | {"ID": "j10"}, PARROT | {"ID": "j2"}])
    assert [entry["ID"] for entry in C.entries()] == [text[0] for text in C.texts()] == ["j2", "j10"]


@pytest.mark.parametrize("row", [
    {"Word": "pōpaṭu", "Word_Language": "Pk", "Form": "pōpaṭu", "Stage": "MIA"},
    {"Word": "śúka", "Word_Language": "Sk", "Form": "śúka", "Stage": "OIA"},
    {"Form": "*jaṭā́ŋgʰr̩ḣ", "Stage": "OIA"},
    {"Form": "*gālʰaḍa", "Stage": "MIA"},
])
def test_an_ancestor_is_attested_or_has_a_star(folder, row):
    write_forms([row | {"Language_ID": "Pk"} if row["ID"] == "f_k" else row for row in TABLE])
    folder([PARROT | row], [link("f_m"), link("f_g"), link("f_k", Notes="Pk pōpaṭu")])
    assert C.problems() == []


@pytest.mark.parametrize("note", ["K popaṭu", "K pōpaṭu; pōpaṭ", "K pōpaṭu from Marathi"])
def test_a_source_may_correct_an_accent_of_a_word_or_give_it_more_spellings(folder, note):
    folder(words=[link("f_m"), link("f_g"), link("f_k", Notes=note)])
    assert C.problems() == []


@pytest.mark.parametrize("found, sets, words", [
    ("j1: given 2 times", [PARROT, PARROT], None),
    ("no number like j12", [PARROT | {"ID": "j01"}], None),
    ("Language_ID is neither", [PARROT | {"Language_ID": "M"}], None),
    ("is empty", [PARROT | {"Reason": ""}], None),
    ("has no partner", [PARROT | {"Reason": "From *\\*poppaṭṭa."}], None),
    ("without a star is no attested word", [OLD | {"Form": "pōppaṭṭa"}], None),
    ("without a star is no attested word", [OLD | {"Form": "popaṭ"}], None),
    ("without a star is no attested word",
     [PARROT | {"Word": "khaṭṭana", "Word_Language": "Sk", "Form": "khaṭṭana", "Stage": "MIA"}], None),
    ("Stage is OIA or MIA", [OLD | {"Stage": ""}], None),
    ("Stage is OIA or MIA", [OLD | {"Stage": "NIA"}], None),
    ("Stage is OIA or MIA", [PARROT | {"Stage": "MIA"}], None),
    ("Stage is OIA or MIA", [OLD | {"Language_ID": "PDr"}], None),
    ("letters that Jambu does not use", [OLD | {"Form": "*ḍhaṅga"}], None),
    ("no such decision", [OLD | {"Decision": "yes"}], None),
    ("a decision without a Form", [PARROT | {"Decision": "accepted"}], None),
    ("j1: not in cldf/sources.bib", [PARROT | {"Source": "claude-opus-0"}], None),
    ("merged into a set that is merged itself",
     [PARROT, PARROT | {"ID": "j2", "Merged_Into": "j3"}, PARROT | {"ID": "j3", "Merged_Into": "j1"}], None),
    ("is none of the words of the set", [PARROT | {"Word_Language": "H"}], None),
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
    assert C.problems() == ["j1: M popaṭ is none of the words of the set"]


def test_a_spelling_variant_of_a_word_may_head_the_set(folder):
    folder([PARROT | {"Word": "pōppaṭṭu", "Word_Language": "K"}])
    write_forms([*TABLE, {"ID": "f_v", "Language_ID": "K", "Form": "pōppaṭṭu"}])
    variant = {"Child_ID": "f_v", "Kind": "variant", "Rank": "1"}
    write_links([*LINKS, variant | {"Parent_ID": "f_else"}])
    assert C.problems() == ["j1: K pōppaṭṭu is none of the words of the set"]
    write_links([*LINKS, variant | {"Parent_ID": "f_k"}])
    assert C.problems() == []


def test_a_word_joins_a_set_that_jambu_had_before(folder):
    joined = {"Form_ID": "f_h", "Etymon_ID": "f_e", "Kind": "reflex", "Rank": "1", "Status": "accepted",
              "Source": "claude-opus-5-6", "Notes": "H lahaṅgā"}
    folder(words=[*map(link, WORDS), joined])
    assert C.problems() == []


def test_a_word_that_has_left_the_tables_is_found(folder):
    write_forms([])
    assert "j1: f_m is no word of the tables" in C.problems()


@pytest.fixture
def newcomer(folder, monkeypatch):
    """The address of Sindhi popaṭu, the second word of a dictionary that came in after the last rebuild."""
    import source_files

    file = "data/other/forms/20270102-new.csv"
    monkeypatch.setattr(source_files, "appended_source_files", lambda: [file])
    write_source("forms/20270102-new.csv", parrot_of("S", "suo", "birds:1"), parrot_of("S", "popaṭu", "birds:2"))
    return mint_id(fingerprint({}, "birds:2"), "20270102-new-1", set())


def test_a_word_that_waits_for_the_next_rebuild_is_found_in_its_source(folder, newcomer):
    words = [link("f_m"), link("f_g", Form_ID=newcomer, Notes="S popaṭu")]
    folder(words=words)
    assert C.problems() == []
    folder([PARROT | {"Word": "pōpaṭu", "Word_Language": "S"}], words)  # Jambu's spelling is open until the rebuild
    assert C.problems() == []
    folder([PARROT | {"Word_Language": "K"}], words)
    assert C.problems() == ["j1: K popaṭ is none of the words of the set"]
    folder(words=[link("f_m"), link("f_g", Form_ID=newcomer, Notes="S suo")])
    assert C.problems() == [f"j1: {newcomer} is S popaṭu, and the note says 'S suo'"]


def test_a_source_word_of_a_loan_is_found_before_the_rebuild_too(folder):
    row = dict(Source="birds2027[p. 1]", Language_ID="H", Form="popaṭ", Gloss="parrot")
    write_source("params/20270102-new-donors.csv", ["loan-new-popat", "H", "popaṭ", "parrot", "birds2027[p. 1]"])
    address = mint_id(fingerprint(row), "loan-new-popat", set())
    folder(words=[link("f_m"), link("f_g", Form_ID=address, Notes="H popaṭ")])
    assert C.problems() == []


@pytest.mark.parametrize("note, problems", [
    ("K pōpaṭu", []), ("K papaṭu", []), ("K pipaṭu", ["j1: f_k is K papaṭu, and the note says 'K pipaṭu'"])])
def test_a_source_may_correct_a_word_after_the_last_rebuild(folder, note, problems):
    write_registry([{"Form_ID": "f_k", "Source_Key": "birds:3"}])
    write_source("forms/20270102-new.csv", parrot_of("K", "papaṭu", "birds:3"))
    folder(words=[link("f_m"), link("f_g"), link("f_k", Notes=note)])
    assert C.problems() == problems


@pytest.mark.parametrize("note, problems", [
    ("K popaṭu", []), ("K totā", []), ("K pipaṭu", ["j1: f_k is K totā, and the note says 'K pipaṭu'"])])
def test_a_word_without_a_key_may_get_another_spelling(folder, monkeypatch, note, problems):
    import assign_form_ids

    respellings = C.ROOT / "data/form-respellings.csv"
    write(respellings, ["Form_ID", "Original"], [{"Form_ID": "f_k", "Original": "totā"}])
    monkeypatch.setattr(assign_form_ids, "RESPELLINGS", [respellings])
    write_registry([{"Form_ID": "f_k", "Language_ID": "K"}])
    folder(words=[link("f_m"), link("f_g"), link("f_k", Notes=note)])
    assert C.problems() == problems


def test_a_set_that_takes_a_word_from_its_base_word_says_so(folder):
    assert C.replaced() == ["f_g leaves f_base (variant) for j1"]


@pytest.mark.parametrize("moves, problem", [
    ([dict(Etymon_ID="7749"), dict(Etymon_ID="7748", Rank="2")], None),
    ([dict(Notes="H lahangā < *laṅgʰaka"), dict(Form_ID="f_new", Notes="H popaṭ")], None),  # one waits for the next rebuild
    ([dict(Form_ID="f_k", Rank="2", Notes="K pōpaṭu")], None),                 # its first origin is the set
    ([dict(Notes="G lahaṅgā")], "f_h to 7748: this is H lahaṅgā, and the note says 'G lahaṅgā'"),
    ([dict(Source="claude-opus-0")], "f_h to 7748: not in cldf/sources.bib: 'claude-opus-0'"),
    ([dict(Rank="2")], "f_h to 7748: a second origin, and no file here names the first one"),
    ([dict(Form_ID="f_k", Notes="K pōpaṭu")], "f_k: 2 links of rank 1, and only the last one would count"),
])
def test_words_that_move_belong_to_no_set(folder, tmp_path, moves, problem):
    row = {"Form_ID": "f_h", "Etymon_ID": "7748", "Kind": "reflex", "Rank": "1", "Status": "accepted", "Source": "claude-opus-5-6",
           "Notes": "H lahaṅgā < *laṅgʰaka"}
    write(tmp_path / C.MOVED, links.FIELDS, [row | move for move in moves])
    assert C.problems() == [problem] * bool(problem)
    assert [path.name for path in C.set_files()] == ["birds-words.csv"]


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
