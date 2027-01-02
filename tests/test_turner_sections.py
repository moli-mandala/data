"""Words of other dictionaries stand in the section of Turner's entry that has them (turner_sections.py)."""

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import turner_sections  # noqa: E402
from compiled import _with_own_origin, awaits_rebuild  # noqa: E402
from test_section_addresses import NEW, built_sections  # noqa: E402
from turner_sections import FIELDS, TABLE, apply_to_build, credited, moves, read_choices  # noqa: E402


def word(ident, form, source="CDIAL", language="H"):
    return {"ID": ident, "Language_ID": language, "Form": form, "Source": source}


def link(child, parent, kind="reflex", rank="1"):
    return {"Child_ID": child, "Parent_ID": parent, "Kind": kind, "Rank": rank, "Pos": "", "Source": "", "Note": ""}


# Turner has būṭā 'small bush' under 9297-2 *būṭṭa, and būṛ under the headword.
TURNER = [word("t1", "būṭā"), word("t2", "būṛ")], [link("t1", "9297-2"), link("t2", "9297")]


def moved(words, links, choices=None, own=frozenset()):
    """Where the words go, without the name of who decided it."""
    settled, undecided = moves([*TURNER[0], *words], [*TURNER[1], *links], {key: (section, "claude") for key, section in (choices or {}).items()}, own)
    return {ident: section for ident, (section, _) in settled.items()}, undecided


def test_a_word_goes_to_the_section_where_turner_prints_it():
    words = [word("m1", "būṭā", "mcgregor[p. 747]"), word("m2", "būṛ", "mcgregor[p. 747]"), word("m3", "būṭī", "mcgregor[p. 747]")]
    assert moved(words, [link(w["ID"], "9297") for w in words]) == ({"m1": "9297-2"}, {})


def test_a_word_formed_from_the_headword_stays():
    words = [word(f"m{n}", "būṭā", "platts1884[p. 173]") for n in range(3)]
    assert moved(words, [link("m0", "9297", "derived"), link("m1", "9297", "component"), link("m2", "t1", "variant")]) == ({}, {})


def test_a_loan_from_sanskrit_stays_with_the_sanskrit_word():
    # Hindi kapāl is inherited from *kappāla in Turner, and borrowed from Sanskrit kapāla in McGregor.
    def place(main="kapā́la", section="*kappāla", kind="borrowed", in_turner="reflex", tags="noun m loanword loan:Sanskrit"):
        words = [word("2744", main), word("2744-4", section), word("t3", "kapāl"), word("m1", "kapāl", "mcgregor[p. 163]") | {"Tags": tags}]
        return moved(words, [link("t3", "2744-4", in_turner), link("m1", "2744", kind)])

    stays, moves_there = ({}, {}), ({"m1": "2744-4"}, {})
    assert place() == stays
    assert place(tags="noun m loanword") == stays                    # the lender is not named
    assert place(tags="noun m loanword loan:Hindi") == moves_there   # the inherited word of another language
    assert place(kind="reflex") == moves_there
    assert place(in_turner="borrowed") == moves_there
    assert place(section="kappāla") == moves_there
    assert place(main="*kapāla") == moves_there                      # not from Sanskrit in either case


def test_the_word_has_to_be_of_the_same_language_and_entry():
    words = [word("p1", "būṭā", "singh1895[p. 190]", "P"), word("m1", "būṭā", "mcgregor[p. 747]")]
    assert moved(words, [link("p1", "9297"), link("m1", "9298")]) == ({}, {})


def test_a_word_that_turner_has_under_the_headword_too_stays():
    words = [word("t3", "būṭā"), word("m1", "būṭā", "mcgregor[p. 747]")]
    assert moved(words, [link("t3", "9297"), link("m1", "9297")]) == ({}, {})


def test_the_first_of_turners_own_possibilities_counts():
    words = [word("t3", "būṭar"), word("m1", "būṭar", "mcgregor[p. 747]")]
    assert moved(words, [link("t3", "9297-3"), link("t3", "9297-4", rank="2"), link("m1", "9297")]) == ({"m1": "9297-3"}, {})


def test_a_link_that_names_a_section_stays():
    words = [word("m1", "būṭā", "mcgregor[p. 747]"), word("m2", "būṭā", "platts1884[p. 173]")]
    links = [link("m1", "9297-3"), link("m2", "9297"), link("m2", "9297-3", rank="2")]
    assert moved(words, links) == ({}, {})


def test_an_origin_that_jambu_gives_itself_stays():
    words = [word("m1", "būṭā", "mcgregor[p. 747]")]
    assert moved(words, [link("m1", "9297")], own={"m1"}) == ({}, {})


def test_a_word_in_two_sections_waits_for_a_choice():
    words = [word("t3", "būṭā"), word("m1", "būṭā", "mcgregor[p. 747]")]
    links = [link("t3", "9297-4"), link("m1", "9297")]
    key = ("9297", "H", "būṭā")
    assert moved(words, links) == ({}, {"m1": ["9297-2", "9297-4"]})
    assert moved(words, links, {key: "9297-4"}) == ({"m1": "9297-4"}, {})
    assert moved(words, links, {key: ""}) == ({}, {})                                    # it is another word


def test_a_choice_places_words_that_turner_does_not_print_and_his_own_without_a_number():
    words = [word("m1", "būṭiyā", "mcgregor[p. 747]"), word("t3", "būṭī"), word("m2", "būṭī", "mcgregor[p. 747]")]
    links = [link("m1", "9297"), link("t3", "9297"), link("m2", "9297")]
    assert moved(words, links) == ({}, {})
    choices = {("9297", "H", "būṭiyā"): "9297-2", ("9297", "H", "būṭī"): "9297-2"}
    assert moved(words, links, choices) == ({"m1": "9297-2", "t3": "9297-2", "m2": "9297-2"}, {})
    assert moved(words, links, choices, own={"m1", "t3"}) == ({"m2": "9297-2"}, {})
    assert moved(words, links, {("9297", "H", "būṛ"): ""}) == ({}, {})                   # his own word stays


def test_a_link_names_who_moved_it_behind_the_works():
    assert credited("", "CDIAL", "5777", "claude") == "CDIAL[5777];claude"
    assert credited("", "callewaert2009[p. 1456]", "11739", "claude") == "callewaert2009[p. 1456];CDIAL[11739];claude"
    assert credited("platts1884[p. 300];CDIAL[5777]", "platts1884[p. 300]", "5777", "claude") == "platts1884[p. 300];CDIAL[5777];claude"
    assert credited("CDIAL[5777];claude", "mcgregor[p. 440]", "5777", "claude") == "CDIAL[5777];claude"


def test_the_build_rewrites_the_first_link_alone(tmp_path):
    (tmp_path / "data/cdial").mkdir(parents=True)
    edges = tmp_path / "edges.csv"
    links = [*TURNER[1], link("m1", "9297"), link("m1", "9297", "reflex", "2") | {"Note": "review:old"}, link("m2", "9297")]
    with edges.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(links[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(links)
    forms = [*TURNER[0], word("m1", "būṭā", "mcgregor[p. 747]"), word("m2", "būṭā", "platts1884[p. 173]"), word("9297-2", "*būṭṭa")]
    choices(tmp_path, "9297,H,būṛ,9297-2,by the sound laws,claude")
    assert apply_to_build(forms, edges, {"m2"}, tmp_path) == ({"m1": ("9297-2", ""), "t2": ("9297-2", "claude")}, {})
    with edges.open(encoding="utf-8", newline="") as handle:
        assert list(csv.DictReader(handle)) == [
            links[0], link("t2", "9297-2") | {"Source": "CDIAL[9297];claude"}, link("m1", "9297-2"), links[3], links[4]]
    with pytest.raises(ValueError, match="do not exist"):
        apply_to_build(forms[:-1], edges, frozenset(), tmp_path)


# ---------------------------------------------------------------- the exceptions


def choices(tmp_path, *rows):
    path = tmp_path / TABLE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([",".join(FIELDS), *rows]) + "\n", encoding="utf-8")
    return read_choices(tmp_path)


def test_the_table_of_exceptions(tmp_path):
    assert read_choices(tmp_path) == {}
    assert choices(tmp_path, "8205,B,pĩpul,,the fig tree,claude", "774,Si,vaḷa,774-2,two sections,claude") == {
        ("8205", "B", "pĩpul"): ("", "claude"), ("774", "Si", "vaḷa"): ("774-2", "claude")}
    for rows in (["774,Si,vaḷa,774-2,,claude"], ["774,Si,vaḷa,775-2,why,claude"], ["774,Si,vaḷa,,why,claude"] * 2):
        with pytest.raises(ValueError):
            choices(tmp_path, *rows)


# ---------------------------------------------------------------- the built tables


def tables():
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        forms = [{field: row[field] for field in ("ID", "Language_ID", "Form", "Source", "Tags")} for row in csv.DictReader(handle) if row["Source"]]
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        return forms, [edge for edge in csv.DictReader(handle) if edge["Kind"] in turner_sections.KINDS and edge["Parent_ID"][0].isdigit()]


def test_the_tables_have_each_word_under_its_section():
    if awaits_rebuild("The words of Turner's sections", NEW, built_sections()):
        return
    forms, edges = tables()
    chosen = read_choices(ROOT)
    left, undecided = moves(forms, edges, chosen, _with_own_origin())
    words = {row["ID"]: (row["Language_ID"], row["Form"].strip().strip("-°")) for row in forms}
    his = {row["ID"] for row in forms if row["Source"].startswith("CDIAL")}
    placed, back, chosen_words = set(), [], {key: [] for key in chosen}
    for edge in edges:
        place, child = turner_sections.PLACE.fullmatch(edge["Parent_ID"]), edge["Child_ID"]
        if place and child in words and child not in his:
            placed.add(child)
        key = (place[1], *words[child]) if place and edge["Rank"] == "1" and child in words else None
        # A word of Turner's own stands where he prints it, unless the link says that somebody moved it.
        if key in chosen and (child not in his or edge["Source"].endswith(";" + chosen[key][1])):
            chosen_words[key].append(child)
            edge = edge | {"Parent_ID": place[1]}
        back.append(edge)
    # Some words wait for the next rebuild, where a choice or a correction is newer than the tables. Others, mostly of a new
    # dictionary, could go to two sections and stay with the whole entry until the table of exceptions has them.
    assert len(left) + len(undecided) < len(placed) / 100, [*left, *undecided][:20]
    # Nearly all choices are needed: if their words hung on the whole entry, they would not find their place without them.
    # (One has no use any more when its words get their origin elsewhere.)
    alone, waiting = moves(forms, back, {})
    idle = [key for key, (section, _) in chosen.items()
            if all(word not in waiting and alone.get(word, ("",))[0] == section for word in chosen_words[key])]
    assert len(idle) < len(chosen) / 20, idle[:20]
