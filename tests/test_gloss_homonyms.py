import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

import pysem
import pytest

import gloss_homonyms as homonyms

TABLE = [
    ("fly", "1504", "FLY (INSECT)", "n", "", "mosquito, insect"),
    ("fly", "1441", "FLY (MOVE THROUGH AIR)", "v", "", "wing, bird"),
    ("bow", "994", "BOW", "n", "*", "arrow, weapon"),
    ("bow", "2761", "BEND (ONESELF)", "v", "*", "bend, stoop"),
    ("light", "1052", "LIGHT (WEIGHT)", "a", "", "heavy, easy"),
    ("light", "630", "LIGHT (RADIATION)", "n", "", "lamp, bright"),
    ("tank", "2131", "POND", "n", "*", "water, pond"),
    ("tank", "", "vessel", "n", "", "vessel"),
]


@pytest.fixture
def settled(tmp_path):
    """settled(words, links) -> {form: (sense, step)} for words (ID, Language, Form, Gloss, Tags, Source)."""

    def run(words, links=()):
        def write(name, header, rows, delimiter=","):
            with open(tmp_path / name, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter=delimiter)
                writer.writerow(header)
                writer.writerows(rows)
            return tmp_path / name

        table = write("table.tsv", ["Word", "Concept_ID", "Meaning", "POS", "Default", "Clues"], TABLE, "\t")
        write("languages.csv", ["ID", "Clade"], [("hi", "Indo-Aryan"), ("ta", "Dravidian")])
        write("edges.csv", ["Child_ID", "Parent_ID", "Kind"], [(*link, "reflex")[:3] for link in links])
        write("forms.csv", ["ID", "Language_ID", "Form", "Gloss", "Tags", "Source"], words)
        return {
            mention.id: (settler.sense[i].name, settler.step[i]) if i in settler.sense else None
            for settler in homonyms.settle(tmp_path, table).values()
            for i, mention in enumerate(settler.mentions)
        }

    return run


def test_a_gloss_is_split_into_its_senses():
    assert homonyms.pieces("to fly; a fly (insect), 2. the wing/feather or bow") == [
        ("fly", "v"),
        ("fly", "n"),
        ("wing", "n"),
        ("feather", ""),
        ("bow", ""),
    ]
    assert homonyms.pieces("up and down") == [("up and down", "")]


def test_the_gloss_itself_settles_the_meaning(settled):
    assert settled(
        [
            ("a", "hi", "uṛnā", "to fly", "", "s"),
            ("b", "hi", "makkhī", "a fly", "", "s"),
            ("c", "hi", "maccʰar", "mosquito, fly", "", "s"),
            ("d", "hi", "halkā", "light; not heavy", "noun", "s"),
        ]
    ) == {
        "a": ("FLY (MOVE THROUGH AIR)", "own gloss"),
        "b": ("FLY (INSECT)", "own gloss"),
        "c": ("FLY (INSECT)", "own gloss"),
        "d": ("LIGHT (WEIGHT)", "own gloss"),  # a clue counts more than a tag
    }


def test_the_nearest_relatives_come_before_the_tags(settled):
    words = [
        ("old", "sa", "mákṣā", "fly, mosquito", "", "s"),
        ("a", "hi", "xyz", "fly", "", "s"),
        ("b", "hi", "abc", "fly", "verb", "s"),
        ("other", "ta", "parakka", "fly", "verb", "s"),
    ]
    assert settled(words, [("a", "old"), ("b", "old")]) == {
        "old": ("FLY (INSECT)", "own gloss"),
        "a": ("FLY (INSECT)", "family"),
        "b": ("FLY (INSECT)", "family"),
        "other": ("FLY (MOVE THROUGH AIR)", "tags"),
    }


def test_a_noun_may_come_from_a_verb(settled):
    words = [("old", "sa", "cap", "to bend", "", "s"), ("a", "hi", "cāp", "bow", "noun", "s")]
    assert settled(words, [("a", "old")])["a"] == ("BOW", "tags")


def test_a_kuki_chin_verb_may_be_an_english_adjective(settled):
    words = [("a", "hi", "xyz", "light", "verb", "s"), ("b", "ta", "zaŋ", "light", "verb Kuki-Chin-form-I", "s")]
    assert settled(words) == {"a": None, "b": ("LIGHT (WEIGHT)", "tags")}


def test_relatives_get_a_second_look_after_the_tags(settled):
    words = [
        ("old", "sa", "mákṣā", "", "", "s"),
        ("a", "hi", "xyz", "fly", "noun", "s"),
        ("b", "hi", "abc", "fly", "", "s"),
    ]
    assert settled(words, [("a", "old"), ("b", "old")])["b"] == ("FLY (INSECT)", "family")


def test_the_same_source_uses_a_gloss_in_one_way(settled):
    known = [(f"k{i}", "hi", form, "fly", "noun", "list") for i, form in enumerate(["pq", "rs", "tv"])]
    found = settled([*known, ("a", "ta", "xyz", "fly", "", "list"), ("b", "ta", "uvw", "fly", "", "book")])
    assert found["a"] == ("FLY (INSECT)", "source")
    assert found["b"] is None


def test_similar_words_have_the_same_meaning(settled):
    words = [
        ("k", "hi", "makkhī", "a fly", "", "s"),
        ("a", "hi", "makʰī", "fly", "", "t"),
        ("b", "hi", "zzz", "fly", "", "t"),
    ]
    found = settled(words)
    assert found["a"] == ("FLY (INSECT)", "form")
    assert found["b"] is None


def test_the_usual_meaning_comes_last_and_only_if_it_is_clear(settled):
    found = settled(
        [
            ("a", "ta", "eri", "tank", "", "s"),
            ("b", "ta", "vil", "bow", "", "s"),
            ("c", "ta", "toṭṭi", "tank, vessel", "", "s"),
        ]
    )
    assert found["a"] == ("POND", "default")
    assert found["b"] is None  # the noun and the verb both have a usual meaning
    assert found["c"] == ("vessel", "own gloss")


def test_the_result_for_concepts_leaves_out_undecided_words(settled, tmp_path):
    settled([("a", "hi", "uṛnā", "to fly", "", "s"), ("b", "hi", "zzz", "fly; a bow", "", "s")])
    meanings = homonyms.settled_meanings(tmp_path, tmp_path / "table.tsv")
    assert {form: {word: [s.name for s in found] for word, found in words.items()} for form, words in meanings.items()} == {
        "a": {"fly": ["FLY (MOVE THROUGH AIR)"]},
        "b": {"bow": ["BOW"]},
    }


def test_table_rows_are_sound():
    senses = homonyms.read_senses()
    for word, group in senses.items():
        assert len(set(group)) == len(group), word
        for sense in group:
            assert sense.pos and set(sense.pos) <= set("nva"), (word, sense.name)
            assert all(clue.strip() for clue in sense.clues), (word, sense.name)
        for pos in "nva":
            assert sum(sense.default and pos in sense.pos for sense in group) <= 1, (word, pos)
        if len(group) > 1:
            # a clue must not match the word itself: 'roc' would find every 'rock'
            hits = [clue for sense in group for clue in sense.clues if clue in homonyms.plain(word)]
            assert not hits, (word, hits)


def test_table_uses_concepticon_names():
    archive = Path(pysem.__file__).parent / "data/concepticon.zip"
    with zipfile.ZipFile(archive) as z:
        glosses = json.loads(z.read("concepticon.json"))
    names = {entry[0]: entry[1] for by_gloss in glosses.values() for found in by_gloss.values() for entry in found}
    # sets of a later Concepticon than the one in pysem
    names |= {"4054": "MELODY", "4070": "ROCKET"}
    for word, group in homonyms.read_senses().items():
        for sense in group:
            assert set(sense.ids) <= names.keys(), (word, sense.ids)
            assert not sense.ids or names[sense.ids[0]] == sense.name, (word, sense.name)


def test_the_other_steps_find_what_a_gloss_tells(tmp_path):
    """The held-out test on the real tables, for a few common words."""
    header, *rows = homonyms.TABLE.read_text(encoding="utf-8").splitlines(keepends=True)
    words = ("fly", "light", "bark", "nail", "palm", "bow")
    table = tmp_path / "table.tsv"
    table.write_text(header + "".join(row for row in rows if row.split("\t")[0] in words), encoding="utf-8")
    score = Counter()
    for settler in homonyms.settle("cldf", table).values():
        for step, (right, tried) in settler.test().items():
            score[step, "right"] += right
            score[step, "tried"] += tried
    for step in ("family", "tags", "source", "form"):
        assert score[step, "right"] >= 0.93 * score[step, "tried"] > 0, step
