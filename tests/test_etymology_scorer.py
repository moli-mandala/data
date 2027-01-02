"""The etymology scorer on a few made-up tables. None of this needs the language model."""
import csv

import pytest

from etymology_scorer import __main__ as commands
from etymology_scorer import accuracy, expected, lexicon, loans, meanings
from etymology_scorer.endings import is_verb, verb_stem, verb_stems
from etymology_scorer.scorer import Scorer
from etymology_scorer.sounds import broad, letters, narrow, stem

LANGUAGES = {"Indo-Aryan": "OIA", "Sk": "OIA", "H": "W. Hindi", "B": "Eastern", "N": "E. Pahari", "Pers": "Iranian",
             "Tamil": "South Dravidian"}
FORMS = [  # ID, language, form, gloss, source, tags, redirect
    ("14024", "Indo-Aryan", "hásta", "hand", "CDIAL", "", ""),
    ("2830", "Indo-Aryan", "kárṇa", "ear", "CDIAL", "", ""),
    ("2814", "Indo-Aryan", "karṓti", "does", "CDIAL", "", ""),
    ("6924", "Indo-Aryan", "nagará", "town", "CDIAL", "", ""),
    ("99", "Indo-Aryan", "hásta", "", "CDIAL", "", "14024"),
    ("sk1", "Sk", "nāgarin", "townsman", "macdonell1893[p. 1]", "", ""),
    ("pers1", "Pers", "kitāb", "book", "steingass1892[p. 1]", "", ""),
    ("h1", "H", "hātʰ", "hand", "CDIAL", "", ""),
    ("h2", "H", "hātʰ", "hand; arm", "mcgregor[p. 1]", "", ""),
    ("h3", "H", "kān", "ear", "CDIAL", "", ""),
    ("h4", "H", "karnā", "to do", "CDIAL", "verb", ""),
    ("h5", "H", "kitāb", "book", "mcgregor[p. 2]", "", ""),
    ("h6", "H", "nāgrī", "townsman", "mcgregor[p. 3]", "", ""),
    ("h7", "H", "nagar", "town", "mcgregor[p. 4]", "", ""),
    ("h8", "H", "hātʰī", "handle", "mcgregor[p. 5]", "", ""),
    ("b1", "B", "hāt", "hand", "CDIAL", "", ""),
    ("b2", "B", "kitāb", "book", "census[p. 1]", "", ""),
    ("b3", "B", "pāt", "leaf", "census[p. 2]", "", ""),
    ("b4", "B", "pātā", "leaf", "census[p. 2]", "", ""),
    ("t1", "Tamil", "nakar", "town", "dedr[1]", "", ""),
]
EDGES = [  # child, parent, kind, rank
    ("h1", "14024", "reflex", "1"), ("h2", "99", "reflex", "1"), ("b1", "14024", "reflex", "1"),
    ("h3", "2830", "reflex", "1"), ("h4", "2814", "reflex", "1"),
    ("h5", "pers1", "borrowed", "1"), ("b2", "pers1", "reflex", "1"),
    ("h6", "sk1", "borrowed", "1"), ("sk1", "6924", "derived", "1"), ("h7", "6924", "borrowed", "1"),
    ("h8", "h2", "derived", "1"), ("b4", "b3", "variant", "1"), ("t1", "6924", "borrowed", "1"),
]


def write(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([header, *rows])


@pytest.fixture()
def tables(tmp_path):
    write(tmp_path / "languages.csv", ["ID", "Clade"], LANGUAGES.items())
    write(tmp_path / "forms.csv", ["ID", "Language_ID", "Form", "Gloss", "Source", "Tags", "Redirect"], FORMS)
    write(tmp_path / "edges.csv", ["Child_ID", "Parent_ID", "Kind", "Rank", "Source"], [(*edge, "") for edge in EDGES])
    return tmp_path


class SameWords:
    """Stands for the language model: meanings with a word in common are alike, others are not."""

    def learn(self, glosses):
        pass

    def alike(self, one, other):
        a, b = ({word for sense in meanings.senses(gloss) for word in sense.split()} - {"to"} for gloss in (one, other))
        return (1.0 if a & b else .1) if a and b else None


@pytest.fixture()
def scorer(tables):
    return Scorer(lexicon.Lexicon(tables), SameWords())


def test_one_letter_for_each_sound_whatever_the_source_writes():
    assert letters("kʰā̃sī") == letters("kʰãːsī".replace("ãː", "ā̃")) == "KANsI"
    assert letters("dā̃t") == letters("dānt") == "dANt"
    assert letters("vr̩kṣa") == "briksa"
    assert letters("cʰai") == "CE"
    assert letters("moṛ, mor") == "moḍ"


def test_each_key_leaves_out_more():
    assert narrow("rāma") == narrow("rām") != narrow("ram")
    assert broad("rāma") == broad("ram")
    assert broad("samajʰnā") == "samaJna" and broad("calanā") == broad("calnā") == "calna"
    assert stem("gʰoṛā") == stem("gʰoṛī") != broad("gʰoṛā")


def test_a_verb_meets_its_relatives_by_its_stem():
    assert is_verb("to do") and is_verb("does", "verb") and not is_verb("toe")
    assert verb_stem("karnā", "H") == verb_stem("karibā", "Or") == verb_stem("karṇẽ", "M") == "kar"
    assert "kar" in verb_stems("karata", "OH")


def test_senses_of_a_gloss():
    assert meanings.senses("1. the hand; arm (of a person), a sleeve") == ["hand", "arm", "sleeve"]
    assert meanings.senses("हाथ") == []


@pytest.mark.parametrize("old, new, kind", [
    ("nagará", "nagar", "borrowed"), ("nagará", "nayar", "inherited"),
    ("rā́tri", "rātri", "borrowed"), ("rā́tri", "rāt", "inherited"),
    ("mukʰa", "mukʰ", "borrowed"), ("mukʰa", "mũh", "inherited"),
    ("satya", "satya", "borrowed"), ("satya", "sac", "inherited"),
    ("grāmaka", "gāmak", "mixed"), ("kāla", "kāl", "open"), ("*kōlʰu", "kolʰū", "open"),
])
def test_a_learned_loan_keeps_the_sounds_that_inherited_words_changed(old, new, kind):
    assert loans.judge(old, new).kind == kind


def test_the_ending_of_an_old_verb_says_nothing():
    assert loans.judge("karṓti", "karnā", verb=True).kind == "open"


def test_the_lexicon_climbs_to_the_old_word(tables):
    words = {word.id: word for word in lexicon.Lexicon(tables).words}
    assert (words["h2"].origin, words["h2"].kind) == ("14024", "inherited")  # by way of an old address
    assert (words["h8"].origin, words["h8"].kind) == ("14024", "derived")
    assert (words["h6"].origin, words["h6"].kind) == ("sk1", "borrowed")  # not the word that nāgarin is formed from
    assert (words["b2"].origin, words["b2"].kind) == ("pers1", "borrowed")  # whatever the list calls the link
    assert words["b3"].origin == ""
    assert "b4" not in words and "t1" not in words  # a variant of an open word; a Dravidian word


def test_which_entries_belong_together(tables):
    words = lexicon.Lexicon(tables)
    assert words.family("sk1", "6924") and words.family("3197-2", "3197") and not words.family("2830", "2814")


def test_the_lexicon_is_read_again_when_the_tables_change(tables, tmp_path):
    cache = tmp_path / "cache"
    assert len(lexicon.load(tables, cache).words) == len(lexicon.load(tables, cache).words) == 11
    write(tables / "edges.csv", ["Child_ID", "Parent_ID", "Kind", "Rank", "Source"], [])
    assert all(word.origin == "" for word in lexicon.load(tables, cache).words)


def test_relatives_with_the_same_meaning_decide(scorer):
    result = scorer.score("N", "hātʰ", "hand")
    assert result.families[0][1] == ["14024"] and result.families[0][0] > .9
    assert {vote.word.id for vote in result.votes["14024"]} == {"h1", "h2", "h8"}
    assert scorer.score("N", "hātʰ", "market").families[0][0] < .1


def test_a_verb_finds_the_other_citation_form(scorer):
    assert scorer.score("B", "karā", "to do").families[0][1] == ["2814"]


def test_an_entry_votes_even_if_no_word_of_it_may(scorer):
    alone = scorer.score("N", "nagara", "town", hidden=lambda word: True)
    assert alone.families[0][1] == ["6924"] and not any(alone.votes.values())
    assert scorer.score("N", "nagara", "town", hidden=lambda word: True, gone=lambda entry: True).families == []


def test_the_form_expected_by_the_sound_changes_votes(tables):
    of = Scorer(lexicon.Lexicon(tables), SameWords(), lambda language: {broad("hātta"): {"14024": ("hātta", "")}})
    assert of.score("N", "hātta", "hand", hidden=lambda word: True).families[0][1] == ["14024"]


def test_a_better_word_without_an_origin_lowers_the_probability(tables):
    sure = Scorer(lexicon.Lexicon(tables), SameWords()).score("N", "kān", "ear; leaf").families[0][0]
    write(tables / "forms.csv", ["ID", "Language_ID", "Form", "Gloss", "Source", "Tags", "Redirect"],
          [*FORMS, ("b5", "B", "kān", "leaf", "census[p. 3]", "", "")])
    of = Scorer(lexicon.Lexicon(tables), SameWords())
    assert of.score("N", "kān", "ear; leaf").families[0][0] > .9 * sure  # no better than the linked ones
    doubtful = of.score("N", "kān", "leaf")
    assert doubtful.families[0][0] < .01 and doubtful.open_words[0].word.id == "b5"


def test_a_chain_of_sound_changes_gives_the_expected_forms(tables, tmp_path, monkeypatch):
    assert expected.chain("H") == "H" and expected.chain("Tamil") is None
    (_, found), = expected.reflexes(("H", [("kárṇa", "ear")]))
    assert ("kan", "kān", "") in found
    words = lexicon.Lexicon(tables)
    table = expected.load("H", words, tmp_path, workers=1)
    assert table["kan"]["2830"] == ("kān", "") and expected.load("Tamil", words, tmp_path) == {}
    monkeypatch.setattr(expected, "ProcessPoolExecutor", None)  # the second time nothing is left to work out
    assert expected.load("H", words, tmp_path) == table


def test_a_table_of_words_gets_a_table_of_answers(scorer, tmp_path):
    write(tmp_path / "words.csv", ["ID", "Language_ID", "Form", "Gloss"],
          [("x1", "N", "hātʰ", "hand"), ("x2", "B", "nagar", "town"), ("x3", "N", "kitāb", "book"), ("x4", "N", "zzz", "nothing")])
    commands.score(scorer, tmp_path / "words.csv", tmp_path / "answers.csv")
    with (tmp_path / "answers.csv").open(encoding="utf-8", newline="") as file:
        hand, town, book, nothing = csv.DictReader(file)
    assert (hand["ID"], hand["Etymon_ID"], hand["Headword"]) == ("x1", "14024", "hásta") and float(hand["P"]) > .9
    assert "hātʰ 'hand; arm' (mcgregor)" in hand["Evidence"]
    assert (town["Etymon_ID"], town["Kind"], town["Sounds"]) == ("6924", "borrowed", "g between vowels")
    assert (book["Etymon_ID"], book["Kind"]) == ("pers1", "borrowed")
    assert (nothing["P"], nothing["Etymon_ID"]) == ("0.00", "")


def test_a_table_without_a_language_is_refused(scorer, tmp_path):
    write(tmp_path / "words.csv", ["Form", "Gloss"], [("hāt", "hand")])
    with pytest.raises(SystemExit, match="Language_ID"):
        commands.score(scorer, tmp_path / "words.csv", tmp_path / "answers.csv")
    write(tmp_path / "words.csv", ["Language_ID", "Form", "Gloss"], [("Hindi", "hāt", "hand")])
    with pytest.raises(SystemExit, match="Hindi"):
        commands.score(scorer, tmp_path / "words.csv", tmp_path / "answers.csv")


def test_the_accuracy_test_hides_what_it_asks_for(scorer, tables):
    found = accuracy.answers(scorer, ["H"], 10)
    assert {way: len(of) for way, of in found.items()} == {
        "known from a book": 3, "new to the language": 3, "learned word": 1, "entry taken away": 3, "loan from elsewhere": 1}
    assert sum(answer.right for answer in found["known from a book"]) == 1  # hāth, which mcgregor has, too
    assert not any(answer.right for answer in found["entry taken away"] + found["loan from elsewhere"])
    report = accuracy.report(found, accuracy.of_loans(tables, scorer.lexicon))
    assert "| known from a book | 3 | 33% | 33% |" in report


def test_the_language_model_knows_what_is_alike():
    pytest.importorskip("onnxruntime")
    if not all((meanings.CACHE / "minilm" / name).exists() for name in meanings.FILES):
        pytest.skip("the model is not here: python -m etymology_scorer setup")
    model = meanings.Model(meanings.CACHE / "minilm")
    assert model.tokens("An élite water-pot") == [101, 2019, 7069, 2300, 1011, 8962, 102]
    house, home, run = model.vectors(["house", "home", "to run"]).astype(float)
    assert house @ home > .6 > house @ run
