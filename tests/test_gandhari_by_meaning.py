"""The articles of the Gandhari dictionary that its importer leaves out: the choices made by hand, and the rows made of them."""
import csv
import importlib.util
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
SPEC = importlib.util.spec_from_file_location("gandhari_by_meaning", FORMS / "raw_data/gandhari_by_meaning.py")
by_meaning = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(by_meaning)


@lru_cache
def choices():
    return by_meaning.table(by_meaning.CHOICES)


@lru_cache
def articles():
    return {article["Gandhari_ID"]: article for article in by_meaning.table(by_meaning.AUDIT)}


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_every_ambiguous_article_is_decided_once():
    assert len({choice["Gandhari_ID"] for choice in choices()}) == len(choices()) == 1210
    assert {key for key, article in articles().items() if article["Status"] == "ambiguous"} <= {
        choice["Gandhari_ID"] for choice in choices()}
    assert all(bool(choice["CDIAL_ID"]) != bool(choice["Left_Out_Because"]) for choice in choices())
    assert Counter(choice["Left_Out_Because"] for choice in choices()) == {
        "": 1057,
        "a compound, and Turner has only its parts": 62,
        "a personal or place name": 50,
        "Turner has the word only without its prefix": 13,
        "the dictionary doubts the meaning or the origin, or gives no meaning": 11,
        "Turner has only another word of this spelling": 11,
        "Turner has no entry": 6,
    }


def test_choices_name_main_entries_of_turner():
    headwords = {row[0]: row[1] for row in rows(ROOT / "data/cdial/params.csv")}
    chosen = [choice for choice in choices() if choice["CDIAL_ID"]]
    assert all(headwords[choice["CDIAL_ID"]] == choice["CDIAL_Headword"] for choice in chosen)
    # From 14190 up stand the Addenda, whose pages only lead to the main entry.
    assert all(int(re.match(r"\d+", choice["CDIAL_ID"])[0]) < 14190 for choice in chosen)


def test_turner_cites_the_word_where_the_table_says_so():
    main = dict(rows(ROOT / "cldf/merges.csv")[1:])
    cited = {(row[0], main.get(number := row[1].split("-")[0], number), row[2]) for row in rows(ROOT / "data/cdial/cdial.csv")}
    named = [choice for choice in choices() if choice["Turner_Cites"]]
    assert len(named) == 665
    for choice in named:
        language, word = choice["Turner_Cites"].split(". ", 1)
        assert (language, choice["CDIAL_ID"], word) in cited, choice


def test_rows_are_made_from_the_snapshot_and_the_table():
    installed = rows(by_meaning.OUTPUT)
    assert installed == by_meaning.rows()
    assert len(installed) == 1057 and {len(row) for row in installed} == {15}
    keys = {row[10] for row in installed}
    assert len(keys) == 1057 and not keys & {row[10] for row in rows(FORMS / "20260805-gandhari-org.csv")}
    assert all(row[0] == "Dhp" and row[7].startswith("gandhari[entry ") and row[3] and row[4] and row[14] for row in installed)


def test_article_numbers_are_written_out_as_words():
    assert by_meaning.etymology("(#435 + #2380; cf. Skt. ekaviṃśati, P ekavīsati)", articles()) == (
        "(eka + ¹viśadi; cf. Skt. ekaviṃśati, P ekavīsati)")
    assert by_meaning.etymology("(Skt. agni, P aggi; bib:688: 769)", articles()) == "(Skt. agni, P aggi)"
    assert not any(re.search(r"#|bib:", row[9]) for row in rows(by_meaning.OUTPUT))


def test_words_with_sanskrit_e_and_o_and_homonyms_reach_their_entry():
    linked = {(row[2], row[3]): row[1] for row in rows(by_meaning.OUTPUT)}
    assert linked["deva", "god; king."] == "6523"
    assert linked["eka", "one, single."] == "2462"
    assert linked["loga", "world; people."] == "11119"
    assert linked["karodi", "does."] == "2814"
    # Turner's Addenda repeat the headword.
    assert linked["jivha", "tongue."] == "5228"
    # Two words of one spelling.
    assert linked["tanu", "thin."] == "5654" and linked["tanu", "personal, belonging to, own."] == "5766"
    # Another stem than in Turner's headword, and forms that he files under the verb.
    assert linked["cadu", "four."] == "4655" and linked["go", "cow."] == "4255"
    assert linked["dahaṃta", "burning."] == "6245" and linked["dadava", "to be given."] == "6141"


def test_the_sample_agrees_with_the_installed_rows():
    sample = by_meaning.table(FORMS / "raw_data/20270101-gandhari-by-meaning-sample.csv")
    linked = {row[10]: row for row in rows(by_meaning.OUTPUT)}
    assert len(sample) == 40 and {entry["Result"] for entry in sample} == {"right"}
    assert all(linked[entry["Entry_Key"]][1:4] == [entry["CDIAL_ID"], entry["Lemma"], entry["Gloss"]] for entry in sample)
