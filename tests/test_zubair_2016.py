"""The word list of Zubair's thesis on Wadiyara Koli (2016): rebuild, place, spelling, origins.

Nothing here needs rebuilt tables.
"""
import csv
import importlib.util
import re
import unicodedata
from collections import defaultdict
from functools import cache
from pathlib import Path

from segments.tokenizer import Tokenizer

import tags

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/other/forms/raw_data"
# Words that are spelled alike and have different origins, such as kʰāṭū̃ 'sour' and 'bed'.
HOMONYMS = {"kʰāṭū̃", "ɓīz", "ᶑāḍī", "gaī̃ḍo", "olvū̃", "hõŋvū̃", "gaḷvū̃", "śekvū̃", "vāḍvū̃", "śīkʰū̃", "ᶑāḍū̃", "keṛyū̃",
            "rāhṛ", "tal", "hāḷī", "celo", "pʰolvū̃", "mẽṇ", "hattar", "nāno"}


def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@cache
def rows():
    with (RAW.parent / "20230306-wadiyara.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def house(printed):
    """The form in Jambu's letters, as make_cldf.py writes it."""
    form = Tokenizer(str(ROOT / "conversion/wadiyara.txt"))(unicodedata.normalize("NFD", printed), column="IPA")
    return unicodedata.normalize("NFC", form.replace(" ", "").replace("#", " "))


def test_importer_rebuilds_the_installed_file():
    spec = importlib.util.spec_from_file_location("wadiyara", RAW / "wadiyara.py")
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    prompts = table(RAW / "wadiyara_wordlist.csv")
    built, counts = importer.installed_rows(prompts, table(RAW / "wadiyara_origins.csv"))
    assert built == rows()
    assert (len(prompts), len(built), counts["inherited"], counts["borrowed"]) == (1654, 2639, 1296, 387)
    later = [line for line in table(RAW / "sindh_batch_2026/later-links.csv") if line["Entry_Key"].startswith("zubair:")]
    assert sum(row[15:] != [] for row in built) == len(later) == 16


def test_rows_have_a_registered_dialect_and_known_tags():
    dialects = {item["Tag"]: item["Language_ID"] for item in table("cldf/dialects.csv")}
    for row in rows():
        words = row[14].split()
        assert row[0] == "WK" and dialects[words.pop(next(i for i, tag in enumerate(words) if tag in dialects))] == "WK"
        assert {tag for tag in words if not tag.startswith("loan:")} <= tags.GRAMMATICAL_TAGS | {"loanword", "uncertain"}


def test_a_comma_inside_a_word_marks_stress():
    """The import of 2023 cut two words in half there; their old addresses lead to the whole words."""
    assert [house(row[2]) for row in rows() if "," in row[2]] == ["śaśõdrū̃", "pʰaṭpʰaṭyū̃"]
    retired = {item["Retired_Form_ID"]: item["Target_ID"] for item in table("data/other/form_aliases/20270101-zubair.csv")}
    assert set(retired.values()) == {"f_cz6ss2su4cm64", "f_vf3nl223eolgm"} and len(retired) == 3
    respelled = {item["Form_ID"]: item["Original"] for item in table("data/form-respellings.csv")}
    assert house(respelled["f_cz6ss2su4cm64"]) == "śaśõdrū̃"


def test_each_link_names_what_shows_it():
    for line in table(RAW / "wadiyara_origins.csv"):
        if line["Borrowed_From"]:
            # A loan hangs on a whole entry of Turner or on a source word, never on a section such as 6333-2.
            assert line["Why_Borrowed"] and not re.fullmatch(r"\d+\w?-\d+", line["Parameter_ID"]), line
        else:
            assert bool(line["Parameter_ID"]) == bool(line["Same_Word"]) and not line["Why_Borrowed"], line


def test_words_spelled_alike_have_one_origin():
    origins = defaultdict(set)
    for row in rows():
        origins[house(row[2])].add(row[1] or row[12] or next((tag for tag in row[14].split() if tag.startswith("loan:")), ""))
    assert {form for form, found in origins.items() if len(found) > 1} == HOMONYMS


def test_origins_follow_the_sounds_of_the_language():
    """Old s is h or lost, c is s, and k is c before front vowels, so a kept s mostly shows a loan."""
    found = {(row[6].split(";")[0].removeprefix("Wordlist no. "), house(row[2])): row for row in rows()}
    for number, form, entry in (
        ("0002", "ɗāṛo", "6333-2"), ("0038", "sā̃ᶑī", "4669"), ("0067", "lāhãṇ", "10990"), ("0175", "hātʰoḷ", "13073-2"),
        ("1419", "halvū̃", "14018"), ("1461", "halāvū̃", "14018-2"),  # 'to move' and the causative 'to shake'
    ):
        assert found[number, form][1] == entry, (number, form)
    sky = found["0001", "āsmān"]
    assert not sky[1] and sky[12] == "id:e50" and sky[14].split()[-2:] == ["loanword", "loan:Persian"]
