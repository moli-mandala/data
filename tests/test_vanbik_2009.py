"""VanBik's Proto-Kuki-Chin (2009): the source files, their tables and a few sets as they stand in the book."""
import collections
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

import originals
import source_meta

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/vanbik_2009"
BUILD = originals.load(PACKAGE / "build.py")
PDF = ROOT.parent / "tmp/pdfs/STEDT_Monograph8_Proto-Kuki-Chin.pdf"
STEM = "20270101-vanbik-kuki-chin"


def rows(path):
    with (ROOT / "data/other" / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


FORMS = rows(f"forms/{STEM}.csv")
ENTRIES = {row[0]: row for row in rows(f"params/{STEM}.csv")}


def of_set(number):
    """Language, printed form, form in Jambu, meaning and tags of every row of a set."""
    names = {language: name for name, (language, _) in BUILD.LANGUAGES.items()}
    return [(row[0], row[2], BUILD.house(names[row[0]], row[2]) if row[0] in names else row[2], row[3], row[14])
            for row in FORMS if re.match(rf"vanbik-{number}:", row[10])]


def test_the_installed_files_follow_the_tables():
    for path, text in BUILD.installed().items():
        assert path.read_text(encoding="utf-8") == text, path


def test_the_tables_follow_the_book(tmp_path):
    if not originals.present(PDF, "the reading of its pages"):
        return
    for name in ("read_book.py", "corrections.csv"):
        shutil.copy(PACKAGE / name, tmp_path)
    subprocess.run([sys.executable, tmp_path / "read_book.py", PDF], check=True)
    for name in ("sets.csv", "proto-forms.csv", "words.csv", "tones.csv"):
        assert (tmp_path / name).read_bytes() == (PACKAGE / name).read_bytes(), name


def test_every_set_and_word_of_the_book_is_there_once():
    assert len(ENTRIES) == 1358 and len(FORMS) == len({row[10] for row in FORMS}) == 10169
    assert collections.Counter(row[1] for row in ENTRIES.values()) == {"PKC": 1166, "PCC": 130, "PNC": 57, "PPC": 3, "PSPC": 2}
    kinds = collections.Counter(re.fullmatch(r"vanbik-[\d.]+:([pw])\d+(:variant:\d+)?", row[10]).groups() for row in FORMS)
    assert kinds["p", None] == 1768 and sum(n for (kind, more), n in kinds.items() if kind == "w" and not more) == 6837
    # The numbers run from 1 to 1355, and three sets were put in between.
    assert {entry[4:] for entry in ENTRIES} == {str(n) for n in range(1, 1356)} | {"542a", "594a", "595a"}


def test_each_row_has_its_language_page_and_set():
    languages = {row["ID"] for row in csv.DictReader((ROOT / "cldf/languages.csv").open(encoding="utf-8", newline=""))}
    tags = {row["Tag"] for row in csv.DictReader((ROOT / "cldf/tags.csv").open(encoding="utf-8", newline=""))}
    first = {row[10]: row for row in FORMS if row[1]}
    for row in FORMS:
        assert len(row) == 15 and row[0] in languages and row[2] and row[3] and set(row[14].split()) <= tags, row
        page, number = re.fullmatch(r"vanbik2009kukichin\[p\. (\d+), no\. ([\d.]+)\]", row[7]).groups()
        assert 65 <= int(page) <= 313 and row[10].startswith(f"vanbik-{number}:"), row
        if row[1]:
            assert row[1] == "pkc-" + number.replace(".1", "a") and row[1] in ENTRIES and not row[11], row
        else:                                                 # a second stem or a variant hangs on its word
            assert first[row[11]][0] == row[0] and row[10].startswith(row[11] + ":variant:"), row


def test_the_first_reconstruction_heads_the_entry():
    for row in FORMS:
        if row[10].endswith(":p1"):
            assert row[2].startswith("*") and [row[0], row[2], row[3], row[7]] == ENTRIES[row[1]][1:], row


def test_the_settings_name_the_profile_of_each_language():
    meta = source_meta.load()
    for language, profile in BUILD.LANGUAGES.values():
        assert meta.transcription(BUILD.KEY, f"data/other/forms/{STEM}.csv", language) == (profile, True)
    for level in ("PKC", "PCC", "PNC", "PPC", "PSPC"):
        assert meta.transcription(BUILD.KEY, f"data/other/forms/{STEM}.csv", level)[1] is False


def test_sets_as_they_stand_in_the_book():
    """Compared with the pages 188, 155, 67 and 301."""
    one, two, invariant = ("verb Kuki-Chin-form-I", "verb Kuki-Chin-form-II", "verb Kuki-Chin-invariant")
    assert of_set("693") == [
        ("PKC", "*sʰuak", "*sʰuak", "scoop, ladle", one), ("PKC", "*sʰuaʔ", "*sʰuaʔ", "scoop, ladle", two),
        ("HakhaChin", "suak", "suak", "scoop", one), ("HakhaChin", "suaʔ", "suaʔ", "scoop", two),
        ("FalamChin", "sûak", "sûak", "scoop", one), ("FalamChin", "sùaʔ", "sùaʔ", "scoop", two),
        ("Mizo", "sûak", "sûak", "to scoop, to ladle out", one), ("Mizo", "sùaʔ", "sùaʔ", "to scoop, to ladle out", two),
        ("TedimChin", "sua?³", "suaʔ³", "scoop water", ""),
        ("ThadoChin", "sôʔ", "sôʔ", "scoop", one), ("ThadoChin", "sòo", "sṑ", "scoop", two),
        ("PaiteChin", "suak", "suak", "scoop", ""),
        ("MindatCho", "hlawk", "hlɔk", "to draw up (liquids, grains, sand) by means of some cup", ""),
        ("KhumiChin", "sew", "sɛv", "scoop up", "")]
    assert of_set("507") == [
        ("PKC", "*ʔaar-θii", "*ʔaar-θii", "star", ""), ("PKC", "*ʔaar-sii", "*ʔaar-sii", "star", ""),
        ("MaraChin", "àw-sī", "ɔ̀-si", "star", ""), ("HakhaChin", "ʔâar-fǐi", "ʔā̂r-fī̌", "star", ""),
        ("FalamChin", "ʔáar-sìi", "ʔā́r-sī̀", "star", ""), ("Mizo", "áar sì", "ā́r sì", "a star", ""),
        ("TedimChin", "a:k² si¹", "āk² si¹", "star", ""), ("ThadoChin", "ʔàʔ sîi", "ʔàʔ sī̂", "star", ""),
        ("PaiteChin", "aak-si", "āk-si", "star", ""), ("SizangChin", "āk sī", "āk sī", "star", ""),
        ("MindatCho", "ai-hli", "ai-hli", "star", ""), ("AshoChin", "àʻsí", "àsʰí", "star", ""),
        ("KhumiChin", "k-á-sii", "k-á-sī", "star", "")]
    assert of_set("14")[1] == ("FalamChin", "bûm", "bûm", "cheat, lie", invariant)
    assert of_set("1296")[2] == ("DaaiChin", "ʔkɣʰa:ŋ", "ʔkɣʰāŋ", "person", "")


def test_remarks_on_the_sets():
    texts = collections.defaultdict(list)
    for entry, _, kind, form, text, source in rows(f"entry_texts/{STEM}.csv")[1:]:
        assert entry in ENTRIES and kind in ("source-note", "etymology") and form == "text", entry
        assert re.fullmatch(r"vanbik2009kukichin\[pp?\. \d+(, \d+)*(, no\. [\d.]+)?\]", source), source
        texts[entry].append(text)
    assert texts["pkc-633"] == ["With tones: *θuu⁴ (Mara L, Hakha Lai F, Falam Lai R, Mizo H, Tedim 2, Thado Kuki H)."]
    assert texts["pkc-507"][0] == "The book shortens the heading: *ʔaar-θii ⪤ *-sii."
    assert sum(text.startswith("With tones: ") for found in texts.values() for text in found) == 497


def test_the_sample_against_the_book_has_no_error():
    with (PACKAGE / "sample-review.csv").open(encoding="utf-8", newline="") as handle:
        sample = list(csv.DictReader(handle))
    assert len(sample) == 40 and not any(int(row["Material_Errors"]) for row in sample)
    assert all(len(of_set(row["Set"])) == int(row["Rows"]) for row in sample)
