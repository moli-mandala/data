"""The December 2026 reading of Berger's Burushaski dictionary (1998) and the rows made from it."""
import csv
import gzip
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/berger_reading_2026"
spec = importlib.util.spec_from_file_location("berger_reading_2026", PACKAGE / "import_source.py")
importer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = importer
spec.loader.exec_module(importer)

READING = importer.read(importer.READING)
BY_KEY = {line["key"]: line for line in READING}
SETS = importer.read(importer.CATALOG)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def installed():
    return {row[10]: row for path in (importer.DICTIONARY, importer.HAND_ENTERED) for row in rows(path)}


def test_the_installed_files_are_what_the_importer_makes_of_the_reading():
    assert importer.source_rows(READING) == (rows(importer.DICTIONARY), rows(importer.HAND_ENTERED))
    new, september = importer.alias_rows(READING, SETS)
    assert new == importer.read(importer.ALIASES)
    assert september == importer.read(importer.SEPTEMBER_ALIASES)


def test_every_line_has_its_place_in_the_text_of_the_scan():
    with gzip.open(FORMS / "raw_data/berger_2026/ocr-pages.jsonl.gz", "rt", encoding="utf-8") as stream:
        lines = {(page["pdf_page"], line["top"]) for page in map(json.loads, stream) for line in page["lines"]}
    assert not [line["key"] for line in READING if (int(line["pdf_page"]), int(line["top"])) not in lines]
    # Page 480 has nothing but the cross-reference "dẓy- s. du-ẓúy-".
    assert {int(line["page"]) for line in READING} == set(range(9, 487)) - {480}
    layers = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))["text_layers"]
    assert len(layers) == 2
    for path, digest in layers.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest


def test_no_former_word_is_lost_without_a_redirect():
    with gzip.open(FORMS / "raw_data/berger_2026/audit.jsonl.gz", "rt", encoding="utf-8") as stream:
        september = {key for line in map(json.loads, stream) for key in line["Emitted_Keys"].split("|") if key}
    retired = {row["retired_key"]: row["target_key"] for row in importer.read(importer.RETIRED)}
    assert not retired.keys() & BY_KEY.keys()
    assert september <= BY_KEY.keys() | retired.keys()
    assert all(importer.follow(key, retired) in BY_KEY for key in retired)


def test_german_words_and_halves_of_words_are_gone():
    forms = {line["form"].casefold() for line in READING}
    assert not forms & {"bewachen", "schrauben", "brücke", "mensch", "glas", "fisch", "und", "vgl.", "s."}
    assert not [form for form in forms if re.search(r"[0-9.,;:äöüß�]", form)]
    # The Turkic words of the etymologies have ä and ö, so only meanings and plurals are searched.
    text = [line[field] for line in READING for field in ("gloss", "plural")]
    german = re.compile(r"[äöß]|\b(?:und|oder|nicht|sich|einer|einen|eine|vgl|siehe|belu|unbelebt)\b")
    assert not [value for value in text if german.search(value)]
    assert all(line["gloss"] and line["gloss"] == line["gloss"].strip() for line in READING)


# Words that the rows of September had with a lost mark, a wrong meaning or as a piece of another word.
WORDS = {
    "ġaáṣ": "somewhat lame, limping, hobbling",
    "biéec̣o": "weaver",
    "raś": "light",
    "ṣiqá": "grass",
    "pác̣i": "side",
    "buc̣": "plane tree",
    "śiriḍáko": "main post of the house",
    # corrected in January 2027
    "ṣũṹ ét-": "to blow (with bellows)",
    "karénṭ": "current",
    "baríṣ": "threshing",
    "bismán -\u0307t-": "to circumcise",
}


def test_words_that_had_lost_their_marks():
    meanings = defaultdict(list)
    for line in READING:
        meanings[line["form"]].append(line["gloss"])
    for form, meaning in WORDS.items():
        assert any(meaning in gloss for gloss in meanings[form]), form
    assert not {"rag", "ras", "biéeço", "śiridáko"} & meanings.keys()


def test_fixed_expressions_stand_beside_the_headword_of_their_article():
    added = [line for line in READING if re.search(r":y\d+:phrase(?::\d+)?$", line["key"])]
    assert len(added) >= 2835
    meanings = {line["form"]: line["gloss"] for line in added}
    for form, meaning in {"bar ét-": "to speak", "haṅ man-\u0301": "to fall silent", "yaṭ gálći": "the next time",
                          "turma-hín": "eleven", "traṅ -\u0307t-": "to divide, to share out, to allot"}.items():
        assert meanings[form] == meaning
    # An expression is made from the word that the article is about. Eight have one that is no entry by itself.
    assert len([line for line in added if not line["base"]]) <= 8
    for line in added:
        assert line["kind"] == "entry" and line["form"] != BY_KEY.get(line["base"], {}).get("form"), line["key"]
        assert not line["turner"] and not line["loan"], line["key"]
    sample = importer.read(PACKAGE / "sample-expressions.csv")
    assert len(sample) == 40 and {row["Entry_Key"] for row in sample} <= {line["key"] for line in added}


def consonants(form):
    """The word without prefix signs, accents, nasal and long vowels, which Yoshioka marks in his own way."""
    form = re.sub(r"^@?-?|-[\u0307\u0308]|-$", "", unicodedata.normalize("NFD", form.replace("@-", "-")))
    form = re.sub(r"(?<=[aeiou-])\u0301|\u0303", "", form)
    return unicodedata.normalize("NFC", re.sub(r"([aeiou])\1", r"\1", form))


def test_the_consonants_agree_with_the_words_that_yoshioka_cites_from_berger():
    letters = {"č": "ć", "š": "ś", "γ": "ġ", "ŋ": "ṅ"}

    def spelled(form):
        form = re.sub("c(?![\u0323\u030c])", "ċ", unicodedata.normalize("NFD", form))
        form = unicodedata.normalize("NFC", form)
        return consonants("".join(letters.get(letter, letter) for letter in form))

    def bare(form):
        return re.sub("[^a-z]", "", unicodedata.normalize("NFD", form))

    ours = {consonants(line["form"]) for line in READING}
    cited = {spelled(row[2]) for row in rows(FORMS / "20260726-yoshioka-eastern-burushaski.csv")
             if "berger[" in row[7]}
    same = cited & ours
    # Words of the same letters with other marks are mostly real differences: another dialect, another word.
    other_marks = {form for form in cited - ours if bare(form) in set(map(bare, ours))}
    assert len(same) >= 1780, len(same)
    # The expressions added in January 2027 brought three more such pairs (-úmuśo ót- and @-úmušo ót- are not among them).
    assert len(other_marks) <= 353, len(other_marks)


def test_sets_join_a_hunza_or_nager_word_with_its_yasin_form():
    words = installed()
    loans = {line["key"] for line in READING if line["loan"]}
    berger = [row for row in SETS if row["Set_ID"].startswith("berger-")]
    assert len(berger) == 1198
    for row in berger:
        members = [BY_KEY[key] for key in row["Evidence_Keys"].split("|")]
        yasin = [member for member in members if "YS" in member["dialects"].split()]
        assert yasin and len(yasin) < len(members), row["Set_ID"]
        head = {member["of"] or member["key"] for member in members}
        assert len(head) == 1 and not head & loans, row["Set_ID"]
        assert not any(words[member["key"]][1] or member["base"] for member in members), row["Set_ID"]


def test_an_accent_on_a_hyphen_is_cut_off_with_it():
    """Berger's -\u0307spal- and man-\u0301 show where the accent falls in the inflected word. The table of forms has the bare root."""
    from make_cldf import cut_boundary_marks

    cut = {row[2]: cut_boundary_marks(row[2], "1234,;.-") for row in installed().values()}
    assert [cut[form] for form in ("-\u0307spal-", "-\u0308balt-", "ajól-ajól man-\u0301")] == ["spal", "balt", "ajól-ajól man"]
    signs = "-\u0301\u0307\u0308"
    assert not [form for form, root in cut.items() if root[0] in signs or root[-2:] in {f"-{sign}" for sign in signs}]
    # Where the source asks for its hyphens, nothing is cut, and a real first letter with an accent stays.
    assert cut_boundary_marks("-\u0301kin", "1234,;.") == "-\u0301kin"
    assert cut_boundary_marks("-áljai", "1234,;.-") == "áljai"


def test_the_last_sample_is_on_record_and_the_september_importer_refuses_to_install():
    sample = importer.read(PACKAGE / "sample-review.csv")
    assert len(sample) == 20
    assert {row["Material_Error"] for row in sample} == {"no"}
    assert all(row["Entry_Key"] in BY_KEY for row in sample)
    result = subprocess.run(
        [sys.executable, str(FORMS / "raw_data/berger_cleanup.py"), "--install"], capture_output=True, text=True,
    )
    assert result.returncode == 2 and "berger_reading_2026/import_source.py --install" in result.stderr
