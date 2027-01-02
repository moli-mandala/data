"""Candrakānta Abhidhāna, the Assamese dictionary (3rd edition, 1987): source package tests.

DSAL's pages are not in the repository, so the reader is tested on short pieces typed the way DSAL types them. The
installed files are checked against the audit, which holds the text of every article.
"""

import csv
import gzip
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import as_built, by_word, turner_lists_it, with_later_links, without_version
from gloss_policy import public_gloss
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/candrakanta_assamese_1987"
STEM, KEY = "20261231-candrakanta-assamese", "candrakanta1987"
_PACKAGE, (link, match, origin, outputs, parse, rows, script, similar, text) = _package_modules.load(
    PKG, "link", "match", "origin", "outputs", "parse", "rows", "script", "similar", "text")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, header=True):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


RAW = read(ROOT / f"data/other/forms/{STEM}.csv", header=False)
ROWS = [dict(zip(rows.FORM_FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
SIDECAR = without_version(read(ROOT / f"data/other/forms/etymologies/{STEM}.csv"))
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _handle:
    AUDIT = {found["entry"]: found for found in map(json.loads, _handle)}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
COUNTS = MANIFEST["counts"]
FORM_IDS = {key: mint_id(fingerprint({}, key), f"{STEM}-{i}", set()) for i, key in enumerate(BY_KEY)}
_BY_IMPORTER = {FORM_IDS[word["rows"][0]] for found in AUDIT.values() for word in found.get("words", [])
                if word.get("link", {}).get("parent") and word.get("rows")}
OWN = [link_ for link_ in SIDECAR if link_["Form_ID"] in _BY_IMPORTER and not turner_lists_it(link_)]
LATER = [link_ for link_ in SIDECAR if link_["Form_ID"] not in _BY_IMPORTER or turner_lists_it(link_)]        # added afterwards


def row(place, tail=""):
    """The row of an article or of a word in it, ``row("308.23", "variant:2")``."""
    page, number = place.split(".")
    return BY_KEY[f"{KEY}:p{page}:e{number}" + (f":{tail}" if tail else "")]


def tags(line):
    return line["Tags"].split()


# ------------------------------------------------------------------ counts and scope


def test_counts_of_the_audit_the_rows_and_the_manifest_agree():
    assert (len(ROWS), {len(line) for line in RAW}) == (36873, {15})
    assert Counter(found["status"].split(" with ")[0] for found in AUDIT.values()) == {
        "imported": 26625, "left out: the name of a letter": 34, "typed twice": 7, "goes on": 2}
    assert (COUNTS["entries_of_dsal"], COUNTS["articles"], COUNTS["rows"]) == (26619, 26659, 36873)
    assert COUNTS["rows_by_key"] == Counter((key.split(":")[3:4] or ["headword"])[0] for key in BY_KEY) == {
        "headword": 26625, "sub": 7467, "variant": 1481, "inflection": 802, "synonym": 498}
    assert COUNTS["words_by_kind"] == Counter(word["kind"] for found in AUDIT.values() for word in found.get("words", []))
    assert {name: len(read(PKG / f"{name}.csv")) for name in MANIFEST["tables_made_by_hand"]} == MANIFEST["tables_made_by_hand"]
    assert (COUNTS["entry_texts"], COUNTS["sidecar_links"]) == (len(TEXTS), len(OWN))


def test_every_entry_of_the_922_pages_is_accounted_for_once():
    of_dsal = [entry.split(".") for entry in AUDIT if entry[-1].isdigit()]
    last = {int(page): int(number) for page, number in of_dsal}
    assert list(last) == [page for page in range(1, 923) if page != 348]        # DSAL has the text of page 348 under 349
    assert sum(last.values()) == len(of_dsal) == 26619 and last[349] == 53
    assert sum(not entry[-1].isdigit() for entry in AUDIT) == 49 == COUNTS["headwords_typed_into_the_article_before"]
    made = [key for found in AUDIT.values() for word in found.get("words", []) for key in word.get("rows", [])]
    assert sorted(made) == sorted(BY_KEY) and len(BY_KEY) == len(ROWS)


def test_rows_name_their_page_and_headword():
    for line in ROWS:
        assert line["Language_ID"] in ("A", "OA") and line["Form"].strip() == line["Form"] != "", line["Entry_Key"]
        page, entry = re.match(rf"{KEY}:p(\d+):e(\d+[b-h]?)", line["Entry_Key"]).groups()
        assert line["Source"] == f"{KEY}[p. {page}, s.v. {AUDIT[f'{page}.{entry}']['headwords'][0]}]"
    assert Counter(line["Language_ID"] for line in ROWS)["OA"] == 1660


def test_the_bibliography_states_the_edition_the_permission_and_the_size():
    entry = re.search(rf"@\w+\{{{KEY},.*?\n\}}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S).group(0)
    for words in ("1987", "Neog", "Goswami", "Gauhati University", "DSAL", "Copyright 1962 by Assam Sahitya Sabha",
                  "with permission via the SARVA project", f"{len(ROWS):,}", "{No}"):
        assert words in entry, words


# ------------------------------------------------------------------ the installed columns


def test_meanings_are_clean():
    assert sum(not line["Gloss"] for line in ROWS) == COUNTS["rows_without_a_meaning"] == 1699
    for line in ROWS:
        gloss, key = line["Gloss"], line["Entry_Key"]
        assert not re.search(r"[<>\[\]{}|\u0980-\u09ff�]|\s{2}|\s[,;:.)]|\(\s|;;|,;", gloss), (key, gloss)
        assert not re.match(r"[,;:.)]|(?:To|A|An|The)\b(?!-)", gloss) and not re.search(r"[,;:(]$", gloss), (key, gloss)
        assert gloss.count("(") == gloss.count(")") and gloss.count('"') % 2 == 0, (key, gloss)
        parts = re.split(r"; (?![^(]*\))", gloss)
        assert len(parts) == len(set(parts)) and not re.fullmatch(r"\([^()]*\)", gloss), (key, gloss)
        assert not re.search(r"\b(?:wordly|Krsna|Visnu|Siva)\b|\bthe letter(?:$|[;,.])", gloss), (key, gloss)


@pytest.mark.parametrize("place, gloss", [
    ("123.2", "proud; boastful"),                                # typed without a semicolon between the two
    ("3.8", "ending in a"), ("166.2", "the letter k"),           # DSAL's text has lost the Assamese letter
    ("143.22", "the letter r̥, especially its symbol"),
    ("886.5", "the sun-flower; Helianthus annuus"),
    ("266.4", "a father's younger brother"), ("567.6", "a kind of reel for winding thread on"),
    ("375.24", "posset"), ("251.16", "a definitive affix"),      # the definition is another word of several meanings
    ("640.6", "to sit down (said of an elephant)"),
    ("275.5", "Christ; Christian; a year in the Christian era; A.D"),
    ("641.18", "heron; egret"), ("284.20", "a heron or egret with a yellow beak"),        # one kind of the bird
    ("190.23", "a kind of pot-herb; Brassica rugosa"),           # "see লাই", whose article names other kinds too
])
def test_meanings(place, gloss):
    assert row(place)["Gloss"] == gloss


def test_translations_made_for_jambu_are_marked():
    noted = [line for line in ROWS if re.search(r"translated (?:from the Assamese definition )?by Claude Opus 5\.6", line["Notes"])]
    adapted = [line for line in ROWS if "English adapted by Claude Opus 5.6" in line["Notes"]]
    assert (len(noted), len(adapted), COUNTS["meanings_translated_for_jambu"]) == (7015, 205, 6632)
    assert all(line["Gloss"] for line in noted + adapted)
    assert row("150.13")["Notes"] == "English translated from the Assamese definition by Claude Opus 5.6"
    assert row("497.8")["Notes"].startswith("‘collector of a tax or toll’ translated from the Assamese definition by Claude Opus 5.6")
    assert row("308.23", "variant:2")["Gloss"] == "a cowherd woman; a milk-woman"          # গোপিকা, গোপিনী, গোপী


def test_origins_and_notes_are_well_formed():
    for line in ROWS:
        assert re.fullmatch(r"(?:<p>.+</p>)?", line["Etymology"]) and line["Phonemic"] == line["Cognateset"] == "", line["Entry_Key"]
        for cell in (line["Etymology"], line["Notes"]):
            assert cell.count("<i>") == cell.count("</i>") and "�" not in cell, line["Entry_Key"]
            assert not re.search("[\u0980-\u09ff]", cell.replace("ব (<i>b</i>) or ৱ (<i>w</i>)", "")), (line["Entry_Key"], cell)
    assert sum("does not show whether the book has ব" in line["Notes"] for line in ROWS) == 21


def test_tags_are_registered():
    used = Counter(tag for line in ROWS for tag in tags(line))
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS or re.fullmatch(r"loan:[A-Z][A-Za-z-]+", tag), tag
    assert all("loanword" in tags(line) for line in ROWS if "loan:" in line["Tags"])
    assert {tag: used[tag] for tag in ("loan:Sanskrit", "loan:Arabic", "loan:Persian", "loan:English", "loan:Hindi", "loan:Ahom")} == {
        "loan:Sanskrit": 6542, "loan:Arabic": 448, "loan:Persian": 393, "loan:English": 298, "loan:Hindi": 268, "loan:Ahom": 52}


def test_forms_are_the_transliteration_of_the_assamese_words():
    convert = match.converter(ROOT, "candrakanta")
    for line in ROWS:
        assert re.fullmatch("[\u0980-\u09ff' -]+", line["Native"]) and not re.search("\u09bc", line["Native"]), line["Entry_Key"]
        assert line["Form"] in {script.roman(line["Native"], *how) for how in ((), (True,), (False, True))}, line["Entry_Key"]
        assert not re.search("[�\u0980-\u09ff]", convert(line["Form"])), line["Entry_Key"]


@pytest.mark.parametrize("native, adjective, form", [
    ("হাত", False, "hāt"), ("শব্দ", False, "śabda"), ("আহত", True, "āhata"), ("আহত", False, "āhat"), ("প্ৰিয়", False, "priẏa"),
    ("মৃগ", False, "mr̥ga"), ("স্বামী", False, "svāmī"), ("দুঃখ", False, "duḥkha"), ("ম'হ", False, "moh"), ("অ'ত", False, "ot"),
    ("হাবাং", False, "hābāṃ"), ("হাঁহ", False, "hā̃h"), ("ঘৰ-চীয়া", False, "ghar-cīẏā"), ("হাৱা", False, "hāvā"),
    ("তুলতুলীয়া", False, "tultulīẏā"), ("কৃতকৃত্য", False, "kr̥takr̥tya"), ("ধন্যধন্য", False, "dhanyadhanya"), ("ক", False, "ka"),
])
def test_transliteration(native, adjective, form):
    assert script.roman(native, adjective) == form


def test_entry_texts_belong_to_the_headwords():
    assert Counter((line["Kind"], line["Format"], line["Position"]) for line in TEXTS) == {("source-article", "markdown", "10"): 26625}
    assert [line["Entry_Key"] for line in TEXTS] == [key for key in BY_KEY if key.count(":") == 2]
    for line in TEXTS:
        content = line["Content"]
        assert content.strip() and not re.search(r"</?(?:eng|b|hw|span)\b|�", content), line["Entry_Key"]
        assert content.count("**") % 2 == 0 and not re.search(r"(?<!\S)\*\*\s|\*\* [।;,.]", content), line["Entry_Key"]


# ------------------------------------------------------------------ links


def test_relations_point_to_rows_and_cdial_entries():
    numbers = {line[0] for line in read(ROOT / "data/cdial/params.csv", header=False)}
    for key, line in BY_KEY.items():
        parent, lender = line["Parameter_ID"], line["Borrowed_From_Key"]
        assert not parent or re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", parent) and parent.split("-")[0] in numbers, key
        # ">13474" would be tagged as marked in the source, and the build drops "id:113-3x" and "id:f_…" here
        assert not lender or re.fullmatch(r"id:\d+[a-z]?(?:-\d+)?", lender) and lender[3:].split("-")[0] in numbers, key
        assert bool(parent) + bool(lender) + bool(line["Variant_Of_Key"]) + bool(line["Derivation_Parent_Keys"]) < 2, key
        main, steps = line, 0
        while main["Variant_Of_Key"]:
            main, steps = BY_KEY[main["Variant_Of_Key"]], steps + 1
            assert steps < 4, key
        assert all(part in BY_KEY and part != key for part in line["Derivation_Parent_Keys"].split("|") if part), key


def test_sidecar_ids_are_those_of_a_build():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    key_of, ranks = {ident: key for key, ident in FORM_IDS.items()}, {}
    assert SIDECAR == OWN + LATER                                  # the order in which the importer writes them
    for found in SIDECAR:
        line = BY_KEY[key_of[found["Form_ID"]]]
        assert turner_lists_it(found) or not (line["Parameter_ID"] or line["Borrowed_From_Key"] or line["Variant_Of_Key"]), line["Entry_Key"]
    for found in OWN:
        line = BY_KEY[key_of[found["Form_ID"]]]
        assert not line["Derivation_Parent_Keys"], line["Entry_Key"]
        assert found["Kind"] in ("reflex", "borrowed") and found["Status"] == "accepted"
        assert re.fullmatch(rf"CDIAL\[\d+[a-z]?\]|{KEY}\[p\. .+\]", found["Source"]), found
        assert ("loanword" in tags(line)) == (found["Kind"] == "borrowed"), line["Entry_Key"]
        ranks.setdefault(found["Form_ID"], []).append(int(found["Rank"]))
    assert (len(OWN), len(ranks)) == (240, 169)
    assert all(rank == list(range(1, len(rank) + 1)) for rank in ranks.values())


def test_the_importer_keeps_links_that_were_added_later(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs, "permanent_ids", lambda _, wanted, *__: {key: FORM_IDS[key] for key in wanted})
    sidecar, ours = tmp_path / "sidecar.csv", SimpleNamespace(forms=ROWS)
    free, bound = (next(FORM_IDS[key] for key, line in BY_KEY.items() if bool(line["Variant_Of_Key"]) == variant and
                        not (line["Parameter_ID"] or line["Borrowed_From_Key"]) and FORM_IDS[key] not in _BY_IMPORTER) for variant in (False, True))
    added = dict.fromkeys(outputs.LINK_FIELDS, "") | {"Form_ID": free, "Etymon_ID": "14024", "Kind": "reflex", "Rank": "1", "Status": "accepted"}
    outputs.write_csv(sidecar, outputs.LINK_FIELDS, [*OWN[1:], added])                       # one link of the importer is new
    assert outputs.with_later_links(OWN, ours, sidecar, STEM, ROOT) == [*OWN, added]
    outputs.write_csv(sidecar, outputs.LINK_FIELDS, [*OWN, added | {"Form_ID": bound}])      # the word is a variant now
    with pytest.raises(SystemExit, match=f"1 IDs, such as {bound}, fit no word"):
        outputs.with_later_links(OWN, ours, sidecar, STEM, ROOT)


def test_links_follow_the_audit():
    kinds, parents = Counter(), {}
    for found in OWN:
        parents.setdefault(found["Form_ID"], set()).add((found["Etymon_ID"], found["Kind"]))
    for found in AUDIT.values():
        for word in found.get("words", []):
            claim = word.get("link", {})
            if not claim.get("parent") or not word.get("rows"):
                continue
            line = BY_KEY[word["rows"][0]]
            kinds[claim["kind"]] += 1
            made = {(line["Parameter_ID"], "reflex")} if line["Parameter_ID"] else {(line["Borrowed_From_Key"][3:], "borrowed")} \
                if line["Borrowed_From_Key"] else parents[FORM_IDS[line["Entry_Key"]]]
            assert (claim["parent"], claim["kind"]) in made, line["Entry_Key"]
    assert sum(kinds.values()) == sum(bool(line["Parameter_ID"] or line["Borrowed_From_Key"]) for line in ROWS) + len(parents)


def test_loans_are_tagged_and_inherited_words_are_not():
    for line in ROWS:
        assert not line["Borrowed_From_Key"] or "loanword" in tags(line), line["Entry_Key"]
        assert not line["Parameter_ID"] or "loanword" not in tags(line), line["Entry_Key"]


@pytest.mark.parametrize("place, column, target", [
    ("906.14", "Parameter_ID", "14024"),                         # hasta > hāt has changed as the spoken language did
    ("784.28", "Borrowed_From_Key", "id:10404a"),                # yatna > yatan has only a vowel more
    ("454.18", "Borrowed_From_Key", "id:13666"),                 # stana > tan has only dropped its s: an inherited word has th
    ("480.13", "Parameter_ID", "13744"),                         # thal: CDIAL lists it as inherited and is followed
    ("615.14", "Parameter_ID", "8835"),                          # pohār: Turner's "← Centre" stands behind the word
    ("202.24", "Borrowed_From_Key", "id:3028"), ("795.16", "Borrowed_From_Key", "id:10600"),       # kānan, ratan
    ("177.15", "Parameter_ID", "2744-4"), ("9.8", "Parameter_ID", "1064a"), ("599.18", "Parameter_ID", "8974"),
    ("8.1", "Borrowed_From_Key", "id:100"),                      # aṅka the noun, though the word is a verb too
    ("876.18", "Parameter_ID", "12815"), ("574.22", "Parameter_ID", "8633"),        # label and origin typed in the headword
    ("308.23:variant:2", "Variant_Of_Key", f"{KEY}:p308:e23"),   # gopikā, gopinī, gopī
    ("338.5", "Derivation_Parent_Keys", f"{KEY}:p336:e15"),      # cariyā, from car 'slap'
])
def test_links_of_single_words(place, column, target):
    line = row(*place.split(":", 1))
    assert line[column] == target
    assert ("loanword" in tags(line)) == (column == "Borrowed_From_Key")


def test_words_that_look_like_another_word_have_no_link():
    for place in ("273.21", "705.1"):                            # khoroṃ is not kroḍá 'breast', baudh not baudhá 'of Mercury'
        assert not any(row(place)[name] for name in ("Parameter_ID", "Borrowed_From_Key", "Variant_Of_Key", "Derivation_Parent_Keys"))
    assert row("795.16")["Etymology"] == ""                      # the origin is ours: the book has no bracket
    assert tags(row("565.20")) == ["noun", "loanword", "loan:Sanskrit"]           # [সং.], typed in the headword


def test_labels_of_old_assamese_reach_only_what_they_stand_beside():
    languages = {place: row(*place.split(":", 1))["Language_ID"] for place in (
        "101.16", "101.16:variant:3", "804.25", "804.25:sub:3", "786.20", "786.20:synonym:2", "109.20", "109.20:variant:1")}
    assert languages == {
        "101.16": "A", "101.16:variant:3": "OA", "804.25": "OA", "804.25:sub:3": "A",
        "786.20": "A", "786.20:synonym:2": "OA", "109.20": "OA", "109.20:variant:1": "A"}


@pytest.mark.parametrize("place, words, note", [
    ("194.29", "noun uncertain loanword loan:Bhutia", "the dictionary puts a question mark after this origin"),
    ("228.15", "adj loanword loan:Sanskrit", ""), ("98.18", "noun adj loanword loan:Sanskrit", "Old Assamese in the meaning ‘pleasant’"),
    ("470.33", "adj onomatopoeia", ""), ("77.20", "noun loanword loan:Portuguese", ""), ("13.4", "prefix", ""),
])
def test_tags_of_single_words(place, words, note):
    line = row(*place.split(":", 1))
    assert (line["Tags"], line["Notes"]) == (words, note)


# ------------------------------------------------------------------ DSAL's text


def test_the_mistakes_of_the_whole_text_are_repaired():
    typed = "স্হান গ্ৰন্হ বস্ত্ত কিন্ত্ত ধৈৰ্ষ্য ঈৰ্ষ্যা ক ্ষীণ আকৱতি <enG>a <b>cow</b></eng >"
    assert text.repair(typed) == "স্থান গ্ৰন্থ বস্তু কিন্তু ধৈৰ্য্য ঈৰ্ষ্যা ক্ষীণ আকৃতি <eng>a cow</eng>"
    assert text.repair("[সং.] গো-শালা] বি.") == "[সং. গো-শালা] বি."
    assert text.printed("হোবা, পোবা; বহ্") == "হোৱা, পোৱা; বহ্"                 # ৱ is typed ব, and told apart word by word


@pytest.mark.parametrize("typed, corrected", [
    ("a well- known man", "a well-known man"), ("fit ( for use ), ; good", "fit (for use); good"), ("one,two;three", "one, two; three"),
    ("unconcious", "unconscious"), ("a part of division of a village", "a part or division of a village"),
    ("Helianthus annus", "Helianthus annuus"),
])
def test_english_is_put_in_order(typed, corrected):
    assert text.english(typed) == corrected


@pytest.fixture
def pages(monkeypatch):
    """The reader gets the text of DSAL's entries from the audit instead of the saved pages."""
    entries = {}
    for entry, found in AUDIT.items():
        if entry[-1].isdigit():
            entries.setdefault(int(entry.split(".")[0]), []).append((found["typed"], found.get("html", "")))
    monkeypatch.setattr(text, "pages", lambda _: entries.items())
    monkeypatch.setattr(text, "cut", lambda page: page)


def test_every_correction_fits_and_says_why(pages, monkeypatch):
    class Used(dict):
        def __getitem__(self, typed):
            used.add(typed)
            return super().__getitem__(typed)

    used, (pattern, words) = set(), text._english()
    monkeypatch.setattr(text, "_english", lambda: (pattern, Used(words)))
    assert len(text.articles(None)) == 26659                     # stops at a row of corrections.csv or headwords.csv that does not fit
    assert used == set(words) and all(typed != corrected for typed, corrected in words.items())
    for name, why in (("corrections", "reason"), ("headwords", "evidence")):
        assert all(change[why] for change in read(PKG / f"{name}.csv"))


# ------------------------------------------------------------------ reading an article


def article(html, native=""):
    """The parts of an article as (words in bold, senses of the headword before them, fields of the senses)."""
    return [(part.heads, part.after, [{name: value for name, value in vars(sense).items() if value and (name, value) != ("number", 1)}
                                      for sense in part.senses]) for part in parse.article(text.repair(html), native)]


@pytest.mark.parametrize("html, native, expected", [
    ("[সং. গুলিকা] বি. হিলৈত ভৰাই মৰা গুটি; <eng>a bullet</eng>. <b>2</b>। জালৰ সীহ; <eng>a sinker</eng>. <b>গুলী মাৰ্</b> হিলৈৰে মাৰ্; "
     "<eng>to shoot</eng>. সক. ধা. <b>গুলীয়া</b> গুলীৰে আঘাত কৰ্; <eng>to fire at</eng>.", "গুলী", [
         ([], 0, [{"tags": ["noun"], "origin": ["সং. গুলিকা"], "definition": "হিলৈত ভৰাই মৰা গুটি", "english": ["a bullet"]},
                  {"number": 2, "definition": "জালৰ সীহ", "english": ["a sinker"]}]),
         (["গুলী মাৰ্"], 2, [{"definition": "হিলৈৰে মাৰ্", "english": ["to shoot"]}]),
         (["গুলীয়া"], 2, [{"tags": ["verb", "tr"], "definition": "গুলীৰে আঘাত কৰ্", "english": ["to fire at"]}])]),
    # a quotation with its text, and a remark in parentheses that belongs to the next word in bold
    ('বি. সৰু মোনা; <eng>a small bag</eng>; যেনে-"মোনা লৈ আহে" (কীৰ্ত্তন). (সমনীয়াক) <b>হোঁবাঁ</b> <eng>take this</eng>.', "হোঁ", [
        ([], 0, [{"tags": ["noun"], "definition": "সৰু মোনা", "english": ["a small bag"], "examples": [("মোনা লৈ আহে", "কীৰ্ত্তন")]}]),
        (["হোঁবাঁ"], 1, [{"definition": "(সমনীয়াক)", "english": ["take this"]}])]),
    # cross-references to a word, and to one meaning of it
    ('বি. "ভেবা" চোবাঁ।', "ভেবাহি", [([], 0, [{"tags": ["noun"], "see": ["ভেবা"]}])]),
    ('বি. "ভেবা" শব্দৰ 2য় অৰ্থ চোবাঁ।', "ভেবাহি", [([], 0, [{"tags": ["noun"], "see": ["ভেবা"], "which": [2]}])]),
    # Old Assamese: before the bracket, inside it, at a later meaning, at the end
    ("(পু. অ.) [সং. তত্ৰ] ক্ৰি. বিণ. তাত; <eng>there</eng>. বি. <b>তথি</b> ঠাই.", "তথা", [
        ([], 0, [{"tags": ["adv"], "old": True, "origin": ["সং. তত্ৰ"], "definition": "তাত", "english": ["there"]}]),
        (["তথি"], 1, [{"tags": ["noun"], "definition": "ঠাই"}])]),
    ("[পু. অ.] বি. ঘৰ.", "আলই", [([], 0, [{"tags": ["noun"], "old": True, "definition": "ঘৰ"}])]),
    ("বি. ঘৰ. <b>2</b>। (পু. অ.) মন্দিৰ.", "দেউল", [
        ([], 0, [{"tags": ["noun"], "definition": "ঘৰ"}, {"number": 2, "old": True, "definition": "মন্দিৰ"}])]),
    ('সক. ধা. পূজা কৰ্ (পু. অ.); যেনে-"হৰি সেব নৰ" (মা., আদিকাণ্ড).', "সেব্", [
        ([], 0, [{"tags": ["verb", "tr"], "old": True, "definition": "পূজা কৰ্", "examples": [("হৰি সেব নৰ", "মা., আদিকাণ্ড")]}])]),
    # a label or a remark inside the bracket
    ("[সং. বি.] সোণ.", "কনক", [([], 0, [{"tags": ["noun"], "origin": ["সং."], "definition": "সোণ"}])]),
    ("[লাগ্] (গুটি ধৰ্) বিণ. ফলবান.", "লগা", [([], 0, [{"tags": ["adj"], "origin": ["লাগ্ (গুটি ধৰ্)"], "definition": "ফলবান"}])]),
    # misprints of a label, a numeral, a causative, two feminines
    ("বিম. ৰঙা. <b>2</b>। হিণ. কেঁচা.", "ৰঙা", [([], 0, [{"tags": ["adj"], "definition": "ৰঙা"}, {"number": 2, "tags": ["adj"], "definition": "কেঁচা"}])]),
    ("স. বি. পাঁচৰ দুগুণ; <eng>ten</eng>.", "দহ", [([], 0, [{"tags": ["num"], "definition": "পাঁচৰ দুগুণ", "english": ["ten"]}])]),
    ("সক. ধা. ওচৰলৈ আন্. পাঁচ. ধা. <b>চপা</b> আনক দি আনা.", "চাপ্", [
        ([], 0, [{"tags": ["verb", "tr"], "definition": "ওচৰলৈ আন্"}]), (["চপা"], 1, [{"tags": ["verb", "caus"], "definition": "আনক দি আনা"}])]),
    ("বিণ. সুন্দৰ. স্ত্ৰী. <b>সুৰূপা, সুৰূপিণী</b>।", "সুৰূপ", [
        ([], 0, [{"tags": ["adj"], "definition": "সুন্দৰ"}]), (["সুৰূপা", "সুৰূপিণী"], 1, [{"tags": ["f"]}])]),
    # the general meaning comes before the names of the kinds in the bracket
    ("বি. এবিধ শাক [<b>বৰ-লাই</b> <eng>(Brassica rugosa)</eng>; <b>সৰু-লাই</b> <eng>(Brassica toria)</eng>।]; <eng>a pot-herb</eng>.", "লাই", [
        ([], 0, [{"tags": ["noun"], "definition": "এবিধ শাক [বৰ-লাই; সৰু-লাই;]", "english": ["a pot-herb", "Brassica rugosa", "Brassica toria"]}])]),
])
def test_articles(html, native, expected):
    found, wanted = (unicodedata.normalize("NFC", repr(parts)) for parts in (article(html, native), expected))
    assert found == wanted


# ------------------------------------------------------------------ from articles to rows


def made(articles, tables):
    """The rows that the importer makes of articles, without links to CDIAL."""
    linker = SimpleNamespace(convert=CONVERT, sanskrit=origin.Sanskrit(set()), link=lambda *_: link.Link())
    found = rows.Rows(articles, linker, {"translations": [], "editorial": [], "origin-glosses": [], "cdial-loans": []} | tables)
    found.build()
    return found


CONVERT = match.converter(ROOT, "candrakanta")


def small(*entries, editorial=()):
    """The rows of a small dictionary by the end of their Entry_Key, without empty cells."""
    articles = [text.Article(1, number, "", heads, heads.split(", "), text.repair(body)) for number, (heads, body) in enumerate(entries, 1)]
    decisions = [dict(zip(("page", "entry", "word", "field", "value"), ("1", *decision))) for decision in editorial]
    return {line.pop("Entry_Key").split(":", 2)[2]: {name: value for name, value in line.items() if value and name != "Source"}
            for line in made(articles, {"editorial": decisions}).forms}


def test_a_cross_reference_takes_the_meaning_named_or_that_of_its_word_class():
    found = small(
        ("কমল", "বি. <eng>lotus</eng>. <b>2</b>। <eng>water</eng>. <b>3</b>। ক্ৰি. বিণ. <eng>softly</eng>."),
        ("পদ্ম", 'বি. "কমল" শব্দৰ 2য় অৰ্থ চোবাঁ।'), ("ধীৰে", 'ক্ৰি. বিণ. "কমল" চোবাঁ।'), ("কমোল", 'বি. "কমল" চোবাঁ।'))
    assert found["e1"]["Gloss"] == "lotus; water; softly"
    assert (found["e2"]["Gloss"], found["e2"]["Notes"]) == ("water", "see <i>kamal</i>")
    assert found["e3"]["Gloss"] == "softly"
    assert (found["e4"]["Gloss"], found["e4"]["Variant_Of_Key"]) == ("lotus; water", f"{KEY}:p1:e1")            # the same word, spelled otherwise


def test_feminines_spellings_and_old_words():
    found = small(
        ("কোচ", "বি. <eng>a Koch</eng>. স্ত্ৰী. <b>কোচনী</b>।"), ("আৰু, আৰো", "(পু. অ.) <eng>and</eng>."), ("সখি, মিত্ৰ", "বি. <eng>friend</eng>."),
        ("দেউল", "বি. <eng>house</eng>. <b>2</b>। (পু. অ.) <eng>temple</eng>."),
        editorial=[("2", "", "language", "A"), ("2", "আৰো", "language", "OA")])
    feminine, spelling, other = found["e1:inflection:1"], found["e2:variant:1"], found["e3:synonym:1"]
    assert (feminine["Tags"], feminine["Variant_Of_Key"], feminine["Notes"]) == ("noun f", f"{KEY}:p1:e1", "feminine of <i>koc</i>")
    assert (found["e2"]["Language_ID"], spelling["Language_ID"], spelling["Variant_Of_Key"]) == ("A", "OA", f"{KEY}:p1:e2")
    assert (other["Form"], other["Gloss"], other["Notes"], "Variant_Of_Key" in other) == ("mitra", "friend", "beside <i>sakhi</i>", False)
    assert (found["e4"]["Language_ID"], found["e4"]["Notes"]) == ("A", "Old Assamese in the meaning ‘temple’")


def test_words_in_bold():
    found = small(
        ("মাছ", "বি. <eng>fish</eng>. <b>মাছ মাৰ্</b> <eng>to fish</eng>. বি. <b>মাছমৰীয়া</b> <eng>a fisherman</eng>. বিণ. <b>মাছুৱৈ</b> <eng>fond of fish</eng>."),
        ("মাছমৰীয়া", "বি. <eng>a fisherman; an angler</eng>."), ("শূন্য", "বিণ. <eng>empty</eng>. বি. <b>শূন্যতা</b> <eng>emptiness</eng>. <b>2</b>। <eng>sky</eng>."),
        editorial=[("3", "শূন্যতা", "back", "2")])
    # the phrase stays in the text of the article, and the fisherman has an article of its own
    assert list(found) == ["e1", "e1:sub:3", "e2", "e3", "e3:sub:1"]
    assert found["e1:sub:3"]["Derivation_Parent_Keys"] == f"{KEY}:p1:e1"
    assert (found["e3"]["Gloss"], found["e3:sub:1"]["Gloss"]) == ("empty; sky", "emptiness")                    # meaning 2 is the headword's


def test_a_word_in_bold_twice_has_one_row():
    found = small(
        ("আক্ৰম্", "সক. ধা. <eng>to attack</eng>. বিণ. <b>আক্ৰান্ত</b> <eng>attacked</eng>. বি. <b>আক্ৰান্ত, আক্ৰান্তি</b> <eng>force</eng>."),
        ("মোহনী, মোহনী-বাণ", "বি. <eng>a love charm</eng>. বি. <b>মোহনী</b> <eng>enchantress</eng>."), ("মোহনী-মন্ত্ৰ", 'বি. "মোহনী" চোবাঁ।'))
    meanings = {line["Native"]: line["Gloss"] for line in found.values()}
    assert len(meanings) == len(found) and meanings == {
        "আক্ৰম্": "to attack", "আক্ৰান্ত": "attacked; force", "আক্ৰান্তি": "force",                                  # a further word at the second place
        "মোহনী": "a love charm; enchantress", "মোহনী-বাণ": "a love charm", "মোহনী-মন্ত্ৰ": "a love charm"}         # what is said of one spelling only
    assert row("71.11", "sub:4")["Native"] == "আক্ৰান্তি" and row("575.1", "synonym:1")["Gloss"] == "Manasā, the goddess of snakes"


def test_a_decision_that_fits_nothing_stops_the_import():
    with pytest.raises(ValueError, match="editorial.csv: 1 rows fit nothing"):
        small(("কোচ", "বি. <eng>a Koch</eng>."), editorial=[("1", "কোচনী", "gloss", "a Koch woman")])


def test_the_installed_rows_follow_from_the_text_in_the_audit(pages):
    """The whole dictionary once more, with the tables made by hand. The links are left out, because they change with CDIAL."""
    found = made(text.articles(None), {name: text.table(f"{name}.csv") for name in ("translations", "editorial", "origin-glosses")})
    assert len(found.forms) == len(ROWS)
    for ours, line in zip(found.forms, ROWS):
        for name in ("Entry_Key", "Language_ID", "Form", "Native", "Gloss", "Source", "Variant_Of_Key"):
            assert ours[name] == line[name], (line["Entry_Key"], name)
    assert found.texts == TEXTS


# ------------------------------------------------------------------ origins


@pytest.mark.parametrize("bracket, claims, english", [
    ("সং.", [("Sanskrit", [], "")], "Sanskrit"),
    ("সং. বিশেষ", [("Sanskrit", ["বিশেষ"], "")], "Sanskrit <i>viśeṣa</i>"),                  # an origin, not the word class বিশেষ্য
    ("সং. ঘোটক (ঘোঁৰা)", [("Sanskrit", ["ঘোটক"], "")], "Sanskrit <i>ghoṭaka</i> 'horse'"),
    ("সং. অগ্ৰ + অশন", [("Sanskrit", ["অগ্ৰ"], ""), ("Sanskrit", ["অশন"], "+")], "Sanskrit <i>agra</i> + <i>aśana</i>"),
    ("সং. অশ্ব বা ঘোটক", [("Sanskrit", ["অশ্ব"], ""), ("Sanskrit", ["ঘোটক"], "/")], "Sanskrit <i>aśva</i> or <i>ghoṭaka</i>"),
    ("তু. হি. চাৰপাঈ", [("Hindi", ["চাৰপাঈ"], "~")], "compare Hindi <i>cārapāī</i>"),
    ("হি. < আ. হক্", [("Hindi", [], ""), ("Arabic", ["হক্"], "<")], "Hindi < Arabic <i>hak</i>"),
    ("পু. অ. সং. কুৰ্ব্ব", [("Old Assamese", [], ""), ("Sanskrit", ["কুৰ্ব্ব"], "")], "Old Assamese; Sanskrit <i>kurva</i>"),
    ("অ. চৰ্", [("Assamese", ["চৰ্"], "")], "Assamese <i>car</i>"), ("ইং. school", [("English", ["school"], "")], "English <i>school</i>"),
])
def test_brackets(bracket, claims, english):
    assert [(claim.language, claim.words, claim.sign) for claim in origin.read(bracket)] == claims
    assert origin.english(bracket, origin.Sanskrit(set()), {"ঘোঁৰা": "horse"}) == english


@pytest.mark.parametrize("own, older, verdict", [
    ("hāt", "hasta", "changed"), ("kājal", "kajjala", "changed"), ("tan", "stana", "changed"), ("mitra", "mitra", "kept"),
    ("ratan", "ratna", "kept"), ("biśruta", "viśruta", "kept"), ("janaka", "janaka", "kept"),
    ("nīl", "nīla", "open"), ("ghor", "ghora", "open"),           # nothing in these could have changed
])
def test_learned_words_keep_their_consonants(own, older, verdict):
    assert link.learned(own, older) == verdict


def test_spellings_of_one_word():
    for one, other in (("kābya", "kāvya"), ("cālic", "chālich"), ("ḍhākan", "ḍhākani"), ("sakāl", "sakāle")):
        assert similar.alike(one, other), (one, other)
    for one, other in (("lāi", "lāi-śāk"), ("gupta", "gopan"), ("koc", "kocanī")):
        assert not similar.alike(one, other), (one, other)


# ------------------------------------------------------------------ decisions by hand, quotations and the review


def test_decisions_have_reasons_and_places():
    decisions = read(PKG / "editorial.csv")
    assert Counter(line["field"] for line in decisions) == {
        "link": 1253, "gloss": 263, "base": 119, "article": 104, "tags": 70, "translation": 60, "origin": 45, "language": 45, "see": 43,
        "spelling": 20, "synonym": 20, "notes": 18, "takes": 15, "back": 13, "uncertain": 5, "of": 1}
    assert all(f"{line['page']}.{line['entry']}" in AUDIT and line["reason"] for line in decisions)
    assert {line["field"] for line in decisions if not line["value"]} == {"origin", "gloss", "see", "tags"}         # nothing there after all
    assert len({tuple(line.values())[:4] for line in decisions if line["field"] not in ("spelling", "synonym")}) == len(decisions) - 40
    kinds = Counter(line["value"].split()[0] for line in decisions if line["field"] == "link")
    assert kinds == {"same": 392, "borrowed": 318, "loan": 234, "reflex": 161, "none": 146, "own": 2}


def test_quotations_name_texts_that_have_signs():
    cited = read(PKG / "citations.csv")
    signs = {line["Siglum"]: line for line in read(ROOT / "data/texts/sigla.csv") if line["Source"] == KEY}
    dates = {line["ID"]: line["From"] for line in read(ROOT / "data/texts/texts.csv")}
    assert (len(cited), COUNTS["rows_with_a_citation"]) == (2358, 2196)
    assert {line["Entry_Key"] for line in cited} <= set(BY_KEY)
    assert {line["Siglum"] for line in cited} == set(signs) and len(signs) == 93
    assert {line["sign"] for line in read(PKG / "titles.csv")} - {""} == set(signs)
    assert all(line["Text_ID"] in dates if line["Text_ID"] else line["Note"] for line in signs.values())
    dated = {line["Entry_Key"] for line in cited if not line["Role"] and dates.get(signs[line["Siglum"]]["Text_ID"])}
    assert len(dated) == 1867


def test_the_sample_was_reviewed_without_errors():
    sample = read(PKG / "sample.csv")
    assert len(sample) == 20 and {unit["Material_Error"] for unit in sample} == {"no"}
    assert [unit["Unit_ID"] for unit in sample] == MANIFEST["seeded_sample"]["unit_ids"]
    assert (MANIFEST["seeded_sample"]["material_errors"], MANIFEST["seeded_sample"]["unreviewed"]) == (0, 0)
    assert MANIFEST["seeded_sample_history"] == outputs.REVIEWS
    texts = {line["Entry_Key"]: line["Content"] for line in TEXTS}
    for unit in sample:                                                   # the verdict is on the rows as installed
        shown = json.loads(unit["Rows"])
        assert unit["Text"] == texts[shown[0]["Entry_Key"]]
        for made_ in shown:
            line = BY_KEY[made_["Entry_Key"]]
            assert all(line[name] == value for name, value in made_.items()), made_["Entry_Key"]


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/ and all edges that start there."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if f"{KEY}[" in line["Source"] and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    keys = {line["Form_ID"]: line["Source_Key"] for line in match.Cdial.read(ROOT / "data/form-identities.csv")
            if line["Source_Key"].startswith(f"{KEY}:")}
    edges = {}
    for edge in read(ROOT / "cldf/edges.csv"):
        if edge["Child_ID"] in nodes:
            edges.setdefault(edge["Child_ID"], []).append(edge)
    return nodes, keys, edges


def test_every_row_survives_the_build(compiled):
    nodes, keys, _ = compiled
    assert len(nodes) == len(ROWS) and {keys[ident] for ident in nodes} == set(BY_KEY)
    for ident, node in nodes.items():
        line = BY_KEY[keys[ident]]
        assert "marked borrowing" not in node["Tags"] and set(tags(line)) <= set(node["Tags"].split()), line["Entry_Key"]
        assert all(node[name] == line[name] for name in ("Language_ID", "Native", "Source")), line["Entry_Key"]
        assert public_gloss(node["Gloss"], node["Source"]) == public_gloss(line["Gloss"], line["Source"]), line["Entry_Key"]


def test_every_link_survives_the_build(compiled):
    nodes, keys, edges = compiled
    merged = {line["Addendum_ID"]: line["Main_ID"] for line in read(ROOT / "cldf/merges.csv")}
    idents, sidecar, later = {keys[ident]: ident for ident in nodes}, {}, by_word(LATER)
    for found in OWN:
        sidecar.setdefault(found["Form_ID"], set()).add((found["Kind"], found["Etymon_ID"]))
    for key, line in BY_KEY.items():
        parts = [idents[part] for part in line["Derivation_Parent_Keys"].split("|") if part]
        expected = (
            {("reflex", line["Parameter_ID"])} if line["Parameter_ID"] else
            {("borrowed", line["Borrowed_From_Key"][3:])} if line["Borrowed_From_Key"] else
            {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else
            {("derived" if len(parts) == 1 else "component", part) for part in parts}
            or sidecar.get(FORM_IDS[key], set()))
        own = as_built(idents[key], {(kind, merged.get(parent, parent)) for kind, parent in expected})
        assert {(edge["Kind"], edge["Parent_ID"]) for edge in edges.get(idents[key], [])} == with_later_links(
            own, later[idents[key]]), key
