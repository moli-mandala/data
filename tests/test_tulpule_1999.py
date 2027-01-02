"""Tulpule and Feldhaus, A Dictionary of Old Marathi (1999): the reader of DSAL's pages, and the rows that it has made.

The pages are not in the repository, so the reader is tested on pieces of made-up articles in their format and the
rows are compared with the tables of the package.
"""
import csv
import gzip
import hashlib
import importlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pytest

import cognate_sets
import link_refs
from compiled import article, as_built, awaits_rebuild, by_entry_key, curated_links, form_ids, links_of
from gloss_policy import public_gloss

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
PACKAGE = FORMS / "raw_data/tulpule_1999"
FIRST, REST = "20260810-tulpule-old-marathi", "20270101-tulpule-old-marathi-rest"


def module(name):
    """A module of the package; its modules have common names (records, origin), so they do not stay importable."""
    sys.path.insert(0, str(PACKAGE))
    before = {n: sys.modules.pop(n, None) for n in ("book", "origin", "records", "romanise", "wording", "tulpule_citations")}
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(PACKAGE))
        for n, old in before.items():
            if old is not None:
                sys.modules[n] = old


importer = module("import_tulpule")
book, origin, records = importer.book, importer.origin, importer.records


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache
def links():
    return {row["Article"]: row for row in table(PACKAGE / "links.csv")}


@lru_cache
def audit():
    """What the package notes of each article: headwords, grammar, the origin that the book prints, numbers."""
    with gzip.open(PACKAGE / "audit.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        return {line["Article"]: line for line in csv.DictReader(stream)}


@lru_cache
def installed(stem):
    with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    assert {len(row) for row in rows} == {len(importer.FIELDS)}
    return [dict(zip(importer.FIELDS, row)) for row in rows]


@lru_cache
def every_row():
    return {row["Entry_Key"]: row for row in installed(FIRST) + installed(REST)}


@lru_cache
def other_words():
    """The rows of other dictionaries that links.csv names by their key, such as macdonell:yūpa-1."""
    wanted = {target for link in links().values() for target in link["Target"].split() if ":" in target}
    found = {}
    for stem in importer.OTHERS.values():
        with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
            found |= {row[10]: dict(zip(importer.FIELDS, row)) for row in csv.reader(stream) if row[10] in wanted}
    assert found.keys() == wanted                          # the build would pass over a missing one without a word
    return found


def article_of(key):
    return ".".join(part[1:] for part in key.split(":")[1:3])


# ---------------------------------------------------------------- the reader

PAGE = """
<div><hw><b>गाणेंवाणें</b> <b>gāṇēṁvāṇēṁ</b></hw> n. [Sk. gāyana- varṇana/cf. gāṇẽ] <d>गायन;</d> singing and
praise. <d>गाणें वाणें</d> Jñā. 18.1517</div>
<div><hw><b>कुटिल</b> <b>kuṭila</b>, <b>कुटिळ</b> <b>kuṭiḷa</b></hw> [Sk.] <b>1</b> adj. <d>हीन;</d> evil. <d>उदाहरण</d>
SV. 59; <b>2</b> (M.) n. <d>पाप;</d> sin (But Ko.: <d>कपट;</d> deceit). <d>उदाहरण</d> JñāGā. 292</div>
<div><hw><b>हात</b> <b>hāta</b></hw> m. [Sk. hasta] <b>1</b> <d>हस्त;</d> a hand. <d>उदाहरण</d> LP. 3.
<d><b>हात देणे</b></d> (<tn>hāta deṇe</tn>) id. <d>साह्य करणे;</d> to help; to support. <d>उदाहरण</d> LU. 7</div>
<div><hw><b>सर</b> <b>sara</b></hw> m. See sarī.</div>
<div><hw><b>संचळ</b> <b>sañcaḷa</b></hw> m. [w.r. for añcaḷa] <d>पदर;</d> an end of a garment.</div>
"""


@pytest.fixture(scope="module")
def read():
    reader = records.Reader()
    reader.heads, reader.remarks = {}, {}                  # the tables speak of the book's own articles
    return [reader.read(entry) for entry in book.articles(9999, PAGE, {})]


def test_an_article_is_cut_into_its_parts(read):
    song = read[0]
    assert (song.key, song.article) == ("tulpule:p9999:e1", "9999.1")
    assert [(word.native, word.form) for word in song.words] == [("गाणेंवाणें", "gāṇẽvāṇẽ")]
    assert song.tags == ["n", "noun"] and song.gloss == "singing and praise"
    assert origin.tidy(song.printed) == "Sk. gāyana-varṇana/cf. gāṇẽ"
    assert song.origin.variants == ["gāṇẽ"]


def test_numbered_meanings_keep_their_numbers_and_other_opinions_are_notes(read):
    crooked = read[1]
    assert [word.form for word in crooked.words] == ["kuṭila", "kuṭiḷa"]
    assert crooked.gloss == "(1) evil; (2) (Mahānubhāva) sin"
    assert set(crooked.tags) == {"adj", "n", "noun"}


def test_an_idiom_is_a_record_of_its_own(read):
    hand, = [record for record in read if record.idioms]
    idiom, = hand.idioms
    assert hand.gloss == "a hand"
    assert (idiom.key, idiom.words[0].form, idiom.gloss) == ("tulpule:p9999:e3:i1", "hāta deṇe", "to help; to support")
    assert idiom.tags == ["multiword-expression"]


def test_references_and_misreadings_are_recognised(read):
    assert read[3].gloss == "" and read[3].see
    assert read[4].origin.wrong == "añcaḷa"


@pytest.mark.parametrize("native, roman", [
    ("करणे", "karaṇe"), ("अंगवणें", "aṅgavaṇẽ"), ("कांटाळा", "kāṇṭāḷā"), ("नांव", "nā̃va"), ("कुंआर", "kũāra"),
    ("अइल", "aïla"), ("आउठ", "āüṭha"), ("पइं", "paï̃"), ("देउ", "deu"), ("भुइ", "bhui"), ("चैत्र", "caitra"), ("गौळी", "gauḷī"),
    ("कृष्ण", "kṛṣṇa"), ("ऋण", "ṛṇa"), ("दुःख", "duḥkha"), ("सु. गा", "su gā"), ("तूं", "tū̃"),
])
def test_devanagari_is_written_as_the_book_writes_it(native, roman):
    assert importer.records.romanise(native) == unicodedata.normalize("NFC", roman)


@pytest.mark.parametrize("bracket, tags", [
    ("onomato./cf. khaḷāḷa", ["onomatopoeia"]), ("Sk. √kṣar, redupl.", ["reduplicated"]),
    ("onomato.?", []), ("Sk. √kṛṣ, redupl.?", []), ("Sk. rājan-onomato.", []),           # only a guess, or only of the second part
])
def test_what_the_bracket_says_of_the_making_of_a_word_is_a_tag(bracket, tags):
    assert [tag for tag, mark in importer.MADE.items() if mark.search(bracket)] == tags


# ---------------------------------------------------------------- the rows

def test_every_article_has_rows_or_a_reason():
    assert list(audit()) == list(links())
    assert len(audit()) == 19_907
    rows = Counter(article_of(key) for key in every_row())
    first = Counter(article_of(row["Entry_Key"]) for row in installed(FIRST))
    for line in audit().values():
        assert (int(line["Rows"]), int(line["First_File"])) == (rows[line["Article"]], first[line["Article"]]), line
    without = [line for line in audit().values() if line["Rows"] == "0"]
    assert len(without) == 28
    assert all(line["Origin"].startswith(("w.r. for", "w. r. for")) for line in without)
    assert {links()[line["Article"]]["Kind"] for line in without} == {"misreading"}


def test_rows_are_complete_and_in_the_order_of_the_book():
    registered = {row["Tag"] for row in table(ROOT / "cldf/tags.csv")}
    assert len(every_row()) == len(installed(FIRST)) + len(installed(REST)) == 20_966
    for stem in (FIRST, REST):
        places = [[int(n) for n in re.findall(r"\d+", row["Entry_Key"])[:2]] for row in installed(stem)]
        assert places == sorted(places)
    for key, row in every_row().items():
        page, entry = article_of(key).split(".")
        assert row["Language_ID"] == "OM" and row["Form"] and row["Native"]
        assert row["Source"] == f"tulpule1999[p. {page}, entry {entry}]"
        tags = row["Tags"].split()
        assert all(tag in registered or tag.startswith("loan:") for tag in tags) and len(tags) == len(set(tags)), row
        assert row["Gloss"] == row["Gloss"].strip(" ;,.") or row["Gloss"].endswith(("etc.", "i.e.", "A.D.")), row
        assert not re.search("[\u0900-\u097f]", row["Form"] + row["Gloss"] + row["Notes"] + row["Etymology"]), row
    assert sum(1 for row in every_row().values() if not row["Gloss"]) == 31


def test_the_rows_of_the_first_import_stay_where_they_were():
    keys = (PACKAGE / "first-file.txt").read_text(encoding="utf-8").split()
    assert [row["Entry_Key"] for row in installed(FIRST)] == keys
    assert len(keys) == 4_704
    retired = table(ROOT / "data/other/form_aliases/20270101-tulpule.csv")
    assert len(retired) == 14
    for line in retired:
        assert line["Retired_Source_Key"] not in every_row() and line["Target_Source_Key"] in every_row()


def test_other_spellings_and_idioms_hang_on_the_headword():
    for key, row in every_row().items():
        head, _, at = key.rpartition(":v")
        ways = [row[name] for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys") if row[name]]
        assert len(ways) <= 1, row
        if at != "1":
            assert ways == [f"{head}:v1"] == [row["Variant_Of_Key"]], row
        elif ":i" in head:
            assert ways == [re.sub(r":i\d+$", ":v1", head)] == [row["Derivation_Parent_Keys"]], row
        elif row["Variant_Of_Key"]:                        # a spelling with an article of its own: straight to the main one
            assert not every_row()[row["Variant_Of_Key"]]["Variant_Of_Key"], row


def test_links_are_those_of_the_table():
    columns = {"reflex": "Parameter_ID", "loan": "Borrowed_From_Key", "variant": "Variant_Of_Key",
               "formed": "Derivation_Parent_Keys", "parts": "Derivation_Parent_Keys", "own": "Derivation_Parent_Keys"}
    for article, link in links().items():
        if link["Kind"] == "misreading":
            continue
        row = every_row()[importer.main_key(article)]
        targets = [t if ":" in t or link["Kind"] == "reflex" else importer.main_key(t) if "." in t else f"id:{t}"
                   for t in link["Target"].split()]
        expected = {columns[link["Kind"]]: "|".join(targets)} if link["Kind"] in columns else {}
        for column in set(columns.values()):
            assert row[column] == expected.get(column, ""), (article, link)
        loan = {"": set(), "unknown": {"loanword"}}.get(link["Loan"], {"loanword", f"loan:{link['Loan']}"})
        assert {tag for tag in row["Tags"].split() if tag.startswith("loan")} == loan, (article, link)
        assert ("uncertain" in row["Tags"].split()) == bool(link["Doubt"] and link["Kind"] not in importer.IN_SIDECAR), (article, link)


def test_every_link_names_the_book_or_claude():
    """The word that the book itself names has the book behind it; the others were worked out by Claude, most of them after Turner
    or after another dictionary."""
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    assert all(f"{{{key}," in bibliography for key in
               ("tulpule1999", "claude-opus-5-6", "CDIAL", *(row["Source"].split("[")[0] for row in other_words().values())))
    assert importer.FIELDS[15:] == ["Link_Source"]         # the 16th column of a source file
    for key, row in every_row().items():
        link, main = links()[article_of(key)], re.fullmatch(r"tulpule:p\d+:e\d+:v1", key)
        if not any(row[c] for c in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys")):
            assert not row["Link_Source"], row
        elif not main or link["Basis"] in ("book", "spelling", "see"):       # other spellings and idioms are the book's, too
            assert row["Link_Source"] == row["Source"], row
        else:
            numbers = [t for t in link["Target"].split() if re.fullmatch(r"\d+[a-z]?(-\d+x?)?", t)]
            others = [other_words()[t]["Source"] for t in link["Target"].split() if ":" in t]
            assert row["Link_Source"] == ";".join(
                [f"CDIAL[{', '.join(numbers)}]"] * bool(numbers) + others + ["claude-opus-5-6"]), (row, link)
    assert every_row()["tulpule:p3:e3:v1"]["Link_Source"] == "tulpule1999[p. 3, entry 3]"          # agara [Sk. agaru]
    # A link is the book's own only where it prints an origin, "cf." or "See"; of gāḍavāṭa it says that it rhymes with āḍavāṭa.
    silent = {article for article, link in links().items() if link["Basis"] == "book" and not audit()[article]["Origin"]}
    assert silent == {"199.2"}
    for article, link in links().items():
        if link["Basis"] in ("spelling", "see"):
            printed = audit()[article]["Origin"] + audit()[article]["Label"] + audit()[link["Target"]]["Origin"]
            assert "cf." in printed or "See" in printed, link
    place = r"tulpule1999\[p\. \d+, entry \d+\]"
    for row in table(FORMS / f"etymologies/{REST}.csv"):
        if re.fullmatch(r"j\d+", row["Etymon_ID"]):             # the head of some of Jambu's sets is the word that the book names
            assert re.fullmatch(rf"{place}|claude-opus-5-6", row["Source"]), row
        else:                                                  # of a word of another language it names the language at most
            assert re.fullmatch(rf"({place};)?claude-opus-5-6", row["Source"]), row


@lru_cache
def turner():
    """Number → headword: entries, their numbered forms and the roots, which link_refs numbers by the alphabet."""
    with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
        entries = [{"ID": row[0], "Name": row[1], "Description": row[3]} for row in csv.reader(stream)]
    names = {row["ID"]: row["Name"] for row in entries}
    return entries, names, {row["ID"]: row["Name"] for row in link_refs.extract_roots(entries)[0]}


def test_numbers_lead_to_the_entries_that_the_table_names():
    entries, names, roots = turner()
    merged = link_refs.compute_merges(entries)
    plain = lambda word: re.sub(r"[^\w√*]", "", unicodedata.normalize("NFD", word).lower().replace("ʰ", "h").replace("ŋ", "ṅ"))
    lacking = {row[0]: row[2] for name in ("20261231-dravidian-loan-donors", "strand3")     # Sanskrit words that Turner lacks
               for row in csv.reader((ROOT / f"data/other/params/{name}.csv").open(encoding="utf-8", newline=""))}
    for article, link in links().items():
        if link["Kind"] not in ("reflex", "loan", "formed", "parts", "own"):
            continue
        for target, name in zip(link["Target"].split(), link["Target_Name"].split(" + "), strict=True):
            if ":" in target:                              # a Kannada or Persian word has its language behind it
                assert other_words()[target]["Form"] == name.split(" (")[0], link
            elif "." in target:
                assert every_row()[importer.main_key(target)]["Form"] == name, link
            elif target in lacking and not target[0].isdigit():
                assert lacking[target] == name, link
            elif target.startswith("r"):
                assert roots[target].strip("√") == name.strip("√"), link
            else:
                # Not an addendum that repeats the word of its main entry, whose page it only leads to. Upaviṣṭa 14327
                # is another word than úpaviśati 2245, and the build leads its words there.
                assert target not in merged or plain(names[target]) != plain(names[merged[target]]), link
                assert target in names or target.split("-")[0] in names, link
                if target in names:
                    assert plain(name) in {plain(names[target]), plain(names[target].split(",")[0])}, (link, names[target])


def test_links_to_other_languages_and_to_jambus_sets_stand_in_the_sidecars():
    wanted = {importer.main_key(article): link for article, link in links().items() if link["Kind"] in importer.IN_SIDECAR}
    assert len(wanted) == 316
    words, sets = {row["Form_ID"] for row in table(ROOT / "data/form-identities.csv")}, {row["ID"] for row in cognate_sets.live()}
    for link in wanted.values():
        assert set(link["Target"].split()) <= (sets if link["Kind"] == "set" else words), link
    for stem, count in ((FIRST, 3), (REST, 313)):
        lines = table(FORMS / f"etymologies/{stem}.csv")
        made = Counter((line["Form_ID"], line["Etymon_ID"], line["Kind"], line["Status"], line["Pos"]) for line in lines)
        ids = importer.permanent_ids(stem, installed(stem), set(wanted))
        assert len(ids) == count
        own = ("the dictionary derives the word from ", "the origin is not the dictionary's")      # the notes of the importer's lines
        assert {line["Form_ID"] for line in lines if line["Notes"].startswith(own)} == set(ids.values())      # none from an earlier run
        for key in ids:
            link = wanted[key]
            relation = {"words": "component", "word": "borrowed", "set": "borrowed" if link["Loan"] else "reflex"}[link["Kind"]]
            for n, target in enumerate(link["Target"].split(), 1):            # the build stops at a part without a position
                assert made[ids[key], target, relation, "uncertain" if link["Doubt"] else "accepted",
                            str(n) if relation == "component" else ""] == 1, (key, link)


@pytest.mark.parametrize("form, gloss, number", [
    ("jūjha", "battle", "10502"), ("gāṇe", "to sing", "4135"), ("māhiera", "maternal home", "10021"),
])
def test_inherited_words_lead_to_their_entry(form, gloss, number):
    assert [row["Parameter_ID"] for row in every_row().values() if row["Form"] == form and gloss in row["Gloss"]] == [number]


@pytest.mark.parametrize("form, gloss, word, meaning", [
    ("yūpa", "sacrificial beast", "yū́pa", "post"),                       # Macdonell: learned words that Turner leaves out
    ("upādāna", "immediate cause", "upādāna", "material cause"),          # … or has under the verb only (dádāti 'gives')
    ("gurukuḷa", "disciples", "gurukula", "teacher"),                     # … a whole compound
    ("gvāhī", "witness", "guwāhī", "evidence"), ("tājuā", "balance", "tarāzū", "balance"),       # Steingass: Persian
])
def test_learned_words_and_loans_lead_to_the_words_of_other_dictionaries(form, gloss, word, meaning):
    row, = [row for row in every_row().values() if row["Form"] == form and gloss in row["Gloss"]]
    other = other_words()[row["Borrowed_From_Key"]]
    assert other["Form"] == word and meaning in other["Gloss"]


def test_a_link_to_another_dictionary_names_its_page():
    key = next(key for key in other_words() if key.startswith("macdonell:"))
    link = importer.Link("parts", ["5", key, "683.1"], basis="read")
    assert [link.key(target) for target in link.targets] == ["id:5", key, "tulpule:p683:e1:v1"]
    assert link.source("the book") == f"CDIAL[5];{other_words()[key]['Source']};claude-opus-5-6"


def test_the_package_is_the_one_that_made_the_rows():
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["sha256 of the tables"].items():
        assert hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() == digest, name
    for name, digest in manifest["sha256 of the output"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    assert manifest["counts"]["rows"] == {stem: len(installed(stem)) for stem in (FIRST, REST)}


# ---------------------------------------------------------------- the notes

def test_the_samples_are_those_that_their_seeds_draw():
    review = table(PACKAGE / "sample-review.csv")
    for seed in dict.fromkeys(line["Seed"] for line in review):
        drawn = [line for line in review if line["Seed"] == seed]
        assert [line["Article"] for line in drawn] == importer.sample(int(seed), links()), seed
    assert all(line["Headword"] == links()[line["Article"]]["Headword"] for line in review)
    assert {line["Text"] for line in review} == {"right"}      # spelling, grammar, meaning and idioms
    assert all(line["Review_Note"] for line in review if line["Link"] != "right")


def gives(text, number):
    return re.search(rf"(?<![\d,.]){number:,}(?!,?\d)", text)


def test_the_notes_give_the_present_numbers():
    notes = (PACKAGE / "README.md").read_text(encoding="utf-8")
    kinds = Counter(link["Kind"] for link in links().values())
    by_the_book = Counter(link["Kind"] for link in links().values() if link["Basis"] in ("book", "spelling", "see") and link["Target"])
    told = {}
    for names, number, named in re.findall(r"^\| (`\w+`(?:, `\w+`)*|empty) \| .+? \| ([\d,]+) \| ([\d,]*) ?\|$", notes, re.M):
        kind = names.replace("`", "").split(", ") if names != "empty" else [""]
        told |= dict.fromkeys(kind)
        assert int(number.replace(",", "")) == sum(kinds[k] for k in kind), kind
        assert int(named.replace(",", "") or 0) == sum(by_the_book[k] for k in kind), kind
    assert told.keys() == kinds.keys()
    forms = Counter(re.sub(r"\d+", "", key.split(":", 3)[3]) + ("" if key.endswith(":v1") else "+") for key in every_row())
    unlinked = Counter(link["Loan"] == "Sanskrit" for link in links().values() if link["Loan"] and not link["Target"])
    elsewhere = Counter(next(t.split(":")[0] for t in link["Target"].split() if ":" in t) for link in links().values() if ":" in link["Target"])
    review = table(PACKAGE / "sample-review.csv")
    verdicts = Counter((line["Link"], line["Seed"]) for line in review)
    for verdict in ("wrong", "incomplete"):
        line = re.search(rf"^\| {verdict} \| (.*) \|$", notes, re.M)[1]
        assert [int(n) for n in line.split(" | ")] == [verdicts[verdict, seed] for seed in dict.fromkeys(line["Seed"] for line in review)]
    tables = {name: len(table(PACKAGE / f"{name}.csv")) for name in ("corrections", "headwords", "nasals", "remarks")}
    with gzip.open(PACKAGE / "citations.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        tables["citations"] = sum(1 for _ in csv.DictReader(stream))
    for number in (len(links()), len(every_row()), len(installed(FIRST)), len(installed(REST)), *forms.values(), *unlinked.values(),
                   *elsewhere.values(),
                   *tables.values(), len(review), len({line["Article"] for line in review}),
                   sum(1 for row in every_row().values() if not row["Gloss"]),
                   json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))["counts"]["rows with a doubtful origin"]):
        assert gives(notes, number), number
    section = re.search(r"^#### Tulpule and Feldhaus's Old Marathi dictionary.*?(?=^#)", (ROOT / "README.md").read_text(encoding="utf-8"), re.M | re.S)[0]
    for number in (len(links()), len(every_row()), forms["i:v"], kinds["reflex"], kinds["loan"], kinds["formed"] + kinds["parts"], kinds["own"],
                   kinds["variant"], kinds["word"] + kinds["words"], kinds["none"] + kinds[""]):
        assert gives(section, number), number


def test_the_bibliography_has_the_source():
    record = re.search(r"@book\{tulpule1999,\n(.*?)\n\}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)[1]
    assert "Copyright 1999 by Anne Feldhaus" in record and "permission via the SARVA project" in record
    assert gives(record, len(links())) and gives(record, len(every_row()))
    for path in re.search(r"provenance += \{(.*?)\}", record)[1].split("; "):
        assert (ROOT / path).exists(), path


# ---------------------------------------------------------------- the built tables

def test_every_row_and_every_link_arrives_in_the_tables():
    if awaits_rebuild("Tulpule and Feldhaus, the words without an entry in Turner", [row["Entry_Key"] for row in installed(REST)]):
        return
    ids, nodes = form_ids(), by_entry_key(every_row())
    name = lambda target: ids.get(target, article(target))      # an entry key, a donor's name, a root (r313) or one of Turner's numbers
    for key, row in every_row().items():
        node = nodes[key]
        assert all(node[column] == row[column] for column in ("Language_ID", "Native", "Source")), (row, node)
        assert node["Gloss"] == public_gloss(row["Gloss"], row["Source"]), (row, node)
        assert set(row["Tags"].split()) <= set(node["Tags"].split()) and "marked borrowing" not in node["Tags"], (row, node)
        parents = [target.removeprefix("id:") for target in row["Derivation_Parent_Keys"].split("|") if target]
        words = [target for target in parents if not re.fullmatch(r"r\d+", target)]     # a root never counts as a part of a compound
        expected = {("reflex", name(row["Parameter_ID"])), ("borrowed", name(row["Borrowed_From_Key"].removeprefix("id:"))),
                    ("variant", name(row["Variant_Of_Key"]))}
        expected |= {("component" if p in words and len(words) > 1 else "derived", name(p)) for p in parents}
        found = {(link["Kind"], link["Parent_ID"]): link for link in links_of(node["ID"])}
        expected = as_built(node["ID"], {(kind, parent) for kind, parent in expected if parent})
        assert expected <= found.keys(), (row, found)
        assert found.keys() - expected <= {(kind, parent) for parent, kind in curated_links(node["ID"])}, (row, found)
