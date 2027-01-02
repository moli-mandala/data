"""Gwynn, A Telugu-English Dictionary (1991): source package tests.

DSAL's pages are not in the repository, so the parser is tested on short articles in the book's style. The
installed files are checked against the audit, which holds the text of every article.
"""

import csv
import gzip
import json
import re
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pytest

import _package_modules
from compiled import article, as_built
from gloss_policy import public_gloss
from originals import NotCheckedHere
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/gwynn_telugu_1991"
STEM = "20261231-gwynn-telugu"
_PACKAGE, (book, entries, import_source, link, loans, outputs, parse, rows, spelling) = _package_modules.load(
    PKG, "book", "entries", "import_source", "link", "loans", "outputs", "parse", "rows", "spelling")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, fields=None):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, fields))


ROWS = read(ROOT / f"data/other/forms/{STEM}.csv", rows.FORM_FIELDS)
BY_KEY = {row["Entry_Key"]: row for row in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
SIDECAR = read(ROOT / f"data/other/forms/etymologies/{STEM}.csv")
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _handle:
    AUDIT = [json.loads(line) for line in _handle]
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))


def key(place, tail=""):
    """``key("298.22", "variant:1")`` → gwynn1991:p298:e22:variant:1"""
    page, number = place.split(".", 1)
    return f"gwynn1991:p{page}:e{number}" + (f":{tail}" if tail else "")


def row(place, tail=""):
    return BY_KEY[key(place, tail)]


def nth(place, number):
    """The key of a word in a heading, 0 for the first. {adoka} still has the one that it had as a form of {adoo}."""
    return key(place, "variant:1" if (place, int(number or 0)) == ("16.12", 1) else f"synonym:{number}" if int(number or 0) else "")


# every word with its key: the ones that the articles are about, and the further words of their headings
WORDS = [(nth(a["entry"], number), word) for a in AUDIT for number, word in enumerate([a, *a.get("others", [])])]
SPELLED = defaultdict(set)                      # every spelling of a word
for _line in ROWS:
    SPELLED[_line["Variant_Of_Key"] or _line["Entry_Key"]].add(spelling.house(_line["Form"]))


def lent(word):
    """The sources of a loan: entries of CDIAL, or records and words of other dictionaries."""
    return word.get("sanskrit", {}).get("cdial") or word.get("donor", {}).get("source") or []


@lru_cache(maxsize=None)
def others():
    """The words of Platts's and McGregor's dictionaries that donors.csv names by their Entry_Key, from the files of those dictionaries."""
    named = {line["source"] for line in read(PKG / "donors.csv") if ":" in line["source"]}
    found = {line["Entry_Key"]: line for name in ("platts-urdu", "platts-urdu-persoarabic", "mcgregor-hindi")
             for line in read(ROOT / f"data/other/forms/20261231-{name}.csv", rows.FORM_FIELDS) if line["Entry_Key"] in named}
    assert set(found) == named
    return found


def in_sidecar(word):
    """Whether a word has several origins or one that belongs to one of its meanings, or comes from a numbered section of CDIAL,
    from a word that is known by its address, or from a Dravidian lender."""
    loan, dravidian = word.get("sanskrit") or word.get("donor") or {}, word.get("dravidian", {})
    return (len(dravidian.get("parents", [])) > 1 or "borrowed_from" in dravidian or "senses" in loan or len(lent(word)) > 1
            or any(re.match(r"\d+[a-z]?-|f_", source) for source in lent(word)))


@lru_cache(maxsize=None)
def sidecar_ids():
    """The f_… ID of every word that has its origin in the sidecar; all at once, because the list of IDs is long."""
    return outputs.permanent_ids(ROWS, {name for name, word in WORDS if in_sidecar(word)}, STEM, ROOT)


def origins(place):
    """The entries that the sidecar names for an article, the one of the main meaning first."""
    return [(line["Etymon_ID"], line["Kind"]) for line in SIDECAR if line["Form_ID"] == sidecar_ids()[key(place)]]


class NoDravidian:
    """In place of link.Dravidian, which reads all words of DEDR."""

    def link(self, forms, meaning):
        return link.Link()


def build(*articles, further=None, made_of=None, compounds=None):
    """The rows that short articles in the notation of parse.show give, without the empty fields.

    ``further`` names the words of a heading that are no spellings of the first, by the number of the article,
    ``made_of`` the word that a word was made of, and ``compounds`` what compounds.csv says.
    """
    words = []
    for number, article in enumerate(articles, 1):
        script, text = article if isinstance(article, tuple) else ("", article)
        found = entries.read(1000, number, script.split(", ") if script else [], parse.unshow(parse.tidy(text)))
        words.append(book.Word(found, text, []))
    made = rows.Rows(book.Book(words, {(1000, number, "words"): value for number, value in (further or {}).items()}
                               | {(1000, number, field): value for (number, field), value in (made_of or {}).items()}),
                     linker=NoDravidian() if compounds else None, compounds=compounds)
    made.build()
    usage = {text["Entry_Key"]: text["Content"] for text in made.texts}
    out = []
    for line in made.forms:
        line = {name: value for name, value in line.items() if value and name not in ("Language_ID", "Source")}
        name = line.pop("Entry_Key")
        out.append(line | ({"usage": usage[name]} if name in usage else {}))
    return out


# ------------------------------------------------------------------ counts and scope


def test_counts_of_the_audit_the_rows_and_the_manifest_agree():
    assert len(AUDIT) == 27675 and len(WORDS) == 27675 + 966 and len(ROWS) == 30669 and len(TEXTS) == 5162
    status = Counter(a["status"] for a in AUDIT)
    assert status == {"entry": 26408, "variant": 1165, "inflection": 100, "left out": 2} == MANIFEST["counts"]["article_status"]
    counts = MANIFEST["counts"]
    assert (counts["articles"], counts["further_words_of_headings"], counts["rows"], counts["usage_texts"]) == (27675, 966, 30669, 5162)
    assert sum(counts["row_links"].values()) == len(ROWS) and counts["sidecar_links"] == len(SIDECAR)
    assert Counter((name.split(":") + ["main"])[3] for name in BY_KEY) == {"main": 27602, "variant": 2040, "synonym": 991, "inflection": 36}


def test_every_article_is_accounted_for_once():
    # a row can stand for two articles: a form that is listed beside its main word and again in its own place
    assert {name for _, word in WORDS for name in word.get("rows", [])} == set(BY_KEY) and len(BY_KEY) == len(ROWS)
    assert [a["entry"] for a in AUDIT if not a.get("rows")] == ["471.1", "471.35"]        # the running head of the page
    pages = Counter(a["entry"].split(".")[0] for a in AUDIT)
    assert set(pages) == {str(page) for page in range(1, 575)}


def test_rows_name_their_page_and_headword():
    printed = {key(a["entry"]): a["printed_page"] for a in AUDIT}
    for line in ROWS:
        assert line["Language_ID"] == "Telugu" and line["Form"].strip() == line["Form"] != ""
        found = re.fullmatch(r"gwynn1991\[p\. (\d+), s\.v\. (\S.*)\]", line["Source"])
        assert found and int(found[1]) == printed[":".join(line["Entry_Key"].split(":")[:3])], line["Entry_Key"]
    # 62 pages of DSAL's begin with an article that begins on the printed page before
    early = [a["entry"] for a in AUDIT if a["printed_page"] != int(a["entry"].split(".")[0])]
    assert len(early) == 62 and all(re.fullmatch(r"\d+\.1", entry) for entry in early)
    assert row("3.1")["Source"] == "gwynn1991[p. 2, s.v. aNTukonu]"


def test_the_article_that_dsal_ran_into_another():
    assert (row("351.17")["Form"], row("351.17.5")["Form"], row("351.17.5")["Gloss"]) == (
        "peelika", "peelu", "(1) to burst, explode; (2) to erupt; (3) (of a gun) to be fired, go off")


# ------------------------------------------------------------------ the installed columns


def test_meanings_are_clean():
    assert sorted(line["Form"] for line in ROWS if not line["Gloss"]) == ["ecculu", "hecculu"]
    for line in ROWS:
        gloss = line["Gloss"]
        rule = gloss.replace(" > ", " → ") if line["Entry_Key"] in (key("165.4"), key("474.23")) else gloss     # sandhi
        assert not re.search(r"[{}\[\]<>|~\ue000-\uf8ff�]|\s{2}|\s[,;:.)]|\(\s|--", rule), (line["Entry_Key"], gloss)
        assert not re.search(r"\b(?:s\.[og]|o\.s|adjvl|advbl|vbl|adj|p\.p|colloq|dial|esp|gen|lit)\.", gloss), (line["Entry_Key"], gloss)
        assert not re.match(r"[,;:.)]", gloss) and not re.search(r"[,;:(—]$", gloss), (line["Entry_Key"], gloss)
        assert gloss.count("(") == gloss.count(")"), (line["Entry_Key"], gloss)


def test_notes_and_etymologies_are_clean():
    for line in ROWS:
        for text in (line["Notes"], line["Etymology"]):
            assert text.count("<i>") == text.count("</i>") and not re.search(r"[{}\ue000-\uf8ff�]|<(?!/?[ip]>)", text), line["Entry_Key"]
        assert re.fullmatch(r"(?:<p>.*</p>)?", line["Etymology"]), line["Entry_Key"]


def test_tags_are_registered():
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS or re.fullmatch(r"loan:[A-Z][a-z]+", tag), tag
    assert {tag: n for tag, n in used.items() if tag.startswith("loan:")} == {
        "loan:Sanskrit": 29, "loan:English": 6, "loan:Hindi": 2, "loan:Urdu": 1}
    for line in ROWS:
        tags = line["Tags"].split()
        assert len(tags) == len(set(tags)) and ("alternate" in tags) <= bool(line["Variant_Of_Key"]), line["Entry_Key"]


def test_a_tag_that_is_rough_leaves_the_exact_word_in_the_notes():
    seen = Counter()
    for a in AUDIT:
        label = re.match(r"(?:<b>[^<]*</b>[^<]*)+<i>([^<]*)</i>", a["html"])        # the first label after the headword
        for short, word in {"class": "classical", "literary": "literary", "slang": "slang"}.items():
            if label and a["status"] == "entry" and re.search(rf"\b{short}\b", label[1]):
                line = BY_KEY[key(a["entry"])]
                tagged = word in line["Notes"] and re.search("formal", line["Tags"])
                assert tagged or f"({word}) " in line["Gloss"], a["entry"]             # the second: of one part of the word
                seen[word] += 1
    assert seen == {"classical": 1192, "slang": 45, "literary": 3}
    assert (row("512.39")["Notes"], row("330.10")["Notes"], row("330.10")["Tags"]) == ("", "classical", "noun formal")


def test_profile_covers_every_form():
    assert not [line["Form"] for line in ROWS if "�" in spelling.house(line["Form"])]
    for gwynn, jambu in {"aNTukonu": "aṇṭukonu", "ankam": "aŋkam", "ṛtwam": "r̩tvam", "jñaanam": "jñānam", "pEElu": "pǣlu", "ayna": "aina",
                         "kaafii": "kāfī", "duḥkham": "duḣkʰam", "śankhu": "śaŋkʰu", "aytee": "aitē", "cawdaa": "caudā"}.items():
        assert spelling.house(gwynn) == jambu


def test_the_telugu_script_agrees_with_the_roman_spelling():
    assert sum(not line["Native"] for line in ROWS) == 106
    assert not [line["Entry_Key"] for line in ROWS if re.search(r"[^\u0c00-\u0c7f\u200c\u200d\s().,!?/-]", line["Native"])]
    assert (row("298.21")["Form"], row("298.21")["Native"]) == ("niluwudoopiDii", "నిలువుదోపిడీ")


def test_usage_texts_belong_to_rows():
    assert {(text["Kind"], text["Format"], text["Position"], text["Form_ID"]) for text in TEXTS} == {("usage", "markdown", "20", "")}
    assert len({text["Entry_Key"] for text in TEXTS}) == len(TEXTS)
    for text in TEXTS:
        content = text["Content"]
        assert text["Source"] == BY_KEY[text["Entry_Key"]]["Source"] and content.strip()
        assert not re.search("[{}\ue000-\uf8ff�]|--", content) and content.count("*") % 2 == 0, text["Entry_Key"]
        assert "\n" not in content or all(line.startswith("- ") for line in content.split("\n")), text["Entry_Key"]


# ------------------------------------------------------------------ links


def test_relations_point_to_rows_and_entries():
    dravidian = {line["ID"] for name in ("dedr", "dbia") for line in read(ROOT / f"data/{name}/params.csv", ["ID"])}
    # a number of the Addenda is good too: the build leads its words to the main entry
    sanskrit = {line["ID"] for line in read(ROOT / "data/cdial/params.csv", ["ID"])}
    donors = {line["ID"] for path in (ROOT / "data/other/params").glob("*.csv") for line in read(path, ["ID"])}
    for line in ROWS:
        name, parent, lender = line["Entry_Key"], line["Parameter_ID"], line["Borrowed_From_Key"]
        assert not parent or parent in dravidian, name
        assert not lender or lender in others() or lender.startswith("id:") and (
            re.fullmatch(r"id:\d+[a-z]?", lender) and lender[3:] in sanskrit or lender[3:] in donors), name
        assert bool(parent) + bool(lender) + bool(line["Variant_Of_Key"]) + bool(line["Derivation_Parent_Keys"]) < 2, name
        for other in filter(None, [line["Variant_Of_Key"], *line["Derivation_Parent_Keys"].split("|")]):
            assert other in BY_KEY and other != name and not BY_KEY[other]["Variant_Of_Key"], name


def test_sidecar_ids_are_those_of_a_build():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    ranks = {}
    for line in SIDECAR:
        assert line["Kind"] in ("reflex", "borrowed") and line["Status"] == "accepted" and line["Source"]
        ranks.setdefault(line["Form_ID"], []).append(int(line["Rank"]))
    assert (len(SIDECAR), len(ranks)) == (1307, 1024) and all(found == list(range(1, len(found) + 1)) for found in ranks.values())
    assert set(sidecar_ids().values()) == set(ranks)
    assert not [name for name in sidecar_ids() if BY_KEY[name]["Parameter_ID"] or BY_KEY[name]["Borrowed_From_Key"] or BY_KEY[name]["Variant_Of_Key"]]


def test_links_follow_the_audit():
    counts, both = Counter(), []
    for name, word in WORDS:
        dravidian, loan, parts = word.get("dravidian", {}).get("parents", []), lent(word), word.get("compound", [])
        both += [name] if dravidian and loan else []
        assert not parts or not dravidian and not loan and set(parts) == set(BY_KEY[name]["Derivation_Parent_Keys"].split("|")), name
        if len(dravidian) == 1 and not in_sidecar(word):
            assert BY_KEY[name]["Parameter_ID"] == dravidian[0], name
        if loan and not in_sidecar(word):
            assert BY_KEY[name]["Borrowed_From_Key"] == (loan[0] if ":" in loan[0] else f"id:{loan[0]}"), name
        counts["one Dravidian entry"] += len(dravidian) == 1
        counts["several Dravidian entries"] += len(dravidian) > 1
        counts["Indo-Aryan"] += "sanskrit" in word
        counts["another source"] += "donor" in word
        counts["compound"] += bool(parts)
    assert counts == {"one Dravidian entry": 6253, "several Dravidian entries": 233, "Indo-Aryan": 4556, "another source": 849, "compound": 7916}
    # each meaning of these five has an origin of its own, the first one before the others: bandu 'bond' and 'vulture', mānam 'measure' and 'honour',
    # which is a loan as well (dbia297), rautu 'rider' and 'stone', vali 'cold' and 'fold of skin', vāsam 'house' and 'rafter'
    assert both == [key("374.7"), key("418.11"), key("459.4"), key("475.25"), key("481.2")]
    assert all([kind for _, kind in origins(place)] == ["borrowed", "reflex"] for place in ("374.7", "418.11", "459.4", "481.2"))
    assert origins("475.25") == [("d5312", "reflex"), ("11412", "borrowed")]


def test_a_link_names_who_made_it():
    """Gwynn states that two spellings are one word, or that a verb is the causative of another. Claude worked out everything else."""
    decided = {nth(a["entry"], number) for a in AUDIT for number in range(len(a.get("others", [])) + 1)
               if {"from", "variant_of"} & {name.removesuffix(f" {number}") for name in a.get("decisions", {})}}
    for name, line in BY_KEY.items():
        found, made_by = [line[field] for field in ("Parameter_ID", "Borrowed_From_Key")], line["Link_Source"]
        if any(found) or "|" in line["Derivation_Parent_Keys"]:
            assert made_by.endswith(book.CLAUDE) and ("[" in made_by or not line["Parameter_ID"]), name
        elif name in decided and (line["Variant_Of_Key"] or line["Derivation_Parent_Keys"]):
            assert made_by == book.CLAUDE, name
        else:                                                                                       # one word said twice is a compound, too
            assert not made_by or made_by == book.CLAUDE and line["Derivation_Parent_Keys"] and not line["Variant_Of_Key"], name
    assert all(line["Source"].endswith(f";{book.CLAUDE}") for line in SIDECAR)
    assert [row(place)["Link_Source"] for place in ("1.1", "282.8", "111.44", "1.2")] == [                # aŋkam, nakka, kamatam, aŋkagaṇitam
        "CDIAL[100];claude-opus-5-6", "dedr[entry 3606];claude-opus-5-6", "dbia[p. 21, no. 79b];claude-opus-5-6", "claude-opus-5-6"]
    assert (ROOT / "cldf/sources.bib").read_text(encoding="utf-8").count(f"\n@misc{{{book.CLAUDE},") == 1


def test_representative_links():
    assert row("282.8")["Form"] == "nakka" and row("282.8")["Parameter_ID"] == "d3606"              # 'jackal'
    assert row("154.22")["Form"] == "gaTTipaDu" and row("154.22")["Parameter_ID"] == "d1148"        # 'to become hard', from gaṭṭi 'hard'
    assert origins("110.36") == [("d1159", "reflex"), ("d1160", "reflex")]                          # kannu 'eye; knot in a bamboo'
    assert row("1.1")["Borrowed_From_Key"] == "id:100"                                              # aŋkam, Sanskrit aṅká
    assert row("447.50")["Borrowed_From_Key"] == "id:10672"                                         # rakkasi, Prakrit rakkʰasī, Sanskrit rākṣasī
    assert row("7.28")["Borrowed_From_Key"] == "id:loan-dbia-3"                                     # akrama, which CDIAL lacks
    # DBIA's words are loans too; a build puts the donor of the set in its place, and the tag "uncertain" where it applies
    assert row("111.44")["Parameter_ID"] == "dbia79b" and not row("111.44")["Borrowed_From_Key"] and row("111.44")["Tags"] == "noun"
    mannika = sidecar_ids()[key("410.23")]                                                          # 'durability; respect'
    assert [(line["Kind"], line["Source"], line["Notes"]) for line in SIDECAR if line["Form_ID"] == mannika] == [
        ("reflex", "dedr[entry 4778];claude-opus-5-6", ""), ("reflex", "dbia[p. 53, no. 291];claude-opus-5-6", "DBIA has mannike 'respect' here")]
    # loans that have changed their shape: jalaga 'leech' from jalūkā, uvida 'woman' from yuvati, mandasa 'chest' from mañjūṣā
    assert [row(place)["Borrowed_From_Key"] for place in ("203.30", "78.37", "403.21")] == ["id:5161", "id:10504", "id:9721"]
    # Sanskrit mukha lent mukʰam 'face', and mogam, which Gwynn lists as another spelling, is the Dravidian word
    assert row("426.1")["Borrowed_From_Key"] == "id:10158" and row("439.33")["Parameter_ID"] == "d4889"
    assert (row("439.33")["Form"], row("439.33")["Notes"]) == ("mogam", "= <i>mukʰam</i>")
    # two Sanskrit words in one article: jāti and jātī
    assert all(kind == "borrowed" for place in ("4.9", "214.2", "450.51") for _, kind in origins(place)) and len(origins("4.9")) == 2


def test_loans_lead_to_the_right_one_of_like_headwords():
    """CDIAL has bhr̥ṅga 'shrike' (9578) and 'bee' (9581), parivēṣa 'circle' (7884) and 'serving of food' (7885), and so on."""
    lender = {"399.1": "id:9581", "322.49": "id:7884", "281.48": "id:7058", "366.15": "id:8789"}    # bʰr̩ŋgam 'bee', parivēṣam 'halo'
    assert {place: row(place)["Borrowed_From_Key"] for place in lender} == lender                   # nandanam 'garden', pravardʰillu 'to grow'
    # the numbered section of the entry that has the word itself: aṣṭami, pratiṣṭʰita, dʰvamsincu 'to destroy'
    assert [origins(place) for place in ("40.20", "362.57", "281.21")] == [[("937-2", "borrowed")], [("8609-2", "borrowed")], [("6896-5", "borrowed")]]
    assert origins("415.20") == [("9972", "borrowed"), ("9964", "borrowed")]                        # mahiṣi 'queen; she-buffalo'
    assert origins("418.11")[0] == ("10041", "borrowed")                                            # mānam 'measure; sense of respect'
    assert row("316.14")["Borrowed_From_Key"] == "id:7714" and row("316.15")["Parameter_ID"] == "dbia250"            # paṇam 'wager', paṇam 'coin'
    assert row("539.5")["Borrowed_From_Key"] == "id:13260"                                          # sariga 'gold lace', Marathi sarī, not Persian zarī


def test_words_that_the_first_import_of_dedr_had_lost():
    """Data PR 94 brought them back. The tables have them, and entry 4453 as a whole, from the rebuild after it."""
    entries = {"12.2": "d82", "62.20": "d410", "94.32": "d914", "169.11": "d1943", "330.45": "d4020", "331.9": "d4020", "353.34": "d4453",
               "413.14": "d4730", "457.23": "d475"}                                                  # aḍusu 'mud', isumanta 'a little', pogaḍa, a tree
    assert {place: row(place)["Parameter_ID"] for place in entries} == entries
    assert BY_KEY[key("330.45", "synonym:1")]["Parameter_ID"] == "d4020"                            # pāradrōlu 'to drive away'
    assert origins("191.39") == [("d2729", "reflex"), ("d2686", "reflex")]                          # cūru 'eaves; to be black with soot'
    assert origins("387.29") == [("d4307", "reflex"), ("d4411", "reflex")]                          # bebbuli 'tiger'
    assert row("176.16")["Borrowed_From_Key"] == "id:4497"                                          # gʰūrṇillu 'to roll', which DEDR has as 'to sound'
    assert not [line["Notes"] for line in SIDECAR if re.search(r"\(or |&lt;|'in:|allomorph|[a-z]see ", line["Notes"])]    # its remarks are no meanings


def test_words_from_tamil_kannada_and_tulu():
    """DEDR has the word in these languages only, and the sidecar names the one that Telugu borrowed."""
    made = [line for line in read(PKG / "editorial.csv") if line["field"] == "lender"]
    assert len(made) == 8
    named = {line["value"].partition("=")[0]: line["value"].partition("=")[2] for line in made}
    known = {line["Form_ID"]: line for line in link.read(ROOT / "data/form-identities.csv") if line["Form_ID"] in named}
    for line in made:
        place, lender = f"{line['page']}.{line['entry']}", line["value"].partition("=")[0]
        assert origins(place) == [(lender, "borrowed")] and not row(place)["Parameter_ID"], line
        assert known[lender]["Status"] == "active" and known[lender]["Language_ID"] == named[lender].split()[0], line
    assert named["f_yvnthp2mh7qys"] == "Tamil tayir" and origins("247.14") == [("f_yvnthp2mh7qys", "borrowed")]       # tairu 'curds'


def test_words_whose_source_turner_does_not_have():
    """donors.csv names a record, or a word that another dictionary brought in, and each exists in the language that it says."""
    lines = read(PKG / "donors.csv")
    named = {line["source"]: line["word"] for line in lines}
    languages = {line["ID"]: line["Name"] for line in read(ROOT / "cldf/languages.csv")}
    known = {line["ID"]: line for path in (ROOT / "data/other/params").glob("*.csv") for line in read(path, ["ID", "Language_ID", "Form"])}
    known |= {line["Form_ID"]: line for line in link.read(ROOT / "data/form-identities.csv") if line["Form_ID"] in named and line["Status"] == "active"}
    known |= others()
    for source, word in named.items():
        assert word.startswith(languages[known[source]["Language_ID"]] + " "), source
    assert Counter(line["word"].split()[0] for line in lines) == {
        "Hindi-Urdu": 234, "Persian": 171, "Marathi": 150, "Arabic": 136, "English": 67, "Sanskrit": 37, "Indo-Aryan": 17, "Tamil": 14, "Kannada": 11,
        "Portuguese": 6, "Turkish": 4, "Latin": 1, "Pali": 1, "Prakrit": 1}
    # the source file names a record, and the sidecar a word of another dictionary: aŋgūru 'grapes', kurcī 'chair'
    assert row("2.10")["Borrowed_From_Key"] == "id:loan-munda-angur" and row("133.56")["Borrowed_From_Key"] == ""
    assert [(line["Etymon_ID"], line["Source"], line["Notes"]) for line in SIDECAR if line["Form_ID"] == sidecar_ids()[key("133.56")]] == [
        ("f_nvvh5lxnvumqg", "uchida-rajapurohit2018[p. 244, col. 2, entry 3];claude-opus-5-6", "Arabic kursī, as in Kannada kurci")]
    # the records that came with this source, one for each word that Jambu did not have in any form
    own = read(ROOT / "data/other/params/20270101-telugu-loan-donors.csv", ["ID", "Language_ID", "Form", "Gloss", "Source"])
    assert len(own) == 26 and {line["ID"] for line in own} <= set(named) and all(line["Gloss"] and "[p. " in line["Source"] for line in own)


def test_a_derived_word_has_an_origin_of_its_base_word():
    origin, parents = defaultdict(set), {name: word.get("dravidian", {}).get("parents", []) for name, word in WORDS}
    for line in ROWS:
        origin[spelling.house(line["Form"])].update(parents.get(line["Variant_Of_Key"] or line["Entry_Key"], []))
    formed = [(line, base[1]) for line in read(PKG / "editorial.csv") if (base := re.fullmatch(r"formed from (.+), which has this origin(; .+)?", line["reason"]))]
    assert len(formed) == 1753
    for line, base in formed:                                                                       # gaṭṭipaḍu 'to become hard', gaṭṭi 'hard'
        assert set(line["value"].split("|")) <= origin[base], (line["page"], line["entry"], base)


STRONG = {"a": "ā", "ā": "ā", "i": "ai", "ī": "ai", "e": "ai", "ē": "ai", "u": "au", "ū": "au", "o": "au", "ō": "au", "r̩": "ār"}


def strengthened(word):
    """How a Sanskrit word begins that is formed from this one with a stronger first vowel: paṇḍita gives pāṇḍityam."""
    before, vowel = re.match("(.*?)(r̩|[aāiīeēuūoō])", word).groups()
    return (before + STRONG[vowel], *([f"{before[:-1]}aiy{vowel}"] if before.endswith("y") else []))    # vyakti, vaiyaktika


def test_a_word_formed_from_another_one_leads_to_it():
    words = dict(WORDS)
    made = [line for line in read(PKG / "editorial.csv") if line["field"].startswith("from")]
    assert len(made) == 3910
    for line in made:                                                                               # kaṣṭapaḍu 'to toil', kaṣṭam 'difficulty'
        number = line["field"].partition(" ")[2]
        name = nth(f"{line['page']}.{line['entry']}", number)
        parent = BY_KEY[name]["Derivation_Parent_Keys"]
        assert spelling.house(line["value"].partition("=")[0]) in SPELLED[parent], line
        # a word formed from a Dravidian one belongs to the entry itself, as DEDR has it, unless another part stands beside that word or it unites several entries
        entries = [] if lent(words[parent]) else [entry for entry in words[parent].get("dravidian", {}).get("parents", []) if re.match(r"d\d", entry)]
        assert len(entries) != 1 or not re.fullmatch(r"formed with the (ending|prefix|verb) [^ ,;]+", line["reason"]), line
        if ending := re.match(r"formed with the ending -([^ ,;]+)", line["reason"]):
            assert any(form.endswith((ending[1], ending[1] + "m")) for form in SPELLED[name]), line
        if line["reason"].endswith("and the first vowel strengthened"):                             # pāṇḍityam 'scholarship', paṇḍita 'scholarly'
            assert any(form.startswith(strengthened(base)) for base in SPELLED[parent] for form in SPELLED[name]), line
    assert (row("118.27")["Form"], row("118.27")["Derivation_Parent_Keys"]) == ("kaSTapaDu", key("118.24"))
    assert row("180.43")["Derivation_Parent_Keys"] == key("180.42")                                 # calam 'obstinacy', not calam 'shaking'
    assert (row("19.24")["Form"], row("19.24")["Derivation_Parent_Keys"]) == ("anarha", key("34.22"))            # 'unfit', arha 'fit'
    assert (row("252.25")["Form"], row("252.25")["Derivation_Parent_Keys"]) == ("tribhujam", key("397.20"))      # 'triangle', bʰujam 'side'
    assert (row("16.12")["Form"], row("16.12")["Parameter_ID"], row("16.12")["Variant_Of_Key"]) == ("adoo", "d1", "")       # adi 'that' and -ō


def test_a_compound_leads_to_its_words():
    lines = read(PKG / "compounds.csv")
    assert len(lines) == len({tuple(line.values())[:3] for line in lines}) == 7916
    assert Counter(line["parts"].count("|") + 1 for line in lines) == {2: 7734, 3: 178, 4: 4}
    named = {}
    for line in lines:
        name = next(name for number in range(5) if line["form"] in SPELLED[name := nth(f"{line['page']}.{line['entry']}", number)])
        named[name] = parts = [part.partition("=") for part in line["parts"].split("|")]
        parents = BY_KEY[name]["Derivation_Parent_Keys"].split("|")
        found = [next(parent for parent in parents if re.fullmatch(f"{key(place)}(:.+)?", parent) and form in SPELLED[parent]) for form, _, place in parts]
        assert list(dict.fromkeys(found)) == parents and name not in parents, line                  # a word can be said twice
    assert set(named) == {name for name, word in WORDS if "compound" in word}
    # cintapaṇḍu 'ripe tamarind', digvijayam 'conquest of the world', vidēśam 'foreign country', whose prefix has an article too,
    # and dʰātusādʰanaśāstram 'metallurgy'
    assert [[form for form, _, _ in named[key(place)]] for place in ("183.24", "262.45", "485.17", "279.17")] == [
        ["cinta", "paṇḍu"], ["dikku", "vijayam"], ["vi", "dēśam"], ["dʰātuvu", "sādʰana", "śāstram"]]


def test_a_linked_word_is_not_among_those_left_out():
    for name, word in WORDS:
        found = word.get("dravidian", {})
        assert not set(found.get("words", [])) & set(found.get("rejected", [])), name
        assert not {left.split(" ")[0] for left in found.get("rejected", [])} & set(found.get("parents", [])), name


def test_the_words_of_a_heading_have_their_own_origins():
    found = {row("157.53", tail)["Form"]: row("157.53", tail)["Borrowed_From_Key"] for tail in ("", "synonym:1")}
    assert found == {"garbhawati": "", "garbhiNi": "id:4062"}                                       # both 'pregnant woman'
    found = {row("67.50", tail)["Form"]: row("67.50", tail)["Parameter_ID"] for tail in ("", "synonym:1")}
    assert found == {"utta": "", "waTTi": "d5233"}                                                  # both 'empty'
    for a in AUDIT:
        for form, place in a.get("elsewhere", {}).items():                                          # a row in another article is enough
            there = [other for name, word in WORDS if re.fullmatch(f"{key(place)}(:.*)?", name) for other in word["rows"]]
            assert form.replace(" ", "") in {spelling.house(BY_KEY[name]["Form"]).replace(" ", "") for name in there}, a["entry"]
    # another spelling than the first can be the one that agrees with the Sanskrit word
    assert row("130.4")["Form"] == "kunkam" and row("130.4")["Borrowed_From_Key"] == "id:3214"      # also kuŋkuma, as in Sanskrit


def test_where_gwynn_says_that_a_word_is_borrowed():
    assert row("286.15")["Tags"].split() == ["noun", "loanword", "loan:English"]                    # nawarasu 'sovereign'
    assert row("18.14")["Tags"].split() == ["prefix", "loanword", "loan:Sanskrit"]
    assert "loanword" not in row("1.1")["Tags"]                                                     # the link alone says so


# ------------------------------------------------------------------ corrections and decisions


def test_corrections_apply_exactly_once():
    fixes = read(PKG / "corrections.csv")
    audit = {a["entry"]: a for a in AUDIT}
    assert len(fixes) == MANIFEST["counts"]["repairs"] == sum(len(a.get("repairs", [])) for a in AUDIT) == 925
    assert {fix["basis"] for fix in fixes} == {"print", "misprint", "layout"} and {fix["field"] for fix in fixes} == {"text", "script", "split"}
    for fix in fixes:
        made = audit[f"{fix['page']}.{fix['entry']}"]["repairs"] if fix["field"] != "split" else [f"{fix['find']} → {fix['replace']}"]
        assert f"{fix['find']} → {fix['replace']}" in made and fix["find"] != fix["replace"], fix


def test_a_correction_that_does_not_fit_stops_the_import():
    def fix(find, replace="x"):
        return {"find": find, "replace": replace}

    assert import_source.repair("today tappers' pot", [fix("pot", "pots"), fix("today", "toddy")]) == "toddy tappers' pots"
    for repairs in ([fix("cow")], [fix("p")], [fix("today tap"), fix("tappers")]):          # absent, twice, overlapping
        with pytest.raises(SystemExit):
            import_source.repair("today tappers' pot", repairs)


def test_decisions_are_recorded():
    made = read(PKG / "editorial.csv")
    assert len(made) == MANIFEST["counts"]["decisions"] == sum(len(a.get("decisions", {})) for a in AUDIT) == 8737
    assert {re.sub(r" \d$", "", line["field"]) for line in made} == {
        "forms", "words", "kind", "key", "variant_of", "target", "gloss", "notes", "tags", "usage", "parent", "lender", "from"}
    assert all(line["reason"] for line in made)


# ------------------------------------------------------------------ parsing


@pytest.mark.parametrize("text, expected", [
    # numbered meanings, a phrase after one of them; the tilde stands for the headword
    ("{jaagaa} _n_. {1} place. {2} _colloq_. house; {~ koTTu} site of a shop; {~ loo} in the house. {3} _econ_. space.", {
        "Form": "jaagaa", "Gloss": "(1) place; (2) (colloquial) house; (3) (economics) space", "Tags": "noun",
        "usage": "- (2) *~ koṭṭu* site of a shop\n- (2) *~ lō* in the house"}),
    # parts for the word classes, and a list inside one
    ("{muuDu} I. _n_. three. II. _adj_. (i) of three; (ii) threefold.", {
        "Form": "muuDu", "Gloss": "(I) three; (II) (i) of three; (ii) threefold", "Tags": "noun adj"}),
    # a register that all meanings share is a tag
    ("{jaloodaram} _n. class_. dropsy.", {"Form": "jaloodaram", "Gloss": "dropsy", "Notes": "classical", "Tags": "noun formal"}),
    # abbreviations, optional letters, the last full stop
    ("{raayu} _v.t_. to write [down] s.g for s.o. at o.'s own cost, etc.", {
        "Form": "raayu", "Gloss": "to write (down) something for someone at one's own cost, etc.", "Tags": "verb tr"}),
    ("{looki} _p.p_. into; {inTloo ~} into the house; {~ raa!} _lit_. come into!", {
        "Form": "looki", "Gloss": "into", "Tags": "postp", "usage": "- *inṭlō ~* into the house\n- *~ rā!* literally come into!"}),
    # what stands in brackets: cases, origins, remarks about Telugu words
    ("{tirugubaDu} _v.i_. to revolt ({-ki}, against); to rebel ({-miida}).", {
        "Form": "tirugubaDu", "Gloss": "to revolt (against); to rebel", "Notes": "<i>-ki</i>: against; <i>-mīda</i>", "Tags": "verb intr"}),
    ("{dampati} _n_. (< {dam} + {pati}) couple.", {
        "Form": "dampati", "Gloss": "couple", "Etymology": "<p>from <i>dam</i> + <i>pati</i></p>", "Tags": "noun"}),
    ("{ceppabaDu} _v.i_. (_passive of_ {ceppu}) to be said.", {
        "Form": "ceppabaDu", "Gloss": "to be said", "Notes": "passive of <i>ceppu</i>", "Tags": "verb intr"}),
    ("{maaTaakabaLam} _n_. beggar (_lit_. one who cries out {maadaakabaLam}!).", {
        "Form": "maaTaakabaLam", "Gloss": "beggar (literally one who cries out mādākabaḷam!)", "Tags": "noun"}),
    # a definition that runs on into its first example
    ("{gaNTa} _n_. bell; e.g., {gaNTa koTTu} to ring a bell.", {
        "Form": "gaNTa", "Gloss": "bell", "Tags": "noun", "usage": "*gaṇṭa koṭṭu* to ring a bell"}),
])
def test_articles(text, expected):
    assert build(text) == [expected]


def test_forms_beside_the_headword():
    assert build(("జాము, జాములు", "{jaamu}, {jaamulu} _n_. watch of three hours (_also_ {jaawu}).")) == [
        {"Form": "jaamu", "Native": "జాము", "Gloss": "watch of three hours", "Notes": "also <i>jāvu</i>", "Tags": "noun"},
        {"Form": "jaamulu", "Native": "జాములు", "Gloss": "watch of three hours", "Tags": "noun alternate", "Variant_Of_Key": key("1000.1")},
        {"Form": "jaawu", "Gloss": "watch of three hours", "Tags": "noun alternate", "Variant_Of_Key": key("1000.1")}]
    assert [line["Form"] for line in build("{aTLaa[gaa/gu]} _adv_. in that way.")] == ["aTLaa", "aTLaagaa", "aTLaagu"]
    assert build("{kannu} _n_. (_pl_. {kaLLu}) eye.")[1] == {
        "Form": "kaLLu", "Gloss": "eye", "Notes": "plural of <i>kannu</i>", "Tags": "noun pl", "Variant_Of_Key": key("1000.1")}


def test_cross_references():
    main = "{paaru}^2^ _v.i_. {1} to flow. {2} to run [away]."
    # another spelling, an inflected form, another word with the same meaning, and a derived word
    assert build(main, "{baaru} _dial. variant of_ {paaru}^2^.")[1] == {
        "Form": "baaru", "Gloss": "(1) to flow; (2) to run (away)", "Notes": "dialectal variant of <i>pāru</i>²",
        "Tags": "verb intr dialectal alternate", "Variant_Of_Key": key("1000.1")}
    assert build(main, "{paari} _past participle of_ {paaru}^2^.")[1] == {
        "Form": "paari", "Gloss": "(1) to flow; (2) to run (away)", "Notes": "past participle of <i>pāru</i>²", "Tags": "verb intr pp",
        "Variant_Of_Key": key("1000.1")}
    assert build(main, "{prawahincu} _same as_ {paaru}^2^ _sense 1_.")[1] == {
        "Form": "prawahincu", "Gloss": "to flow", "Notes": "= <i>pāru</i>² (sense 1)", "Tags": "verb intr"}
    assert build(main, "{paarincu} _causative of_ {paaru}^2^ to let flow.")[1]["Derivation_Parent_Keys"] == key("1000.1")
    # editorial.csv names the loan that a word was made of; a word of the same heading can have been made of another one
    loans_of_it = "{bhayam} _n_. fear.", "{bhiiti} _n_. fear."
    made = build(*loans_of_it, "{bhayapaDu, bhiiticendu} _v.i_. to be afraid.", further={3: "bhiiticendu"},
                 made_of={(3, "from"): "bhayam=1000.1", (3, "from 1"): "bhiiti=1000.2"})
    assert [(line["Form"], line.get("Derivation_Parent_Keys")) for line in made] == [
        ("bhayam", None), ("bhiiti", None), ("bhayapaDu", key("1000.1")), ("bhiiticendu", key("1000.2"))]
    # one row for each of two homonyms
    assert [(line["Form"], line["Gloss"], line.get("Variant_Of_Key")) for line in
            build("{peelu}^1^ _n_. louse.", "{peelu}^2^ _v.i_. to burst.", "{pEElu} _same as_ {peelu}^1^,^2^.")[2:]] == [
        ("pEElu", "louse", key("1000.1")), ("pEElu", "to burst", key("1000.2"))]


def test_a_compound_that_does_not_fit_stops_the_import():
    words = "{cinta} _n_. tamarind.", "{paNDu} _n_. ripe fruit.", "{cintapaNDu} _n_. ripe tamarind."
    first, second = ("cinta", (1000, 1)), ("paṇḍu", (1000, 2))

    def made(*parts, of=(1000, 3), **others):
        return build(*words, compounds={of: {"cintapaṇḍu": list(parts)}}, **others)

    assert [line.get("Derivation_Parent_Keys") for line in made(first, second)] == [None, None, f"{key('1000.1')}|{key('1000.2')}"]
    assert made(first, first)[2]["Derivation_Parent_Keys"] == key("1000.1")
    for wrong in ({"parts": [first, ("puvvu", (1000, 2))]},                                 # no such word there
                  {"parts": [first, second], "of": (1000, 2)},                              # a line on another article
                  {"parts": [first, second], "made_of": {(3, "from"): "cinta=1000.1"}}):    # a second origin
        with pytest.raises(SystemExit):
            made(*wrong.pop("parts"), **wrong)


def test_a_heading_with_two_words():
    heading = ("గర్భవతి, గర్భిణి", "{garbhawati}, {garbhiNi} _n_. pregnant woman; {~ aynadi} she became pregnant.")
    first = {"Form": "garbhawati", "Native": "గర్భవతి", "Gloss": "pregnant woman", "Tags": "noun", "usage": "*~ ainadi* she became pregnant"}
    second = {"Form": "garbhiNi", "Native": "గర్భిణి", "Gloss": "pregnant woman"}
    assert build(heading) == [first, second | {"Tags": "noun alternate", "Variant_Of_Key": key("1000.1")}]
    assert build(heading, further={1: "garbhiNi"}) == [first, second | {"Notes": "= <i>garbʰavati</i>", "Tags": "noun"}]
    with pytest.raises(SystemExit):                                         # the heading has no such word
        build(heading, further={1: "garbham"})
    # a word that the article gives inside, for one of its meanings
    dhruwa = "{dhruwa} _adj_. {1} steady. {2} _sci_. polar (_also_ {dhruwiiya})."
    assert build(dhruwa)[1] == {"Form": "dhruwiiya", "Gloss": "(science) polar", "Tags": "adj alternate", "Variant_Of_Key": key("1000.1")}
    assert "Variant_Of_Key" not in build(dhruwa, further={1: "dhruwiiya"})[1]


def test_a_reference_hangs_on_the_word_that_is_spelled_like_it():
    main, further = "{banjaara}, {lambaaDi}, {sugaali} _n_. name of a tribe.", {1: "lambaaDi|sugaali"}
    assert [(line["Form"], line.get("Variant_Of_Key")) for line in build(main, "{lambaaDa} _variant of_ {banjaara}.", further=further)] == [
        ("banjaara", None), ("lambaaDi", None), ("sugaali", None), ("lambaaDa", key("1000.1", "synonym:1"))]
    # its own row in the heading is enough for a word that has an article as well
    assert [line["Form"] for line in build(main, "{sugaali} _same as_ {banjaara}.", further=further)] == ["banjaara", "lambaaDi", "sugaali"]
    # "A, B same as C, D": in this order
    made = build("{waana} _n_. rain.", "{warSam} _n_. rain.", "{oona}, {warsam} _variant of_ {waana}, {warSam}.")
    assert [(line["Form"], line["Variant_Of_Key"]) for line in made[2:]] == [("oona", key("1000.1")), ("warsam", key("1000.2"))]


def test_a_sense_of_a_word_with_parts():
    main = "{poorambooku} I. _n_. {1} common land. {2} waste land. II. _adj_. idle."
    assert build(main, "{porambooku} _n. same as_ {poorambooku} _sense I_.")[1]["Gloss"] == "(1) common land; (2) waste land"
    assert build(main, "{porambooku} _n. same as_ {poorambooku} _sense 1_.")[1]["Gloss"] == "common land"


@pytest.mark.parametrize("keyed, normal", [
    ("{jaatiiya} ~ to do", "{jaatiiya ~} to do"), ("_see_ {maTTu}^2^ _sense_ I. {3}", "_see_ {maTTu}^2^ _sense I. 3_"), ("lighter -- like cork", "lighter—like cork"),
    ("; ~ (_or_ {poTTa})", "; {~} (_or_ {poTTa})"),
])
def test_signs_are_evened_out(keyed, normal):
    assert parse.tidy(keyed) == normal


# ------------------------------------------------------------------ spelling and matching


def test_the_script_and_the_roman_spelling_are_paired():
    assert spelling.expansions("anka[gaNita] śreeDhi") == ["anka śreeDhi", "ankagaNita śreeDhi"]
    assert spelling.expansions("alaa[gaa/gu]") == ["alaa", "alaagaa", "alaagu"]
    assert spelling.roman("కంటు") == "kaNTu" and spelling.roman("కృష్ణ") == "kṛSNa" and spelling.roman("దుఃఖం") == "duḥkham"
    # the short form first, as the script has it; ḷ after ṭ is not written; what does not fit is reported
    assert spelling.pair(["aTLaagaa", "aTLaa"], ["అట్లా", "అట్లాగా"]) == ([("aTLaa", "అట్లా"), ("aTLaagaa", "అట్లాగా")], [], [])
    assert spelling.pair(["pEEDi"], ["పేడ"])[1:] == (["pEEDi"], ["పేడ"])


def test_words_of_dedr_and_gwynn_compare():
    for dedr, gwynn in {"kaṇṭamu": "kaṇṭam", "koṭṭemu": "koṭṭem", "aṟugu": "arugu", "mū̃gu": "mūgu", "kaṭlu": "kaṭḷu", "pulūgu": "pulugu",
                        "aḍḍamugā": "aḍḍaŋgā"}.items():
        assert link.key(dedr) == link.key(gwynn), dedr
    assert link.key("kolanu") != link.key("kolamu")
    assert link.shared("twenty-one", "21; the number") == {"21"} and link.shared("to repent", "repentance") == {"repent"}
    assert not link.shared("kind of tree", "a kind of small bird")
    assert not link.shared("(1) dog; (2) wolf", "1 cow. DED 2") and "axletree" in link.shared("axletree of a cart", "axle-tree")
    assert str(link.Known("", "ṟappa", "a small stone. DED(N) 271; a small stone", "d321", "dedr")) == "d321 ṟappa 'a small stone'"
    # a build gives an entry without a Proto-Dravidian form the head of its branch, and the importer has to know it all the same
    assert link.PROTO == {line["ID"] for line in read(ROOT / "cldf/languages.csv") if re.match("Proto-(.*Dravidian|Kurukh)", line["Name"])}


def test_words_of_turner_and_gwynn_compare():
    # letters that Telugu does not have: Arabic ḍabṭ, xālin, ʿivaẓ, Persian sifāriś, and Marathi gũʣāīs with its nasal vowel
    for telugu, foreign in {"japtī": "ḍabṭ", "kʰāḷī": "xālin", "sipʰārsu": "sifāriś", "gunjāyiṣī": "gũʣāīs", "kuṣāmattu cēyu": "kuśāmattu",
                            "hālīsikkā": "sikka", "nāgapūr santrā": "santarā"}.items():
        assert loans.close(telugu, foreign), telugu
    for telugu, sanskrit in {"pʰalam": "phála", "aŋkam": "aṅká", "rāju": "rā́jan", "manassu": "mánas", "vākku": "vā́c", "dēśam": "dēśá",
                             "gr̩ham": "gr̥há", "ṭaŋkasāla": "ṭaṅkaśālā", "śʰānti": "śānti", "maŋgaḷam": "maṅgala",
                             "nissaraṇam": "niḣsaraṇa", "kampincu": "kámpatē", "prēmincu": "prēmán", "vardʰillu": "várdhatē",
                             "kōpagillu": "kōpa"}.items():
        assert loans.agree(telugu, sanskrit.replace("ph", "pʰ").replace("dh", "dʰ").replace("ṅ", "ŋ").replace("r̥", "r̩")), telugu
    # a changed shape needs the word of another language, and the length of a vowel counts
    assert not loans.agree("rakkasi", "rākṣasī") and loans.agree("rakkasi", "rakkʰasī") and not loans.agree("kalam", "kāla")
    assert loans.close("rakkasi", "rākṣasī") and not loans.close("rakkasi", "rājan")
    # stripping accents must not turn ś into s, or every word with ś is lost
    assert loans.level("dēśá") == "dēśa"


def test_loans_were_read():
    pairs = read(PKG / "loans.csv")
    named = {(f"{line['page']}.{line['entry']}", line["form"]) for line in pairs}
    assert (len(pairs), len(named)) == (4573, 4556) and Counter(line["basis"] for line in pairs) == {"meaning": 2743, "read": 1827, "note": 3}
    assert sum(bool(line["through"]) for line in pairs) == 703
    others = read(PKG / "donors.csv")
    foreign = {(f"{line['page']}.{line['entry']}", line["form"]) for line in others}
    assert (len(others), len(foreign)) == (850, 849) and Counter(line["basis"] for line in others) == {"meaning": 588, "read": 256, "note": 6}
    assert not foreign & named
    # a word that does not agree with its source is close to it, or to the word of another language that is named, or a note says why it is the source
    assert sum(map(len, loans.read().values())) == len(named | foreign)
    # each has found its word, under the main spelling or another one
    for list_, kind in ((named, "sanskrit"), (foreign, "donor")):
        assert list_ == {(a["entry"], word[kind].get("as") or spelling.house(BY_KEY[name]["Form"]))
                         for a in AUDIT for number, word in enumerate([a, *a.get("others", [])]) if kind in word
                         for name in [nth(a["entry"], number)]}


def test_the_last_sample_has_no_material_error():
    sample, verdicts, rounds = read(PKG / "sample.csv"), read(PKG / "sample-review.csv"), MANIFEST["seeded_samples"]
    assert [unit["Entry"] for unit in sample] == [line["Unit_ID"] for line in verdicts] and len(sample) == rounds[-1]["size"] >= 20
    assert rounds[-1]["material_errors"] == 0 and {line["Material_Error"] for line in verdicts} == {"no"}
    for unit in sample:                                                    # the verdict is on the rows as installed
        for shown in json.loads(unit["Rows"]):
            assert all(BY_KEY[shown["Entry_Key"]][name] == value for name, value in shown.items()), shown["Entry_Key"]


# ------------------------------------------------------------------ compiled tables


# rows that changed together with the links of compounds.csv or after them: adō 'one', which is no form of oka, the misprint madaṭa vippu,
# avaram 'stern', which is no loan, nine words of DBIA that come from the second Sanskrit word of their article, six whose
# entry follows from the words that DEDR gained with data PR 94, eleven loans that led to the wrong one of two like headwords
# or to the entry in place of its section, kēki 'peacock', mukʰam 'face' with the words formed from it and mogam, the loans from
# Tamil, Kannada and Tulu, some of which stood under their entry of DEDR, paṇam 'wager', which is not the coin, and its adverb,
# six words whose base got an entry of DEDR, such as lessagā 'well', and five loans that now lead to the numbered section of their entry
CHANGED = {key("16.12"), key("16.12", "variant:1"), key("38.1"), key("406.9", "synonym:1"), key("424.24", "synonym:1")} | {
    key(place) for place in ("69.55", "69.57", "129.24", "129.25", "141.13", "151.8", "272.37", "272.42",
                                 "62.20", "176.16", "330.45", "331.9", "331.10", "413.14", "40.20", "281.21", "281.48", "293.10",
                                 "322.49", "362.56", "362.57", "366.15", "371.37", "399.1", "415.20",
                                 "138.30", "426.1", "426.2", "426.7", "426.15", "426.19", "439.33", "443.6",
                                 "316.14", "316.16", "89.2", "94.16", "154.13", "220.13", "298.8", "464.17",
                                 "134.20", "152.27", "201.29", "277.45", "380.31")} | {
    key(f"{line['page']}.{line['entry']}") for line in read(PKG / "editorial.csv") if line["field"] == "lender"}


@pytest.fixture(scope="module")
def compiled():
    """What a build made of this source: the nodes by Entry_Key, the links that start there, and the IDs of all entries.

    The links name the model that worked them out (CLAUDE) since the last larger change of the lists. As long as no link in the
    tables does, they lack what came with that change, and the last value says so.
    """
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["Language_ID"] == "Telugu" and "gwynn1991[" in line["Source"] and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    keys = {line["Form_ID"]: line["Source_Key"] for line in link.read(ROOT / "data/form-identities.csv") if line["Form_ID"] in nodes}
    links, waiting = {}, True
    for edge in link.read(ROOT / "cldf/edges.csv"):
        if edge["Child_ID"] in nodes:
            links.setdefault(keys[edge["Child_ID"]], set()).add((edge["Kind"], edge["Parent_ID"]))
            waiting &= book.CLAUDE not in edge["Source"]
    ids = {line["Legacy_ID"]: line["Form_ID"] for line in link.read(ROOT / "cldf/form-id-aliases.csv")}
    ids |= {line["Source_Key"]: line["Form_ID"] for line in link.read(ROOT / "data/form-identities.csv") if line["Source_Key"] in others()}
    if waiting:
        warnings.warn("gwynn1991: the tables wait for a rebuild, so links that they lack are not reported", NotCheckedHere, stacklevel=1)
    return {keys[ident]: node for ident, node in nodes.items()}, links, ids, waiting


def test_every_row_survives_the_build(compiled):
    nodes, _, _, waiting = compiled
    changed = CHANGED if waiting else set()
    assert set(nodes) - changed == set(BY_KEY) - changed
    for name in set(nodes) - changed:
        node, line = nodes[name], BY_KEY[name]
        assert all(node[field] == line[field] for field in ("Language_ID", "Native", "Etymology", "Source")), name
        assert public_gloss(node["Gloss"], node["Source"]) == public_gloss(line["Gloss"], line["Source"]), name
        assert node["Description"] == line["Notes"], name
        assert (node["Original"], node["Form"]) == (line["Form"], spelling.house(line["Form"])), name
        assert set(node["Tags"].split()) - set(line["Tags"].split()) <= {"uncertain"} and set(line["Tags"].split()) <= set(node["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    nodes, links, ids, waiting = compiled
    donors = {ids.get(line["Set_ID"], line["Set_ID"]): line["Donor_ID"]
              for line in read(ROOT / "data/dravidian-loan-sets.csv") if line["Decision"] == "loan"}

    def arrives(kind, entry):
        """A build turns a word under a set of loans into a loan of the word behind the set."""
        entry = ids.get(entry, entry)
        return ("borrowed", ids.get(donors[entry], donors[entry])) if entry in donors else (kind, entry)

    sidecar = {}
    for line in SIDECAR:
        sidecar.setdefault(line["Form_ID"], set()).add(arrives(line["Kind"], line["Etymon_ID"]))
    for name, line in BY_KEY.items():
        if waiting and name in CHANGED:
            continue
        expected = (
            {arrives("reflex", line["Parameter_ID"])} if line["Parameter_ID"] else
            {("borrowed", article(lender) if lender[0].isdigit() else ids.get(lender, lender))} if (lender := line["Borrowed_From_Key"].removeprefix("id:")) else
            {("variant", nodes[line["Variant_Of_Key"]]["ID"])} if line["Variant_Of_Key"] else
            {("component" if "|" in line["Derivation_Parent_Keys"] else "derived", nodes[parent]["ID"])
             for parent in line["Derivation_Parent_Keys"].split("|") if parent}
            or sidecar.get(nodes[name]["ID"], set()))
        expected, found = as_built(nodes[name]["ID"], expected), links.get(name, set())
        assert found == expected or waiting and found < expected, name
