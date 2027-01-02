"""Maya Singh's Panjabi Dictionary (1895): corrections, words, references, compounds, links, loans and spelling."""
import csv
import io
import json
import lzma
import random
import re
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

import pytest
from pybtex.database import parse_file as parse_bibliography

import _package_modules
import source_meta
import tags
from assign_form_ids import assign_ids
from compiled import turner_lists_it, without_persian_arabic_loans
from make_cldf import parse_file, source_entry_dedupe_key

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "data/other/forms/raw_data/singh_panjabi_1895"
_PACKAGE, (importer, extract, headwords, parse, words, lexicon, compounds, links) = _package_modules.load(
    PKG, "import_source", "extract", "headwords", "parse", "words", "lexicon", "compounds", "links")
FIELDS = importer.made.FIELDS
RELATIONS = ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


@cache
def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as handle:
        lines = list(csv.DictReader(handle))
    # The Persian and Arabic loans of all dictionaries stand in one table, which has a test of its own.
    return without_persian_arabic_loans(lines) if path == importer.LINKS.relative_to(ROOT) else lines


def package(name):
    return table((PKG / name).relative_to(ROOT))


@cache
def rows():
    with importer.FORMS.open(encoding="utf-8", newline="") as handle:
        return {line[10]: dict(zip(FIELDS, line, strict=True)) for line in csv.reader(handle)}


@cache
def audit():
    return list(csv.DictReader(io.StringIO(lzma.decompress(importer.AUDIT.read_bytes()).decode())))


@cache
def sidecar():
    """The lines of the etymology file: those that the importer writes, and those that were added afterwards."""
    linked = {lexicon.long(line["entry"]) for line in package("links.csv") if line["parents"]}
    own = {importer.form_id(key, number) for number, key in enumerate(rows()) if key in linked}
    parts = [], []
    for line in table(importer.LINKS.relative_to(ROOT)):
        parts[line["Form_ID"] not in own or turner_lists_it(line)].append(line)
    return parts


def row(name):
    """The row of an entry, `301.6`, or of another word or a compound under it, `301.6:srk`, `24.1:c2`."""
    return rows()[lexicon.long(name)]


def text(name, kind):
    """The longer text of a row: its phrases (usage) or what the book tells about the thing (source-note)."""
    found = [line["Content"] for line in table(importer.TEXTS.relative_to(ROOT)) if (line["Entry_Key"], line["Kind"]) == (lexicon.long(name), kind)]
    return found[0] if found else ""


# ---------------------------------------------------------------- the importer and its tables


class Watched(dict):
    """A table of decisions that remembers what was looked up in it."""

    def __init__(self, decisions):
        super().__init__(decisions)
        self.asked = set()

    def get(self, key, default=None):
        self.asked.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.asked.add(key)
        return super().__contains__(key)


@pytest.fixture(scope="module")
def built():
    """The importer's output (a minute's work), and which decisions it used."""
    readers = {"reference-readings.csv": (lexicon, "readings"), "compound-readings.csv": (compounds, "readings"), "homographs.csv": (words, "homographs"),
               "spelling-pairs.csv": (lexicon, "pairs"), "links.csv": (links, "table")}
    watched = {name: Watched(getattr(module, reader)()) for name, (module, reader) in readers.items()}
    spelled, articles, respell = set(), words.articles, words.respell
    kept = []
    with pytest.MonkeyPatch.context() as patch:
        for name, (module, reader) in readers.items():
            patch.setattr(module, reader, lambda decisions=watched[name]: decisions)
        patch.setattr(words, "respell", lambda markup, numbers: respell(markup, numbers, spelled))
        patch.setattr(words, "articles", lambda: kept or kept.extend(articles()) or kept)
        output = importer.build()
    return {"output": output, "unused": {name: set(decisions) - decisions.asked for name, decisions in watched.items()}, "spelled": spelled, "articles": kept}


def test_the_importer_rebuilds_the_installed_files(built):
    rows_, texts, own, lines = built["output"]
    assert importer.written(FIELDS, rows_, header=False) == importer.FORMS.read_bytes()
    assert importer.written(importer.made.TEXT_FIELDS, texts) == importer.TEXTS.read_bytes()
    assert importer.written(importer.made.LINK_FIELDS, importer.with_later_links(rows_, own)) == importer.LINKS.read_bytes()
    assert importer.written(importer.made.AUDIT_FIELDS, lines) == lzma.decompress(importer.AUDIT.read_bytes())
    assert importer.summary(*built["output"]) == json.loads(importer.MANIFEST.read_text(encoding="utf-8"))


def test_every_decision_still_has_an_effect(built):
    # extract.py stops by itself if a correction of a headword or a text does not fit exactly once.
    assert built["unused"] == dict.fromkeys(built["unused"], set())
    misspelled = {(line["wrong"].lower(), line["entry"]) for line in package("spelling.csv")} | {line["name"] for line in package("latin.csv")}
    assert misspelled - built["spelled"] == set()
    articles = {f"{member.page}.{member.number}": article for article in built["articles"] for member in article.members}
    for line in package("phrase-words.csv"):
        assert any((run["words"] or run["text"]).startswith(line["begins"]) for run in articles[line["entry"]].runs), line
    entries = {f"{entry.page}.{entry.number}": parse.flat(words.respell(entry.markup, ()))[0] for entry in extract.entries()}
    for line in package("later-senses.csv"):
        assert line["begins"] in entries[line["entry"]], line
    linked = {line["entry"]: line for line in package("links.csv")}
    for line in package("link-decisions.csv"):
        assert [linked[line["entry"]][name] for name in ("kind", "parents", "rule")] == [line["kind"], line["parents"], line["reason"]], line


def test_every_printed_entry_is_accounted_for():
    entries = {f"{entry.page}.{entry.number}" for entry in extract.entries()}
    assert len(entries) == 28874
    # Page 23 is the middle of the entry AKKH, which DSAL gives on page 24.
    assert {int(entry.split(".")[0]) for entry in entries} == set(range(1, 1222)) - {23}
    assert {line["Entry"].split(":")[0] for line in audit() if line["Kind"] == "headword"} == entries
    assert {line["Entry_Key"] for line in audit()} == set(rows())
    alone = {line["Entry_Key"] for line in audit() if line["Kind"] in ("headword", "compound")}
    assert alone == set(rows())
    # The entry below is printed twice, once more under another spelling of its Gurmukhi.
    repeated = [line for line in audit() if line["Stored_As"] == "the same word as the entry before it"]
    assert len(repeated) == 85 and all(line["Entry_Key"] in rows() for line in repeated)


def test_the_two_spellings_of_a_headword_agree_or_were_decided():
    entries = extract.entries()
    undecided = [entry for entry in entries if headwords.differences(entry.gurmukhi, entry.roman) and not entry.decision]
    assert undecided == []
    assert headwords.differences("ਅਚੰਬਾ", "achambhá") == [("ਬ", "bh")]                 # DSAL
    assert headwords.differences("ਅਚੰਭਾ", "achambhá") == []                            # the book
    # The addak is printed over the letter that it doubles, and a small r under a letter came out as a bare virama.
    assert row("24.1")["Native"] == "ਅੱਖ" and "੍ਰ" in row("861.1")["Native"]
    decisions = Counter(line["decision"] for line in package("headword-corrections.csv"))
    assert decisions == {"roman": 608, "gurmukhi": 562, "as printed": 436, "both": 21, "one phrase": 2}


def test_corrections_change_something_and_name_their_reason():
    for line in package("text-corrections.csv"):
        assert line["copy"] != line["read_as"] and line["reason"], line
    assert "out of caste" in row("90.1")["Gloss"]                                       # DSAL has lost the f at the line end
    assert text("90.14", "source-note").startswith("This definition breaks off in the print") and not row("90.14")["Gloss"]
    copies = {line["Entry"]: line for line in audit() if line["Kind"] == "headword"}
    assert (copies["3.24"]["Copy_Gurmukhi"], copies["3.24"]["Correction"], row("3.24")["Native"]) == ("ਅਚੰਬਾ", "gurmukhi", "ਅਚੰਭਾ")


# ---------------------------------------------------------------- rows


def test_rows_are_complete_and_registered():
    languages = {line["ID"] for line in table("cldf/languages.csv")}
    dialects = {line["Tag"]: line["Language_ID"] for line in table("cldf/dialects.csv")}
    allowed = tags.GRAMMATICAL_TAGS | tags.GENDER_TAGS | {"uncertain", "loanword"}
    for key, line in rows().items():
        page = re.fullmatch(r"singh:p(\d+):e\d+b?(?::\d)?(?::c\d+(?::\d+)?)?(?::(?:P|srk|poth|kgr))?", key)
        assert page and line["Source"] == f"singh[p. {page[1]}]" and line["Form"] and line["Language_ID"] in languages, line
        assert all(unicodedata.is_normalized("NFC", value) and value == value.strip() and "�" not in value for value in line.values()), line
        assert sum(bool(line[name]) for name in RELATIONS) <= 1, line
        heard = [tag for tag in line["Tags"].split() if tag.startswith("dialect:")]
        assert all(dialects[tag] == line["Language_ID"] for tag in heard) and bool(heard) == (line["Language_ID"] == "srk"), line
        rest = {tag for tag in line["Tags"].split() if not tag.startswith(("dialect:", "loan:"))}
        assert rest <= allowed, line
        assert bool(line["Native"]) <= (":c" not in key), line                          # compounds are printed in roman only
        for name in ("Variant_Of_Key", "Derivation_Parent_Keys"):
            assert not line[name] or line[name] in rows() and line[name] != key, line
        main = rows().get(line["Variant_Of_Key"])
        assert not main or not main["Variant_Of_Key"] and main["Language_ID"] == line["Language_ID"], line
    assert Counter(line["Language_ID"] for line in rows().values()) == {"P": 32481, "srk": 2640, "kgr": 501, "poth": 462}


def test_a_sense_with_a_dialect_label_is_a_row_of_its_own_language():
    # DHAṚÍ s. f. A weight of ten seers; ...;—(M.) The mode in which women wear their hair ...:—dhaṛí jamáuṉí or láuṉí, v. n. ...
    assert row("301.6")["Gloss"].startswith("a weight of ten seers;") and row("301.6")["Language_ID"] == "P"
    assert row("301.6:srk")["Gloss"].startswith("the mode in which women wear their hair")
    # The label holds for its own sense only, so the phrases after it belong to the headword.
    assert text("301.6", "usage").startswith("- *dʰaṛī jamāuṇī* or *dʰaṛī lāuṇī* ‘to make the line on the lips")
    assert not text("301.6:srk", "usage")
    assert [row(name)["Language_ID"] for name in ("445.1:poth", "1060.1:kgr")] == ["poth", "kgr"]


def test_words_of_one_spelling_are_told_apart_by_their_origins():
    names = [name for name in map(lexicon.short, rows()) if re.match(r"1060\.1(?!\d|:c)", name)]
    assert [row(name)["Gloss"].split(";")[0] for name in names] == [
        "a fountain, a view", "milk", "a plot of land in the sailábá cultivated by a separate tenant or set of tenants",
        "a small running spring", "a silky headed small grass (Imperata Kœnigii, Nat. Ord. Gramineæ) abundant at low spots in many parts of the Punjab plains"]
    assert row("1060.1:2")["Etymology"] == "Corrupted from the Persian word Shír"
    assert [row(name)["Gloss"] for name in ("582.1:2", "582.1:3")] == ["eating", "a mine"]
    assert row("582.1")["Variant_Of_Key"] == lexicon.long("581.25")
    assert row("520.10")["Parameter_ID"] == "10535" and row("520.11")["Parameter_ID"] == "10512"        # júṉ 'birth' and júṇ 'louse'


def test_spellings_of_one_word_are_variants_of_the_one_that_is_explained():
    assert row("4.17")["Variant_Of_Key"] == lexicon.long("4.18") and row("4.18")["Parameter_ID"] == "38"       # achchhar, akkhar
    assert row("925.7")["Variant_Of_Key"] == lexicon.long("925.17")                                            # PÍPAL, see Pippal
    assert row("925.7")["Gloss"].startswith("the peepul or sacred fig tree")
    # Two words that are explained alike but sound different are no spellings of each other.
    assert not row("545.24")["Variant_Of_Key"] and row("545.24")["Notes"] == "same as *kā̃jī*"


def test_a_compound_refers_to_the_plant_and_not_to_the_elephant():
    # PÍPAL ...:—gaj pípal, s. m. See in Gaj. The elephant is gaj; the plant stands there as gajpípal.
    assert row("925.7:c2")["Form"] == "gaj pípal" and row("925.7:c2")["Gloss"] == row("357.1")["Gloss"]
    assert row("925.7:c2")["Gloss"].startswith("a tree (Abies Smithiana)") and row("925.7:c2")["Notes"] == "see *gajpīpal*"


def test_compounds_are_rows_and_phrases_are_texts():
    assert row("1.2:c1")["Form"] == "áb-dáṉá" and row("1.2:c1")["Derivation_Parent_Keys"] == lexicon.long("1.2")
    assert {"compound", "noun"} <= set(row("1.2:c1")["Tags"].split())
    assert "multiword-expression" in row("24.1:c2")["Tags"].split() and row("24.1:c2")["Form"] == "akkh bachá ke"
    lines = text("24.1", "usage").split("\n")
    assert "*akkʰ badalnā* or *akkʰ badal laiṇā* ‘to regard with altered looks;" in "\n".join(lines) and all(line.startswith("- ") for line in lines)
    assert not any(line["Form"] == "akkh badalná" for line in rows().values())
    # Hyphens stay as printed.
    assert row("30.3")["Form"] == "ambíá-haldí" and row("153.24")["Form"] == "bií-sab·hán"


@pytest.mark.parametrize("printed, heads, read", [
    ("akál maut or mirt", ["akál"], ["akál maut", "akál mirt"]),
    ("akkh badalná or badal laiṉá", ["akkh"], ["akkh badalná", "akkh badal laiṉá"]),
    ("jid charh jáṉí, charhṉí", ["jid"], ["jid charh jáṉí", "jid charhṉí"]),
    ("laṇgar waṇḍṉá, járí karná", ["laṇgar"], ["laṇgar waṇḍṉá", "laṇgar járí karná"]),
    ("bágbáṉ, váṉ", ["bág"], ["bágbáṉ", "bágváṉ"]),
    ("dukh dáí, dukh dáik, dukh dáiṉ", ["dukh"], ["dukh dáí", "dukh dáik", "dukh dáiṉ"]),
])
def test_shortened_phrases_are_written_out(printed, heads, read):
    assert compounds.alternates(printed, heads) == read


def test_an_entry_is_cut_at_its_dashes_and_labels():
    parsed = parse.parse("<i>s. m</i>. A thread, a string;—(<i>M</i>.) a small string; <i>i. q. Ḍor:—dhággá pauṉá, v. a</i>. To thread a needle:—"
                         "<i>dhaggá tawít, s. m</i>. A charm")
    assert [(group["text"], group.get("dialects", []), group["same"]) for group in parsed["groups"]] == [("A thread, a string", [], []), ("a small string", ["M"], ["Ḍor"])]
    assert [(run["words"], run["classes"], run["text"]) for run in parsed["runs"]] == [
        ("dhággá pauṉá", "v a", "To thread a needle"), ("dhaggá tawít", "s m", "A charm")]
    # A remark is no part of the meaning.
    assert words.meaning_and_remark("A tree found in the hills. The wood is hard.") == (["A tree found in the hills."], [], "The wood is hard.")


def test_meanings_hold_no_labels_and_no_references():
    label = re.compile(r"\((?:M|K|Poṭ?|A|P|S|H|V)\.?\)|\bi\. ?q\.|\bc\. ?w\.|:—|<|(?:^|; )(?:s|v|a|ad)\. |\b[Cc]orrupt(?:ed|ion) (?:from|of) the (?:Arabic|Persian|Sanskrit)")
    for line in rows().values():
        gloss = line["Gloss"]
        assert not label.search(gloss) and not re.search(r"^[,;.) ]|[,;(]$|\s[,;]|\s\s|\(\s", gloss), line
        assert gloss.count("(") == gloss.count(")"), line
    # The word class of MÁLTÍ and the misspelled name of its plant (Agaṇosna) are corrected.
    assert row("714.8")["Gloss"].endswith("a white odoriferous flower (Aganosma Roxburghii)")
    assert text("357.1", "source-note").startswith("The timber is soft and light")
    assert row("1188.5")["Notes"] == row("1188.5:srk")["Notes"] == "also said with v"
    assert row("1.1")["Notes"] == "imperative of *āuṇā*" and row("1.1")["Derivation_Parent_Keys"] == lexicon.long("56.23")


# ---------------------------------------------------------------- links and loans


def test_links_are_those_of_the_table():
    headword = {line["entry"]: line for line in package("links.csv")}
    in_sidecar = {}
    for line in sidecar()[0]:
        in_sidecar.setdefault(line["Form_ID"], []).append(line)
    merged = {line["Addendum_ID"] for line in table("cldf/merges.csv")}
    linked = 0
    for number, (key, line) in enumerate(rows().items()):
        found = headword.get(lexicon.short(key), {"parents": "", "kind": ""})
        parents = found["parents"].split()
        if line["Variant_Of_Key"]:
            continue                                                                    # it has the link of its main spelling
        if line["Parameter_ID"]:
            assert [line["Parameter_ID"]] == parents and found["kind"] == "reflex", line
        elif line["Borrowed_From_Key"]:
            assert [line["Borrowed_From_Key"].removeprefix("id:")] == parents and found["kind"] == "borrowed", line
        else:
            lines = in_sidecar.pop(importer.form_id(key, number), [])
            assert [(link["Etymon_ID"], link["Kind"]) for link in lines] == [(parent, found["kind"]) for parent in parents], line
            assert [link["Rank"] for link in lines] == [str(n) for n in range(1, len(lines) + 1)]
        linked += bool(parents)
        assert not {parent.split("-")[0] for parent in parents} & merged, line          # those pages only redirect
    assert not in_sidecar and linked == 6375
    # Every link says what it rests on, and names the entries of CDIAL that were considered and left out.
    assert all(line["rule"] for line in headword.values())
    assert headword["1.1"]["parents"] == "" and "13276 ā" in headword["1.1"]["considered"]


def test_links_added_after_the_import():
    """They were found by comparing the words that CDIAL does not print with its entries and with each other (see README.md)."""
    own, later = sidecar()
    assert own + later == table(importer.LINKS.relative_to(ROOT))
    assert Counter(line["Kind"] for line in later) == {"derived": 2581, "reflex": 1776, "borrowed": 826, "component": 203} and len({line["Form_ID"] for line in later}) == 5281
    assert all((line["Rank"] == "1" or turner_lists_it(line)) and line["Notes"] and line["Source"] for line in later)
    assert Counter(line["Status"] for line in later) == {"accepted": 5322, "uncertain": 64}
    named = {importer.form_id(key, number): line for number, (key, line) in enumerate(rows().items())}
    for line in later:
        assert turner_lists_it(line) or not any(named[line["Form_ID"]][name] for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key")), line
        # What Singh or Turner takes from Persian or Arabic has no Indo-Aryan origin.
        assert not {"loan:Persian", "loan:Arabic"} & set(named[line["Form_ID"]]["Tags"].split()) or line["Kind"] in ("derived", "component"), line
    merged = {line["Addendum_ID"] for line in table("cldf/merges.csv")}
    assert not {line["Etymon_ID"].split("-")[0] for line in later} & merged
    of = {importer.form_id(key, number): lexicon.short(key) for number, key in enumerate(rows())}
    kinds = {of[line["Form_ID"]]: (line["Kind"], of.get(line["Etymon_ID"], line["Etymon_ID"]), line["Notes"]) for line in later}
    assert kinds["812.2"] == ("reflex", "7136", "neṛ < nikaṭam; inherited: has lost k between vowels")
    assert kinds["149.5"] == ("borrowed", "11930", "bibek < vivēka; a loan: keeps k between vowels")
    # Turner prints haḍḍ, which is the Panjabi word; the long vowel and the single consonant are Hindi.
    assert kinds["430.3"] == ("borrowed", "13952", "hāṛ < haḍḍa; a loan from Hindi, the Panjabi word is haḍḍ") and row("419.1")["Parameter_ID"] == "13952"
    assert kinds["314.10"] == ("derived", "314.3", "ḍʰulvāī, derived from ḍʰulāuṇā")


def test_loans_lead_to_words_that_turner_still_has():
    """A word of CDIAL gets a new address when it is filed under another language, and a link to the old one stops the build."""
    own, later = ({line["Etymon_ID"] for line in lines if line["Etymon_ID"].startswith("f_")} for lines in sidecar())
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        named = {line["Form_ID"]: (line["Language_ID"], line["Original"]) for line in csv.DictReader(handle) if line["Form_ID"] in own | later}
    with (ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as handle:
        printed = {(line[0], line[2]) for line in csv.reader(handle)}
    assert named.keys() >= own
    # cunnī 'veil' is formed from cunnā in McGregor's Hindi dictionary, whose words get into the tables with the next rebuild.
    assert later - named.keys() <= {"f_ixdarg25xoux6"}
    assert not {address: named[address] for address in own if named[address] not in printed}


def test_a_loan_is_marked_where_the_book_or_turner_names_the_lender():
    for line in rows().values():
        loan, lenders = "loanword" in line["Tags"].split(), [tag for tag in line["Tags"].split() if tag.startswith("loan:")]
        assert loan or not lenders, line
        assert not (loan and line["Parameter_ID"]) and (loan or not line["Borrowed_From_Key"]), line
    assert "loan:Persian" in row("1.2")["Tags"].split() and row("1.2")["Etymology"] == "Persian"
    # Singh takes khán 'a mine' from Persian kán. Turner shows that it is Sanskrit khā́ni, so it is no loan; the statement stays.
    assert row("582.1:3")["Parameter_ID"] == "3873" and row("582.1:3")["Etymology"] == "Corrupted from the Persian word Kán"
    assert "loanword" not in row("582.1:3")["Tags"].split()
    # Turner names these behind an arrow: "H. hāthī (→ P. hāthī)". The basket is his loan, the branch of the same name is not.
    assert "loan:Hindi" in row("436.18")["Tags"].split() and "loan:Hindi" in row("265.2:2")["Tags"].split()
    assert row("265.2")["Parameter_ID"] == "5546" and row("1047.12")["Borrowed_From_Key"] == "id:12424"


# ---------------------------------------------------------------- spelling and addresses


def test_the_sound_profile_reads_every_word():
    errors = io.StringIO()
    parsed, counts = parse_file(str(importer.FORMS), errors, file_num=importer.STEM)
    assert counts == {"converted": 36084, "for_conversion": 36084} and not errors.getvalue()
    forms = {line.entry_key: line.form for line in parsed}
    assert not any("�" in form for form in forms.values())
    for name, form in {"24.1": "akkʰ", "4.17": "accʰar", "56.23": "āuṇā", "520.11": "jū̃", "545.24": "kā̃cī", "1057.5": "siŋgʰ", "357.1": "gajpīpal",
                       "153.24": "biī-sabhān", "30.3": "ambīā-haldī", "861.1": "pañjhattar", "1180.14": "vā"}.items():
        assert forms[lexicon.long(name)] == form, name
    # Nothing merges in the build.
    meta = source_meta.load()
    assert len({(line.lang, line.param, line.form, source_entry_dedupe_key(line, meta)) for line in parsed}) == 36084


def test_a_corrected_or_moved_row_keeps_its_address():
    some = random.Random(1895).sample(list(rows().values()), 2000)
    lines = [{"ID": f"{importer.STEM}-{n}", "Language_ID": line["Language_ID"], "Original": line["Form"], "Form": line["Form"], "Gloss": line["Gloss"],
              "Native": line["Native"], "Source": line["Source"], "Status": "unlinked"} for n, line in enumerate(some)]
    keys = {line["ID"]: old["Entry_Key"] for line, old in zip(lines, some)}
    first, registry = assign_ids(lines, [], keys)
    assert len(set(first.values())) == 2000
    later = [{**line, "ID": f"new {line['ID']}", "Form": "corrected", "Gloss": "corrected"} for line in reversed(lines)]
    second, _ = assign_ids(later, registry, {f"new {place}": key for place, key in keys.items()})
    assert all(second[f"new {place}"] == address for place, address in first.items())


# ---------------------------------------------------------------- the review


def test_the_reviewed_samples_can_be_drawn_again():
    review = package("sample-review.csv")
    names = sorted(f"{entry.page}.{entry.number}" for entry in extract.entries())
    seeds = [line["Sample"] for line in review if line["Sample"].startswith("entries, seed ")]
    assert Counter(seeds) == {f"entries, seed {seed}": importer.SAMPLE_SIZE for seed in range(1, 21)}
    for seed in range(1, 21):
        assert {line["Unit_ID"] for line in review if line["Sample"] == f"entries, seed {seed}"} == set(random.Random(seed).sample(names, importer.SAMPLE_SIZE))
    assert {line["Unit_ID"] for line in review} <= set(names)
    assert {line["Material_Error"] for line in review} == {"yes", "no"}
    assert not [line for line in review if line["Sample"] == "entries, seed 20" and line["Material_Error"] == "yes"]


def test_the_book_is_in_the_bibliography():
    book = parse_bibliography(str(ROOT / "cldf/sources.bib")).entries["singh"]
    assert book.fields["year"] == "1895" and "Maya" in str(book.persons["author"][0])
    assert book.fields["license"].startswith("Used by permission via the SARVA project")
    meta = json.loads(importer.MANIFEST.read_text(encoding="utf-8"))
    assert meta["entries"] == 28874 and meta["rows"] == len(rows()) == 36084 and meta["permission"] == "permission via the SARVA project"
