"""Turner, A Comparative and Etymological Dictionary of the Nepali Language (1931): source package tests.

DSAL's pages are not in the repository, so the parser is tested on short pieces in the book's style. The
installed files are checked against the audit, which holds the text of every article.
"""

import csv
import gzip
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import as_built, without_persian_arabic_loans, without_version
from gloss_policy import public_gloss
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/turner_nepali_1931"
STEM = "20261231-turner-nepali"
_PACKAGE, (devanagari, headwords, import_source, match, model, origin, outputs, parse) = _package_modules.load(
    PKG, "devanagari", "headwords", "import_source", "match", "model", "origin", "outputs", "parse")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, header=True):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


RAW = read(ROOT / f"data/other/forms/{STEM}.csv", header=False)
ROWS = [dict(zip(model.FORM_FIELDS, row)) for row in RAW]
BY_KEY = {row["Entry_Key"]: row for row in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
SIDECAR = without_version(without_persian_arabic_loans(read(ROOT / f"data/other/forms/etymologies/{STEM}.csv")))
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _handle:
    AUDIT = [json.loads(line) for line in _handle]
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
FORM_IDS = {key: mint_id(fingerprint({}, key), f"{STEM}-{i}", set()) for i, key in enumerate(BY_KEY)}
_BY_IMPORTER = {FORM_IDS[a["rows"][0]] for a in AUDIT if a.get("rows") and a.get("link", {}).get("parent")}
OWN = [link for link in SIDECAR if link["Form_ID"] in _BY_IMPORTER]
LATER = [link for link in SIDECAR if link["Form_ID"] not in _BY_IMPORTER]         # added to other words afterwards


def row(place, tail=""):
    """The row of an article, ``row("298.22", "inflection:1")``."""
    page, number = place.split(".")
    return BY_KEY[f"turner1931:p{page}:e{number}" + (f":{tail}" if tail else "")]


def article(text):
    """What the parser finds in an article, without the empty fields."""
    return {name: value for name, value in parse.read_article(text).items() if value}


# ------------------------------------------------------------------ counts and scope


def test_counts_of_the_audit_the_rows_and_the_manifest_agree():
    assert len(AUDIT) == 26505 and len(ROWS) == 27305 and {len(line) for line in RAW} == {15}
    status = Counter(a["status"].split(":")[0] for a in AUDIT)
    assert status == {"entry": 19191, "variant": 5700, "equals": 595, "phrase": 570, "addendum": 239,
                      "grammatical form": 167, "own row": 35, "left out": 8}
    assert MANIFEST["counts"]["article_status"] == status
    assert (MANIFEST["counts"]["articles"], MANIFEST["counts"]["rows"]) == (26505, 27305)
    assert Counter(key.split(":")[3] for key in BY_KEY if key.count(":") > 2) == {
        "variant": 797, "inflection": 136, "homonym": 114}


def test_every_article_is_accounted_for_once():
    assert sorted(key for a in AUDIT for key in a.get("rows", [])) == sorted(BY_KEY) and len(BY_KEY) == len(ROWS)
    assert all(bool(a.get("rows")) != a["status"].startswith(("left out", "addendum")) for a in AUDIT)
    pages = [int(a["entry"].split(".")[0]) for a in AUDIT]
    assert set(pages) == set(range(1, 655)) - {585}                   # its articles stand on DSAL's page 584
    assert sum(page >= 645 for page in pages) == 240                  # the Addenda


def test_rows_name_their_page_and_headword():
    printed = {f"turner1931:p{a['entry'].replace('.', ':e')}": a["printed_page"] for a in AUDIT}
    for line in ROWS:
        assert line["Language_ID"] == "N" and line["Form"].strip() == line["Form"] != ""
        found = re.fullmatch(r"turner1931\[p\. (\d+), s\.v\. (\S.*)\]", line["Source"])
        assert found, line["Source"]
        if ":variant:" not in line["Entry_Key"]:                       # the Addenda add spellings of their own
            assert found[1] == printed[":".join(line["Entry_Key"].split(":")[:3])], line["Entry_Key"]
    assert (row("298.22")["Form"], row("298.22")["Source"]) == ("thun", "turner1931[p. 298, s.v. thun²]")
    # DSAL's page 584 also holds printed page 585, and an article is filed where it ends
    assert Counter(a["printed_page"] for a in AUDIT if a["entry"].startswith("584."))["585"] == 43
    assert sum(a["printed_page"] != a["entry"].split(".")[0] for a in AUDIT) == 250


def test_the_article_that_only_the_corrigenda_have():
    assert row("78.50")["Form"] == "karsimlā" and row("78.50")["Variant_Of_Key"] == "turner1931:p605:e34"
    assert "uncertain" in row("78.50")["Tags"].split()


# ------------------------------------------------------------------ the installed columns


def test_meanings_are_clean():
    assert sum(not line["Gloss"] for line in ROWS) == 23
    for line in ROWS:
        gloss = line["Gloss"]
        assert not re.search(r"[{}\[\]<>|\ue000-\uf8ff�⟦⟧˚]|\s{2}|\s[,;:.)]|\(\s", gloss), (line["Entry_Key"], gloss)
        assert not re.search(r"\b(?:partic|usu|esp|adj|adv|vb|phr|pvb|lw|q\.v|v\.s\.v|opp)\.", gloss), (line["Entry_Key"], gloss)
        assert not re.match(r"[,;:.)]", gloss) and not re.search(r"[,;:(]$|\bthe$", gloss), (line["Entry_Key"], gloss)
        assert gloss.count("(") == gloss.count(")"), (line["Entry_Key"], gloss)


def test_brackets_stay_out_of_the_meanings():
    line = row("298.22")
    assert line["Gloss"] == "teat, udder, nipple"
    assert line["Etymology"].startswith("<p>Sk. <i>stánaḥ</i> m.: Pa. <i>thano</i> m.")
    for line in ROWS:
        assert re.fullmatch(r"(?:<p>.*</p>|<!--addendum-->)*", line["Etymology"]), line["Entry_Key"]
        assert line["Etymology"].count("<i>") == line["Etymology"].count("</i>"), line["Entry_Key"]
        assert not re.search("[{}\ue000-\uf8ff�]", line["Etymology"] + line["Notes"]), line["Entry_Key"]


def test_tags_and_dialects_are_registered():
    dialects = {line["Tag"] if "Tag" in line else list(line.values())[1] for line in read(ROOT / "cldf/dialects.csv")}
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS | dialects or re.fullmatch(r"loan:[A-Z][a-z]+", tag), tag
    assert {tag: n for tag, n in used.items() if tag.startswith("dialect:")} == {
        "dialect:N:turner-n-western:Western": 86, "dialect:N:turner-n-darjeeling:Darjeeling": 105,
        "dialect:N:cdial-N-tarai:Tarai": 60, "dialect:N:turner-n-eastern:Eastern": 11}
    # a code that stands twice in this column would move words of another language here
    codes = Counter(line["Source_Language_ID"] for line in read(ROOT / "cldf/dialects.csv"))
    assert all(codes[f"Turner1931:N-{name}"] == 1 for name in ("Western", "Eastern", "Darjeeling"))


def test_profile_covers_every_form():
    convert = match.converter(ROOT)
    assert not [line["Form"] for line in ROWS if "�" in convert(line["Form"])]
    assert convert("r̥ṣi-muni") == convert("r̥ṣi-muni").strip() != ""


def test_devanagari_of_the_headwords():
    assert sum(bool(line["Native"]) for line in ROWS) == 26372
    assert not [line for line in ROWS if re.search(r"[^\u0900-\u097f\u200d\s().,*'°-]", line["Native"])]
    assert row("298.22")["Native"] == "थुन्"


def test_entry_texts_belong_to_rows():
    assert Counter((text["Kind"], text["Format"], text["Position"]) for text in TEXTS) == {
        ("usage", "markdown", "20"): 5084, ("literal-gloss", "text", "10"): 62}
    for text in TEXTS:
        assert text["Entry_Key"] in BY_KEY and text["Content"].strip()
        assert not re.search("[{}\ue000-\uf8ff�⟦⟧]", text["Content"]), text["Entry_Key"]
        assert text["Content"].replace("\\*", "").count("*") % 2 == 0, text["Entry_Key"]


# ------------------------------------------------------------------ links


def test_relations_point_to_rows_and_cdial_entries():
    numbers = {line[0] for line in read(ROOT / "data/cdial/params.csv", header=False)}
    for line in ROWS:
        key, parent, lender = line["Entry_Key"], line["Parameter_ID"], line["Borrowed_From_Key"]
        assert not parent or re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", parent) and parent.split("-")[0] in numbers, key
        # ">13474" would be tagged as marked in the source, and the build drops "id:13574-2" and "id:f_…" here
        assert not lender or re.fullmatch(r"id:\d+[a-z]?", lender) and lender[3:] in numbers, key
        assert bool(parent) + bool(lender) + bool(line["Variant_Of_Key"]) + bool(line["Derivation_Parent_Keys"]) < 2, key
        main, steps = line, 0
        while main["Variant_Of_Key"]:                              # ajjor, v. ajor; ajor = ajoṛ
            main, steps = BY_KEY[main["Variant_Of_Key"]], steps + 1
            assert steps < 3, key
        for part in filter(None, line["Derivation_Parent_Keys"].split("|")):
            assert part in BY_KEY and part != key or part.removeprefix("id:").split("-")[0] in numbers, key


def test_sidecar_ids_are_those_of_a_build():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    key_of = {ident: key for key, ident in FORM_IDS.items()}
    ranks = {}
    for link in SIDECAR:
        line = BY_KEY[key_of[link["Form_ID"]]]
        assert not (line["Parameter_ID"] or line["Borrowed_From_Key"] or line["Variant_Of_Key"]), line["Entry_Key"]
        assert link["Source"]
    for link in OWN:
        assert link["Kind"] in ("reflex", "borrowed") and link["Status"] == "accepted"
        ranks.setdefault(link["Form_ID"], []).append(int(link["Rank"]))
    assert (len(OWN), len(ranks)) == (493, 391)
    assert all(rank == list(range(1, len(rank) + 1)) for rank in ranks.values())
    assert row("7.1")["Form"] == "aṅgul" and row("7.1")["Borrowed_From_Key"] == "id:134"


def test_links_added_after_the_import():
    """They were found by comparing the words with CDIAL, or stand in Turner's own references ("cf. X", "v. X")."""
    assert Counter(link["Kind"] for link in LATER) == {"reflex": 457, "derived": 445, "component": 335, "borrowed": 295}
    assert all(link["Notes"] and link["Status"] in ("accepted", "uncertain") for link in LATER)
    # the order in which the importer writes the file, so that its next run changes nothing
    assert SIDECAR == OWN + LATER


def test_links_follow_the_audit():
    kinds = Counter()
    for a in AUDIT:
        link = a.get("link", {})
        if not link.get("parent") or not a.get("rows"):
            continue
        line, kinds[link["kind"]] = BY_KEY[a["rows"][0]], kinds[link["kind"]] + 1
        if line["Variant_Of_Key"]:
            continue
        in_sidecar = {(s["Etymon_ID"], s["Kind"]) for s in SIDECAR if s["Form_ID"] == FORM_IDS[line["Entry_Key"]]} \
            if not (line["Parameter_ID"] or line["Borrowed_From_Key"]) else set()
        found = in_sidecar or {(line["Parameter_ID"], "reflex") if line["Parameter_ID"] else (line["Borrowed_From_Key"][3:], "borrowed")}
        assert (link["parent"], link["kind"]) in found, line["Entry_Key"]
        assert not link["rule"].startswith("doubtful")
    assert kinds == {"reflex": 4940, "borrowed": 2128}


def test_representative_links():
    assert row("31.5")["Parameter_ID"] == "43"                            # ã̄kho 'eye', Sk. ákṣi
    assert row("31.6")["Parameter_ID"] == "21"                            # ã̄kho 'knot in wood', Sk. ákṣa
    assert row("3.9")["Borrowed_From_Key"] == "id:11"                     # akāl, lw. Sk. akāla
    assert row("12.32")["Tags"].split() == ["noun", "loanword", "loan:Sanskrit"]     # adhikāri: CDIAL has no such word
    assert row("370.38")["Parameter_ID"] == "8825"                        # pasrinu, whose causative is pasārnu
    assert row("138.4")["Derivation_Parent_Keys"].split("|") == [row("137.27")["Entry_Key"], row("409.18")["Entry_Key"]]
    assert row("136.5")["Parameter_ID"] == "4008" and row("136.5")["Tags"].split()[-1] == "pret"      # gayo 'went'
    assert "loanword" not in row("31.5")["Tags"]


def test_loans_are_tagged_and_inherited_words_are_not():
    kind = {link["Form_ID"]: link["Kind"] for link in OWN}
    for line in ROWS:
        how = kind.get(FORM_IDS[line["Entry_Key"]]) or ("reflex" if line["Parameter_ID"] else "borrowed" if line["Borrowed_From_Key"] else "")
        assert not how or ("loanword" in line["Tags"].split()) == (how == "borrowed"), line["Entry_Key"]


def test_loans_that_only_one_of_the_two_dictionaries_marks():
    def links(place):
        ident = FORM_IDS[row(place)["Entry_Key"]]
        return [(link["Etymon_ID"], link["Kind"]) for link in SIDECAR if link["Form_ID"] == ident]

    # CDIAL lists kero 'plantain' among the inherited words; the bracket calls it a loan
    assert row("104.21")["Borrowed_From_Key"] == "id:2712" and "loan:Bihari" in row("104.21")["Tags"].split()
    # CDIAL: "N. juwālo, jwālo (ND 226 b 26 wrongly ← Sk.)"
    assert links("226.36") == [("5312-2", "reflex")] or row("226.36")["Parameter_ID"] == "5312-2"
    # CDIAL: "H. ḍā̃ṭnā (→ N. ḍā̃ṭnu)"; the bracket only compares
    assert links("257.31") == [("f_7imghjdcab6e4", "borrowed")]
    # tāṛ is Hindi and tār the Nepali form; jhagaṛā "has replaced jhagaro in educated speech"
    for loan, native, entry in (("278.14", "280.12", "5750"), ("227.8", "227.16", "5321-2"), ("414.1", "414.3", "12186-2")):
        assert "loan:Hindi" in row(loan)["Tags"].split() and links(loan)[0][1] == "borrowed"
        assert row(native)["Parameter_ID"] == entry and not row(native)["Variant_Of_Key"]


def test_spellings_and_inflected_forms_are_variants():
    assert (row("12.32", "variant:1")["Form"], row("12.32", "variant:1")["Variant_Of_Key"]) == ("adhikārī", "turner1931:p12:e32")
    line = row("298.22", "inflection:1")
    assert (line["Form"], line["Gloss"], line["Tags"]) == ("thuna", "teat, udder, nipple", "noun obl")
    assert line["Notes"] == "oblique of <i>thun</i>" and line["Variant_Of_Key"] == "turner1931:p298:e22"


# ------------------------------------------------------------------ parsing: characters


@pytest.mark.parametrize("keyed, normal", [
    ("lw.Sk.id.", "lw. Sk. id."), ("=<i>x</i>", "= <i>x</i>"), ("s.Residence", "s. Residence"),
    ("＜<i>x</i>", "&lt; <i>x</i>"), ("(:Pa. <i>x</i>)", "(: Pa. <i>x</i>)"), ("<i>x</i>-m.", "<i>x</i>- m."),
    ("Pers.,Ar.", "Pers.,Ar."), ("O.,<i>x</i>", "O.,<i>x</i>"), ("B,Ku", "B, Ku"), ("<i>x</i>¹,²", "<i>x</i>¹,²"),
    ("n\u0311 n\u030a a\u0303\u0304 ˚", "ñ ñ ã̄ °"),                           # DSAL's ways to write ñ and ã̄
    ("<i>zon</i>u", "<i>zon<sup>u</sup></i>"), ("&udotdot;", "<sup>ü</sup>"),       # raised letters
    ("<i>rāti</i> - <i>geṛi</i>", "<i>rāti-geṛi</i>"), ("<i>ek</i> <i>jnā</i>", "<i>ek jnā</i>"),
])
def test_characters_and_spaces(keyed, normal):
    assert parse.normalise(keyed) == normal


def test_corrections_apply_exactly_once():
    fixes = read(PKG / "corrections.csv")
    audit = {a["entry"]: a for a in AUDIT}
    assert len(fixes) == MANIFEST["counts"]["repairs"] == sum(len(a.get("repairs", [])) for a in AUDIT) == 1641
    for fix in fixes:
        a = audit[f"{fix['page']}.{fix['entry']}"]
        assert a["html"].count(fix["find"]) == 1 and fix["find"] != fix["replace"] and fix["kind"], fix
        assert f"{fix['find']} → {fix['replace']}" in a["repairs"]


def test_a_correction_that_does_not_fit_stops_the_import():
    def fix(find, replace="x"):
        return {"find": find, "replace": replace}

    assert import_source.repair("to window; a mill", [fix("mill", "till"), fix("window", "winnow")]) == "to winnow; a till"
    for repairs in ([fix("winnow")], [fix("o")], [fix("window"), fix("dow; a")]):      # absent, twice, overlapping
        with pytest.raises(SystemExit):
            import_source.repair("to window; a mill", repairs)


# ------------------------------------------------------------------ parsing: articles


@pytest.mark.parametrize("text, expected", [
    ("<b>bhāt</b> ¹, (l.) s. Food; (pop.) boiled rice. — <i>bh˚ khānu</i> to eat (rice). [Sk. <i>bhaktá</i>- n. food.]", {
        "head": "bhāt", "homonyms": ["1"], "kind": "entry", "labels": ["learned"], "tags": ["noun"],
        "senses": ["food; (colloquial) boiled rice"], "usage": ["{bhāt khānu} to eat (rice)."],
        "etymology": ["Sk. {bhaktá}- n. food."]}),
    # a Nepali name inside a meaning, and an example after it
    ("<b>dhulikhel</b>, s. A village in <i>Pāṭan</i> famous for its temple.", {
        "head": "dhulikhel", "kind": "entry", "tags": ["noun"], "senses": ["a village in Pāṭan famous for its temple"]}),
    ("<b>lekh</b>, s. Ridge, in <i>l˚ lāgnu</i> to suffer from mountain sickness.", {
        "head": "lekh", "kind": "entry", "tags": ["noun"], "senses": ["ridge"],
        "usage": ["in {lekh lāgnu} to suffer from mountain sickness"]}),
    # a word class after a phrase: of the phrase if that has one of its own, else of the headword
    ("<b>aṛko</b>, W. <i>aṭko</i>, s. Hindrance. — <i>aṛko paṛko</i>, s. Want; — adv. In time of need.", {
        "head": "aṛko", "kind": "entry", "tags": ["noun"], "senses": ["hindrance"],
        "variants": [{"form": "{aṭko}", "labels": ["W"], "article": False, "queried": False}],
        "usage": ["{aṛko paṛko}, s. Want; adv. In time of need."]}),
    ("<b>kot</b>, s. Fort. — <i>k˚ ghar</i> store; — adv. Up.", {
        "head": "kot", "kind": "entry", "tags": ["noun", "adv"], "senses": ["fort", "up"], "usage": ["{kot ghar} store;"]}),
    ("<b>goru</b>, s. Ox (lit. going); — s. pl. Cattle, quadrupeds (= <i>bastu</i> q.v.).", {
        "head": "goru", "kind": "entry", "tags": ["noun"], "senses": ["ox", "(plural) cattle, quadrupeds"],
        "literal": ["going"], "notes": ["= {bastu} q.v."]}),
    # cross-references
    ("<b>pāñc</b>, (old) v. <i>pã̄c</i>².", {
        "head": "pāñc", "kind": "see", "labels": ["archaic"], "targets": [("pã̄c", "2")], "what": "v."}),
    ("<b>rājai</b>, emph. of <i>rājā</i>.", {
        "head": "rājai", "kind": "form", "targets": [("rājā", "")], "what": "emph."}),
    ("<b>pan</b>, adj. = <i>pani</i> q.v.", {
        "head": "pan", "kind": "equals", "tags": ["adj"], "targets": [("pani", "")], "what": "="}),
    ("<b>tane</b>, in <i>tane boṛi</i>, s. A partic. kind of bean.", {
        "head": "tane", "kind": "phrase", "what": "in", "tags": ["noun"], "phrases": ["tane boṛi"],
        "senses": ["a particular kind of bean"]}),
    ("<b>mandro</b>, in <i>m˚-sut</i>¹ q.v.", {
        "head": "mandro", "kind": "phrase", "what": "in", "phrases": ["mandro-sut"], "targets": [("m°-sut", "1")]}),
])
def test_articles(text, expected):
    assert article(text) == expected


def test_abbreviations_are_written_out():
    assert parse.spell_out("A partic. kind of tree, usu. in {usu.}; opp. to it") == (
        "A particular kind of tree, usually in {usu.}; opposed to it")
    assert parse.spell_out("to hold; pass. be held") == "to hold; passive be held"
    assert parse.spell_out("a mountain pass. The road") == "a mountain pass. The road"
    assert [parse.lower_first(text) for text in ("Ascetic", "(rare) Food", "Hindi word", "Prime Minister")] == [
        "ascetic", "(rare) food", "Hindi word", "Prime Minister"]


@pytest.mark.parametrize("text, forms", [
    ("obl. {khaniũ}, old {khaniyã̄}", [("obl", "", "khaniũ"), ("obl", "archaic", "khaniyã̄")]),
    ("obl. sg. {yasai}, pl. {yinai}", [("obl sg", "", "yasai"), ("obl pl", "", "yinai")]),
    ("imperat. 2nd sg. {de}, 3rd sg. {dewas}", [("imperat 2nd sg", "", "de"), ("imperat 3rd sg", "", "dewas")]),
    ("obl. -{a}", []), ("c. {ko}", []),
])
def test_inflected_forms(text, forms):
    assert model.inflected(text) == forms


@pytest.mark.parametrize("head, printed, whole", [
    ("adhikāri", "-{ī}", ["adhikārī"]), ("avanati", "{aba}-", ["abanati"]), ("cahal-mahal", "-{pahal}", ["cahal-pahal"]),
    ("jã̄gh", "{jã̄g(h)e}", ["jã̄ghe", "jã̄ge"]), ("arĩgāl", "{arĩgā̆l}", ["arĩgāl", "arĩgal"]), ("-nu", "-{inu}", ["-inu"]),
])
def test_spellings_printed_in_part_are_completed(head, printed, whole):
    assert model.spellings(printed, head) == [unicodedata.normalize("NFC", word) for word in whole]


def test_phrases_are_worded_in_full():
    lines, pointers = model.usage([
        "{aṛko paṛko}, s. Want; adv. In time of need.", "Pvb. {tel ko dhup} oil instead of incense.", "{māl-puwā} v.s.vv.",
        "only in {x-y}"])
    assert lines == ["*aṛko paṛko*, (noun) want; (adverb) in time of need", "proverb: *tel ko dhup* oil instead of incense",
                     "only in *x-y*"]
    assert pointers == ["māl-puwā"]
    assert model.literal("half cut off', i.e. a slave") == "lit. ‘half cut off’, i.e. a slave"
    assert model.note("obl. -{a}") == "oblique <i>-a</i>"


@pytest.mark.parametrize("roman, printed, native", [
    ("ã̄khi", "", "आँखि"), ("añjali", "", "अञ्जलि"), ("r̥ṣi-muni", "", "ऋषि-मुनि"), ("caṛhnu", "", "चढ़्नु"),
    ("aĩṭh", "", "ऐँठ्"), ("aïṭh", "", "अइठ्"), ("duḥkha", "", "दुःख"), ("garyo", "", "गर्यो"), ("garyo", "गय्रो", "गर्\u200dयो"),
])
def test_devanagari(roman, printed, native):
    assert devanagari.devanagari(roman, printed) == unicodedata.normalize("NFC", native)


# ------------------------------------------------------------------ what a bracket claims


@pytest.mark.parametrize("bracket, kind, forms, hedged", [
    ("Sk. {ákṣi} n. eye: Pa. {akkhi} n.", "inherited", ["ákṣi n."], False),
    ("< *{thunu}", "inherited", ["*thunu"], False),
    ("perh. Sk. {ákṣi} n.", "inherited", ["ákṣi n."], True),
    ("Sk. {ákṣi} n. ?", "inherited", ["ákṣi n."], True),
    ("lw. Sk. {adhikārin}- having authority.", "loan", ["adhikārin-"], False),
    ("lw. Sk. id.", "loan", [""], False),
    ("der. {gal}² and {phulnu}.", "formed", ["gal²", "phulnu"], False),
    ("der. {thān} or {thānu}", "formed", ["thān", "thānu"], False),
    ("caus. of {basnu}", "formed", ["basnu"], False),
    ("der. Sk. {kṣetra}- field", "formed from Sanskrit", ["kṣetra-"], False),
    ("onom.", "sound word", [], False),
    ("lw., cf. Tib. {khol-mo} mown corn.", "loan", ["khol-mo"], False),
    ("der. lw. Sk. {saṁskāra}- rite.", "formed from Sanskrit", ["saṁskāra-"], False),
    ("metath. fr. {piśāc}.", "formed", ["piśāc"], False),
    ("for {nagat}.", "formed", ["nagat"], False),
    ("pronom. stem {u}- (v.s.v. {u}¹); — cf. {kasto}", "formed", ["u¹"], False),
    ("{nāphā} contam. {lābh}.", "formed", ["nāphā", "lābh"], False),
])
def test_claims(bracket, kind, forms, hedged):
    claim, = origin.claims(bracket)
    assert (claim.kind, claim.forms, claim.hedged) == (kind, forms, hedged)


def test_comparisons_claim_nothing():
    for bracket in ("cf. H. {x}", "v. {aṛkanu}", "Ku. {x}, H. {y}", "der. *{pasranu}; — caus. {pasārnu} q.v."):
        assert origin.claims(bracket) == []


def test_loans_and_compounds():
    loan, = origin.claims("lw. H. {khet} < Sk. {kṣétra}-: P. {khet}")
    assert (loan.languages, loan.forms, loan.older) == (["Hindi"], ["khet"], ["kṣétra-"])
    loan, = origin.claims("lw. H. {qalam} fr. Pers. fr. Ar.")
    assert loan.languages == ["Hindi", "Persian", "Arabic"]
    # words that are only compared do not name the lender
    loan, = origin.claims("lw. cf. A. {lilām}, H. {nīlām}, P. {lalām}, fr. Port. {leilam}.")
    assert (loan.languages, loan.compared) == (["Portuguese"], True)
    # "and" joins the parts of a word, "or" two spellings of its origin
    parts = [origin.claims(text)[0].compound for text in (
        "der. {gal}² and {phulnu}.", "cmpd. {kān} and {pāt}", "lw. Sk. {agra}- and {aśana}- food", "der. {thān} or {thānu}")]
    assert parts == [True, True, True, False]


def test_stems_and_meanings():
    assert match.stems("añjalíḥ m.")[1:] == ["añjali"] and "nāman" in match.stems("nā́ma n.")
    assert "rājan" in match.stems("rā́jā m.") and match.stems("mahat-") == ["mahat", "mahant"]
    assert match.shares("to repent", "repentance") and match.shares("horse", "a small horse")
    assert not match.shares("a kind of tree", "a kind of bird")


# ------------------------------------------------------------------ decisions by hand and the review


def test_a_word_without_a_meaning_does_not_fit_every_meaning(tmp_path):
    """CDIAL prints N. ho under the call hṓ without a meaning; ho 'yes' is another word."""
    (tmp_path / "cldf").mkdir()
    with (tmp_path / "cldf/forms.csv").open("w", encoding="utf-8", newline="") as handle:
        table = csv.writer(handle)
        table.writerows([
            ["ID", "Language_ID", "Form", "Original", "Gloss", "Source", "Tags", "Redirect"],
            ["14172", "Indo-Aryan", "hṓ", "hṓ", "", "CDIAL", "", ""], ["f_1", "N", "ho", "", "", "CDIAL", "", ""],
            ["2574", "Indo-Aryan", "ká", "ká", "", "CDIAL", "", ""], ["f_2", "N", "kas", "", "", "CDIAL", "", ""],
            ["f_3", "H", "kaun", "", "who?", "CDIAL", "", ""]])
    with (tmp_path / "cldf/edges.csv").open("w", encoding="utf-8", newline="") as handle:
        table = csv.writer(handle)
        table.writerows([["Child_ID", "Parent_ID", "Kind", "Rank"],
                         ["f_1", "14172", "reflex", "1"], ["f_2", "2574", "reflex", "1"], ["f_3", "2574", "reflex", "1"]])
    cdial = match.Cdial(tmp_path, "N")
    assert not cdial.same_word("ho", "yes").parent
    assert not cdial.same_word("kas", "a tight grip").parent
    assert cdial.same_word("kas", "who?, which?, what?").parent == "2574"      # another word of the article means that
    assert row("642.49")["Variant_Of_Key"] == row("641.2")["Entry_Key"]        # ho 'yes' is a form of hunu
    assert row("173.24")["Parameter_ID"] == "4775"                             # cāhā 'desire', not cāhā 'snipe'
    assert not row("105.37")["Parameter_ID"] and row("105.36")["Parameter_ID"] == "2574"     # ko of the genitive, ko 'who?'


def test_decisions_have_reasons_and_places():
    places = {a["entry"] for a in AUDIT}
    decisions = read(PKG / "editorial.csv")
    assert Counter(d["field"] for d in decisions) == {
        "etymon": 449, "target": 121, "gloss": 88, "loan": 31, "usage": 24, "notes": 9, "under": 9, "skip": 8, "forms": 2}
    assert all(f"{d['page']}.{d['entry']}" in places and d["reason"] for d in decisions)
    assert Counter(d["field"] for d in read(PKG / "print.csv")) == {
        "queried": 313, "printed page": 250, "devanagari": 1, "article": 1}


def test_the_sample_was_reviewed_without_errors():
    sample = read(PKG / "sample.csv")
    assert len(sample) == 20 and {unit["Material_Error"] for unit in sample} == {"no"}
    assert [unit["Unit_ID"] for unit in sample] == MANIFEST["seeded_sample"]["unit_ids"]
    assert (MANIFEST["seeded_sample"]["material_errors"], MANIFEST["seeded_sample"]["unreviewed"]) == (0, 0)
    assert MANIFEST["seeded_sample_history"] == outputs.REVIEWS
    for unit in sample:                                                   # the verdict is on the rows as installed
        for shown in json.loads(unit["Rows"]):
            line = BY_KEY[shown["Entry_Key"]]
            assert all(line[name] == value for name, value in shown.items()), shown["Entry_Key"]


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/ and all edges that start there."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if "turner1931[" in line["Source"] and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    keys = {line["Form_ID"]: line["Source_Key"] for line in match.Cdial.read(ROOT / "data/form-identities.csv")
            if line["Source_Key"].startswith("turner1931:")}
    edges = {}
    for edge in read(ROOT / "cldf/edges.csv"):
        if edge["Child_ID"] in nodes:
            edges.setdefault(edge["Child_ID"], []).append(edge)
    return nodes, keys, edges


# Corrected here after the tables were built last: upāsan and upāsanā 'worship', which stood under 'archery';
# kaṇḍeulo and ṭiṭihari, which belong to groups of their entries (2670, 5461) that have another number since then;
# udhinu, khodalnu, dābilo, dhutāhā and rĩdhnu, which no longer belong to an entry that only names them;
# and patto 'clue', whose link to pattra was only a guess.
# The next build brings them in.
AWAITING_REBUILD = {f"turner1931:{key}" for key in (
    "p52:e4", "p52:e5",
    "p70:e3", "p244:e3", "p49:e33", "p129:e26", "p309:e30", "p329:e18", "p536:e30", "p256:e24", "p289:e42", "p362:e21",
    "p459:e12", "p459:e13", "p459:e17")}        # their addendum 14327 is joined with its article 2245


def test_every_row_survives_the_build(compiled):
    nodes, keys, _ = compiled
    assert len(nodes) == len(ROWS) and {keys[ident] for ident in nodes} == set(BY_KEY)
    changed = set()
    for ident, node in nodes.items():
        line = BY_KEY[keys[ident]]
        assert "marked borrowing" not in node["Tags"]
        if (any(node[name] != line[name] for name in ("Language_ID", "Native", "Source"))
                or public_gloss(node["Gloss"], node["Source"]) != public_gloss(line["Gloss"], line["Source"])
                or not set(line["Tags"].split()) <= set(node["Tags"].split())):
            changed.add(line["Entry_Key"])
    assert changed <= AWAITING_REBUILD


def test_every_link_survives_the_build(compiled):
    nodes, keys, edges = compiled
    idents = {keys[ident]: ident for ident in nodes}
    sidecar, later = {}, {}
    for links, found in ((OWN, sidecar), (LATER, later)):
        for link in links:
            found.setdefault(link["Form_ID"], set()).add((link["Kind"], link["Etymon_ID"]))
    changed = set()
    for key, line in BY_KEY.items():
        parts = [idents.get(part, part.removeprefix("id:")) for part in line["Derivation_Parent_Keys"].split("|") if part]
        expected = (
            {("reflex", line["Parameter_ID"])} if line["Parameter_ID"] else
            {("borrowed", line["Borrowed_From_Key"][3:])} if line["Borrowed_From_Key"] else
            {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else
            {("derived" if len(parts) == 1 else "component", part) for part in parts}
            or sidecar.get(FORM_IDS[key], set()))
        found = {(edge["Kind"], edge["Parent_ID"]) for edge in edges.get(idents[key], [])}
        more = expected | later.get(FORM_IDS[key], set())                             # the next build brings later links in
        if found not in (as_built(idents[key], expected), as_built(idents[key], more)):
            changed.add(key)
    assert changed <= AWAITING_REBUILD
