"""Gwynn, A Telugu-English Dictionary (1991): source package tests.

DSAL's pages are not in the repository, so the parser is tested on short articles in the book's style. The
installed files are checked against the audit, which holds the text of every article.
"""

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

import _package_modules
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


# every word with its key: the ones that the articles are about, and the further words of their headings
WORDS = [(key(a["entry"], f"synonym:{number}" if number else ""), word) for a in AUDIT for number, word in enumerate([a, *a.get("others", [])])]


def in_sidecar(word):
    """Whether a word has several origins, a numbered section of CDIAL, or an origin that belongs to one of its meanings."""
    sanskrit = word.get("sanskrit", {})
    return len(word.get("dravidian", {}).get("parents", [])) > 1 or bool(sanskrit) and ("senses" in sanskrit or bool(re.match(r"\d+[a-z]?-", sanskrit["cdial"][0])))


def origins(place):
    """The entries that the sidecar names for an article, the one of the main meaning first."""
    ident = outputs.permanent_ids(ROWS, {key(place)}, STEM, ROOT)[key(place)]
    return [(line["Etymon_ID"], line["Kind"]) for line in SIDECAR if line["Form_ID"] == ident]


def build(*articles, further=None, made_of=None):
    """The rows that short articles in the notation of parse.show give, without the empty fields.

    ``further`` names the words of a heading that are no spellings of the first, by the number of the article, and
    ``made_of`` the word that a word was made of.
    """
    words = []
    for number, article in enumerate(articles, 1):
        script, text = article if isinstance(article, tuple) else ("", article)
        found = entries.read(1000, number, script.split(", ") if script else [], parse.unshow(parse.tidy(text)))
        words.append(book.Word(found, text, []))
    made = rows.Rows(book.Book(words, {(1000, number, "words"): value for number, value in (further or {}).items()}
                               | {(1000, number, field): value for (number, field), value in (made_of or {}).items()}))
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
    assert len(AUDIT) == 27675 and len(WORDS) == 27675 + 965 and len(ROWS) == 30669 and len(TEXTS) == 5162
    status = Counter(a["status"] for a in AUDIT)
    assert status == {"entry": 26406, "variant": 1167, "inflection": 100, "left out": 2} == MANIFEST["counts"]["article_status"]
    counts = MANIFEST["counts"]
    assert (counts["articles"], counts["further_words_of_headings"], counts["rows"], counts["usage_texts"]) == (27675, 965, 30669, 5162)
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
    # the page of an Addenda number only redirects to the main entry
    sanskrit = {line["ID"] for line in read(ROOT / "data/cdial/params.csv", ["ID"])} - {line["Addendum_ID"] for line in read(ROOT / "cldf/merges.csv")}
    donors = {line["ID"] for line in read(ROOT / loans.DONORS, ["ID"])}
    for line in ROWS:
        name, parent, lender = line["Entry_Key"], line["Parameter_ID"], line["Borrowed_From_Key"]
        assert not parent or parent in dravidian, name
        assert not lender or lender.startswith("id:") and (re.fullmatch(r"id:\d+[a-z]?", lender) and lender[3:] in sanskrit or lender[3:] in donors), name
        assert bool(parent) + bool(lender) + bool(line["Variant_Of_Key"]) + bool(line["Derivation_Parent_Keys"]) < 2, name
        for other in filter(None, [line["Variant_Of_Key"], *line["Derivation_Parent_Keys"].split("|")]):
            assert other in BY_KEY and other != name and not BY_KEY[other]["Variant_Of_Key"], name


def test_sidecar_ids_are_those_of_a_build():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    ranks = {}
    for line in SIDECAR:
        assert line["Kind"] in ("reflex", "borrowed") and line["Status"] == "accepted" and line["Source"]
        ranks.setdefault(line["Form_ID"], []).append(int(line["Rank"]))
    assert (len(SIDECAR), len(ranks)) == (648, 387) and all(found == list(range(1, len(found) + 1)) for found in ranks.values())
    named = {name for name, word in WORDS if in_sidecar(word)}
    ids = outputs.permanent_ids(ROWS, named, STEM, ROOT)
    assert set(ids.values()) == set(ranks)
    assert not [name for name in named if BY_KEY[name]["Parameter_ID"] or BY_KEY[name]["Borrowed_From_Key"] or BY_KEY[name]["Variant_Of_Key"]]


def test_links_follow_the_audit():
    counts = Counter()
    for name, word in WORDS:
        dravidian, sanskrit = word.get("dravidian", {}).get("parents", []), word.get("sanskrit", {})
        assert not (dravidian and sanskrit), name
        if len(dravidian) == 1:
            assert BY_KEY[name]["Parameter_ID"] == dravidian[0], name
        if sanskrit and not in_sidecar(word):
            assert BY_KEY[name]["Borrowed_From_Key"] == f"id:{sanskrit['cdial'][0]}", name
        counts["one Dravidian entry"] += len(dravidian) == 1
        counts["several Dravidian entries"] += len(dravidian) > 1
        counts["Sanskrit"] += bool(sanskrit)
    assert counts == {"one Dravidian entry": 5465, "several Dravidian entries": 222, "Sanskrit": 4166}


def test_representative_links():
    assert row("282.8")["Form"] == "nakka" and row("282.8")["Parameter_ID"] == "d3606"              # 'jackal'
    assert row("154.22")["Form"] == "gaTTipaDu" and row("154.22")["Parameter_ID"] == "d1148"        # 'to become hard', from gaṭṭi 'hard'
    assert origins("110.36") == [("d1159", "reflex"), ("d1160", "reflex")]                          # kannu 'eye; knot in a bamboo'
    assert row("1.1")["Borrowed_From_Key"] == "id:100"                                              # aŋkam, Sanskrit aṅká
    assert row("447.50")["Borrowed_From_Key"] == "id:10672"                                         # rakkasi, Prakrit rakkʰasī, Sanskrit rākṣasī
    assert row("7.28")["Borrowed_From_Key"] == "id:loan-dbia-3"                                     # akrama, which CDIAL lacks
    # DBIA's words are loans too; a build puts the donor of the set in its place, and the tag "uncertain" where it applies
    assert row("111.44")["Parameter_ID"] == "dbia79b" and not row("111.44")["Borrowed_From_Key"] and row("111.44")["Tags"] == "noun"
    ident = outputs.permanent_ids(ROWS, {key("410.23")}, STEM, ROOT)[key("410.23")]                 # mannika 'durability; respect'
    assert [(line["Kind"], line["Source"], line["Notes"]) for line in SIDECAR if line["Form_ID"] == ident] == [
        ("reflex", "dedr[entry 4778]", ""), ("reflex", "dbia[p. 53, no. 291]", "DBIA has mannike 'respect' here")]
    # two Sanskrit words in one article: jāti and jātī
    assert all(kind == "borrowed" for place in ("4.9", "214.2", "450.51") for _, kind in origins(place)) and len(origins("4.9")) == 2


def test_a_derived_word_has_an_origin_of_its_base_word():
    origin = defaultdict(set)
    for _, word in WORDS:
        for name in word.get("rows", []):
            origin[spelling.house(BY_KEY[name]["Form"])].update(word.get("dravidian", {}).get("parents", []))
    formed = [(line, base[1]) for line in read(PKG / "editorial.csv") if (base := re.fullmatch(r"formed from (.+), which has this origin", line["reason"]))]
    assert len(formed) == 1392
    for line, base in formed:                                                                       # gaṭṭipaḍu 'to become hard', gaṭṭi 'hard'
        assert set(line["value"].split("|")) <= origin[base], (line["page"], line["entry"], base)


def test_a_word_made_from_a_loan_leads_to_it():
    loan = {name for name, word in WORDS if "sanskrit" in word}
    made = [line for line in read(PKG / "editorial.csv") if line["field"].startswith("from")]
    assert len(made) == 599
    for line in made:                                                                               # kaṣṭapaḍu 'to toil', kaṣṭam 'difficulty'
        number = line["field"].partition(" ")[2]
        parent = BY_KEY[key(f"{line['page']}.{line['entry']}", f"synonym:{number}" if number else "")]["Derivation_Parent_Keys"]
        spelled = {other["Form"] for other in ROWS if parent in (other["Entry_Key"], other["Variant_Of_Key"])}
        assert parent in loan and line["value"].partition("=")[0] in spelled, line
    assert (row("118.27")["Form"], row("118.27")["Derivation_Parent_Keys"]) == ("kaSTapaDu", key("118.24"))
    assert row("180.43")["Derivation_Parent_Keys"] == key("180.42")                                 # calam 'obstinacy', not calam 'shaking'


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
    assert len(fixes) == MANIFEST["counts"]["repairs"] == sum(len(a.get("repairs", [])) for a in AUDIT) == 923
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
    assert len(made) == MANIFEST["counts"]["decisions"] == sum(len(a.get("decisions", {})) for a in AUDIT) == 4608
    assert {re.sub(r" \d$", "", line["field"]) for line in made} == {
        "forms", "words", "kind", "variant_of", "target", "gloss", "notes", "tags", "usage", "parent", "from"}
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


def test_words_of_turner_and_gwynn_compare():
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
    assert (len(pairs), len(named)) == (4179, 4166) and Counter(line["basis"] for line in pairs) == {"meaning": 2550, "read": 1629}
    # a word that does not agree with its Sanskrit source is close to it, or to the word of another language that is named
    assert sum(bool(line["through"]) for line in pairs) == 453 and len(loans.read(PKG / "loans.csv")) == len({(line["page"], line["entry"]) for line in pairs})
    # each has found its word, under the main spelling or another one
    made = {(a["entry"], word["sanskrit"].get("as") or spelling.house(BY_KEY[name]["Form"]))
            for a in AUDIT for number, word in enumerate([a, *a.get("others", [])]) if "sanskrit" in word
            for name in [key(a["entry"], f"synonym:{number}" if number else "")]}
    assert made == named


def test_the_last_sample_has_no_material_error():
    sample, verdicts, rounds = read(PKG / "sample.csv"), read(PKG / "sample-review.csv"), MANIFEST["seeded_samples"]
    assert [unit["Entry"] for unit in sample] == [line["Unit_ID"] for line in verdicts] and len(sample) == rounds[-1]["size"] >= 20
    assert rounds[-1]["material_errors"] == 0 and {line["Material_Error"] for line in verdicts} == {"no"}
    for unit in sample:                                                    # the verdict is on the rows as installed
        for shown in json.loads(unit["Rows"]):
            assert all(BY_KEY[shown["Entry_Key"]][name] == value for name, value in shown.items()), shown["Entry_Key"]


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """What a build made of this source: the nodes by Entry_Key, the links that start there, and the IDs of all entries."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if "gwynn1991[" in line["Source"]}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    keys = {line["Form_ID"]: line["Source_Key"] for line in link.read(ROOT / "data/form-identities.csv") if line["Form_ID"] in nodes}
    links = {}
    for edge in link.read(ROOT / "cldf/edges.csv"):
        if edge["Child_ID"] in nodes:
            links.setdefault(keys[edge["Child_ID"]], set()).add((edge["Kind"], edge["Parent_ID"]))
    ids = {line["Legacy_ID"]: line["Form_ID"] for line in link.read(ROOT / "cldf/form-id-aliases.csv")}
    return {keys[ident]: node for ident, node in nodes.items()}, links, ids


def test_every_row_survives_the_build(compiled):
    nodes, _, _ = compiled
    assert set(nodes) == set(BY_KEY)
    for name, node in nodes.items():
        line = BY_KEY[name]
        assert all(node[field] == line[field] for field in ("Language_ID", "Gloss", "Native", "Etymology", "Source")), name
        assert node["Description"] == line["Notes"], name
        assert (node["Original"], node["Form"]) == (line["Form"], spelling.house(line["Form"])), name
        assert set(node["Tags"].split()) - set(line["Tags"].split()) <= {"uncertain"} and set(line["Tags"].split()) <= set(node["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    nodes, links, ids = compiled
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
        expected = (
            {arrives("reflex", line["Parameter_ID"])} if line["Parameter_ID"] else
            {("borrowed", ids.get(lender, lender) if lender.startswith("loan-") else lender)} if (lender := line["Borrowed_From_Key"].removeprefix("id:")) else
            {("variant", nodes[line["Variant_Of_Key"]]["ID"])} if line["Variant_Of_Key"] else
            {("derived", nodes[parent]["ID"]) for parent in line["Derivation_Parent_Keys"].split("|") if parent}
            or sidecar.get(nodes[name]["ID"], set()))
        assert links.get(name, set()) == expected, name
