"""Raverty, A Dictionary of the Puk'hto, Pus'hto, or Language of the Afghans (1867): source package tests."""

import csv
import gzip
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import own_set_links, without_persian_arabic_loans, without_version
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/raverty_pashto_1867"
STEM = "20261231-raverty-pashto"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
_PACKAGE, (entries, extract, import_source, inflection, model, parse, transcribe) = _package_modules.load(
    PKG, "entries", "extract", "import_source", "inflection", "model", "parse", "transcribe")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, header=True):
    opened = gzip.open(path, "rt", encoding="utf-8", newline="") if str(path).endswith(".gz") else \
        Path(path).open(encoding="utf-8", newline="")
    with opened as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


def is_pointer(path):
    with Path(path).open("rb") as handle:
        return handle.read(20).startswith(b"version https://git")


RAW = read(FORMS, header=False)
ROWS = [dict(zip(import_source.FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
SIDECAR = without_version(without_persian_arabic_loans(read(ROOT / f"data/other/forms/etymologies/{STEM}.csv")))
AUDIT = read(PKG / "audit.csv.gz")
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
FORM_IDS = {key: mint_id(fingerprint({}, key), f"{STEM}-{i}", set()) for i, key in enumerate(BY_KEY)}
_BY_IMPORTER = {FORM_IDS[line["Entry_Key"]] for line in read(PKG / "links.csv")}
OWN = [link for link in SIDECAR if link["Form_ID"] in _BY_IMPORTER]
LATER = [link for link in SIDECAR if link["Form_ID"] not in _BY_IMPORTER]         # added to other words afterwards


def key(place):
    """``622:3:inflection:1`` → the Entry_Key."""
    page, number, *rest = place.split(":")
    return ":".join([f"raverty1867:p{page}:e{number}", *rest])


def row(place):
    return BY_KEY[key(place)]


# ------------------------------------------------------------------ the installed files


def test_the_importer_gives_the_installed_files():
    rows, texts, audit = import_source.build()
    import_source.check(rows, texts, audit)
    assert import_source.table(None, rows) == FORMS.read_bytes()
    assert [text[1:] for text in texts] == [list(text.values())[1:] for text in TEXTS]
    assert [{name: str(value) for name, value in line.items()} for line in audit] == AUDIT
    if not is_pointer(REGISTRY):
        links = import_source.origins(rows, read(PKG / "links.csv"))
        assert links == [list(line.values()) for line in OWN]
        assert json.loads(json.dumps(import_source.summarise(rows, texts, audit, links))) == MANIFEST


def test_counts():
    assert len(ROWS) == len(BY_KEY) == MANIFEST["rows"] == 15325 and {len(line) for line in RAW} == {15}
    kinds = Counter(name.split(":")[-2] if name.count(":") > 2 else "headword" for name in BY_KEY)
    assert kinds == {"headword": 10584, "sub": 2866, "variant": 1159, "inflection": 361, "synonym": 170, "word": 141,
                     "form": 32, "sense": 12}
    assert (sum(bool(line["Variant_Of_Key"]) for line in ROWS), sum(bool(line["Derivation_Parent_Keys"]) for line in ROWS)) \
        == (1794, 3561)


def test_every_paragraph_is_accounted_for_once():
    assert len(AUDIT) == 10653 and len({(line["Page"], line["Number"]) for line in AUDIT}) == 10653
    assert Counter(line["Status"] for line in AUDIT) == {"installed": 10584, "joined": 3, "not a word": 66}
    assert sorted(name for line in AUDIT for name in line["Entry_Keys"].split()) == sorted(BY_KEY)
    for line in AUDIT:
        assert bool(line["Entry_Keys"]) == (line["Status"] == "installed") and (line["Entry_Keys"] or line["Remark"]), line
    # DSAL shows these columns as empty: one long article runs over each of them
    assert set(range(1, 1167)) - {int(line["Page"]) for line in AUDIT} == {
        91, *range(128, 138), 269, 402, 595, 596, 806, 844, 958, 959, 960, 1065}


def test_rows_cite_the_column_and_the_entry():
    for line in ROWS:
        page, number = re.match(r"raverty1867:p(\d+):e(\d+)", line["Entry_Key"]).groups()
        assert line["Source"] == f"raverty1867[p. {page}, entry {number}]" and line["Language_ID"] == "Psht"
        # every link is in the sidecar
        assert not (line["Parameter_ID"] or line["Cognateset"] or line["Borrowed_From_Key"])


def test_the_bibliography_has_the_source():
    record = re.search(r"@book\{raverty1867,\n(.*?)\n\}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)[1]
    assert "permission via the SARVA project" in record and "15,325 rows" in record


# ------------------------------------------------------------------ columns


def test_meanings_and_remarks_are_clean():
    # vowel signs, and Pashto words that the book does not transcribe
    assert sum(bool(re.search("[\u0600-\u06ff]", line["Gloss"])) for line in ROWS) == 17
    for line in ROWS:
        gloss = line["Gloss"]
        assert gloss and not re.search(r"[«»⟦⟧{}<>|̱]|\s{2}|\s[,;:.)]|\(\s|[;,:(]$", gloss), (line["Entry_Key"], gloss)
        assert not re.search(r"\bs\. ?[mf]\.|\b(?:Pl|Sing|Fem)\.|\(\d(?:st|nd|rd|th)\)", gloss), (line["Entry_Key"], gloss)
        assert gloss.count("(") == gloss.count(")"), (line["Entry_Key"], gloss)
        for text in (line["Notes"], line["Etymology"]):
            assert not re.search(r"[«»⟦⟧{}|]|\s{2}|\s[,;.](?!\.)", text), (line["Entry_Key"], text)
            assert text.count("<i>") == text.count("</i>"), (line["Entry_Key"], text)


def test_spellings():
    for line in ROWS:
        assert not re.search(r"[^\u0600-\u06ff\s‌]", line["Native"]), line["Entry_Key"]
    assert [name for name, line in BY_KEY.items() if line["Form"] == line["Native"]] == [key("420:2:variant:1"), key("1160:2")]
    assert sum(bool(line["Phonemic"]) for line in ROWS) == 314


def test_tags_and_dialects_are_registered():
    dialects = read(ROOT / "cldf/dialects.csv")
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS | {line["Tag"] for line in dialects} \
            or re.fullmatch(r"loan:[A-Z][a-z]+(?:-[A-Z][a-z]+)?", tag), tag
    assert {tag: n for tag, n in used.items() if tag.startswith("dialect:")} == {
        "dialect:Psht:raverty-western:Western%20Pashto": 502, "dialect:Psht:raverty-eastern:Eastern%20Pashto": 442}
    # a code that stands twice in this column would move words of another language here
    codes = Counter(line["Source_Language_ID"] for line in dialects)
    assert codes["raverty1867:W"] == codes["raverty1867:E"] == 1
    assert {f"Pashto-noun-class-{n}" for n in range(1, 10)} <= set(used)


def test_the_build_reads_every_form_as_the_importer_does():
    errors = io.StringIO()
    parsed, _ = parse_file(str(FORMS), errors, file_num=STEM)
    assert len(parsed) == len(ROWS) and not errors.getvalue()
    for node in parsed:
        line = BY_KEY[node.entry_key]
        heard = line["Phonemic"] or transcribe.plain(line["Form"])
        assert node.form == re.sub(r"\s+", " ", heard.translate(transcribe.HOUSE)).strip(), node.entry_key
        assert set(node.tags.split()) == set(line["Tags"].split()), node.entry_key
        assert not re.search(r"[̱̠čǰžṅʃʈw’]", unicodedata.normalize("NFD", node.form)), (node.entry_key, node.form)


def test_usage_texts_belong_to_rows():
    assert (len(TEXTS), sum(text["Content"].count("\n") + 1 for text in TEXTS)) == (2526, 4862)
    for text in TEXTS:
        assert text["Entry_Key"] in BY_KEY and (text["Kind"], text["Format"]) == ("usage", "markdown")
        for phrase in text["Content"].split("\n"):                       # two phrases have no romanisation in the book
            assert re.match(r"- .*\*\*\S.*\S\*\*", phrase) or text["Entry_Key"] in (key("1093:3"), key("1110:5")), phrase
            assert phrase.count("**") % 2 == 0, phrase
            assert not re.search(r"[«»⟦⟧{}|]|\s{2}", phrase), phrase


# ------------------------------------------------------------------ relations and links


def test_relations_lead_to_other_rows_without_a_loop():
    for name, line in BY_KEY.items():
        main, parents = line["Variant_Of_Key"], line["Derivation_Parent_Keys"].split("|") if line["Derivation_Parent_Keys"] else []
        assert not (main and parents), name
        assert not main or main != name and not BY_KEY[main]["Variant_Of_Key"], name
        seen, front = set(), set(parents)
        while front:
            assert name not in front and front <= set(BY_KEY), name
            seen |= front
            front = {p for x in front for p in BY_KEY[x]["Derivation_Parent_Keys"].split("|") if p} - seen


def test_links_name_the_row_that_the_build_makes():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    of_id = {ident: name for name, ident in FORM_IDS.items()}
    ranks = {}
    for link in SIDECAR:
        assert not BY_KEY[of_id[link["Form_ID"]]]["Variant_Of_Key"], link       # the build would drop its link to the headword
        assert link["Notes"] and link["Source"], link
    for link in OWN:
        line = BY_KEY[of_id[link["Form_ID"]]]
        assert link["Status"] == "accepted" and re.match(r"(?:CDIAL|cheung2007ediv|raverty1867)\[", link["Source"]), link
        ranks.setdefault(link["Form_ID"], []).append(int(link["Rank"]))
        if link["Rank"] == "1":
            assert ("loanword" in line["Tags"].split()) == (link["Kind"] == "borrowed"), line["Entry_Key"]
    assert Counter(link["Kind"] for link in OWN) == {"reflex": 305, "borrowed": 55}
    assert Counter(map(tuple, ranks.values())) == {(1,): 324, (1, 2): 18}


def test_links_added_after_the_import():
    """Indo-Aryan loans found by comparing the words with CDIAL."""
    assert Counter(link["Kind"] for link in LATER) == {"borrowed": 593, "component": 8, "derived": 4}
    assert all(link["Status"] in ("accepted", "uncertain") for link in LATER)
    # the order in which the importer writes the file, so that its next run changes nothing
    assert SIDECAR == OWN + LATER


@pytest.mark.parametrize("place, expected", [
    # a headword with its class, its loan mark and a reference
    ("1:2", {"Form": "ab", "Gloss": "father, master, possessor", "Native": "اب", "Notes": "See پلار plār.",
             "Tags": "noun m Pashto-noun-class-9 loanword loan:Arabic"}),
    ("10:6", {"Etymology": "infinitive IV of جمع"}),
    # HI is no loan, and a remark on one of several meanings does not make the word a loan
    ("267:2", {"Etymology": "marked HI, found in Urdu as well as in Pashto", "Tags": "noun m Pashto-noun-class-5"}),
    ("185:8", {"Tags": "noun f Pashto-noun-class-3"}),
    # a remark that only compares
    ("60:6", {"Gloss": "fire", "Etymology": "compare Hebrew אור “light”", "Tags": "noun m Pashto-noun-class-2"}),
    ("159:11", {"Etymology": "compare Sanskrit पर", "Tags": "prep"}),
    # another spelling, a corruption of a word that has its own entry, a by-form of the other gender
    ("276:4:variant:1", {"Form": "tomat", "Variant_Of_Key": key("276:4"),
                         "Tags": "noun m Pashto-noun-class-2 loanword loan:Arabic vulgar"}),
    ("601:4", {"Variant_Of_Key": key("686:10"), "Etymology": "corruption of Arabic صرصر"}),
    ("261:7:sub:1", {"Form": "tandara’h", "Variant_Of_Key": key("261:7"), "Tags": "noun f Pashto-noun-class-3"}),
    # irregular forms
    ("255:8:inflection:1", {"Form": "ḏẕī", "Notes": "present of <i>tlal</i>", "Tags": "verb intr pres"}),
    ("622:3:inflection:1", {"Form": "swārah", "Notes": "plural of <i>sor</i>", "Variant_Of_Key": key("622:3")}),
    # derived words, printed under the headword or as a headword of their own
    ("21:5:sub:1", {"Form": "ār-wawul", "Tags": "verb tr caus", "Derivation_Parent_Keys": key("21:5")}),
    ("184:2", {"Form": "plan-edal", "Derivation_Parent_Keys": key("184:1")}),
    ("197:2:synonym:1", {"Form": "posal tīā", "Notes": "Given beside posal tob with the same meaning."}),
    # ږ, which the romanisation does not tell from ژ
    ("96:9:sense:1", {"Form": "g̠ẖaj̱ẕa-wūnkaey", "Phonemic": "ɣaʐavūnkay", "Gloss": "a harper"}),
    ("1093:3", {"Form": "āḵẖistal", "Notes": "Addenda: a further meaning of the word on p. 14."}),
    # the class depends on the dialect
    ("264:6", {"Notes": "Also 2nd declension (Western). See تندور.",
               "Tags": "noun m Pashto-noun-class-4 Pashto-noun-class-2 loanword loan:Persian"}),
])
def test_representative_rows(place, expected):
    line = row(place)
    assert {name: line[name] for name in expected} == expected


# ------------------------------------------------------------------ the text and its repairs


def test_corrections_apply_exactly():
    fixes = read(PKG / "corrections.csv")
    printed = {(page, number): text for page, number, text in extract.read_entries()}
    assert Counter(fix["Evidence"] for fix in fixes) == {"scan": 477, "reading": 72, "misprint": 42}
    for fix in fixes:
        assert printed[int(fix["Page"]), int(fix["Number"])].count(fix["Typed"]) == int(fix["Count"]) and fix["Typed"] != fix["Printed"]
    with pytest.raises(ValueError, match="is not in the text"):
        extract.correct(1, 1, "a b a", [{"Typed": "a", "Printed": "c", "Count": "1"}])


@pytest.mark.parametrize("typed, printed", [
    ("See <pa>اب .پلار</pa> <i>ab</i>", "See <pa>پلار</pa>. <pa>اب</pa> <i>ab</i>"),        # typed from left to right
    ("<i>bœl</i> and Kœmpfer", "<i>bæl</i> and Kæmpfer"),
    ("sucr‚ <i>pala’h</i> ’alī", "sucré <i>pala’h</i> Æalī"),
    ("<i>palaʿh</i>", "<i>pala’h</i>"),
])
def test_signs_of_the_digital_edition(typed, printed):
    assert extract.settle(typed) == printed


def test_decisions_have_reasons():
    decisions = read(PKG / "editorial.csv")
    assert len(decisions) == 1882 and all(line["Reason"] for line in decisions)
    assert MANIFEST["decisions"] == 1882 + len(read(PKG / "forms.csv")) == 2041


def test_the_samples_were_reviewed_without_errors():
    review = read(PKG / "sample-review.csv")
    assert Counter(line["Seed"] for line in review) == {"1867": 60, "1868": 40, "1869": 40}
    assert {line["Material_Error"] for line in review} == {"no"} and all(line["Entry_Key"] in BY_KEY for line in review)
    sample = read(PKG / "sample.csv")
    assert MANIFEST["sample_seed"] == 1869
    assert [line["Entry_Key"] for line in sample] == [line["Entry_Key"] for line in review if line["Seed"] == "1869"]
    for line in sample:                                                  # the verdict is on the rows as installed
        assert all(BY_KEY[line["Entry_Key"]][name] == line[name] for name in line if name != "Text"), line["Entry_Key"]


# ------------------------------------------------------------------ parsing


def article(html):
    return parse.parse(*parse.mark(html))


def test_an_article_is_cut_into_words():
    found = article(
        "P <pa>خر</pa> <i>ḵẖar</i>, s.m. (5th) A donkey. Pl. <pa>خران</pa> <i>ḵẖarān</i>. "
        "<pa>خره</pa> <i>ḵẖara’h</i>, s.f. (3rd) A female donkey. See <pa>اوښ</pa>")
    assert found.origin == "P" and [unit.kind for unit in found.units] == ["entry", "sub"]
    ass, jenny = found.units
    assert [(alt.native, alt.roman) for head in ass.heads for alt in head.alts] == [("خر", "ḵẖar")]
    assert (ass.heads[0].labels, ass.heads[0].classes, ass.gloss.strip()) == (["s.m."], ["5"], "A donkey.")
    assert [(form.label, form.alts[0].roman) for form in ass.forms] == [("Pl.", "ḵẖarān")]
    assert jenny.heads[0].alts[0].roman == "ḵẖara’h" and len(jenny.see) == 1


@pytest.mark.parametrize("label, tags", [
    ("s.m.", "noun m"), ("s.f.", "noun f"), ("verb trans.", "verb tr"), ("verb intrans.", "verb intr"), ("adj.", "adj"),
    ("adv.", "adv"), ("interj.", "interj"),
])
def test_labels(label, tags):
    assert model.label_tags(label) == tags.split()


def test_meanings_are_divided_at_the_numbers():
    assert model.split_senses("A knot. 2. A band of horsemen. 3. A strap.") == ["A knot.", "A band of horsemen.", "A strap."]
    assert model.sentences("Drugs, etc. (applied to grain). See p. 5.") == ["Drugs, etc. (applied to grain).", "See p. 5."]
    assert model.tidy("fish, meat, etc. eaten with rice.") == "fish, meat, etc. eaten with rice"


@pytest.mark.parametrize("remark, etymology, tags", [
    ("(from {P} «0»)", "from Persian گند", "loanword loan:Persian"),
    ("(corrup. of {A} «0»)", "corruption of Arabic گند", "loanword loan:Arabic"),
    ("({S} «0»)", "Sanskrit گند", "loanword loan:Sanskrit"),
    ("({HI} «0»)", "", ""),
])
def test_remarks_on_the_origin(remark, etymology, tags):
    found = entries.read_origin([remark], [["گند", ""]], model.Lexicon())
    assert " ".join(entries.loan_tags(found.codes)) == tags
    assert not etymology or found.etymology == [etymology]


# ------------------------------------------------------------------ romanisation


@pytest.mark.parametrize("native, roman, read_as", [
    ("پښتو", "puś̱ẖto", "puṣto"), ("پښتو", "puḵ́ẖto", "pux́to"), ("ځوان", "ḏẕwān", "ʣvān"), ("کړل", "kṟṟal", "kṛal"),
    ("اوږد", "uj̱ẕd", "uẓd"), ("ژبه", "j̱ẕaba’h", "źaba"),                     # one digraph for two letters
    ("بل", "bæl", "bəl"), ("جماعت", "jamāæat", "jamāʿat"),                   # æ is ə or ع
    ("بادشاه", "bādshāh", "bādśāh"),                                         # a digraph without its line
    ("ملک الموت", "malak-ul-maut", "malak ulmaut"), ("اقليم", "iḳ-līm", "iqlīm"),   # hyphens
    ("سړيَ", "saṟṟaey", "saṛay"), ("ملګرئِي", "malgara’ī", "malgaraī"),
])
def test_romanisation(native, roman, read_as):
    assert transcribe.house(native, roman) == unicodedata.normalize("NFC", read_as)


def test_spellings_and_romanisations_are_paired():
    assert [pair[:2] for pair in transcribe.pair(["توت", "دود"], ["dūd", "tūt"])] == [("دود", "dūd"), ("توت", "tūt")]
    # a shortened one is completed
    assert [pair[1] for pair in transcribe.pair(["زوړ توب"], ["zoṟṟ tob", "zaṟṟ"])] == ["zoṟṟ tob", "zaṟṟ tob"]


@pytest.mark.parametrize("kind, word, form, predictable", [
    ("pl", "kor", "korūnah", True), ("pl", "saṟṟaey", "saṟṟī", True), ("pl", "sor", "swārah", False),
    ("fem", "tor", "tora’h", True), ("fem", "ror", "ḵẖor", False),
    ("pres", "rasedal", "rasej̱ẕī", True), ("pres", "t’lal", "ḏẕī", False),
])
def test_regular_forms(kind, word, form, predictable):
    assert inflection.regular(kind, inflection.lemmas([word]), form, [word]) == predictable


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/ and the edges that start there."""
    if is_pointer(ROOT / "cldf/forms.csv") or is_pointer(REGISTRY):
        pytest.skip("the Git LFS files are not downloaded")
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["Source"].startswith("raverty1867[") and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    with REGISTRY.open(encoding="utf-8", newline="") as handle:
        idents = {line["Source_Key"]: line["Form_ID"] for line in csv.DictReader(handle)
                  if line["Source_Key"].startswith("raverty1867:") and line["Status"] == "active"}
    edges = {}
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in nodes:
                edges.setdefault(edge["Child_ID"], set()).add((edge["Kind"], edge["Parent_ID"]))
    return nodes, idents, edges


def test_every_row_survives_the_build(compiled):
    nodes, idents, _ = compiled
    assert set(idents) == set(BY_KEY) and set(idents.values()) == set(nodes)
    for name, line in BY_KEY.items():
        node = nodes[idents[name]]
        assert all(node[column] == line[column] for column in ("Language_ID", "Native", "Source")), name
        assert public_gloss(node["Gloss"], node["Source"]) == public_gloss(line["Gloss"], line["Source"]), name
        assert set(line["Tags"].split()) <= set(node["Tags"].split()) and "marked borrowing" not in node["Tags"], name


# its group of CDIAL 5461 has another number since the tables were built last; the next build brings it in
AWAITING_REBUILD = {"raverty1867:p298:e4"}


def test_every_link_survives_the_build(compiled):
    _, idents, edges = compiled
    linked, later = {}, {}
    for links, found in ((OWN, linked), (LATER, later)):
        for link in links:
            found.setdefault(link["Form_ID"], set()).add((link["Kind"], link["Etymon_ID"]))
    for name, line in BY_KEY.items():
        parents = [part for part in line["Derivation_Parent_Keys"].split("|") if part]
        expected = {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else \
            {("derived" if len(parents) == 1 else "component", idents[part]) for part in parts} if (parts := parents) else set()
        expected |= linked.get(idents[name], set()) | own_set_links(idents[name])
        # the next build brings the later links in
        found = edges.get(idents[name], set())
        assert found in (expected, expected | later.get(idents[name], set())) or name in AWAITING_REBUILD, name
