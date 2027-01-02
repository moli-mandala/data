"""The Pali Text Society's Pali-English Dictionary (Rhys Davids and Stede, 1921-25): source package tests.

DSAL's pages are not in the repository, so the parser is tested on short pieces in the book's style. The
installed files are checked against the audit, which holds the text of every article.
"""

import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import as_built, without_version
from gloss_policy import public_gloss
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/pts_pali_1921"
STEM = "20261231-pts-pali"
_NEPALI, (match,) = _package_modules.load(PKG.parent / "turner_nepali_1931", "match")
with _NEPALI.active():                                                 # link.py takes match.py from there
    _PACKAGE, (body, citations, extract, gloss, heading, labels, link, markup, model, origin, outputs, pointers, rows) = \
        _package_modules.load(PKG, "body", "citations", "extract", "gloss", "heading", "labels", "link", "markup", "model",
                              "origin", "outputs", "pointers", "rows")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _NEPALI.active(), _PACKAGE.active():
        yield


def read(path, header=True):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


def packed(name):
    return gzip.open(PKG / name, "rt", encoding="utf-8", newline="")


RAW = read(ROOT / f"data/other/forms/{STEM}.csv", header=False)
ROWS = [dict(zip(rows.FORM_FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
SIDECAR = without_version(read(ROOT / f"data/other/forms/etymologies/{STEM}.csv"))
with packed("audit.jsonl.gz") as _handle:
    AUDIT = [json.loads(line) for line in _handle]
with packed("citations.csv.gz") as _handle:
    CITATIONS = list(csv.DictReader(_handle))
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
# the importer writes its own links first and keeps those that others have added to the file after them
OWN, LATER = SIDECAR[:MANIFEST["counts"]["sidecar_links"]], SIDECAR[MANIFEST["counts"]["sidecar_links"]:]
FORM_IDS = {key: mint_id(fingerprint({}, key), f"{STEM}-{i}", set()) for i, key in enumerate(BY_KEY)}


def key(place, tail=""):
    """The key of an article's row, ``key("595.10", "inflection:3")``."""
    page, number = place.split(".")
    return f"rhysdavids1921:p{page}:e{number}" + (f":{tail}" if tail else "")


def row(place, tail=""):
    return BY_KEY[key(place, tail)]


# ------------------------------------------------------------------ counts and scope


def test_counts_of_the_audit_the_rows_and_the_manifest_agree():
    assert len(AUDIT) == 16280 and len(ROWS) == 19623 and {len(line) for line in RAW} == {15}
    status = Counter(a["status"].split(":")[0] for a in AUDIT)
    assert status == {"own": 14604, "variant": 590, "left out": 511, "inflected": 264, "derived": 165, "equal": 120,
                      "own, no meaning": 26}
    counts = MANIFEST["counts"]
    assert (counts["article_status"], counts["articles"], counts["rows"]) == (status, 16280, 19623)
    assert counts["left_out"] == Counter(a["status"].split(": ")[1] for a in AUDIT if a["status"].startswith("left out"))
    assert counts["row_kinds"] == {"article": 15769, "inflection": 3163, "variant": 691}
    assert Counter(name.split(":")[3] for name in BY_KEY if name.count(":") > 2) == {"inflection": 3163, "variant": 691}
    assert counts["without_gloss"] == sum(not line["Gloss"] for line in ROWS) == 317


def test_every_article_is_accounted_for_once():
    assert sorted(name for a in AUDIT for name in a.get("rows", [])) == sorted(BY_KEY) and len(BY_KEY) == len(ROWS)
    assert all(bool(a.get("rows")) != a["status"].startswith("left out") for a in AUDIT)
    places = [tuple(map(int, a["entry"].split("."))) for a in AUDIT]
    assert places == sorted(places) and len(set(places)) == len(places)
    pages = Counter(page for page, _ in places)
    assert len(set(range(1, 734)) - set(pages)) == 27                  # a long article runs over them
    assert all((page, number) in places for page in (1, 336 + 3, 733) for number in range(1, pages[page] + 1))


def test_rows_name_their_page_and_headword():
    for line in ROWS:
        assert line["Language_ID"] == "Pa" and line["Form"].strip() == line["Form"] != ""
        found = re.fullmatch(r"rhysdavids1921\[pp?\. (?:(\d+)–)?(\d+), s\.v\. (\S.*)\]", line["Source"])
        assert found and found[2] == line["Entry_Key"].split(":")[1][1:], line["Source"]
        assert re.fullmatch(r"\*?[^˚*^()\s]+(?: [^˚*^()\s]+)*", line["Form"]), line["Form"]      # *asati: a form that the book infers
    assert (row("90.4")["Form"], row("90.4")["Source"]) == ("assa", "rhysdavids1921[p. 90, s.v. assa³]")
    assert row("339.1")["Source"] == "rhysdavids1921[pp. 336–339, s.v. dhamma¹]"      # it fills three pages before
    assert row("249.9")["Form"] == "-gāmin"


# ------------------------------------------------------------------ the installed columns


def test_meanings_are_clean():
    for line in ROWS:
        meaning = line["Gloss"]
        assert not re.search(r"[{}\[\]<>|\ue000-\uf8ff�˚‹›«»⟨⟩^]|\s{2}|\s[,;:.)]|\(\s", meaning), (line["Entry_Key"], meaning)
        assert not re.search(r"\b(?:esp|usu|freq|orig|adj|adv|q\.v|v\.l|opp|cpd|comb)\.", meaning), (line["Entry_Key"], meaning)
        assert not re.match(r"[,;:.)]", meaning) and not re.search(r"[,;:(]$|\w (?:the|and|or|a|an)$", meaning), (line["Entry_Key"], meaning)
        assert meaning.count("(") == meaning.count(")"), (line["Entry_Key"], meaning)
    assert row("90.4")["Gloss"] == "a horse" and row("728.5", "inflection:1")["Gloss"] == "a she-elephant"


def test_a_passive_or_causative_without_a_printed_meaning_has_none():
    blank = [line for line in ROWS if not line["Gloss"] and ":inflection:" in line["Entry_Key"]]
    voice = [line for line in blank if {"pass", "caus"} & set(line["Tags"].split())]
    assert len(voice) == 201 and all(re.match(r"(?:\S+ )*(?:passive|causative|desiderative|denominative)", line["Notes"]) for line in voice)


def test_the_bracket_stays_out_of_the_meaning():
    assert row("90.4")["Etymology"].startswith("<p>Vedic aśva, cp. Av. aspō; Gr. ἵππος")
    for line in ROWS:
        assert re.fullmatch(r"(?:<p>.*</p>)*", line["Etymology"]), line["Entry_Key"]
        for column in ("Etymology", "Notes"):
            assert all(line[column].count(f"<{tag}>") == line[column].count(f"</{tag}>") for tag in ("i", "sup", "b")), line["Entry_Key"]
            assert not re.search("[{}\ue000-\uf8ff�‹›«»⟨⟩]", line[column]), (line["Entry_Key"], line[column])


def test_tags_are_registered():
    used = {tag for line in ROWS for tag in line["Tags"].split()}
    assert not {tag for tag in used - GENDER_TAGS - GRAMMATICAL_TAGS if not re.fullmatch(r"loan:[A-Z][a-z]+", tag)}
    for line in ROWS:
        tags = line["Tags"].split()
        assert len(tags) == len(set(tags)) and ("loanword" in tags) == bool(line["Borrowed_From_Key"]), line["Entry_Key"]
    assert row("595.10", "inflection:3")["Tags"].split() == ["verb", "tr", "intr", "caus"]
    # a word class printed after a derived word is not that of the headword: "agga … {mahaggha} (adj.)"
    assert "adj" not in next(line for line in ROWS if line["Form"] == "aggha")["Tags"].split()


def test_the_profile_writes_pali_as_cdial_does():
    convert = match.converter(ROOT, "pts-pali")
    assert not [line["Form"] for line in ROWS if "�" in convert(line["Form"])]
    for printed, house in [("ettha", "ettʰa"), ("eka", "ēka"), ("vaḍḍheti", "vaḍḍʰēti"), ("aŋsa", "aṁsa"), ("anga", "aŋga"),
                           ("sankhāra", "saŋkʰāra"), ("koṭṭha", "koṭṭʰa"), ("loka", "lōka"), ("bodhi", "bōdʰi"), ("tuṇhī", "tuṇhī"),
                           ("daḷha", "daḷʰa"), ("-gāmin", "-gāmin")]:
        assert convert(printed) == house


def test_entry_texts_belong_to_rows():
    assert Counter((text["Kind"], text["Format"], text["Position"]) for text in TEXTS) == {("usage", "markdown", "20"): 3145}
    lines = 0
    for text in TEXTS:
        assert text["Source"] == BY_KEY[text["Entry_Key"]]["Source"] and text["Content"].strip() and not text["Form_ID"]
        for line in text["Content"].split("\n"):
            lines += 1
            assert re.match(r"(?:- )?\*[^* ][^*]*\* (?:\S)", line), (text["Entry_Key"], line)
            assert not re.search("[{}\ue000-\uf8ff�˚‹›«»⟨⟩]", line) and line.count("*") % 2 == 0, (text["Entry_Key"], line)
    assert lines == 11770
    texts = {text["Entry_Key"]: text["Content"].split("\n") for text in TEXTS}
    assert "- *-âcariya* elephant trainer" in texts[key("728.5")]


# ------------------------------------------------------------------ links


def test_relations_point_to_rows_and_cdial_entries():
    numbers = {line[0] for line in read(ROOT / "data/cdial/params.csv", header=False)}
    redirected = {line["From"] if "From" in line else next(iter(line.values())) for line in read(ROOT / "cldf/merges.csv")}
    for line in ROWS:
        name, parent, lender = line["Entry_Key"], line["Parameter_ID"], line["Borrowed_From_Key"]
        assert not parent or re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", parent) and parent.split("-")[0] in numbers, name
        assert not lender or re.fullmatch(r"id:\d+[a-z]?", lender) and lender[3:] in numbers, name
        assert not {parent, lender[3:]} & redirected, name               # a number of the Addenda is no page of its own
        # any two of these together would give the word a second link that nobody made
        assert bool(parent) + bool(lender) + bool(line["Variant_Of_Key"]) + bool(line["Derivation_Parent_Keys"]) < 2, name
        assert not line["Variant_Of_Key"] or line["Variant_Of_Key"] in BY_KEY, name
        parts = [part for part in line["Derivation_Parent_Keys"].split("|") if part]
        assert all(part in BY_KEY and part != name for part in parts), name


def test_no_word_is_formed_from_itself():
    parents = {line["Entry_Key"]: [part for part in (line["Derivation_Parent_Keys"] or line["Variant_Of_Key"]).split("|") if part] for line in ROWS}
    done = set()
    for start in parents:
        path, stack = [], [(start, 0)]
        while stack:
            name, depth = stack.pop()
            del path[depth:]
            assert name not in path, path + [name]
            if name not in done:
                path.append(name)
                stack += [(parent, depth + 1) for parent in parents[name]]
        done.add(start)


def test_sidecar_ids_are_those_of_a_build():
    """The f_… ID of a new row follows from its Entry_Key and its place in the file."""
    key_of, ranks = {ident: name for name, ident in FORM_IDS.items()}, {}
    for one in OWN:
        line = BY_KEY[key_of[one["Form_ID"]]]
        assert not (line["Parameter_ID"] or line["Borrowed_From_Key"] or line["Variant_Of_Key"] or line["Derivation_Parent_Keys"]), line["Entry_Key"]
        assert (one["Kind"], one["Status"]) == ("reflex", "accepted"), one
        assert one["Source"] in (f"CDIAL[{one['Etymon_ID'].split('-')[0]}]", line["Source"]), one      # who lists the word there
        ranks.setdefault(one["Form_ID"], []).append(int(one["Rank"]))
    assert (len(OWN), len(ranks)) == (172, 85)
    assert all(rank == list(range(1, len(rank) + 1)) for rank in ranks.values())
    assert [one["Etymon_ID"] for one in OWN if one["Form_ID"] == FORM_IDS[key("1.5")]] == ["6", "2"]      # aŋsa 'shoulder'
    for one in LATER:
        line = BY_KEY[key_of[one["Form_ID"]]]
        assert not (one["Form_ID"] in ranks or line["Parameter_ID"] or line["Borrowed_From_Key"] or line["Variant_Of_Key"]), line["Entry_Key"]


def test_links_follow_the_audit():
    in_sidecar = {}
    for one in OWN:
        in_sidecar.setdefault(one["Form_ID"], []).append(one["Etymon_ID"])
    kinds = Counter()
    for a in AUDIT:
        claim = a.get("link", {})
        if not a.get("rows"):
            continue
        line = BY_KEY[a["rows"][0]]
        if claim.get("parent"):
            found = in_sidecar.get(FORM_IDS[line["Entry_Key"]]) or [line["Parameter_ID"] or line["Borrowed_From_Key"].removeprefix("id:")]
            assert found == [claim["parent"], *claim.get("others", [])], line["Entry_Key"]
            assert bool(line["Borrowed_From_Key"]) == (claim["kind"] == "borrowed"), line["Entry_Key"]
            kinds[claim["kind"]] += 1
        elif claim.get("parts") and line["Entry_Key"] != key("95.15"):      # āgilāyati "ā + gilāyati", but "gilāyati: see āgilāyati"
            whole = [name for name in claim["parts"] if " " not in name]      # "… agghāpeti" is a form inside that article
            found = line["Derivation_Parent_Keys"].split("|")
            assert len(found) == len(claim["parts"]) and set(whole) <= set(found), line["Entry_Key"]
            kinds["formed"] += 1
        else:
            assert not (line["Parameter_ID"] or line["Borrowed_From_Key"]), line["Entry_Key"]
            kinds["none"] += 1
    assert kinds == {"reflex": 5458, "borrowed": 7, "formed": 8145, "none": 2159}


def test_representative_links():
    assert row("90.4")["Parameter_ID"] == "920" and row("90.3")["Parameter_ID"] == "918-2"      # assa 'horse', assa 'corner'
    assert row("90.6")["Variant_Of_Key"] == key("89.26")                                       # assa, potential of asmi
    assert row("595.10")["Parameter_ID"] == "11376"                                            # vaḍḍhati 'to increase'
    assert row("595.10", "inflection:3")["Parameter_ID"] == "11382"                            # vaḍḍheti, which CDIAL lists apart
    assert row("595.10", "inflection:3")["Notes"] == "causative of <i>vaḍḍhati</i>"
    assert row("249.9")["Derivation_Parent_Keys"] == key("240.1")                               # -gāmin, "from gacchati"
    assert row("522.1", "inflection:9")["Derivation_Parent_Keys"].split("|") == [key("522.1"), key("198.1")]      # manasikaroti
    assert row("17.5", "inflection:1")["Derivation_Parent_Keys"].split("|") == [key("30.29"), key("17.5")]        # an- + aṇa
    assert (row("105.14")["Borrowed_From_Key"], row("105.14")["Tags"]) == ("id:1294", "adj loanword loan:Sanskrit uncertain")
    assert (row("582.26", "variant:1")["Form"], row("582.26", "variant:1")["Variant_Of_Key"]) == ("lājā", key("582.26"))


# ------------------------------------------------------------------ passages cited


def test_passages_name_rows_and_known_texts():
    texts = read(PKG / "texts.csv")
    signs = {line["Siglum"] for line in texts}
    assert len(texts) == len(signs) == 75 and Counter(line["Listed"] for line in texts) == {"yes": 54, "no": 21}
    dated = {line["Siglum"] for line in read(ROOT / "data/texts/sigla.csv") if line["Source"] == "rhysdavids1921"}
    assert signs == dated
    assert Counter(line["Role"] for line in CITATIONS) == {"": 68879, "compound": 41473, "comparison": 8406, "form": 34} == {
        "" if role == "of the word itself" else role: count for role, count in MANIFEST["counts"]["citations"].items()}
    seen = set()
    for line in CITATIONS:
        place = line["Entry_Key"], line["Siglum"], line["Locator"]
        assert line["Entry_Key"] in BY_KEY and line["Siglum"] in signs and re.match(r"[\dcdiklmvxp]", line["Locator"]), line
        assert place not in seen, line
        seen.add(place)
    # no text has a word with an asterisk, so attestations.py must not give it a date
    starred = {line["Entry_Key"] for line in ROWS if line["Form"].startswith("*")}
    assert len(starred) == 19 and row("102.12", "variant:1")["Form"] == "*āvā"
    assert {line["Role"] for line in CITATIONS if line["Entry_Key"] in starred} == {"form", "compound", "comparison"}
    assert (key("90.4"), "Vin", "iii.52") in seen and (key("90.4"), "A", "v.271") in seen


@pytest.mark.parametrize("run, found", [
    ("Vin ⟨iii.⟩14, 78; J ⟨v.⟩26 (=khandha C.)", [("Vin", "iii.14", ""), ("Vin", "iii.78", ""), ("J", "v.26", "")]),
    ("Th 1, 23 (=x ThA 3); Th 2, 364", [("Th 1", "23", ""), ("ThA", "3", "comparison"), ("Th 2", "364", "")]),
    ("D ⟨i.⟩9 sq., foll.; Dial. ⟨i.⟩4; Mhvs 5, 37; Vv 50^15^", [("D", "i.9", ""), ("Mhvs", "5, 37", ""), ("Vv", "50¹⁵", "")]),
    ("Dh 12; S ⟨i.⟩33 (paññā˚)", [("Dh", "12", ""), ("S", "i.33", "compound")]),
    ("cp. Divy 23; Nd^1^ 140", [("Divy", "23", "comparison"), ("Nd¹", "140", "")]),
    ("J ⟨vi.⟩", [("J", "vi", "")]),
    ("Sv.64; Sn A 158", [("S", "v.64", ""), ("SnA", "158", "")]),
])
def test_passages(run, found):
    assert [(one.siglum, one.locator, one.role) for one in citations.passages(run, "dhamma", {"Divy"})] == found


# ------------------------------------------------------------------ parsing: characters


def test_a_page_is_cut_into_articles():
    page = ("<nav></nav><div class=\"rounded shadow px-4 py-3\">\n<hw><b>Sasura</b></hw>Sasura [Vedic śvaśura] father-\nin-law.</div>"
            "<hw><b>Sassu</b></hw>Sassu (f.) mother-in-law.</span> <span class=\"new_p\">Sā see under <b>sa</b>.</span></div>"
            "<div class=\"container mb-3 roboto_slab_regular\"></div>")
    assert extract.cut(page) == [("Sasura", "Sasura [Vedic śvaśura] father- in-law."), ("Sassu", "Sassu (f.) mother-in-law."),
                                 ("Sā", "Sā see under <b>sa</b>.")]      # "Sā" on page 701 has no headword sign


@pytest.mark.parametrize("html, line", [
    ("Assa<superscript>3</superscript> [Gr. <at>ἵππος</at>] a horse A <smallcaps>ii.</smallcaps>207", "Assa^3^ [Gr. «ἵππος»] a horse A ⟨ii.⟩207"),
    ("to over- spread, comb<superscript>d.</superscript> with <i>acc.</i> &amp; <b>x -- y</b>", "to overspread, combined with ‹acc.› & {x-y}"),
    ("a horse.<br> &nbsp;&nbsp;&nbsp;&nbsp;<b>-âroha</b> a rider", "a horse. ¶ {-âroha} a rider"),
    ("expl<superscript>d.</superscript> as \"good\"", "explained as \"good\""),
])
def test_one_line_with_signs_for_the_type(html, line):
    assert markup.line(html) == line


def test_references_are_set_apart():
    text, runs = markup.references("a horse Vin ⟨iii.⟩6 (pañcamattehi assa-satehi), 52; Sn 769 (gavâssa). ¶ {-âroha} a rider Miln 178.")
    assert text == f"a horse {markup.REF}. ¶ {{-âroha}} a rider {markup.REF}."
    assert runs == ["Vin ⟨iii.⟩6 (pañcamattehi assa-satehi), 52; Sn 769 (gavâssa)", "Miln 178"]


# ------------------------------------------------------------------ parsing: articles


@pytest.mark.parametrize("text, forms, tags, origins, rest", [
    ("Tanaya & tanuya^1^ (adj.) (-˚) [cp. Ved. tanaya] a son", ["tanaya", "tanuya"], ["adj"], ["cp. Ved. tanaya"], "a son"),
    ("Apakāra & ˚ka [cp. Sk. apakāra] injury", ["apakāra", "apakāraka"], [], ["cp. Sk. apakāra"], "injury"),
    ("Anu(g)gaṇhāti [anu + gaṇhāti] to have pity", ["anugaṇhāti", "anuggaṇhāti"], [], ["anu + gaṇhāti"], "to have pity"),
    ("Agghati (intr.) [Sk. arghati] to be worth", ["agghati"], [], ["Sk. arghati"], "(intr.) to be worth"),
    ("˚Gāmin (adj.) [from gacchati, {gam}] f. ˚iṇī, going", ["˚gāmin"], ["adj"], ["from gacchati, {gam}"], "f. ˚iṇī, going"),
    ("Hāyati see jahati", ["hāyati"], [], [], "see jahati"),
])
def test_headings(text, forms, tags, origins, rest):
    found, after = heading.read_heading(text, text.split()[0])
    assert ([form.text for form in found.forms], found.tags, found.origin, after) == (forms, tags, origins, rest)


def test_the_feminine_after_two_words_is_that_of_the_second():
    found, _ = heading.read_heading("Lāja & Lājā (f.) [cp. Vedic lāja] fried grain", "Lāja")
    assert [(form.text, form.tags) for form in found.forms] == [("lāja", []), ("lājā", ["noun", "f"])] and found.tags == ["noun"]
    assert row("582.26")["Tags"] == "noun" and row("582.26", "variant:1")["Tags"].split() == ["noun", "f", "alternate"]


PALI = {"kaṭhina", "suttaŋ", "deva", "vihāra", "bhikkhu", "x"}


def article(html, *heads):
    """What the parser finds after the heading: (senses, phrases, forms)."""
    text, _ = markup.references(markup.line(html))
    found = body.read_body(text, lambda word: word.lower() in PALI, frozenset(heads))
    return ([(sense.number, [meaning for _, meaning in sense.texts]) for sense in found.senses],
            [(words, meaning) for words, _, meaning in found.phrases],
            [(form.label, form.words, form.meaning) for form in found.forms])


def test_a_meaning_after_a_form_belongs_to_the_form():
    assert article("to be worth, to deserve J <smallcaps>i.</smallcaps>112. — Caus. <b>agghāpeti</b> to value, to appraise J <smallcaps>i.</smallcaps>124.") == (
        [("", ["to be worth, to deserve"])], [], [("Caus.", ["agghāpeti"], "to value, to appraise")])


def test_senses_and_the_forms_behind_them():
    assert article("1. a horse Vin <smallcaps>i.</smallcaps>1. — 2. (fig.) speed J <smallcaps>i.</smallcaps>2; swift DhA <smallcaps>i.</smallcaps>3. "
                   "— aor. <b>vedi</b> D <smallcaps>i.</smallcaps>9; ger. <b>vedetvā</b> (= jānitvā) S <smallcaps>i.</smallcaps>4.") == (
        [("1.", ["a horse"]), ("2.", ["(fig.) speed", "swift"])], [], [("aor.", ["vedi"], ""), ("ger. (= jānitvā)", ["vedetvā"], "")])


def test_phrases_and_compounds():
    assert article("to go. Freq. in phrase <b>iriyaŋ kappeti</b> to wander about J <smallcaps>i.</smallcaps>22.<br> &nbsp;&nbsp;<b>-atthara</b> elephant rug "
                   "Vin <smallcaps>i.</smallcaps>192. <b>-âcariya</b> elephant trainer Vin <smallcaps>i.</smallcaps>345.") == (
        [("", ["to go"])], [("iriyaŋ kappeti", "to wander about"), ("-atthara", "elephant rug"), ("-âcariya", "elephant trainer")], [])


def test_a_meaning_goes_on_after_a_bracket_that_compares():
    senses, _, _ = article("(of hair:) bristling, standing on end M <smallcaps>i.</smallcaps>1 (opp. to <b>x</b>); terrified J <smallcaps>i.</smallcaps>2.")
    assert senses == [("", ["(of hair:) bristling, standing on end", "terrified"])]


def test_a_word_whose_class_is_printed_after_it_is_a_form():
    _, _, forms = article("an elephant Vin <smallcaps>i.</smallcaps>218. — <b>hatthinī</b> (f.) a she-elephant Dh 105.", "hatthin")
    assert forms == [("f", ["hatthinī"], "a she-elephant")]


@pytest.mark.parametrize("printed, meaning, grammar", [
    ("the kaṭhina cloth, to plait, twist, spin, esp. suttaŋ", "the kaṭhina cloth, to plait, twist, spin", []),
    ("(cp. {deva}) shining, bright (acc.)", "shining, bright", ["acc."]),
    ("to give (dat.), to bestow, usually ‹acc.›", "to give, to bestow", ["dat."]),
    ("resting-place of a bhikkhu, i. e. a vihāra q. v.", "resting-place of a bhikkhu", []),
    ("(a kind of tree)", "(a kind of tree)", []),
])
def test_meanings_lose_quotations_and_grammar(printed, meaning, grammar):
    found = gloss.tidy(printed, lambda word: word.lower() in PALI)
    assert found[:2] == (meaning, grammar)


@pytest.mark.parametrize("label, tags, name, derived", [
    ("3rd pl. aor.", ["3pl", "aor"], "third person plural aorist", False), ("Caus. II.", ["caus"], "causative", True),
    ("grd. (q. v.)", ["participle", "fut", "pass"], "gerundive", False), ("nom. sg. m.", ["nom", "sg", "m"], "masculine nominative singular", False),
    ("instr. as adv.", ["instr", "adv"], "instrumental used as adverb", False), ("abstr. f.", ["noun", "f"], "feminine abstract noun", True),
    ("neg.", ["neg"], "negative", False), ("v. l.", [], "", False),
])
def test_labels(label, tags, name, derived):
    found = labels.read_label(label)
    assert (found.tags, found.name, found.derived) == (tags, name, derived)


@pytest.mark.parametrize("head, printed, whole", [
    ("hatthin", "˚inī", "hatthinī"), ("vedeti", "˚esi", "vedesi"), ("deva", "˚tā", "devatā"),
])
def test_forms_printed_in_part_are_completed(head, printed, whole):
    assert labels.complete(head, printed) == whole


@pytest.mark.parametrize("text, kind, words, label", [
    ("see {deva}.", "see", ["deva"], ""), ("= deva.", "equal", ["deva"], ""), ("is gen. dat. sg. of {deva}, this.", "inflected", ["deva"], "gen. dat. sg."),
    ("is spelling for deva at \ue000", "spelling", ["deva"], ""), ("v. l. for {deva}", "spelling", ["deva"], ""),
    ("at \ue000 is to be read {deva}", "misreading", ["deva"], ""),
])
def test_articles_that_only_point_to_another(text, kind, words, label):
    found = pointers.pointer(text, lambda word: word in PALI)
    assert (found.kind, found.words, found.label) == (kind, words, label)


def test_an_article_with_a_meaning_points_nowhere():
    assert pointers.pointer("a god; see also deva", lambda word: word in PALI) is None


# ------------------------------------------------------------------ what a bracket claims


@pytest.mark.parametrize("bracket, claims", [
    ("Vedic pralāpa, pa+{lap}; taken by some", [("older", ["pralāpa"], False), ("parts", ["pa", "{lap}"], False)]),
    ("cp. Sk. lavaṇa, for which see also x", [("older", ["lavaṇa"], False)]),
    ("abhi + jīvana + ika", [("parts", ["abhi", "jīvana", "ika"], False)]),
    ("pp. of abhisapati, cp. Sk. abhiśapta", [("formed", ["abhisapati"], False), ("older", ["abhiśapta"], False)]),
    ("fr. last", [("formed", ["last"], False)]),
    ("perhaps fr. deva", [("formed", ["deva"], True)]),
    ("either fr. deva or fr. div", [("formed", ["deva"], True)]),
    ("(1) = Sk. mṛta; (2) = Sk. smṛta", []), ("see etym. under iṇa", []), ("etym.?", []),
])
def test_claims(bracket, claims):
    assert [(claim.kind, claim.words, claim.doubtful) for claim in origin.claims(bracket)] == claims


# ------------------------------------------------------------------ a small book from its text to its rows


@pytest.fixture
def small(tmp_path):
    """Nine articles, and the entries that CDIAL has for them."""
    (tmp_path / "cldf").mkdir()
    with (tmp_path / "cldf/forms.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([
            ["ID", "Language_ID", "Form", "Original", "Gloss", "Source", "Tags", "Redirect"],
            *([number, "Indo-Aryan", word, word, meaning, "CDIAL", "", ""] for number, word, meaning in [
                ("920", "áśva", "horse"), ("918", "áśri", "sharp side"), ("1294", "āyuṣmant", "long-lived"),
                ("11376", "várdʰatē", "grows"), ("11382", "vardʰáyati", "makes grow")]),
            *([ident, "Pa", word, "", meaning, "CDIAL", "", ""] for ident, word, meaning in [
                ("f_1", "assa", "horse"), ("f_2", "assa", "corner"), ("f_3", "vaḍḍʰati", "grows, increases"),
                ("f_4", "vaḍḍʰēti", "increases, raises")])])
    with (tmp_path / "cldf/edges.csv").open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["Child_ID", "Parent_ID", "Kind", "Rank"], ["f_1", "920", "reflex", "1"], ["f_2", "918", "reflex", "1"],
                                      ["f_3", "11376", "reflex", "1"], ["f_4", "11382", "reflex", "1"]])
    texts = {
        (1, 1): ("Assa", "Assa<superscript>1</superscript> [Vedic aśva] a horse Vin <smallcaps>iii.</smallcaps>6.<br> &nbsp;&nbsp;"
                         "<b>-âroha</b> a rider on horse -- back, spec. in war D <smallcaps>i.</smallcaps>51."),
        (1, 2): ("Assa", "Assa<superscript>2</superscript> [Vedic aśra] corner, point Vv 78<superscript>2</superscript>. See <b>caturassa</b>."),
        (1, 3): ("Assatara", "Assatara [assa<superscript>1</superscript> + tara] a mule J <smallcaps>iv.</smallcaps>464. "
                             "— f. <b>assatarī</b> a she -- mule Vin <smallcaps>ii.</smallcaps>188."),
        (1, 4): ("Āyasmant", "Āyasmant (adj.) [Sk. āyuṣmant] lit. old, i. e. venerable."),
        (1, 5): ("Bhaya", "Bhaya (nt.) [fr. <b>bhī</b>] fear, fright Dh 39."),
        (2, 1): ("Vaddhati", "Vaddhati see <b>vaḍḍhati</b>."),
        (2, 2): ("Vaḍḍhati", "Vaḍḍhati [Vedic vardhati] to increase, to grow Dh 109. — aor. <b>avaḍḍhi</b> J <smallcaps>i.</smallcaps>2. — Caus. "
                             "<b>vaḍḍheti</b> to increase, to raise Vin <smallcaps>i.</smallcaps>3; Pass. <b>vaḍḍhiyati</b> J <smallcaps>iv.</smallcaps>1."),
        (2, 3): ("Vaḍḍhana", "Vaḍḍhana (nt.) [fr. vaḍḍheti] increasing (trs.)."),
        (2, 4): ("Vaddhate", "Vaddhate is a misprint at S <smallcaps>i.</smallcaps>1."),
    }

    def build(corrections=(), decisions=()):
        book = model.Book(texts, dict(corrections), dict(decisions))
        built = rows.Rows(book, link.Linker(book, match.Cdial(tmp_path, "Pa"), match.converter(ROOT, "pts-pali")))
        built.build()
        return built, {line["Entry_Key"].removeprefix("rhysdavids1921:"): line for line in built.forms}
    return build


LEFT_OUT = ((2, 4, "relation"), "left out: reading doubted or rejected by the book")


def test_rows_of_a_small_book(small):
    built, found = small([((1, 1), [("horse -- back", "horseback")])], [LEFT_OUT, ((1, 4, "link"), "borrowed? 1294")])
    links = {name: (line["Form"], line["Parameter_ID"] or line["Borrowed_From_Key"]
                    or (line["Variant_Of_Key"] or line["Derivation_Parent_Keys"]).replace("rhysdavids1921:", "")) for name, line in found.items()}
    assert links == {
        "p1:e1": ("assa", "920"), "p1:e2": ("assa", "918"), "p1:e3": ("assatara", "p1:e1"), "p1:e3:inflection:1": ("assatarī", "p1:e3"),
        "p1:e4": ("āyasmant", "id:1294"), "p1:e5": ("bhaya", ""), "p2:e1": ("vaddhati", "p2:e2"), "p2:e2": ("vaḍḍhati", "11376"),
        "p2:e2:inflection:1": ("avaḍḍhi", "p2:e2"), "p2:e2:inflection:2": ("vaḍḍheti", "11382"),
        "p2:e2:inflection:3": ("vaḍḍhiyati", "p2:e2"), "p2:e3": ("vaḍḍhana", "")}
    assert found["p2:e1"]["Gloss"] == found["p2:e2"]["Gloss"] == found["p2:e2:inflection:1"]["Gloss"] == "to increase, to grow"
    assert found["p2:e2:inflection:2"]["Gloss"] == "to increase, to raise" and found["p2:e2:inflection:3"]["Gloss"] == ""
    assert (found["p2:e2:inflection:1"]["Tags"], found["p2:e2:inflection:1"]["Notes"]) == ("verb aor", "aorist of <i>vaḍḍhati</i>")
    assert found["p1:e4"]["Tags"].split()[-3:] == ["loanword", "loan:Sanskrit", "uncertain"]
    assert found["p1:e5"]["Etymology"] == "<p>fr. <i>bhī</i></p>" and found["p1:e5"]["Gloss"] == "fear, fright"
    assert [text["Content"] for text in built.texts] == ["*-âroha* a rider on horseback, special in war"]
    cited = [tuple(line.values()) for line in citations.table(built, set())]
    assert ("rhysdavids1921:p1:e1", "D", "i.51", "compound") in cited and ("rhysdavids1921:p2:e2:inflection:2", "Vin", "i.3", "") in cited


@pytest.mark.parametrize("decisions, name, column, value", [
    ([((1, 5, "gloss"), "terror")], "p1:e5", "Gloss", "terror"), ([((1, 5, "gloss"), "")], "p1:e5", "Gloss", ""),
    ([((1, 1, "link"), "none")], "p1:e1", "Parameter_ID", ""), ([((1, 1, "link"), "918|920")], "p1:e1", "Parameter_ID", ""),
    ([((2, 3, "link"), "formed 2.2:vaḍḍheti")], "p2:e3", "Derivation_Parent_Keys", "rhysdavids1921:p2:e2:inflection:2"),
    ([((2, 3, "relation"), "inflected 2.2 ger.")], "p2:e3", "Notes", "gerund of <i>vaḍḍhati</i>"),
    ([((2, 2, "labels"), "avaḍḍhi: 3rd sg. aor. = grew")], "p2:e2:inflection:1", "Tags", "verb 3sg aor"),
    ([((2, 2, "link vaḍḍheti"), "none")], "p2:e2:inflection:2", "Derivation_Parent_Keys", "rhysdavids1921:p2:e2"),
    ([((1, 5, "tags"), "noun m")], "p1:e5", "Tags", "noun m"), ([((1, 2, "forms"), "assa|assi")], "p1:e2:variant:1", "Form", "assi"),
    ([((1, 2, "forms"), "assa|assi"), ((1, 2, "tags assi"), "adv alternate")], "p1:e2:variant:1", "Tags", "adv alternate"),
])
def test_decisions_by_hand(small, decisions, name, column, value):
    built, found = small([], [LEFT_OUT, *decisions])
    assert found[name][column] == value
    assert built.book.used == {LEFT_OUT[0], *(place for place, _ in decisions)}


def test_a_correction_has_to_fit_once(small):
    for find in ("horse -- cart", "<b>"):                                # absent, or there twice after the second repair
        with pytest.raises(SystemExit):
            small([((1, 1), [("a horse", "a <b>horse</b>"), (find, "x")])], [LEFT_OUT])


# ------------------------------------------------------------------ repairs, decisions by hand and the review


def test_corrections_apply_exactly_once():
    fixes = read(PKG / "corrections.csv")
    audit = {a["entry"]: a for a in AUDIT}
    assert len(fixes) == MANIFEST["counts"]["corrections"] == sum(len(a.get("corrections", [])) for a in AUDIT) == 507
    assert Counter(fix["reason"] for fix in fixes) == {"keying": 213, "misprint": 123, "hyphen": 96, "bracket": 68, "short form": 7}
    for fix in fixes:
        a = audit[f"{fix['page']}.{fix['entry']}"]
        assert fix["find"] != fix["replace"] and f"{fix['find']} → {fix['replace']}" in a["corrections"], fix


def test_decisions_name_an_article_and_a_field():
    decisions, heads = read(PKG / "editorial.csv"), {a["entry"]: a["headword"] for a in AUDIT}
    fields = Counter(line["field"].split(" ")[0] for line in decisions)
    assert fields == {"link": 3652, "gloss": 2138, "relation": 948, "phrase": 775, "labels": 287, "add": 369, "tags": 184, "usage": 152, "forms": 39}
    assert len(decisions) == MANIFEST["counts"]["decisions"] == len({(line["page"], line["entry"], line["field"]) for line in decisions})
    for line in decisions:
        assert re.sub("[⁰¹²³⁴-⁹˚]", "", heads[f"{line['page']}.{line['entry']}"]) == re.sub("[⁰¹²³⁴-⁹˚]", "", line["headword"]), line


def test_the_sample_was_reviewed_without_errors():
    sample = read(PKG / "sample.csv")
    assert len(sample) == 20 and {unit["Material_Error"] for unit in sample} == {"no"} and all(unit["Review_Note"] for unit in sample)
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
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if "rhysdavids1921[" in line["Source"] and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    keys = {line["Form_ID"]: line["Source_Key"] for line in match.Cdial.read(ROOT / "data/form-identities.csv")
            if line["Source_Key"].startswith("rhysdavids1921:")}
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
        assert "�" not in node["Form"] and "marked borrowing" not in node["Tags"], line["Entry_Key"]
        assert all(node[name] == line[name] for name in ("Language_ID", "Source")), line["Entry_Key"]
        # Quotation marks around a whole meaning do not reach the tables.
        assert public_gloss(node["Gloss"], node["Source"]) == public_gloss(line["Gloss"], line["Source"]), line["Entry_Key"]
        assert set(line["Tags"].split()) <= set(node["Tags"].split()), line["Entry_Key"]


def test_every_link_survives_the_build(compiled):
    nodes, keys, edges = compiled
    idents, sidecar, later = {keys[ident]: ident for ident in nodes}, {}, {}
    for links, found in ((OWN, sidecar), (LATER, later)):
        for one in links:
            found.setdefault(one["Form_ID"], set()).add((one["Kind"], one["Etymon_ID"]))
    for name, line in BY_KEY.items():
        parts = [idents[part] for part in line["Derivation_Parent_Keys"].split("|") if part]
        expected = (
            {("reflex", line["Parameter_ID"])} if line["Parameter_ID"] else
            {("borrowed", line["Borrowed_From_Key"][3:])} if line["Borrowed_From_Key"] else
            {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else
            {("derived" if len(parts) == 1 else "component", part) for part in parts}
            or sidecar.get(FORM_IDS[name], set()))
        expected, extra = as_built(idents[name], expected), later.get(FORM_IDS[name])
        found = {(edge["Kind"], edge["Parent_ID"]) for edge in edges.get(idents[name], [])}
        assert found == expected or extra and found in (extra, expected | extra), name        # a later link comes in with the next build
