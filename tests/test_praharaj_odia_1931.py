"""Praharaj, Purnnachandra Ordia Bhashakosha (Odia dictionary, 1931-1940): source package tests.

DSAL's pages are not in the repository, so the reader is tested on short entries typed the way DSAL types them. The
installed files are checked against the audit, which names every entry and the rows made of it, and against the tables of
what was decided by reading.
"""

import csv
import gzip
import json
import re
import unicodedata
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path
from types import SimpleNamespace

import pytest
from segments.tokenizer import Tokenizer

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import as_built, by_word, home, identifiers, turner_lists_it, with_later_links, without_persian_arabic_loans
from dialects import load_dialect_aliases, normalize_dialect
from gloss_policy import public_gloss
from tags import GENDER_TAGS, GRAMMATICAL_TAGS
from unify_cldf import section_entry
from utils import language_code

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/praharaj_odia_1931"
STEM, KEY, CLAUDE = "20261231-praharaj-odia", "praharaj1931", "claude-opus-5-6"
_PACKAGE, (book, english, formed, import_source, meanings, origins, outputs, rows, signs) = _package_modules.load(
    PKG, "book", "english", "formed", "import_source", "meanings", "origins", "outputs", "rows", "signs")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, fields=None):
    path = Path(path)
    with gzip.open(path, "rt", encoding="utf-8", newline="") if path.suffix == ".gz" else path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, fields))


FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
          "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags", "Link_Source"]
LINKS = ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys")
ROWS = read(ROOT / f"data/other/forms/{STEM}.csv", FIELDS)
BY_KEY = {row["Entry_Key"].removeprefix(f"{KEY}:"): row for row in ROWS}
SIDECAR = without_persian_arabic_loans(read(ROOT / f"data/other/forms/etymologies/{STEM}.csv"))
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _handle:
    AUDIT = {found["entry"]: found for found in map(json.loads, _handle)}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
DECIDED = {line["entry"]: line for line in read(PKG / "links.csv")}
# the ID that a build gives a new row follows from its Entry_Key and its place in the file
FORM_IDS = {name: mint_id(fingerprint({}, row["Entry_Key"]), f"{STEM}-{place}", set()) for place, (name, row) in enumerate(BY_KEY.items())}
INSIDE = {FORM_IDS[name]: line for name, line in DECIDED.items() if line["etymon"].startswith("f_")}
OWN = [line for line in SIDECAR if line["Form_ID"] in INSIDE and not turner_lists_it(line)]
LATER = [line for line in SIDECAR if line["Form_ID"] not in INSIDE or turner_lists_it(line)]                  # added afterwards


def tags(name):
    return BY_KEY[name]["Tags"].split()


# ------------------------------------------------------------------ short entries


def typed(head, roman, *blocks, before=""):
    """An entry as DSAL types it. A block is the label with what stands in its brackets, then pairs of Odia and English."""
    markup = f"<hw><or><b>{head}</b></or>—</hw> <tr>{roman}</tr> {before}"
    for label, *senses in blocks:
        said = " ".join(f'<span class="new_p"><or>{odia}</or>— {text}</span>' for odia, text in senses)
        markup += f'<gramGrp><span class="new_p"><or>{label}</or>—</span> <sense>{said}</sense></gramGrp>'
    return markup


@pytest.fixture
def small(monkeypatch):
    """The rows of a dictionary of a few entries by the end of their Entry_Key, without empty cells and the tables made by hand."""
    monkeypatch.setattr(meanings, "edit", lambda _: None)
    monkeypatch.setattr(rows, "decided", dict)

    def make(*entries):
        html = '<div class="rounded shadow px-4 py-3">' + "".join(f"<entry>{entry}</entry>" for entry in entries) + "container mb-3 roboto_slab_regular"
        whole = book.Book(book.read_page((9999, html)))
        meanings.Meanings(whole)
        out = {}
        for row in rows.Rows(whole).rows:
            cells = {name: cell.replace(f"{KEY}:p9999:", "") for name, cell in zip(FIELDS, row.cells()) if cell and name != "Source"}
            out[cells.pop("Entry_Key")] = cells
        return out
    return make


def test_words_of_two_origins_in_one_entry_are_two_rows(small):
    found = small(typed(
        "ଧାନ", "Dhāna", ("ସଂ. ବି. (ଧା. ଧାତୁ+ଅଧିକରଣେ. ଅନ)", ("<nmb>1</nmb>। ସ୍ଥାନ", "1. Place; habitation."), ("<nmb>2</nmb>। ଆଧାର", "2. Container; holder.")),
        ("ଦେ. ବି. (ସଂ. ଧାନ୍ୟ)", ("ଶସ୍ୟବିଶେଷ", "Paddy; unhusked rice; Oryza Sativa.")), before="<gender><or>(ଧାନ, ଧାନିକା—ସ୍ତ୍ରୀ)</or></gender> "))
    assert found == {
        "e1": {"Language_ID": "Or", "Form": "dhāna", "Gloss": "place, habitation; container, holder", "Native": "ଧାନ", "Notes": "f. <i>dhānikā</i>",
               "Etymology": "<p>√<i>dhā</i> + <i>ana</i>.</p>", "Tags": "noun loanword loan:Sanskrit"},
        "e1:homonym:1": {"Language_ID": "Or", "Form": "dhāna", "Gloss": "paddy; unhusked rice; Oryza Sativa", "Native": "ଧାନ",
                         "Etymology": "<p>Sk. <i>dhānya</i>.</p>", "Tags": "noun"}}


def test_a_reference_to_another_spelling_makes_a_variant(small):
    found = small(
        typed("ହର ଗଉରା", "Hara gaurā", ("ଦେ. ବି. (ସଂ ହର ଓ ଗୌରୀ)", ("<nmb>1</nmb>। ହର ଓ ପାର୍ବତୀ", "1. Ṡiva and his consort Pārbatī"),
                                        ("<nmb>2</nmb>। ହଜାରି ଫୁଲ", "2. Indian balsam"))),
        typed("ହରଗୋରା", "Haragorā", ("ଦେ. ବି.", ("ହରଗଉରା (ଦେଖ)", "Haragaurā (See)"))),
        typed("ହଜାରି", "Hajāri", ("ଦେ. ବି.", ("ହରଗଉରା <nmb>2</nmb> (ଦେଖ)", "Haragaurā 2 (See)"))))
    assert (found["e2"]["Form"], found["e2"]["Variant_Of_Key"], found["e2"]["Tags"]) == ("haragorā", "e1", "noun alternate")
    assert found["e2"]["Gloss"] == found["e1"]["Gloss"] == "Śiva and his consort Pārbatī; Indian balsam"
    # another word takes the meaning of the sense that is named, and is no variant
    assert found["e3"] == {"Language_ID": "Or", "Form": "hajāri", "Gloss": "Indian balsam", "Native": "ହଜାରି", "Notes": "see <i>hara gaürā</i>", "Tags": "noun"}


def test_a_bracket_that_says_what_a_word_is_gives_no_other_ending(small):
    """"Kusuma (tree)" is not the word *kusutree*, and the root *khaṇḍ* is not the noun."""
    found = small(
        typed("କୁସୁମ", "Kusuma", ("ସଂ. ବି.", ("<nmb>1</nmb>। ଚକ୍ଷୁରୋଗ", "1. A disease of the eyes."), ("<nmb>2</nmb>। ଗଛ", "2. A tree, Schleichera Trijuga."))),
        typed("କୁସୂ", "Kusū", ("ସଂ. ବି.", ("ଜିଆ", "Earthworm"))),
        typed("କ୍ଷୁଦ୍ରାମ୍ର", "Kshudrāmra", ("ସଂ. ବି.", ("କୁସୁମ (ଗଛ) (ଦେଖ)", "Kusuma (tree) (See)"))),
        typed("ଖଣ୍ଡ୍</b> (ଧାତୁ)<b>", "Khaṇḍ (root)", ("ସଂ.", ("ଭାଙ୍ଗିବା", "To break."))), typed("ଖଣ୍ଡ", "Khaṇḍa", ("ସଂ. ବି.", ("ଅଂଶ", "A piece."))),
        typed("ଖଡ଼୍</b> (ଧାତୁ)<b>", "Khaṟḍ̠ (root)", ("ସଂ.", ("ଖଣ୍ଡ (ଧାତୁ) (ଦେଖ)", "Khaṇḍ (root) (See)"))),
        typed("ରସ ପାନ", "Rasa pāna", ("ସଂ. ବି.", ("ରସ ପିଇବା", "Drinking juice")), before="<or>(ରସପାୟୀ (ପୁଂ.), ରସପାୟିନୀ (ସ୍ତ୍ରୀ)—ବିଣ)</or> "))
    assert (found["e3"]["Gloss"], found["e3"]["Notes"]) == ("a tree, Schleichera Trijuga", "see <i>kusuma</i>")
    assert (found["e6"]["Gloss"], found["e6"]["Notes"]) == ("to break", "root; see <i>khaṇḍ</i>")
    assert found["e7"]["Notes"] == "adj. <i>rasapāyī</i>, <i>rasapāyinī</i>"


def test_a_remark_on_the_form_of_a_word_is_no_meaning(small):
    """A word of which the book says nothing else means what the other one means, and the Odia definition names that one best."""
    found = small(
        typed("ଝାଡ଼ିବା", "Jhāṟḍ̠ibā", ("ଦେ. କ୍ରି.", ("<nmb>1</nmb>। ସଫା କରିବା", "1. To sweep a place clean; to cleanse."), ("<nmb>2</nmb>। ପିଟିବା", "2. (slang) To beat."))),
        typed("ଝଡ଼ିବା", "Jhaṟḍ̠ibā", ("ଦେ. କ୍ରି.", ("ପଡ଼ିବା", "To drop down."))),
        typed("ଝଡ଼ାଇବା", "Jhaṟḍ̠āibā", ("ଦେ. କ୍ରି.", ("ଝାଡ଼ିବା କ୍ରିୟାର ଣିଜନ୍ତ ରୂପ", "The causative form of Jhaṟḍ̠ibā."))),
        typed("କମାର", "Kamāra", ("ଦେ. ବି. (ପୁଂ)", ("ଲୌହକାର", "A blacksmith."))),
        typed("କମାରୁଣୀ", "Kamāruṇī", ("ଦେ. ବି. (ସ୍ତ୍ରୀ)", ("<nmb>1</nmb>। କମାରର ସ୍ତ୍ରୀଲିଙ୍ଗ", "1. Feminine of Kamāra."), ("<nmb>2</nmb>। କମାର ପତ୍ନୀ", "2. A blacksmith's wife."))))
    assert (found["e3"]["Gloss"], found["e3"]["Notes"]) == ("to cause to sweep a place clean, to cause to cleanse; (slang) to cause to beat", "caus. of <i>jhāṛibā</i>")
    assert (found["e5"]["Gloss"], found["e5"]["Notes"]) == ("a blacksmith's wife", "f. of <i>kamāra</i>")


@pytest.mark.parametrize("sense, expected", [
    ("the causative form of the verb 'Dābibā'", ("causative", "Dābibā", "")), ("feminine of Kamāra", ("feminine", "Kamāra", "")),
    ("to strike (causative of Māribā)", ("causative", "Māribā", "to strike")), ("(passive voice of Chhāpibā) to be printed", ("passive", "Chhāpibā", "to be printed")),
    ("another form of the word Kuśaḷa", ("other", "Kuśaḷa", "")), ("a form of Durgā", None), ("the feminine of a noun", None), ("causative", None),
])
def test_remarks_on_the_form(sense, expected):
    assert formed.remark(sense) == expected


def test_a_spelling_that_the_entry_lists_has_a_row(small):
    found = small(typed("ଦିଆଲି", "Diāli", ("ଦେ. ବି (ସଂ. ଦୀପାବଳୀ)", ("କାର୍ତ୍ତିକ ଅମାବାସ୍ୟା", "The new moon of the month of Kārttika")),
                        before='<span class="new_p"><or>(ଦିୟାଲୀ—ଅନ୍ୟରୂପ)</or></span> '))
    assert found["e1:variant:1"] == {"Language_ID": "Or", "Form": "diyālī", "Gloss": found["e1"]["Gloss"], "Native": "ଦିୟାଲୀ", "Variant_Of_Key": "e1",
                                     "Tags": "noun alternate"}


def test_an_entry_that_dsal_repeats_for_a_second_spelling(small):
    said = ("ସଂ. ବି. (ହରିତ+ଅଙ୍ଗ)", ("ସବୁଜ ବର୍ଣ୍ଣର ଏକପ୍ରକାର ପକ୍ଷୀ", "A kind of green bird that lives in the woods of the hills"))
    found = small(typed("ହରିତାଙ୍ଗ", "Haritānga", said), typed("ହରିତାଂଗ", "Haritānga", said), typed("ଶୁଆ", "Suā", said))
    assert found["e2"]["Variant_Of_Key"] == "e1" and found["e2"]["Gloss"] == found["e1"]["Gloss"]
    assert "Variant_Of_Key" not in found["e3"] and found["e3"]["Notes"] == "= <i>haritāṅga</i>"          # the book has two words in one headword


@pytest.mark.parametrize("label, language, expected", [
    ("ଦେ. ବି.", "Or", "noun"), ("ଗ୍ରା. ବି.", "Or", "noun colloquial"), ("ପ୍ରାଦେ. (ଗଞ୍ଜାମ) ବି.", "Or", "noun dialect:Or:praharaj-ganjam:Ganjam"),
    ("ପ୍ରାଦେ. (ଲରିଆ) ବି.", "NDu", "noun"), ("ପ୍ରାଦେ. (ଭତ୍ରିଭାଖା) ବି.", "Bhatri", "noun"),                    # words of Chhattisgarhi and Bhatri
    ("ସଂ. ବି.", "Or", "noun loanword loan:Sanskrit"), ("ବୈଦେ. ବି. (ଇଂ. ସ୍କୁଲ୍)", "Or", "noun loanword loan:English"),
    ("ଦେ. ବି. (ବଙ୍ଗଳାରୁ ଅନୁକୃତ)", "Or", "noun loanword loan:Bengali"), ("ଦେ. ବି. (ତୁଳ. ବ. ଖୋକା)", "Or", "noun"),           # "taken from" and "compare"
])
def test_labels(small, label, language, expected):
    row = small(typed("ଖୋକା", "Khokā", (label, ("ଶିଶୁ ପୁତ୍ର", "A little boy"))))["e1"]
    assert (row["Language_ID"], row["Tags"]) == (language, expected)


@pytest.mark.parametrize("senses, gloss", [
    (["Place; habitation.", "Container; holder."], "place, habitation; container, holder"), (["The sun.", "The sun.", "Gold."], "the sun; gold"),
    (["An ancient city (Apte).", "Sky (M. W.)"], "an ancient city; sky"), (["(logic) The major term of a syllogism"], "(logic) the major term of a syllogism"),
    # names keep their capital letter: of plants, persons, places and peoples
    (["A kind of tree, Shorea Robusta; the Sal tree."], "a kind of tree, Shorea Robusta; the Sal tree"),
    (["A Brahmin; A Hindu of the first caste"], "a Brahmin; a Hindu of the first caste"), (["The river Ganges"], "the river Ganges"),
])
def test_meanings_are_joined(senses, gloss):
    numbered = [(str(number) if len(senses) > 1 else "", text) for number, text in enumerate(senses, 1)]
    assert english.finished(english.meaning(numbered)) == gloss


def test_roman_spelling():
    for native, form in {"ମଇଁଷି": "maï̃ṣi", "ଦଶେଇଁ": "daśeĩ", "ଓଡ୍କନା": "oḍkanā", "ବଢ଼େଇ": "baṛhei", "ଦୁଃଖ": "duḥkha", "ସଂସାର": "saṁsāra", "ସଙ୍ଗ": "saṅga",
                         "ଯଜ୍ଞ": "jajña", "କୃଷ୍ଣ": "kr̥ṣṇa", "ଐରାବତ": "airābata", "ସ୍ୱାମୀ": "swāmī", "କାଳିଆ": "kāḷiā", "ଘିଅ": "ghia", "ହାତ୍": "hāt"}.items():
        assert rows.form_of(native) == form


def test_page_numbers():
    """DSAL counts on through the lettered pages that were added between two volumes."""
    assert [book.PAGES.label(page) for page in (1, 7624, 7625, 7637, 7638, 8017, 8018, 8028, 8029, 9272)] == [
        "1", "7624", "7625-ka", "7625-ḍa", "7625", "8004", "8004-ka", "8004-ṭa", "8005", "9248"]
    # and it puts an entry on the page where it ends
    assert BY_KEY["p3700:e2"]["Source"] == f"{KEY}[p. 3699, s.v. daśeĩ]"
    assert BY_KEY["p7626:e25:variant:1"]["Source"] == f"{KEY}[p. 7625-kha, s.v. śādhā siṭāma]"


# ------------------------------------------------------------------ counts and scope


def test_every_entry_is_accounted_for_once():
    counts = MANIFEST["counts"]
    assert (len(AUDIT), counts["entries"], len(ROWS), counts["rows"]) == (148261, 148261, 164393, 164393)
    assert [name for found in AUDIT.values() for name in found["rows"]] == [row["Entry_Key"] for row in ROWS] and len(BY_KEY) == len(ROWS)
    numbers = Counter()
    for entry in AUDIT:                                          # numbered without a gap on each page; 192 pages lie inside one long entry
        page, number = map(int, re.fullmatch(r"p(\d+):e(\d+)", entry).groups())
        numbers[page] += 1
        assert number == numbers[page], entry
    assert (min(numbers), max(numbers), len(numbers)) == (1, 9272, 9272 - 192)
    assert Counter((name.split(":")[2:] or ["entry"])[0] for name in BY_KEY) == {"entry": 148261, "variant": 9004, "homonym": 7128}
    assert sum("repeats" in found for found in AUDIT.values()) == counts["entries_that_repeat_one"] == 12290


def test_counts_of_the_manifest():
    counts, kinds = MANIFEST["counts"], Counter()
    assert sum(counts["row_kinds"].values()) == sum(counts["row_links"].values()) == len(ROWS)
    ids = {FORM_IDS[name]: name for name in BY_KEY}
    inside = {ids[line["Form_ID"]] for line in OWN}
    for name, row in BY_KEY.items():
        kinds["a spelling or form of another row" if row["Variant_Of_Key"] else "linked in the etymology sidecar" if name in inside else
              "borrowed from a word of CDIAL" if row["Borrowed_From_Key"] else "inherited from an entry of CDIAL" if row["Parameter_ID"] else
              "derived from another word of the book" if row["Derivation_Parent_Keys"] else "no link"] += 1
    assert kinds == counts["row_links"]
    assert Counter(word.get("mark", "none") for found in AUDIT.values() for word in found.get("words", [])) == counts["marks"]
    assert Counter(field for found in AUDIT.values() for field, _, _ in found.get("repairs", [])) == counts["repairs"]
    assert Counter(line["field"] for line in read(PKG / "corrections.csv")) == counts["repairs"]


def test_every_row_names_its_page_and_headword():
    for name, row in BY_KEY.items():
        entry = AUDIT[":".join(name.split(":")[:2])]
        page, number = map(int, re.findall(r"\d+", entry["entry"]))
        assert row["Source"].startswith(f"{KEY}[p. {entry['page']}, s.v. ") and entry["page"] == book.PAGES.name(page, number), name
        assert row["Source"].endswith("]") and row["Source"].count("[") == 1, name
    assert Counter(row["Language_ID"] for row in ROWS) == {"Or": 164151, "Bhatri": 133, "NDu": 109}


def test_the_bibliography_names_the_edition_and_the_permission():
    entry = re.search(rf"@\w+\{{{KEY},.*?\n\}}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S).group(0)
    for words in ("Praharaj", "1931", "Cuttack", "dsal.uchicago.edu/dictionaries/praharaj", "SARVA"):
        assert words in entry, words


# ------------------------------------------------------------------ the installed columns


def test_meanings_are_clean():
    assert sum(not row["Gloss"] for row in ROWS) == MANIFEST["counts"]["without_gloss"] == 357
    odd = {"p1631:e3", "p7871:e11"}                              # "{ } the middle bracket", and a size in inches
    for name, row in BY_KEY.items():
        gloss = row["Gloss"]
        assert not re.search(r"[<>\[\]{}|\u0900-\u0b7f�\x00-\x1f]|\s{2}|\s[,;:.)]|\(\s|;;|,;", gloss) or name in odd, (name, gloss)
        assert not re.match(r"[,;:.)]|(?:To|A(?!\. D\.)|An|The|Of|In)\b(?!-)", gloss) and not re.search(r"[,;:(]$|\([Ss]ee\b|\bSee$|(?<!to )(?<!-)\bsee$", gloss), (name, gloss)
        assert gloss.count("(") == gloss.count(")") and (gloss.count('"') % 2 == 0 or name in odd), (name, gloss)
        parts = gloss.split("; ")
        assert len(parts) == len(set(parts)) and not re.fullmatch(r"\([^()]*\)|\W*", gloss or "none"), (name, gloss)
    # "the causative form of Kobibā", a verb that the book does not have
    assert [name for name, row in BY_KEY.items() if any(map(formed.remark, row["Gloss"].split("; ")))] == ["p1798:e14"]


def test_notes_and_origins_are_well_formed():
    for name, row in BY_KEY.items():
        assert row["Phonemic"] == row["Cognateset"] == "" and re.fullmatch(r"(?:<p>.+\.</p>)?", row["Etymology"]), name
        assert not (row["Etymology"] and row["Variant_Of_Key"]), name
        for cell in (row["Notes"], row["Etymology"]):
            assert cell.count("<i>") == cell.count("</i>") and not re.search(r"[\u0900-\u0b7f�]|<i></i>|\s{2}", cell), (name, cell)


def test_tags_and_places_are_registered():
    registered = {line["Tag"] for line in read(ROOT / "cldf/tags.csv")}
    places = {f"dialect:{line['Language_ID']}:{line['ID']}" for line in read(ROOT / "cldf/dialects.csv") if line["Language_ID"] == "Or"}
    used = Counter(tag for row in ROWS for tag in row["Tags"].split())
    for tag in used:
        assert tag in GRAMMATICAL_TAGS | GENDER_TAGS | registered or re.fullmatch(r"loan:[A-Z][A-Za-z-]+", tag) or tag.rsplit(":", 1)[0] in places, tag
    assert {tag: used[tag] for tag in ("loan:Sanskrit", "loan:English", "loan:Persian", "loan:Arabic")} == {
        "loan:Sanskrit": 63240, "loan:English": 3715, "loan:Persian": 3515, "loan:Arabic": 2193}
    marked = Counter({tag.split(":")[2]: count for tag, count in used.items() if tag.startswith("dialect:")})
    assert len(marked) == 36 and marked.most_common(5) == [
        ("cdial-Or-sambhalpur", 4271), ("praharaj-garhjat", 1417), ("praharaj-ganjam", 1235), ("praharaj-balasore", 941), ("praharaj-midnapore", 505)]


def test_forms_are_the_odia_words_in_roman_letters():
    """The form is made from the Odia letters, unless the book's own romanisation shows another pronunciation."""
    spoken = {entry for entry, found in AUDIT.items() if any(field == "spoken" for field, _, _ in found.get("repairs", []))}
    other = Counter()
    for name, row in BY_KEY.items():
        assert re.fullmatch(r"[\u0b01-\u0b71 '’‘ଽ.,:;!।+—-]+", row["Native"]) and row["Form"].strip(" -") == row["Form"] != "", (name, row["Native"])
        if row["Form"] != rows.form_of(row["Native"]):
            assert ":".join(name.split(":")[:2]) in spoken, name
            other[name] += 1
    assert len(other) == 1377
    profile = Tokenizer(str(ROOT / "conversion/cdial.txt"))
    assert not [form for form in {row["Form"] for row in ROWS} if "�" in profile(form, column="IPA")]


# ------------------------------------------------------------------ links


def test_relations_point_to_rows_and_cdial_entries():
    numbers = {line["ID"] for line in read(ROOT / "data/cdial/params.csv", ["ID"])}
    for name, row in BY_KEY.items():
        assert sum(bool(row[field]) for field in LINKS) < 2, name
        number = row["Parameter_ID"] or row["Borrowed_From_Key"].removeprefix("id:")
        # the build leads a word of Turner's addenda to its main entry, but it drops "id:113-3x" and "id:f_…" without an error
        assert not number or re.fullmatch(r"\d+[a-z]?(?:-\d+)?", number) and (section_entry(number) or number) in numbers, name
        assert not row["Borrowed_From_Key"] or row["Borrowed_From_Key"].startswith("id:"), name
        parent = (row["Variant_Of_Key"] or row["Derivation_Parent_Keys"]).removeprefix(f"{KEY}:")
        assert not parent or parent in BY_KEY and parent != name and not BY_KEY[parent]["Variant_Of_Key"], name


def test_links_come_from_the_table():
    """links.csv holds every link to Turner and every derived word, and each of them arrives."""
    made = {}
    for name, row in BY_KEY.items():
        if row["Parameter_ID"]:
            made[name] = ("reflex", row["Parameter_ID"])
        elif row["Borrowed_From_Key"]:
            made[name] = ("borrowed", row["Borrowed_From_Key"].removeprefix("id:"))
        elif row["Derivation_Parent_Keys"]:
            made[name] = ("derived", row["Derivation_Parent_Keys"].removeprefix(f"{KEY}:"))
    of = {ident: name for name, ident in FORM_IDS.items()}
    made |= {of[line["Form_ID"]]: (line["Kind"], line["Etymon_ID"]) for line in OWN}
    assert made == {name: (line["kind"], line["etymon"]) for name, line in DECIDED.items()}
    assert Counter(line["how"] for line in DECIDED.values()) == {"named": 11369, "turner": 3506, "read": 1409, "sound": 424}


def test_the_etymology_file_names_the_ids_of_a_build():
    of = {ident: name for name, ident in FORM_IDS.items()}
    assert SIDECAR == OWN + LATER and len(OWN) == len({line["Form_ID"] for line in OWN}) == 2163
    for line in SIDECAR:
        row = BY_KEY[of[line["Form_ID"]]]
        assert turner_lists_it(line) or not (row["Parameter_ID"] or row["Borrowed_From_Key"] or row["Variant_Of_Key"]), row["Entry_Key"]
    for line in OWN:
        assert (line["Kind"], line["Rank"], line["Status"]) == ("borrowed", "1", "accepted") and line["Notes"], line
        assert all(re.fullmatch(rf"CDIAL\[\d+[a-z]?\]|{KEY}\[p\. .+\]|{CLAUDE}", source) for source in line["Source"].split(";")), line


def test_a_link_that_the_book_does_not_state_names_who_made_it():
    """Turner, where he prints the same Odia word, and otherwise the version of Claude that settled it."""
    of = {ident: name for name, ident in FORM_IDS.items()}
    made = {name: row["Link_Source"] for name, row in BY_KEY.items() if row["Link_Source"]}
    said = made | {of[line["Form_ID"]]: line["Source"] for line in OWN}
    assert said.keys() == {name for name, line in DECIDED.items() if line["how"] != "named" or line["etymon"].startswith("f_")}
    for name, source in said.items():
        line, book = DECIDED[name], BY_KEY[name]["Source"]
        number = line["number"] if line["etymon"].startswith("f_") else line["etymon"] if line["kind"] != "derived" else ""
        rest = source.removeprefix(f"CDIAL[{number}]").strip(";")
        assert rest in {"turner": [""], "named": [book]}.get(line["how"], [CLAUDE, f"{book};{CLAUDE}"]), name


def test_loans_lead_to_words_that_turner_still_has():
    """A word of CDIAL gets a new address when it is filed under another language, and a link to the old one stops the build."""
    wanted = {line["Etymon_ID"] for line in OWN}
    respelled = {line["Form_ID"]: line["Original"] for line in read(ROOT / "data/form-respellings.csv") if line["Original"]}
    named = {line["Form_ID"]: (line["Language_ID"], respelled.get(line["Form_ID"], line["Original"]), line["Source"])
             for line in read(ROOT / "data/form-identities.csv") if line["Form_ID"] in wanted and line["Status"] == "active"}
    languages = {line["ID"] for line in read(ROOT / "cldf/languages.csv")}
    aliases, printed, new = load_dialect_aliases(ROOT / "cldf/dialects.csv"), set(), set()
    with (ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as handle:
        for place, (label, _, word, gloss, native, _, _, source, *_) in enumerate(csv.reader(handle)):
            language, _ = normalize_dialect(language_code(label), "", aliases, languages)
            printed.add((language, word))
            # a word that no build has seen yet gets its address from its row, as in tests/test_cdial_loans.py
            row = {"Language_ID": language, "Original": word, "Gloss": gloss, "Native": native, "Source": source}
            new.add(mint_id(fingerprint(row), f"0-{place}", set()))
    # roots and the source words that other files record are no rows of Turner's table
    assert not {address: word for address, word in named.items() if word[2] == "CDIAL" and word[:2] not in printed}
    assert not wanted - named.keys() - new


def test_loans_are_tagged_and_inherited_words_are_not():
    of = {ident: name for name, ident in FORM_IDS.items()}
    borrowed = {name for name, row in BY_KEY.items() if row["Borrowed_From_Key"]} | {of[line["Form_ID"]] for line in OWN}
    for name, row in BY_KEY.items():
        assert "loanword" in tags(name) or not (name in borrowed or "loan:" in row["Tags"]), name
        assert not row["Parameter_ID"] or "loanword" not in tags(name), name


def test_the_importer_keeps_links_that_were_added_later(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs, "permanent_ids", lambda _, wanted, *__: {key: FORM_IDS[key.removeprefix(f"{KEY}:")] for key in wanted})
    made = SimpleNamespace(rows=[SimpleNamespace(key=row["Entry_Key"], parameter=row["Parameter_ID"], borrowed_from=row["Borrowed_From_Key"],
                                                 variant_of=row["Variant_Of_Key"]) for row in ROWS[:5000]])
    free, bound = (next(FORM_IDS[name] for name, row in BY_KEY.items() if bool(row["Variant_Of_Key"]) == variant and not row["Parameter_ID"]
                        and not row["Borrowed_From_Key"] and FORM_IDS[name] not in INSIDE) for variant in (False, True))
    own, path = [list(line.values()) for line in OWN[:3]], tmp_path / "sidecar.csv"
    added = dict(zip(outputs.LINK_FIELDS, (free, "14024", "reflex", "1", "accepted", "CDIAL[14024]", "", "")))
    # the file of the last run lacks one link of the importer's, has one that it makes no longer, and one that somebody added
    outputs.write_rows(path, outputs.LINK_FIELDS, [*own[1:], list(OWN[3].values()), list(added.values())])
    assert outputs.with_later_links(own, made, path, STEM, ROOT) == [*own, list(added.values())]
    outputs.write_rows(path, outputs.LINK_FIELDS, [*own, list((added | {"Form_ID": bound}).values())])
    with pytest.raises(SystemExit, match=f"1 IDs, such as {bound}, fit no word"):
        outputs.with_later_links(own, made, path, STEM, ROOT)


# ------------------------------------------------------------------ origins added after the import

NAMES = {ident: name for name, ident in FORM_IDS.items()}
ADDED = {}                    # entry -> its lines in the sidecar, without loans from Steingass's Persian, words of Jambu's own sets (j1 …) and words that Turner lists
for _line in LATER:
    if not (_line["Etymon_ID"].startswith("j") or "steingass1892[" in _line["Source"] or turner_lists_it(_line)):
        ADDED.setdefault(NAMES[_line["Form_ID"]], []).append(_line | {"to": NAMES.get(_line["Etymon_ID"], _line["Etymon_ID"])})
SANSKRIT = ("macdonell1893[", "monier-williams1899[")                # the dictionaries that say what a learned word comes from
SINGLE = {name: lines[0] for name, lines in ADDED.items() if lines[0]["Kind"] in ("reflex", "borrowed")}


def test_added_origins_say_what_they_rest_on():
    """The word or the entry that the link leads to, and the version of Claude that worked it out."""
    elsewhere = {"2615", "8056", "8289", "11387", "13337"}     # entries that Praharaj, Platts, McGregor and Sen argue for, not Turner
    stated = []
    for name, lines in ADDED.items():
        assert len({(line["Kind"], line["Status"], line["Notes"]) for line in lines}) == 1 and lines[0]["Notes"], name
        places = [str(place) for place in range(1, len(lines) + 1)] if lines[0]["Kind"] == "component" else [""]
        assert [line["Pos"] for line in lines] == places != ["1"] and {line["Rank"] for line in lines} == {"1"}, name
        for line in lines:
            source, to = line["Source"].removesuffix(f";{CLAUDE}"), line["to"]
            if source == line["Source"]:
                stated.append(name)
            elif to in BY_KEY:
                assert source == BY_KEY[to]["Source"], line
            elif source != BY_KEY[name]["Source"] and not source.startswith(SANSKRIT):                     # those two: learned words
                assert source and (to.startswith("f_") or to in elsewhere or source.startswith((f"CDIAL[{to}]", f"dedr[entry {to[1:]},"))), line
    assert stated == ["p2289:e15"] and ADDED["p2289:e15"][0]["Source"] == BY_KEY["p2289:e15"]["Source"]           # as the book says itself
    assert Counter(lines[0]["Kind"] for lines in ADDED.values()) == {
        "component": 54251, "derived": 17000, "variant": 4256, "reflex": 2771, "borrowed": 14951}


def test_added_origins_lead_to_an_old_word():
    """No link leads in a circle, together with the importer's own, and every target exists."""
    own = {name: {row[field].removeprefix(f"{KEY}:") for field in ("Variant_Of_Key", "Derivation_Parent_Keys") if row[field]} for name, row in BY_KEY.items()}
    TopologicalSorter({name: own[name] | {line["to"] for line in ADDED.get(name, [])} for name in BY_KEY}).prepare()
    outside = {line["to"] for lines in ADDED.values() for line in lines} - BY_KEY.keys()
    entries = {line["ID"] for source in ("cdial", "dedr") for line in read(ROOT / f"data/{source}/params.csv", ["ID"])}
    assert {section_entry(to) or to for to in outside if not to.startswith("f_")} <= entries
    # words of Hindi, English and Odia that the sources of the last days of 2026 brought along: they get into the tables with this dictionary
    waiting = {"f_4alvj2mwqpqbg", "f_6pugvscw3kets", "f_d7qzb2dkpv6e4", "f_meel4m4iyctis", "f_oam5s4ow33njw", "f_v3owignt4das2", "f_w2akvtbrtnaww",
               "f_nty7ixe2i3si6", "f_yxf2sqcy6gogy"} | set(identifiers("20270102-macdonell-sanskrit").values())
    known = {line["Form_ID"] for line in read(ROOT / "data/form-identities.csv") if line["Status"] == "active"}
    assert {to for to in outside if to.startswith("f_")} <= known | waiting
    # an inherited word leads to an entry, or to the three words that are entries themselves or stand in one
    assert {line["to"] for line in SINGLE.values() if line["Kind"] == "reflex" and line["to"].startswith("f_")} == {
        "f_jg7fkl55nyhjm", "f_oginieexnvedw", "f_i4qmhpulwjmtw"}


def test_added_origins_of_loans_and_inherited_words():
    inherited = [name for name, line in SINGLE.items() if line["Kind"] == "reflex"]
    assert not [name for name in inherited if "loanword" in tags(name)]
    # kṣ has become kh or ch in every inherited word; these two are only spelled like the Sanskrit one
    assert {BY_KEY[name]["Form"] for name in inherited if "kṣ" in BY_KEY[name]["Form"]} == {"bhikṣāri", "pakṣiā"}
    # each says which sound or which other word shows it, or that none does
    assert all("; " in line["Notes"] for line in SINGLE.values())


def test_a_note_that_names_another_word_of_the_book_is_true():
    """ "The same word as X": X has this very origin, also after a change of its own link."""
    def plain(word):
        return unicodedata.normalize("NFD", word.replace("ʰ", "h").replace("ŋ", "ṅ").replace("v", "w")).translate({0x308: None, 0x325: 0x329, 0x323: None, 0x307: None})
    origins = {}
    for name, line in DECIDED.items():
        origins.setdefault(plain(BY_KEY[name]["Form"]), set()).add((name, line["kind"], home(line["etymon"])))
    for name, line in SINGLE.items():
        origins.setdefault(plain(BY_KEY[name]["Form"]), set()).add((name, line["Kind"], home(line["Etymon_ID"])))
    named = {name: re.search(r"; the same word as ([^',]+?)(?: '|, |$)", line["Notes"]) for name, line in SINGLE.items()}
    false = {name for name, other in named.items() if other and not any(
        (kind, etymon) == (SINGLE[name]["Kind"], home(SINGLE[name]["Etymon_ID"])) for word, kind, etymon in origins.get(plain(other[1]), ()) if word != name)}
    assert not false and sum(map(bool, named.values())) > 1900


@pytest.mark.parametrize("name, kind, origins, note", [
    # an expression or a compound leads to its words in the book, a helping verb included
    ("p2407:e7", "component", ["p2401:e5", "p6070:e1"], "gʰara bʰāŋgibā < gʰara + bʰāŋgibā"),
    ("p1474:e15", "component", ["p1471:e6", "p8943:e18"], "kāṭʰahaṇā < kāṭʰa + haṇā"),                        # woodpecker
    # one of two words that are spelled alike: pāṇi 'hand' in a name of Vishnu, and not pāṇi 'water'; buṛi from buṛibā 'to dive', and not 'twenty cowries'
    ("p7520:e14", "component", ["p7517:e1", "p4736:e4"], "śaŋkʰa pāṇi < śaŋkʰa + pāṇi"),
    ("p5825:e2", "component", ["p5825:e1", "p6308:e7"], "buṛi maribā < buṛibā + maribā"),
    ("p145:e2:homonym:1", "derived", ["p2989:e9"], "ajiṇā, derived from jiṇibā"),                                 # and not from Sanskrit ajita
    ("p5834:e24", "derived", ["9277"], "buddʰimanta, derived from buddʰi"),
    ("p3537:e5", "variant", ["p3537:e6"], "tejaṇā is another form of tejana"),
    ("p5553:e1:homonym:1", "reflex", ["9216"], "bāḷa < bālá; inherited, like Kashmiri bāla in CDIAL"),            # 'tender'; bāḷa 'hair' is 11572
    ("p5585:e4", "reflex", ["9188"], "bāhāri < bahukāra; inherited: has lost k between vowels"),
    ("p3212:e8", "reflex", ["13776"], "ṭʰolakā < stʰūlá; inherited: the group stʰ is simplified"),
    ("p2213:e8", "borrowed", ["5276"], "giā̃ti < jñātí; a loan: keeps t between vowels"),
    ("p8543:e1", "borrowed", ["f_oam5s4ow33njw"], "simpāñji < English chimpanzee; a loan"),
    ("p2270:e2", "borrowed", ["d1795"], "gulā < Proto-Dravidian *kurL; a loan"),                                  # snail
])
def test_known_added_origins(name, kind, origins, note):
    lines = ADDED[name]
    assert (lines[0]["Kind"], [line["to"] for line in lines], lines[0]["Notes"]) == (kind, origins, note)


# ------------------------------------------------------------------ single words


@pytest.mark.parametrize("name, form, gloss", [
    ("p6171:e6", "maï̃ṣi", "buffalo"), ("p6171:e6:homonym:1", "maï̃ṣi", "she-buffalo"),                                # in Singhbhum
    ("p78:e1", "aguru", "having no preceptor; light, not heavy; disrespectful"), ("p78:e1:homonym:1", "aguru", "from the top"),
    ("p78:e1:homonym:2", "aguru", "aloes wood, Agallocha, Aquilaria Agallocha; the Sissoo tree, Dalbergia Sissoo"),
    ("p84:e18", "agnibeśa", "name of an author of a Sanskrit medical treatise"),
    ("p210:e7", "atti", "mother (in stage language); mother-in-law; elder sister; father's sister"),                  # not "(in stage language) mother"
    ("p3660:e1", "dabāibā", "to cause to press down; to cause to press the limbs and legs for massage, to cause to massage"),      # "the causative form of Dābibā"
    ("p1990:e1", "khiā hebā", "to be eaten"), ("p21:e7", "aṁhatī", "disease, sickness; abandonment; gift"),                         # "another form of Aṁhati"
    ("p7882:e4", "śḷīpadī", "suffering from elephantiasis"), ("p8974:e21", "haragorā", None), ("p8974:e22", "haragaurā", None),
])
def test_meanings_of_single_words(name, form, gloss):
    assert BY_KEY[name]["Form"] == form
    assert BY_KEY[name]["Gloss"] == (gloss or BY_KEY["p8974:e12"]["Gloss"]) and (gloss or BY_KEY[name]["Variant_Of_Key"] == f"{KEY}:p8974:e12")


@pytest.mark.parametrize("name, form, field, target", [
    ("p6171:e6", "maï̃ṣi", "Parameter_ID", "9964"), ("p3700:e2", "daśeĩ", "Parameter_ID", "6234"), ("p9090:e1", "hāta", "Parameter_ID", "14024"),
    ("p4003:e1", "dhāna", "Borrowed_From_Key", "id:6775"), ("p4003:e1:homonym:1", "dhāna", "Parameter_ID", "6778"),    # place, and paddy
    ("p2401:e1", "ghamira", "Parameter_ID", "4445"),
    ("p2401:e5", "ghara", "Parameter_ID", "4428"), ("p4030:e3:homonym:1", "dhuri", "Parameter_ID", "6826"),             # inherited, though marked as Sanskrit
    ("p4611:e6", "parājita", "Borrowed_From_Key", "id:7799q-2"),                                                        # the second word of an entry
    ("p4334:e1", "nimīḷikā", "Derivation_Parent_Keys", f"{KEY}:p4333:e19"), ("p3752:e9:variant:1", "diyālī", "Variant_Of_Key", f"{KEY}:p3752:e9"),
    ("p1165:e1", "oṛkanā", "Parameter_ID", "1728"),                                                                     # Laria
])
def test_links_of_single_words(name, form, field, target):
    assert BY_KEY[name]["Form"] == form and BY_KEY[name][field] == target


@pytest.mark.parametrize("name, form, lender", [("p3752:e9", "diāli", "Bengali"), ("p1457:e4", "kāṅgāḷa", "Punjabi")])
def test_loans_from_words_inside_an_entry(name, form, lender):
    line = INSIDE[FORM_IDS[name]]
    assert (BY_KEY[name]["Form"], line["lender"]) == (form, lender) and f"loan:{lender}" in tags(name)


@pytest.mark.parametrize("name, etymology, used", [
    ("p9:e21", "<p>Pers. <i>āina</i> + <i>bāj</i>.</p>", "adj loanword loan:Persian"),                                # "the suffix bāj"
    ("p1657:e4", "<p>Sk. <i>kuntala</i>; Sk. <i>kuntalāḥ</i>.</p>", None), ("p1996:e3", "<p>H.</p>", "verb loanword loan:Hindi"),
    ("p760:e5", "<p>Ar. <i>ādam</i>.</p>", None), ("p598:e2:homonym:1", "<p>Ar.</p>", None),                             # "an Arabic name"
    ("p2365:e7", "<p>Gk. <i>grāmmā</i>.</p>", "noun loanword loan:English loan:French loan:Greek"),
])
def test_origins_of_single_words(name, etymology, used):
    assert BY_KEY[name]["Etymology"] == etymology and used in (None, BY_KEY[name]["Tags"])


@pytest.mark.parametrize("name, notes", [
    ("p4003:e1", "f. <i>dhānikā</i>"), ("p4030:e3:homonym:1", "Sanskrit in the book"), ("p1165:e1", "Laria"),
    ("p6500:e15", "meaning translated from the Odia definition"), ("p5:e4", "= <i>aïchaṇikā</i>; see <i>ehikṣaṇi</i>"),
    ("p3660:e1", "caus. of <i>dābibā</i>"), ("p6:e7", "term of abuse; f. of <i>aïṇṭhākhiā</i>"), ("p1990:e1", "pass. of <i>khāibā</i>"), ("p4138:e16", "f. of <i>naba</i>"),
])
def test_notes_of_single_words(name, notes):
    assert BY_KEY[name]["Notes"] == notes


# ------------------------------------------------------------------ what was decided by reading


def table(name):
    return read(PKG / f"{name}.csv")


def test_every_correction_has_a_place_and_a_reason():
    for line in table("corrections"):
        entry = AUDIT[line["entry"]]
        assert [line["field"], line["typed"], line["meant"]] in entry["repairs"] and line["typed"] != line["meant"] and line["evidence"], line
    for name, first in (("corrections", ("entry", "field", "typed")), ("english-slips", ("typed",)), ("latin-names", ("typed",)), ("name-slips", ("typed",)),
                        ("etymon-slips", ("entry", "read")), ("editorial", ("entry", "word")), ("links", ("entry",)), ("references", ("entry", "reference"))):
        keys = [tuple(line[field] for field in first) for line in table(name)]
        assert len(keys) == len(set(keys)), (name, [key for key, count in Counter(keys).items() if count > 1][:3])
    assert all(line["typed"] != line["meant"] for name in ("english-slips", "latin-names", "name-slips") for line in table(name))
    assert all(line["evidence"] for line in table("english-slips")) and all(line["reason"] for name in ("editorial", "apart") for line in table(name))
    assert {line["entry"] for name in ("apart", "editorial", "etymon-slips", "references") for line in table(name)} <= set(AUDIT)


def test_translated_meanings_say_so():
    """Where the book defines a word only in Odia, the meaning is ours."""
    ours = {(line["entry"], int(line["word"])): line for line in table("editorial") if line["reason"].startswith("translated")}
    noted = {name for name, row in BY_KEY.items() if "meaning translated from the Odia definition" in row["Notes"]}
    assert (len(ours), len(noted)) == (599, 599)
    assert {name.split(":homonym")[0] for name in noted} >= {entry for entry, _ in ours}


def test_source_words_are_words_of_the_list():
    """A note that is a whole sentence gives its source word, not the sentence: what etymon-slips.csv says stands in the origins."""
    stated = {}
    for line in read(PKG / "origins.csv.gz"):
        stated.setdefault(":".join(line["Entry_Key"].split(":")[1:3]), []).append(line)
    left = [line for line in table("etymon-slips") if any(each["Native"] == origins.tidy(line["read"]) for each in stated.get(line["entry"], ()))
            and line["read"] != line["meant"]]
    assert not left
    lost = [line for line in table("etymon-slips") if line["meant"]
            and not any(each["Native"] == origins.tidy(line["meant"]).lstrip("√") for each in stated.get(line["entry"], ()))]
    assert not lost


def test_stated_origins():
    stated = read(PKG / "origins.csv.gz")
    assert list(stated[0]) == outputs.ORIGIN_FIELDS and len(stated) == 135059
    assert {line["Entry_Key"].removeprefix(f"{KEY}:") for line in stated} <= set(BY_KEY)
    assert {line["Mark"] for line in stated} == {"sanskrit", "native", "regional", "foreign", "rustic", ""}
    assert all(line["Etymon"] and not re.search("[\u0b00-\u0b7f�]", line["Etymon"]) for line in stated)
    assert [(line["Relation"], line["Language"], line["Etymon"]) for line in stated if line["Entry_Key"] == f"{KEY}:p6171:e6"] == [("from", "Sanskrit", "mahiṣa")]


def test_quotations_name_works_that_have_a_sign():
    cited, signed = read(PKG / "citations.csv.gz"), {line["Siglum"] for line in read(ROOT / "data/texts/sigla.csv") if line["Source"] == KEY}
    assert list(cited[0]) == outputs.CITATION_FIELDS and len(cited) == len({(line["Entry_Key"], line["Siglum"]) for line in cited}) == 16810
    assert {line["Siglum"] for line in cited} <= signed and len({line["Siglum"] for line in cited}) == 176
    assert {line["Entry_Key"].removeprefix(f"{KEY}:") for line in cited} <= set(BY_KEY)
    assert signs.cite("ଅଇଣ୍ଠା ପୋଛିବାରେ କିଁପା ଅଛୁ ମାତି।\nକୃଷ୍ଣସିଂହ, ମହାଭାରତ, ବିରାଟ।") == [("କୃଷ୍ଣସିଂହ, ମହାଭାରତ", "ବିରାଟ")]
    assert signs.cite("ଆରେ ଛତରା। ଦଶରା ଗଲା (କଟକ ସହର ପ୍ରବଚନ)") == []                                               # a proverb


def test_the_last_sample_was_read_without_an_error():
    drawn, verdicts = read(PKG / "sample.csv"), {line["Unit_ID"]: line for line in read(PKG / "sample-review.csv")}
    assert len(drawn) == 20 and {line["Material_Error"] for line in drawn} == {"no"}
    assert all(verdicts[line["Unit_ID"]]["Material_Error"] == "no" for line in drawn)
    assert [(each["material_errors"], each["note"] != "") for each in MANIFEST["seeded_sample_history"]] == [(1, True), (0, True), (0, False), (1, True), (0, True)]
    for line in drawn:                                                                  # the verdict is on the rows as installed
        name = line["Unit_ID"]
        shown = [" | ".join(cell for cell in BY_KEY[key.removeprefix(f"{KEY}:")].values() if cell) for key in AUDIT[name]["rows"]]
        assert line["Rows"].split("\n") == shown, name


def test_the_numbers_of_the_readme():
    text = (PKG / "README.md").read_text(encoding="utf-8")
    sizes = {name: int(size.replace(",", "")) for name, size in re.findall(r"^\| `([\w-]+)\.csv` \| ([\d,]+) \|", text, re.M)}
    assert sizes == {name: len(table(name)) for name in sizes} and len(sizes) == 11
    assert {path.stem for path in PKG.glob("*.csv")} == set(sizes) | {"sample", "sample-review"}
    listed = {name: len((PKG / f"{name}.txt").read_text(encoding="utf-8").splitlines()) for name in ("names", "sanskrit-b")}
    assert f"| `names.txt`, `sanskrit-b.txt` | {listed['names']:,}; {listed['sanskrit-b']} |" in text
    links = MANIFEST["counts"]["row_links"]
    for number in (links["inherited from an entry of CDIAL"], links["borrowed from a word of CDIAL"], links["linked in the etymology sidecar"],
                   links["derived from another word of the book"], *MANIFEST["counts"]["row_kinds"].values(), len(ROWS)):
        assert f"{number:,}" in text, number


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """What a build made of this source: the forms by Entry_Key, and the links that start there."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
    # not by the column Source: words of other lists cite this dictionary too
    names = {line["Form_ID"]: line["Source_Key"].removeprefix(f"{KEY}:") for line in read(ROOT / "data/form-identities.csv")
             if line["Source_Key"].startswith(f"{KEY}:") and line["Status"] == "active"}
    if not names:
        pytest.skip("cldf/ was built before this source was added")
    forms, links = {}, {}
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        for line in csv.DictReader(handle):
            if line["ID"] in names:
                forms[names[line["ID"]]] = line
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in names:
                links.setdefault(names[edge["Child_ID"]], set()).add((edge["Kind"], edge["Parent_ID"]))
    return forms, links


def test_every_row_survives_the_build(compiled):
    forms, _ = compiled
    assert forms.keys() == BY_KEY.keys()
    for name, form in forms.items():
        row = BY_KEY[name]
        assert form["ID"] == FORM_IDS[name] and "�" not in form["Form"], name
        assert all(form[field] == row[field] for field in ("Language_ID", "Native", "Source")), name
        assert form["Gloss"] == public_gloss(row["Gloss"], KEY), name
        assert "marked borrowing" not in form["Tags"] and set(tags(name)) <= set(form["Tags"].split()), name


def test_every_link_survives_the_build(compiled):
    forms, links = compiled
    merged = {line["Addendum_ID"]: line["Main_ID"] for line in read(ROOT / "cldf/merges.csv")}
    later, inside = by_word(LATER), {line["Form_ID"]: line["Etymon_ID"] for line in OWN}
    for name, row in BY_KEY.items():
        kind, parent = next(((kind, row[field]) for kind, field in zip(("reflex", "variant", "borrowed", "derived"), LINKS) if row[field]), ("", ""))
        parent = FORM_IDS[parent.removeprefix(f"{KEY}:")] if parent.startswith(f"{KEY}:") else parent.removeprefix("id:")
        if FORM_IDS[name] in inside:
            kind, parent = "borrowed", inside[FORM_IDS[name]]
        own = as_built(FORM_IDS[name], {(kind, merged.get(parent, parent))} if kind else set())
        assert links.get(name, set()) == with_later_links(own, later[FORM_IDS[name]]), name
