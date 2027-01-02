"""Carter's Sinhalese–English dictionary (1924): the reader, the installed rows and their audit."""
import csv
import gzip
import json
import re
import sys
import unicodedata
from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path

import pytest

from compiled import turner_lists_it

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/carter_sinhala_1924"
TARGET = ROOT / "data/other/forms/20261231-carter-sinhala.csv"
sys.path.insert(0, str(PACKAGE))

import carter_text  # noqa: E402
import import_carter as C  # noqa: E402
from carter_parse import parse_article, parse_plant, split_heads  # noqa: E402
from carter_text import MAIN_END, read_page, rows as table  # noqa: E402
from sinhala import clean, native, romanise  # noqa: E402


def sl(word):
    return f"<sl>{word}</sl>"


# ---------------------------------------------------------------- script

@pytest.mark.parametrize("word, roman", [
    ("අංක", "aṃka"), ("අඟුල්", "an̆gul"), ("ළඳ", "ḷan̆da"), ("බිඹ", "bim̆ba"), ("කඬ", "kan̆ḍa"),
    ("කෘෂ්ණ", "kr̥ṣṇa"), ("ක්‍රමය", "kramaya"), ("වෛද්‍යයා", "vaidyayā"), ("දුඃඛ", "duḥkha"),
    ("ඇස", "æsa"), ("ෆර්", "far"),
    ("අත්හරිනවා", "at·harinavā"),  # not th, which is ථ
])
def test_romanisation_is_made_from_the_sinhala_letters(word, roman):
    assert romanise(word) == unicodedata.normalize("NFC", roman)


@pytest.mark.parametrize("typed, printed", [
    ("ක්‍රැර", "ක්‍රුර"),  # the u of ru typed as æ
    # the letters after an r-mark: a joined or doubled consonant whose join DSAL did not type
    ("ස්වර්‍ගගිය", "ස්වර්‍ග්ගිය"), ("තාර්‍කකික", "තාර්‍ක්කික"), ("වර්‍දධිත", "වර්‍ද්ධිත"), ("ගර්‍වවිත", "ගර්‍ව්විත"),
    ("ඌර්‍ඬව", "ඌර්‍ද්ධ්ව"), ("පාර්‍ශවය", "පාර්‍ශ්වය"), ("අ·පාශර්‍ව·ගතිය", "අ·පාර්‍ශ්ව·ගතිය"),
    # ddh typed as n̆ḍ, ṭṭh as ṭh
    ("ප්‍රසිඬ", "ප්‍රසිද්ධ"), ("කොඨාසය", "කොට්ඨාසය"),
    # the sign for e or o, printed before the whole joined group, typed after its first letter
    ("විචේඡ්දනය", "විච්ඡේදනය"), ("පරිචේඡේදය", "පරිච්ඡේදය"), ("උකෙඛ්පනිය", "උක්ඛේපනිය"), ("සෙන්හය", "ස්නේහය"),
    ("උප·කේෂ්පය", "උප·ක්ෂේපය"), ("අශේල්ෂාව", "අශ්ලේෂාව"), ("මහා·ශෙව්තා", "මහා·ශ්වේතා"), ("ශෙල්ෂම", "ශ්ලේෂ්ම"),
    # kṣṇ and ghn
    ("තීක්ෂණ", "තීක්ෂ්ණ"), ("විඝනය", "විඝ්නය"), ("කෘත·ඝන", "කෘත·ඝ්න"),
    # the vowel r̥ typed as sr̥, and once the other way round
    ("ග්‍රීෂ්ම·සෘතුව", "ග්‍රීෂ්ම·ඍතුව"), ("මහා·සෘෂි", "මහා·ඍෂි"), ("නෛර්‍සෘතිය", "නෛර්ඍතිය"), ("නෛඪෘතිය", "නෛර්ඍතිය"),
    ("සං·ඍෂ්ටත්වය", "සං·සෘෂ්ටත්වය"), ("ස්වඍ", "ස්වසෘ"), ("සතර·ඍධිය", "සතර·ඍද්ධිය"), ("සෘඬිය", "ඍද්ධිය"),
    ("සෘජු", "ඍජු"), ("සෘග්වේදය", "ඍග්වේදය"),
])
def test_dsal_keying_habits_are_undone(typed, printed):
    assert clean(typed) == printed
    assert clean(printed) == printed


@pytest.mark.parametrize("word", (
    "ධූර්‍තතාව මූර්‍තත්වය ස්වර්‍ගගත තර්‍කකරනවා ආචාර්‍යයා පූර්‍වවත් පූර්‍වවිදේහය දුර්‍ලලිත ගරුඬ ලුහුඬු කාර්‍ය්‍යක්ෂමතාව තිතික්ෂණය "
    "ප්‍රතීක්ෂණය ලක්ෂණ පාඨ ඝනකම ශ්‍රී·ඝන අයෝඝනය සෘෂ්ටිය මසෘණ සෘණිය අ·සං·සෘතිය සෘජ් සෘජය සමෘද්ධි").split())
def test_words_that_only_look_mistyped_stay(word):
    assert clean(word) == word


def test_ligature_and_written_out_word():
    assert romanise(clean("සඦ")) == "sañja"  # the ligature ñj typed as n̆j
    assert native("කඳ·සුරිඳු") == "කඳසුරිඳු"
    assert romanise("ැ") == "ැ"  # Carter speaks of the sign itself


# ---------------------------------------------------------------- articles

def test_labels_meaning_and_synonyms_are_kept_apart():
    art = parse_article("අකරුණාව", f", <i>n</i>. unkindness, cruelty, {sl('නපුරු කම')}.")
    assert art.tags == ["noun"] and art.gloss == "unkindness, cruelty"
    assert art.equivalents == ["නපුරු කම"]


def test_words_that_belong_to_the_english_sentence_stay():
    art = parse_article("අක්", f", <i>n</i>. the letter {sl('ක')}; wheel, {sl('රෝදය')}.")
    assert art.gloss == "the letter <i>ka</i>; wheel"


def test_source_word_and_wrong_spelling_become_links():
    elu = parse_article("අග", f", <i>n</i>. E. of {sl('අග්‍ර')}: end, point.")
    assert [(x.kind, x.targets) for x in elu.links] == [("elu", ["අග්‍ර"])]
    assert elu.etymology == ["Elu form of <i>agra</i>"] and elu.gloss == "end, point"
    wrong = parse_article("අකූරු", f", <i>n. pl</i>. Er. for {sl('අකුරු')}.")
    assert [(x.kind, x.targets) for x in wrong.links] == [("erroneous", ["අකුරු"])] and not wrong.gloss


def test_paradigm_goes_to_the_notes():
    art = parse_article("අඬනවා", f", <i>v. i</i>. to cry, weep; <i>pret</i>. {sl('ඇඬුවා')}; <i>v. n</i>. {sl('ඇඬීම')}.")
    assert art.tags == ["verb", "intr"] and art.gloss == "to cry, weep"
    assert [x[0] for x in art.paradigm] == ["pret.", "v.n."]


@pytest.mark.parametrize("body, tags, paradigm", [
    (f", <i>v. t. pret</i>. {sl('ගත්තා')}, to take.", ["verb", "tr"], {"pret.": "ගත්තා"}),
    (f", <i>v</i>. see {sl('ගන්නවා')}; <i>pret</i>. {sl('ගත්තා')}; <i>v. n</i>. {sl('ගැනීම')}.", ["verb"], {"pret.": "ගත්තා", "v.n.": "ගැනීම"}),
    (f", <i>pl</i>. {sl('ගම්')}, <i>n</i>. village.", ["noun"], {"pl.": "ගම්"}),
    (f", <i>v. n</i>. of {sl('ගන්නවා')}, <i>v. i</i>. taking.", ["noun"], {}),
])
def test_label_of_another_form_is_not_given_to_the_headword(body, tags, paradigm):
    art = parse_article("අ", body)
    assert art.tags == tags and {label: form.strip("⟦⟧") for label, form in art.paradigm} == paradigm


def test_what_stood_between_the_senses_is_replaced_by_a_semicolon():
    """DSAL often lacks the ";" after a Sinhala synonym."""
    assert parse_article("දිව", f", <i>n</i>. island, {sl('දිවයින')} continent.").gloss == "island; continent"
    assert parse_article("දිව", f", <i>n</i>. island, {sl('දිවයින')} (small), continent.").gloss == "island, (small), continent"
    assert parse_article("නම", f", <i>n</i>. nine, <i>ord</i>. for {sl('නව')}.").gloss == "nine, ordinarily for <i>nava</i>"


def test_dots_for_a_word_left_out_go_with_the_synonym():
    body = f", <i>n. pl</i>. the excellences: of the teeth, fine, {sl('දන්ත')}...; of age, youth."
    assert parse_article("ගුණ", body).gloss == "the excellences: of the teeth, fine; of age, youth"
    art = parse_article("දොවනවා", f", <i>v</i>. ({sl('කිරි...')}) to milk.")
    assert (art.gloss, art.notes, art.etymology) == ("to milk", ["with <i>kiri</i>"], [])


@pytest.mark.parametrize("head, forms", [
    ("වාරි(ය)", ["වාරි", "වාරිය"]), ("ගැහැණි(නී)", ["ගැහැණි", "ගැහැනී"]), ("සිදු(ඳු)", ["සිදු", "සිඳු"]),
    ("බිම·බඩ, ·බිල", ["බිම·බඩ", "බිම·බිල"]), ("කතම...ද", ["කතම ... ද"]),
])
def test_headings_are_written_out(head, forms):
    assert split_heads(head) == forms


def test_plant_entries():
    art = parse_plant("කඳල (කඳ අල)", ", a kind of yam, Colocasia Antiquorum (<i>Araceœ</i>).")
    assert [h.text for h in art.heads] == ["කඳල"] and art.etymology == ["<i>kan̆da</i> + <i>ala</i>"]
    assert art.families == ["Araceœ"] and art.gloss == "a kind of yam, Colocasia Antiquorum"


@pytest.mark.parametrize("body, gloss", [
    (f", <i>n</i>. name of a city N. E. of Bengal, {sl('නගරය')}.", "name of a city N. E. of Bengal"),
    (f", <i>n</i>. a Tamil man, {sl('දෙමළා')}.", "Tamil man"),
    (", <i>a</i>. bold, pert, saucy.", "bold, pert, saucy"),
    (", <i>a</i>. pert, to elephants.", "pertaining to elephants"),
    (", <i>n</i>. ap. of Vishnu.", "appellation of Vishnu"),
    (", <i>a</i>. the same, that same.", "the same, that same"),
    (", <i>n</i>. (Sanscrit) a sp. of Sanseviera.", "(Sanscrit) a species of Sanseviera"),
])
def test_abbreviations_are_written_out_and_words_like_them_are_not(body, gloss):
    assert re.sub("^a ", "", parse_article("අ", body).gloss) == gloss


def test_family_names_are_kept_out_of_the_meaning():
    art = parse_plant("කටක", ", a tree, Strychnos potatorum (<i>Logan</i>.). The nuts clear water.")
    assert art.families == ["Logan"] and art.gloss == "a tree, Strychnos potatorum. The nuts clear water"
    assert parse_plant("කටක", ", Abrus precatorius (Legum).").gloss == "Abrus precatorius"


def test_abbreviations_in_the_list_of_plants():
    art = parse_plant("අතිවිෂා", ", Cryptocoryne sp.; a creeper, Abrus precatorius (<i>Legum.)</i>.")
    assert (art.gloss, art.families) == ("Cryptocoryne species; a creeper, Abrus precatorius", ["Legum"])
    assert parse_plant("බිම්තල්", ", two sp. and a variety of Curculigo.").gloss == "two species and a variety of Curculigo"
    art = parse_plant("සිඞ", f", P. of {sl('සිද්ධ')}, a plant.")
    assert [link.kind for link in art.links] == ["pali"]  # not a base it is derived from


def test_page_reader_keeps_every_heading():
    html = ('<div class="rounded shadow px-4 py-3"> <hw0>අ</hw0><hw1>a</hw1>, <i>n</i>. one</div>'
            '<div><hw0>ආ</hw0> <hw1>ā</hw1>, <i>n</i>. two</div><div class="container mb-3 roboto_slab_regular">')
    assert [(x.key, x.head, x.body) for x in read_page(5, html)] == [
        ("carter1924:p5:e1", "අ", ", <i>n</i>. one"), ("carter1924:p5:e2", "ආ", ", <i>n</i>. two")]


# ---------------------------------------------------------------- what is installed

@pytest.fixture(scope="module")
def installed():
    with TARGET.open(encoding="utf-8", newline="") as handle:
        return [dict(zip(C.FIELDS, row, strict=True)) for row in csv.reader(handle)]


@pytest.fixture(scope="module")
def audit():
    with gzip.open(C.AUDIT, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def test_every_article_is_accounted_for(installed, audit):
    report = json.loads((PACKAGE / "report.json").read_text(encoding="utf-8"))
    status = Counter(x["status"] for x in audit)
    assert status == report["articles by status"] and len(installed) == report["rows"]
    assert set(status) == {"ok", "no meaning", "duplicate", "joined"}
    assert sum(x.get("rows", 0) for x in audit) == len(installed)
    assert all(bool(x.get("rows")) == (x["status"] == "ok") for x in audit)
    own = [x for x in audit if "head" in x]
    assert len(own) == report["articles in DSAL's text"] + report["articles typed from the image of page 259"] == 56908
    assert Counter(x["page"] for x in own)[259] == 71
    assert {x["page"] for x in audit} == set(range(1, 807))


def test_rows_are_complete_and_their_links_resolve(installed):
    keys = {r["Entry_Key"] for r in installed}
    assert len(keys) == len(installed)
    assert all(r["Language_ID"] == "Si" and r["Form"] and r["Gloss"] and r["Native"] for r in installed)
    assert all(re.fullmatch(r"carter1924\[p\. \d+, entry \d+[a-f]?\]", r["Source"]) for r in installed)
    assert not [r for r in installed if any("\ufffd" in value or "\n" in value or value != value.strip() for value in r.values())]
    for r in installed:  # everything is in Latin letters; only signs that Carter himself discusses stay in Sinhala
        text = r["Form"] + re.sub(r"</?i>", "", r["Gloss"] + r["Notes"] + r["Etymology"]).replace("\u0dca\u200dය", "")
        assert not re.search(r"[\u0d85-\u0dc6⟦⟧‹›<>]", text), r["Entry_Key"]
    for r in installed:
        assert not r["Variant_Of_Key"] or r["Variant_Of_Key"] in keys
        assert not r["Derivation_Parent_Keys"] or r["Derivation_Parent_Keys"] in keys  # one, or the build makes a compound
        # one origin per row: the build would file a second one as a rival etymology
        assert sum(bool(r[x]) for x in ("Parameter_ID", "Borrowed_From_Key", "Variant_Of_Key", "Derivation_Parent_Keys")) <= 1
    with C.CDIAL.open(encoding="utf-8", newline="") as handle:
        cdial = {row[1] for row in csv.reader(handle)}
    with C.MERGES.open(encoding="utf-8", newline="") as handle:
        merges = {x["Addendum_ID"]: x["Main_ID"] for x in csv.DictReader(handle)}
    cdial = (cdial - set(merges)) | set(merges.values())  # a word of the Addenda stands under its main entry
    assert all(r["Parameter_ID"] in cdial for r in installed if r["Parameter_ID"])
    assert all(r["Borrowed_From_Key"].removeprefix("id:") in cdial for r in installed if r["Borrowed_From_Key"])


def test_loans_are_never_inherited(installed):
    loans = [r for r in installed if "loanword" in r["Tags"].split()]
    assert loans and not [r for r in loans if r["Parameter_ID"]]
    assert all("loanword" in r["Tags"].split() for r in installed if r["Borrowed_From_Key"])
    assert not [r for r in installed if r["Borrowed_From_Key"] and {"loan:Tamil", "loan:Dravidian"} & set(r["Tags"].split())]


def test_every_line_of_the_hand_made_tables_is_used(installed, audit):
    row = {r["Entry_Key"]: r for r in installed}
    record = {x.get("key", f"carter1924:p{x['page']}:e{x['entry']}"): x for x in audit}
    key = "carter1924:p{page}:e{entry}".format_map
    loans = {key(x): x for x in table("turner-loans.tsv")}
    for k, x in loans.items():
        tags = row[k]["Tags"].split()
        assert "loanword" in tags and record[k]["parameter"] == x["cdial"], k
        if re.search(r"prob|\?", x["turner"]) and x["lender"]:
            assert "uncertain" in tags or not record[k].get("turner"), k
    for x in table("cdial-links.tsv"):
        k = key(x)
        assert record[k]["rule"] == "printed in CDIAL, read by hand" and record[k]["parameter"] == x["cdial"], k
        assert row[k]["Parameter_ID"] == ("" if "loanword" in row[k]["Tags"].split() else x["cdial"]), k
    for x in table("references.tsv"):
        assert not x["means"] or "carter1924:p{}:e{}".format(*x["means"].split(":")) in row, x


def test_references_take_the_meaning_they_name(installed):
    """"See X", "the same", "as above" and "of the above" are replaced by what they stand for."""
    gloss = {r["Entry_Key"].removeprefix("carter1924:"): r["Gloss"] for r in installed}
    assert gloss["p110:e1"].startswith("to be born")  # "for upan", which is no heading
    assert gloss["p580:e18"].startswith("to lie down") and gloss["p582:e49"].startswith("rains, rain")
    assert gloss["p351:e2"] == gloss["p351:e1"]  # "The same"
    assert gloss["p371:e26"].startswith(gloss["p371:e26"].split("; also")[0]) and "also means, way" in gloss["p371:e26"]
    assert gloss["p797:e24"].endswith("Vitex Negundo")  # the plant nilnika, not the horse of the same name
    assert gloss["p806:e58"] == "lit. yellow-indicator: iron-wood tree, Mesua ferrea"
    assert "p356:e21" not in gloss  # "see X", where X is no article


def test_the_link_stands_on_the_word_that_turner_quotes(installed, audit):
    """Of several words in one heading, the one with the link is the first row, the others are its variants."""
    form = {r["Entry_Key"]: r["Form"] for r in installed}
    assert (form["carter1924:p540:e8"], form["carter1924:p540:e8:variant:2"]) == ("ruk·mula", "ruk·paya")  # printed the other way round
    other = set()
    for x in audit:
        if x.get("rule", "").startswith("printed in CDIAL"):
            quoted = {C.spelling(c["form"]) for c in x["candidates"] if c["parameter"] == x["parameter"] and "form" in c}
            if C.spelling(form[f"carter1924:p{x['page']}:e{x['entry']}"]) not in quoted:
                other.add(f"{x['page']}:{x['entry']}")
    assert other == {"38:43", "339:14"}  # anū 'ninety' and the prefix nu, which Turner quotes as anūva and no


def test_a_loan_in_turners_table_has_to_be_listed(tmp_path, monkeypatch):
    """The table has an arrow for a loan ("Pa. → Si."); turner-loans.tsv then has to have the entry with Turner's words."""
    monkeypatch.setattr(C, "CDIAL", tmp_path / "cdial.csv")
    C.CDIAL.write_text("Indo-Aryan,1343,ārdrá,wet; the sixth asterism,,,,CDIAL,1:\nSi,1343,adē,the sixth asterism,,,,CDIAL,2:Pa →\n",
                       encoding="utf-8")
    article = carter_text.Raw(25, "15", "අදේ", ", <i>n</i>. the sixth lunar mansion.")
    turner = C.Turner(C.CDIAL)
    row = C.build(C.Book([article]), turner, {article.key: article})[0][0]
    assert (row["Parameter_ID"], row["Borrowed_From_Key"], row["Tags"]) == ("", "id:1343", "noun loanword loan:Pali")
    turner.loans.clear()
    with pytest.raises(ValueError, match="a loan in CDIAL's table, but not in turner-loans.tsv"):
        C.build(C.Book([article]), turner, {article.key: article})


def test_a_changed_article_has_to_be_compared_with_turners_table_again(audit):
    assert not C.not_compared(audit)
    changed = audit[5] | {"corrected": ["අ", ", <i>n</i>. one"]}
    assert C.not_compared([*audit[:5], changed, *audit[6:]]) == [f"{changed['page']}:{changed['entry']}"]


def test_the_snapshot_reproduces_the_installed_files(installed, audit, monkeypatch):
    for table_of_turner in ("CDIAL", "MERGES"):  # a change of the CDIAL tables must not change Carter's rows
        monkeypatch.setattr(C, table_of_turner, Path("not read"))
    raw = C.read_audit()
    book = C.Book(C.above(C.repair(C.mend(C.correct(raw)))))
    rows, again = C.build(book, C.Turner(), {x.key: x for x in raw})
    assert rows == installed
    assert again == audit


def test_repairs_name_the_text_they_replace(monkeypatch):
    repairs = table("repairs.tsv")
    kinds = Counter(x["kind"] for x in repairs)
    assert set(kinds) == {"head", "body", "split", "insert", "join", "label", "class"}
    assert kinds["label"] > 150 and kinds["class"] > 40  # DSAL's slips, and those of the book itself
    assert all(x["old"] != x["new"] for x in repairs if x["kind"] != "join")
    article = next(x for x in C.read_audit() if x.key == "carter1924:p174:e8")
    monkeypatch.setattr(carter_text, "REPEATED_PAGE", 0)
    fits = {"page": "174", "entry": "8", "kind": "label", "new": "x"}
    monkeypatch.setattr(carter_text, "rows", lambda name: [fits | {"old": carter_text.LABEL.match(article.body)[2]}])
    assert carter_text.repair([article])[0].body.startswith(", <i>x</i>. ")
    monkeypatch.setattr(carter_text, "rows", lambda name: [fits | {"old": "y"}])
    with pytest.raises(ValueError, match="the label is not 'y'"):  # a repair that no longer fits stops the importer
        carter_text.repair([article])


def test_corrections_differ_from_dsal_and_name_their_evidence():
    spellings = table("spellings.tsv")
    assert {x["place"] for x in spellings} == {"head", "body", "english"}
    assert all(x["dsal"] != x["printed"] for x in spellings)
    assert all(re.fullmatch(r"eye|second reading|sense|misprint|0\.[89]\d|1\.00", x["evidence"]) for x in spellings)
    assert len({(x["page"], x["entry"], x["place"], x["dsal"]) for x in spellings}) == len(spellings)


def test_words_checked_on_the_page_images(installed):
    """Headwords that DSAL typed wrongly, lost or ran together, as printed."""
    form = {r["Entry_Key"].removeprefix("carter1924:"): r["Native"] for r in installed}
    printed = {"p58:e41": "අයදීම", "p58:e58": "අයශ", "p58:e58:variant:2": "අයස", "p58:e60": "අයශ්චූර්‍ණ", "p113:e23": "ඉහිල", "p113:e45": "ඊප්සාව",
               "p113:e75": "ඊශ්වරී", "p221:e45": "ගෝසුව", "p221:e45b": "ගෝස්තනය", "p312:e10": "ධ්වජය", "p604:e53": "විසල",
               "p534:e60b": "රාජාංගනය", "p772:e19b": "මධුද්‍රුම",
               # several words in one heading: a comma typed inside a compound, a second word written short
               "p305:e8": "ද්වන්ද්වඛඩ්ගධර", "p41:e50": "අන්නාසිකොටුව", "p41:e50:variant:2": "අන්නාසිමඩුව",
               "p41:e50:variant:3": "අන්නාසිවත්ත", "p305:e57:variant:2": "ද්විත්වවෙනවා",
               "p455:e69:variant:2": "බොත්තම්අල්ලනවා", "p699:e7:variant:2": "සෙන්හිනා"}
    assert {k: form.get(k) for k in printed} == printed
    assert MAIN_END == (733, 67)


# ---------------------------------------------------------------- origins added after the import

ORIGINS = ROOT / "data/other/forms/etymologies/20261231-carter-sinhala.csv"
WORKED_OUT = ";claude-opus-5-6"  # after the source of a link that the book does not state itself


@pytest.fixture(scope="module")
def registered():
    """Permanent ID -> entry key of this book's rows, and (language, form) of all others that the added origins name."""
    with ORIGINS.open(encoding="utf-8", newline="") as handle:
        named = {x["Etymon_ID"] for x in csv.DictReader(handle) if x["Etymon_ID"].startswith("f_")}
    keys, others = {}, {}
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        for x in csv.DictReader(handle):
            if x["Source_Key"].startswith("carter1924:"):
                keys[x["Form_ID"]] = x["Source_Key"]
            elif x["Form_ID"] in named:
                others[x["Form_ID"]] = x
    return keys, others


@pytest.fixture(scope="module")
def ranked(registered):
    """Rank -> entry key -> its lines in the file of added origins; ``to`` is the entry key of a word of this book, else the ID.

    Words that Turner lists himself are not among them: see ``test_words_that_turner_lists_himself``."""
    keys, lines = registered[0], {"1": {}, "2": {}}
    with ORIGINS.open(encoding="utf-8", newline="") as handle:
        for x in csv.DictReader(handle):
            if not turner_lists_it(x):
                lines[x["Rank"]].setdefault(keys[x["Form_ID"]], []).append(x | {"to": keys.get(x["Etymon_ID"], x["Etymon_ID"])})
    return lines


@pytest.fixture(scope="module")
def origins(ranked):
    return ranked["1"]


def test_added_origins_say_what_they_rest_on(installed, origins):
    row = {r["Entry_Key"]: r for r in installed}
    stated = 0
    for key, lines in origins.items():
        assert not row[key]["Variant_Of_Key"], key  # a second spelling has the origin of its main word
        assert len({(x["Kind"], x["Notes"], x["Status"]) for x in lines}) == 1 and lines[0]["Notes"], key
        if lines[0]["Kind"] == "component":
            assert [x["Pos"] for x in lines] == [str(n) for n in range(1, len(lines) + 1)] and len(lines) > 1, key
        else:
            assert len(lines) == 1 and not lines[0]["Pos"], key
        for x in lines:
            if x["Source"].endswith(WORKED_OUT):
                cited = x["Source"].removesuffix(WORKED_OUT)
                assert cited == row[x["to"]]["Source"] if x["to"] in row else cited.startswith(("CDIAL[", "dedr[entry ")) or x["to"].startswith("f_"), x
            else:  # what Carter says himself ("v. n. of X"): his article and nobody else
                assert x["Source"] == row[key]["Source"] and x["Kind"] == "derived" and row[key]["Derivation_Parent_Keys"], x
                stated += 1
    assert stated == 723
    assert Counter(lines[0]["Kind"] for lines in origins.values()) == {
        "component": 20176, "derived": 16107, "borrowed": 8134, "reflex": 1211}


def test_second_origins_are_loans_from_tamil(installed, origins, ranked):
    """Turner has an old word for these nine, and a Tamil one is as close: māligāva 'palace', or Tamil māḷikai."""
    row, second = {r["Entry_Key"]: r for r in installed}, ranked["2"]
    assert len(second) == 9 and second["carter1924:p493:e37"][0]["Notes"] == "māligāva < Tamil māḷikai 'palace; temple', if it is a loan"
    for key, lines in second.items():
        assert key in origins or row[key]["Parameter_ID"] or row[key]["Borrowed_From_Key"], key  # no second without a first
        assert [(x["Kind"], x["Status"]) for x in lines] == [("borrowed", "accepted")], key  # the build refuses an uncertain second
        assert lines[0]["Source"].startswith(("madras-tamil-lexicon[", "dedr[")), key


def test_words_that_turner_lists_himself(installed, registered, origins):
    """He has the very word in another entry than the import gives it, or in a second one for another sense."""
    row = {r["Entry_Key"]: r for r in installed}
    with ORIGINS.open(encoding="utf-8", newline="") as handle:
        listed = [x | {"key": registered[0][x["Form_ID"]]} for x in csv.DictReader(handle) if turner_lists_it(x)]
    assert len(listed) == 82 and {(x["Kind"], x["Status"]) for x in listed} == {("reflex", "accepted"), ("borrowed", "accepted")}
    first = {x["key"] for x in listed if x["Rank"] == "1"} | origins.keys()
    for x in listed:
        assert x["Etymon_ID"].split("-")[0] in re.findall(r"CDIAL\[(\w+)\]", x["Source"]), x
        assert x["key"] in first or any(row[x["key"]][name] for name in ("Parameter_ID", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys")), x


def test_added_origins_lead_to_an_old_word(installed, origins, ranked, registered):
    """A link to a word without an origin stops the build, and so does a circle; the importer's own links count too."""
    row = {r["Entry_Key"]: r for r in installed}
    own = {k: [r["Variant_Of_Key"] or r["Derivation_Parent_Keys"]] for k, r in row.items() if r["Variant_Of_Key"] or r["Derivation_Parent_Keys"]}
    TopologicalSorter({k: {*own.get(k, []), *(x["to"] for x in origins.get(k, []))} for k in row}).prepare()
    settled = {k for k, r in row.items() if r["Parameter_ID"] or r["Borrowed_From_Key"]} - origins.keys()
    while new := {k for k in row.keys() - settled if (k in origins or row[k]["Variant_Of_Key"])
                  and all(to in settled or to not in row for to in ([x["to"] for x in origins[k]] if k in origins else own[k]))}:
        settled |= new
    assert origins.keys() <= settled
    # A word of CDIAL gets another address when it is filed under another language, and a link to the old one stops the build.
    with C.CDIAL.open(encoding="utf-8", newline="") as handle:
        cdial = {(x[0], x[2]) for x in csv.reader(handle)}
    others = registered[1]
    assert {x["Etymon_ID"] for part in ranked.values() for lines in part.values() for x in lines if x["to"].startswith("f_")} == others.keys()
    assert not [x for x in others.values() if x["Source"] == "CDIAL" and (x["Language_ID"], x["Original"]) not in cdial]


def test_added_origins_of_loans_and_inherited_words(installed, origins):
    row = {r["Entry_Key"]: r for r in installed}
    single = {k: lines[0] for k, lines in origins.items() if lines[0]["Kind"] in ("reflex", "borrowed")}
    assert not [k for k, x in single.items() if x["Kind"] == "reflex" and "loanword" in row[k]["Tags"].split()]

    # Inherited words have lost the aspirates, ś and ṣ, r̥, and every k, c, t, ṭ and p that stood alone between vowels in the old
    # word. 13 keep one or another of the same kind, nearly all by Turner's own account (piḷikula 'foul' under pratikūla).
    def alone(word):
        plain = unicodedata.normalize("NFC", re.sub("[\u0300\u0301]", "", unicodedata.normalize("NFD", word)))
        return set(re.findall("(?<=[aāiīuūeēoōæǣ])[kctṭp](?=[aāiīuūeēoōæǣ])", plain))
    words = {k: (row[k]["Form"].replace("·", ""), x["Notes"].split(" < ")[-1].split(";")[0]) for k, x in single.items() if x["Kind"] == "reflex"}
    kept = {k: new for k, (new, old) in words.items() if re.search("[kgcjṭḍtdpb]h|[śṣ]|r̥", new) or alone(new) & alone(old)}
    assert len(kept) <= 13, kept
    # Each says which sound shows it, or that none does.
    assert all("; " in x["Notes"] or x["Notes"].startswith("a ") for x in single.values())


def test_known_added_origins(installed, origins):
    form = {r["Entry_Key"]: r["Form"].replace("·", "-") for r in installed}
    found = {k.removeprefix("carter1924:"): (x[0]["Kind"], *(form.get(y["to"], y["to"]) for y in x), x[0]["Notes"]) for k, x in origins.items()}
    assert found["p448:e26"] == ("reflex", "509", "bæri < *abʰāriya; Turner's bāri 'impossible'")
    assert found["p671:e16"] == ("borrowed", "13325", "sāgaraya < sāgara; a loan: keeps g between vowels")
    assert found["p392:e20"] == ("borrowed", "8167", "a loan from Pali piḷakā: keeps k between vowels")
    assert found["p448:e34"] == ("derived", "balanavā", "bælīma, verbal noun of balanavā")  # as the book says
    assert found["p267:e19"] == ("component", "tēruma", "æti", "tērumæti < tēruma + æti")
    assert found["p527:e33"] == ("component", "raja", "gedara", "raja-gedara < raja + gedara")
    # Loans from Tamil lead to the Tamil word, and to the Sanskrit one if the Tamil word is itself a loan.
    assert found["p175:e70"] == ("borrowed", "f_7b4onc7l7qddg", "kuḍaya < kuṭai 'umbrella'; a loan from Tamil")
    assert found["p187:e21"] == ("borrowed", "3550", "koṭārama < kōṣṭʰāgāra; came through Tamil koṭṭāram 'granary'")
    # One of two words that are spelled alike: 'result of merit' is made with kæma 'deed', not with kam 'desire' or kæma 'order'.
    assert [x["to"] for x in origins["carter1924:p152:e52"]] == ["carter1924:p169:e45", "carter1924:p365:e48"]
    # 75 links of the importer are corrected. 61 words are loans and stay with their entry; 14 belong to another one:
    # kata 'woman, lustre' stood under 3033 kānti, where Turner writes "rather < kānta-¹".
    importer = {r["Entry_Key"]: r["Parameter_ID"] or r["Borrowed_From_Key"].removeprefix("id:") for r in installed}
    assert found["p147:e56"] == ("reflex", "3029", "kata < kānta; inherited: has lost the nasal before t")
    assert Counter(x[0]["Etymon_ID"] == importer[k] for k, x in origins.items() if importer[k]) == {True: 61, False: 14}
