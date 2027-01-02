"""Parmanand Mewaram, A Sindhi–English Dictionary (Hyderabad, Sind 1910): source package tests.

DSAL's pages are not in the repository. The audit repeats the text of every article as DSAL typed it, so the whole import
is run again from there; the reader and the rules are also tried on short pieces typed the way DSAL types them.
"""

import csv
import gzip
import io
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import _package_modules
from assign_form_ids import fingerprint, mint_id
from compiled import curated_links
from gloss_policy import public_gloss
from make_cldf import parse_file
from tags import GENDER_TAGS, GRAMMATICAL_TAGS

ROOT = Path(__file__).parents[1]
PKG = ROOT / "data/other/forms/raw_data/mewaram_sindhi_1910"
STEM, KEY = "20261231-mewaram-sindhi", "mewaram1910"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
_PACKAGE, (articles, extract, import_source, link, meaning, model, outputs, parse, readings, rows, sindhi) = _package_modules.load(
    PKG, "articles", "extract", "import_source", "link", "meaning", "model", "outputs", "parse", "readings", "rows", "sindhi")


@pytest.fixture(autouse=True, scope="module")
def _package_modules_active():
    with _PACKAGE.active():
        yield


def read(path, header=True):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle)) if header else list(csv.reader(handle))


RAW = read(FORMS, header=False)
ROWS = [dict(zip(rows.FORM_FIELDS, line)) for line in RAW]
BY_KEY = {line["Entry_Key"]: line for line in ROWS}
TEXTS = read(ROOT / f"data/other/entry_texts/{STEM}.csv")
SIDECAR = read(ROOT / f"data/other/forms/etymologies/{STEM}.csv")
with gzip.open(PKG / "audit.jsonl.gz", "rt", encoding="utf-8") as _handle:
    AUDIT = {record["entry"]: record for record in map(json.loads, _handle)}
MANIFEST = json.loads((PKG / "manifest.json").read_text(encoding="utf-8"))
COUNTS = MANIFEST["counts"]
# the f_… ID of a new row follows from its Entry_Key and its place in the file
FORM_IDS = {key: mint_id(fingerprint({}, key), f"{STEM}-{number}", set()) for number, key in enumerate(BY_KEY)}
OWN = SIDECAR[:COUNTS["sidecar_links"]]                                        # links added later stand behind those of the importer


def row(place):
    """``p1:e1:variant:1`` → the row"""
    return BY_KEY[f"{KEY}:{place}"]


def parents(line):
    return [part for part in line["Derivation_Parent_Keys"].split("|") if part]


# ------------------------------------------------------------------ the installed files


@pytest.fixture(scope="module")
def again():
    """The import once more, from the text in the audit and the tables of the package."""
    typed = outputs.typed(PKG / "audit.jsonl.gz")
    found, printed, inside = import_source.build(typed)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(outputs, "permanent_ids", lambda _, wanted, *__: {key: FORM_IDS[key] for key in wanted})
        side = outputs.sidecar(found, STEM, ROOT)
    audit = list(outputs.records(found, typed, printed, inside, outputs.read(PKG / "corrections.csv")))
    return SimpleNamespace(rows=found, printed=printed, side=side, audit=audit)


def test_the_importer_gives_the_installed_files(again):
    assert [list(line.values()) for line in again.rows.forms] == RAW
    assert [{name: str(value) for name, value in text.items()} for text in again.rows.texts] == TEXTS
    assert [{name: str(value) for name, value in found.items()} for found in again.side] == OWN
    assert outputs.citations(again.rows) == read(PKG / "citations.csv")
    assert json.loads(json.dumps(again.audit)) == list(AUDIT.values())
    assert outputs.statistics(again.rows, again.audit, again.side) == COUNTS


def test_every_decision_has_an_effect(again):
    assert not again.rows.book.unheeded()                                      # decisions.csv
    assert not set(again.rows.linker.fixed) - again.rows.linker.used           # links.csv
    assert not set(again.rows.say.table) - again.rows.say.used                 # vowels.csv
    assert not again.rows.lost                                                 # a phrase under a word without a row


def test_the_manifest_describes_the_package():
    assert MANIFEST["source"]["archive_sha256"] == outputs.ARCHIVE_SHA256 and not MANIFEST["source"]["redistributed"]
    assert {name: len(read(PKG / name)) for name in MANIFEST["tables_made_by_hand"]} == MANIFEST["tables_made_by_hand"]
    assert {name: outputs.digest(PKG / name) for name in MANIFEST["links_made_with"]} == MANIFEST["links_made_with"]
    assert all((ROOT / path).is_file() for path in MANIFEST["outputs"].values())


def test_every_article_of_the_688_pages_is_accounted_for():
    places = [tuple(map(int, entry.split("."))) for entry in AUDIT]
    last = dict(places)
    # page 30 holds the middle of one long article, which DSAL shows on page 31
    assert list(last) == [page for page in range(1, 689) if page != 30] and sum(last.values()) == len(places) == 17139
    assert COUNTS["article_status"] == {"rows": 17059, "no row": 44, "phrases only": 24, "continues another article": 12}
    for entry, record in AUDIT.items():
        assert bool(record.get("rows")) == (record["status"] == "rows"), entry
        # an article without a row is one word with another, or the book gives no meaning
        assert record["status"] != "no row" or record.get("gone") or record.get("doubts"), entry
    assert sorted(f"{KEY}:{key}" for record in AUDIT.values() for key in record.get("rows", [])) == sorted(BY_KEY)


def test_counts():
    assert len(ROWS) == len(BY_KEY) == COUNTS["rows"] == 30796 and {len(line) for line in RAW} == {16}
    kinds = Counter(re.sub(r"\d+[b-g]?", "", key.split(":", 2)[2]) for key in BY_KEY)
    assert kinds == {"e": 17488, "e:derived:": 9572, "e:variant:": 1884, "e:derived::variant:": 1546, "e:inflection:": 252, "e:inflection::variant:": 54}
    assert sum(page >= 665 for page in (int(key.split(":")[1][1:]) for key in BY_KEY)) == 1005                      # the Addenda


def test_rows_cite_the_page_and_the_entry():
    for line in ROWS:
        page, number = re.match(rf"{KEY}:p(\d+):e(\d+)", line["Entry_Key"]).groups()
        assert line["Language_ID"] == "S" and f"{KEY}[p. {page}, entry {number}]" in line["Source"].split(";"), line["Entry_Key"]
        assert not line["Phonemic"] and not line["Cognateset"]


def test_the_bibliography_states_the_edition_the_permission_and_the_size():
    entry = re.search(rf"@book\{{{KEY},.*?\n\}}", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.S)[0]
    for words in ("{Mewaram, Parmanand}", "{1910}", "permission via the SARVA project", "CC BY-NC-ND", f"{len(ROWS):,} rows", "pyki_sindhi-english-dictionary", "{No}"):
        assert words in entry, words


# ------------------------------------------------------------------ the installed columns


def test_meanings_are_clean():
    for line in ROWS:
        gloss, key = line["Gloss"], line["Entry_Key"]
        assert gloss and not re.search(r"[‹›⟦⟧_¦¶{}|<>�\u0600-\u06ff]|\s{2}|^\s|\s$|\(\s|\s[,;:.)]|[;,:(]$|^[,;:.)]|[,;:]\s*[,;:]", gloss), (key, gloss)
        assert gloss.count("(") == gloss.count(")") and gloss.count('"') % 2 == 0, (key, gloss)
        assert not re.search(r"\b(?:Q\.? ?v|q\. ?v|v\. ?[ti]|p\. ?p|abs\. n|plu|dim|corr|cor|indic|Up\. S|L\. S)\.", gloss), (key, gloss)
        assert not re.search(r"(?<!,) (?:or|and|the|a|an|See)$", gloss), (key, gloss)


def test_notes_and_origins_are_clean():
    for line in ROWS:
        for text in (line["Notes"], line["Etymology"]):
            assert text.count("<i>") == text.count("</i>") and not re.search(r"[‹›⟦⟧_¦¶{}|�?]|<(?!/?i>)|\s{2}|\s[,;:)]", text), (line["Entry_Key"], text)
        # the build adds the tag to words whose link is uncertain
        assert ("uncertain" in line["Tags"].split()) == (rows.UNSURE in line["Notes"]), line["Entry_Key"]


def test_spellings():
    for line in ROWS:
        assert line["Native"] == sindhi.clean(line["Native"]) and re.fullmatch("[\u0600-\u06ff ]+", line["Native"]), line["Entry_Key"]
        # raw letters of the importer: implosives with a line below, and ʹ where a stop and an h do not belong together
        assert re.fullmatch(r"[abcdefghijklmnopqrstuvxyzāīūĩũãẽõñṅṇṛṭḍḇġṣẓẕśżḥʿʹü\u0303\u0304\u0320\u0324\u0331 -]+", line["Form"]), (line["Entry_Key"], line["Form"])
        assert line["Form"] == line["Form"].strip(" -") and "  " not in line["Form"], line["Entry_Key"]


def test_the_build_reads_every_form():
    errors = io.StringIO()
    parsed, _ = parse_file(str(FORMS), errors, file_num=STEM)
    assert len(parsed) == len(ROWS) and not errors.getvalue()
    for node in parsed:
        assert node.form and not re.search("[�?ḇʹḥ\u0320\u0331wx]h?(?<!x)", node.form), (node.entry_key, node.form)
        assert set(node.tags.split()) == set(BY_KEY[node.entry_key]["Tags"].split()), node.entry_key


def test_tags_are_registered():
    used = Counter(tag for line in ROWS for tag in line["Tags"].split())
    dialects = {line["Tag"]: line for line in read(ROOT / "cldf/dialects.csv")}
    for tag in used:
        assert tag in GENDER_TAGS | GRAMMATICAL_TAGS or tag in dialects or re.fullmatch(r"loan:(?:Hindi|Punjabi|Lahnda|Gujarati|Sanskrit|Bihari|English|Balochi)", tag), tag
    upper, lower = "dialect:S:mewaram1910-upper-sind:Upper%20Sind", "dialect:S:la:Lari"
    assert (used[upper], used[lower], used["loanword"]) == (42, 17, 171) and dialects[upper]["Language_ID"] == "S"
    for line in ROWS:
        tags = line["Tags"].split()
        assert len(tags) == len(set(tags)) and ("alternate" not in tags or line["Variant_Of_Key"]), line["Entry_Key"]
        assert not ("conjunct-verb" in tags or "multiword-expression" in tags) or " " in line["Native"], line["Entry_Key"]


def test_entry_texts_belong_to_rows():
    assert Counter(line["Kind"] for line in TEXTS) == COUNTS["entry_texts"] == {"usage": 1475, "cross-reference": 412, "comparison": 81}
    order = [(list(BY_KEY).index(line["Entry_Key"]), line["Position"]) for line in TEXTS[:200]]
    assert order == sorted(order)
    for line in TEXTS:
        content = line["Content"]
        assert line["Source"] == BY_KEY[line["Entry_Key"]]["Source"] and line["Format"] == "markdown"
        assert content.strip() == content and content.count("*") % 2 == 0 and not re.search("[‹›⟦⟧_¦¶�?]\\*|[‹›⟦⟧¦¶�]", content), line["Entry_Key"]


# ------------------------------------------------------------------ relations and links


def test_relations_lead_to_other_rows_without_a_loop():
    for name, line in BY_KEY.items():
        # the build would make a second, rival origin of a relation beside a CDIAL number
        assert sum(map(bool, (line["Parameter_ID"], line["Borrowed_From_Key"], line["Variant_Of_Key"], line["Derivation_Parent_Keys"]))) < 2, name
        seen, front = set(), {part for part in (line["Variant_Of_Key"], *parents(line)) if part}
        while front:
            assert name not in front and front <= BY_KEY.keys(), name
            seen |= front
            front = {part for other in front for part in (BY_KEY[other]["Variant_Of_Key"], *parents(BY_KEY[other])) if part} - seen


def test_links_lead_to_entries_of_cdial():
    """A numbered section such as 2071-2 is made by the build, which stops at one that it does not have."""
    merged = {line["Addendum_ID"] for line in read(ROOT / "cldf/merges.csv")}
    numbers = {line[0] for line in read(ROOT / "data/cdial/params.csv", header=False)} - merged
    for line in ROWS:
        parent, lender = line["Parameter_ID"], line["Borrowed_From_Key"]
        assert not parent or re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", parent) and parent.split("-")[0] in numbers, line["Entry_Key"]
        # the build drops "id:113-3x" and "id:f_…" here, and ">13474" would be read as marked by the book itself
        assert not lender or re.fullmatch(r"id:\d+[a-z]?(?:-\d+)?", lender) and lender[3:].split("-")[0] in numbers, line["Entry_Key"]
    for found in SIDECAR:
        # j83 is one of Jambu's own sets, to which words were added later
        assert found["Etymon_ID"].startswith("f_") or re.fullmatch(r"j\d+", found["Etymon_ID"]) or found["Etymon_ID"].split("-")[0] in numbers, found


def test_every_link_names_who_made_it():
    """Turner where he has the same Sindhi word with the same meaning, and this version of Claude where it was settled by reading
    or by rule. A link that the book makes itself names nobody."""
    decided = {(line["key"], line["form"]) for line in read(PKG / "links.csv") if line["etymon"]}
    beside = {found["Form_ID"]: found["Source"] for found in OWN}
    for key, line in BY_KEY.items():
        number = (line["Parameter_ID"] or line["Borrowed_From_Key"].removeprefix("id:")).split("-")[0]
        made_by = {f"CDIAL[{number}]", f"CDIAL[{number}];{link.CLAUDE}"} if number else {"", link.CLAUDE} if line["Derivation_Parent_Keys"] else {""}
        assert line["Link_Source"] in made_by, key
        if (key.split(":", 1)[1], line["Form"]) in decided and not line["Variant_Of_Key"]:          # another spelling follows its main word
            assert (line["Link_Source"] or beside[FORM_IDS[key]]).endswith(link.CLAUDE), key
    for found in OWN:
        cited, parent = re.fullmatch(rf"CDIAL\[(\d+[a-z]?)\](;{link.CLAUDE})?", found["Source"]), found["Etymon_ID"].split("-")[0]
        assert cited and (parent.startswith("f_") or parent == cited[1]), found
        assert cited[2] or not found["Notes"].startswith("Perhaps a loan, judged by its sounds"), found
    assert COUNTS["links_made_by"] == {"the book itself": 12790, "CDIAL": 3467, f"CDIAL;{link.CLAUDE}": 1341, link.CLAUDE: 587}


@pytest.mark.parametrize("place, made_by", [
    ("p172:e1", "CDIAL[5273]"),                                                # jatāiṇu 'to inform': Turner has the word
    ("p1:e6", "CDIAL[2071];claude-opus-5-6"),                                  # ubati: he writes ubato
    ("p395:e16", "CDIAL[3007];claude-opus-5-6"),                               # kā̃cu 'glass': its sounds show the loan
    ("p639:e20:derived:2", "claude-opus-5-6"),                                 # veṛhāiṇu 'to cause to fight': its verb is in another article
    ("p1:e2:derived:1", ""),                                                   # ābidāru: printed under ābu
    ("p137:e12", ""),                                                          # parapoṭo 'great-grandson': has its own article, and stands under para- too
])
def test_makers_of_links(place, made_by):
    assert row(place)["Link_Source"] == made_by


def test_sidecar_ids_are_those_of_a_build():
    key_of, ranks = {ident: key for key, ident in FORM_IDS.items()}, {}
    for found in SIDECAR:
        line = BY_KEY[key_of[found["Form_ID"]]]
        assert not (line["Parameter_ID"] or line["Borrowed_From_Key"] or line["Variant_Of_Key"]), line["Entry_Key"]
    for found in OWN:
        line = BY_KEY[key_of[found["Form_ID"]]]
        ranks.setdefault(found["Form_ID"], []).append(int(found["Rank"]))
        assert ("loanword" in line["Tags"].split()) == (found["Kind"] == "borrowed") or len(ranks[found["Form_ID"]]) > 1, line["Entry_Key"]
        assert found["Status"] == "accepted" or found["Kind"] == "borrowed" and re.match(
            r"CDIAL asks whether the word is a loan from \w|Perhaps a loan, judged by its sounds: \w", found["Notes"]), line["Entry_Key"]
    assert (len(OWN), len(ranks)) == (COUNTS["sidecar_links"], COUNTS["row_links"]["linked in the etymology sidecar"]) == (223, 162)
    assert all(rank == list(range(1, len(rank) + 1)) for rank in ranks.values())


def test_lenders_words_are_words_of_cdial():
    """The next build stops at an f_… target that it does not find in Turner's table."""
    wanted = {found["Etymon_ID"] for found in OWN if found["Etymon_ID"].startswith("f_")}       # links added later may lead to other dictionaries
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("data/form-identities.csv is not downloaded")
        handle.seek(0)
        named = {line["Form_ID"]: line["Original"] for line in csv.DictReader(handle) if line["Form_ID"] in wanted and line["Status"] == "active"}
    assert named.keys() == wanted and set(named.values()) <= {line[2] for line in read(ROOT / "data/cdial/cdial.csv", header=False)}


def test_the_importer_keeps_links_that_were_added_later(tmp_path, monkeypatch):
    monkeypatch.setattr(outputs, "permanent_ids", lambda _, wanted, *__: {key: FORM_IDS[key] for key in wanted})
    sidecar, ours = tmp_path / "sidecar.csv", SimpleNamespace(forms=ROWS)
    mine = {found["Form_ID"] for found in OWN}
    free, bound = (next(FORM_IDS[key] for key, line in BY_KEY.items() if bool(line["Variant_Of_Key"]) == variant and
                        not (line["Parameter_ID"] or line["Borrowed_From_Key"]) and FORM_IDS[key] not in mine) for variant in (False, True))
    added = dict.fromkeys(outputs.LINK_FIELDS, "") | {"Form_ID": free, "Etymon_ID": "13841", "Kind": "reflex", "Rank": "1", "Status": "accepted"}
    outputs.write_csv(sidecar, outputs.LINK_FIELDS, [*OWN[1:], added])                       # one link of the importer is new
    assert outputs.with_later_links(OWN, ours, sidecar, STEM, ROOT) == [*OWN, added]
    outputs.write_csv(sidecar, outputs.LINK_FIELDS, [*OWN, added | {"Form_ID": bound}])      # the word is a variant now
    with pytest.raises(SystemExit, match=f"1 IDs, such as {bound}, fit no word"):
        outputs.with_later_links(OWN, ours, sidecar, STEM, ROOT)


def test_loans_are_tagged_and_inherited_words_are_not():
    borrowed = {found["Form_ID"] for found in OWN if found["Kind"] == "borrowed" and found["Rank"] == "1"}
    for key, line in BY_KEY.items():
        tags, foreign = line["Tags"].split(), re.match("corruption of (English)|marked “Biluchi”", line["Etymology"])
        assert ("loanword" in tags) == bool(line["Borrowed_From_Key"] or FORM_IDS[key] in borrowed or foreign), key
        assert not foreign or f"loan:{foreign.group(1) or 'Balochi'}" in tags and not line["Parameter_ID"], key
    assert sum(line["Etymology"].startswith("corruption of English") for line in ROWS) == 28
    table = read(PKG / "loans.csv")
    assert Counter(line["status"] for line in table) == {"accepted": 147, "uncertain": 16, "tag only": 1}
    assert all(line["remark"] for line in table)


def test_references_to_shah_jo_risalo():
    cited = read(PKG / "citations.csv")
    assert {line["Entry_Key"] for line in cited} == {key for key, line in BY_KEY.items() if "used in Shāh jo Risālo" in line["Notes"]}
    assert len(cited) == COUNTS.get("citations", 47) and {(line["Siglum"], line["Locator"]) for line in cited} == {("Shah", "")}


# ------------------------------------------------------------------ one row for each kind of difficulty

# key | Form | Native | Gloss | Tags | = CDIAL, ~ loan from a word of CDIAL, < variant of, + derived from | Notes | Etymology
EXAMPLES = """
# another spelling, a derived word, a compound whose parts have articles of their own
p1:e1 | ābu | آب | respect, dignity | noun
p1:e1:variant:1 | ābu mānu | آب مان | respect, dignity | noun multiword-expression alternate | <p1:e1
p1:e1:derived:1 | ābāito | آبائتو | respectable, dignified | adj | +p1:e1
p9:e15:derived:4 | āxirīna māliśi | آخرين مالش | extreme unction | noun multiword-expression compound | +p9:e15 +p526:e19
p374:e1:derived:1 | hamaʿaṣuru | همعصر | a contemporary | noun compound | +p374:e1 +p654:e15
p577:e17 | mīrimunśī | ميرمنشيِ | chief secretary | noun
# one spelling of two words: the article is parted, so that the words made from each get its origin and no other
p420:e16 | kamari | ڪَمَرِ | a blanket | noun | =2771
p420:e16b | kamari | ڪَمَرِ | the waist | noun
p155:e7 | piu | پِئيِ | a father | noun | =8179
p155:e7b | piu | پِئيِ | a sweetheart | noun | =8974
p350:e9 | suā | سُئا | an animal that has lately brought forth young | adj | =13555
p350:e9b | suā | سُئا | dill—Anethum sowa | noun
p341:e5b | suvā | سُوا | dill—Anethum sowa | noun alternate | <p350:e9b
p582:e10 | nādī | ناديِ | a large kind of water vessel | noun | =7055
p582:e10b | nādī | ناديِ | a fakir's adopted son (so called from nādu, the sound of incantations repeated in his ear on his adoption) | adj | +p582:e8b
p213:e23:derived:2 | cīro | چِيرو | a subscription, collection; a sawyer | noun | +p213:e23
p213:e23b | cīro | چِيرو | a variegated turban | noun | =4843
p437:e3 | kesu | ڪيسُ | a hair; a dye for the hair | noun | =3480
p437:e3b | kesu | ڪيسُ | case | loanword loan:English |  |  | corruption of English ‘case’
p420:e16b:derived:1 | kamaribasto | ڪَمَرِبَسْتو | having the waist girded up | adj | +p420:e16b
p628:e7 | vasaṇu | وَسَڻُ | to rain, fall from heaven | verb intr | =11394
p628:e7b | vasaṇu | وَسَڻُ | to flourish, be well cultivated, be prosperous; to flap (as a flag); to put the grain forward for measuring at the baṭāī | verb intr tr
p628:e5 | vasandī | وَسَندي | a hamlet, a spot where there is cultivation or inhabitants; fertileness, fertility | noun | +p628:e7b
p180:e26 | jog̠a | جوڳَ | a yoke of oxen, &c. | noun | =10529
p180:e26c | jog̠a | جوڳَ | fit, suitable, becoming, proper; to, for, (used in letters and hundis in respectful indication of the addressee or payee) | adj prep | =10528
p33:e22 | ojho | اوجهو | there, yonder; there! | adv interj
p33:e22b | ojho | اوجهو | a teacher, a school master | noun loanword loan:Hindi
p439:e16b | khāḍ̠ī | کاڎيِ | a gulf, bay, inlet, creek, backwater, frith; a dozen of leeches | noun | =3860
p576:e3b | mai | مَئيِ | wine | noun
p643:e17 | hāṛu | هاڙُ | summer, the hot weather | noun | =1473
p643:e17b | hāṛu | هاڙُ | wonderfully skilled or knowing, producing astonishment | adj
p146:e1 | palaṅgu | پَلنَگُ | a bedstead, a cot, a sleeping couch | noun | =7964
p146:e1b | palaṅgu | پَلنَگُ | a leopard | noun
p143:e5 | pasāhu | پَساهُ | breath, respiration | noun | =8819
p143:e5b | pasāhu | پَساهُ | a method of cooking rice | noun | =8889
p519:e3 | lahando | لَهَندو | a slope | noun | +p519:e4b
p350:e12 | siāru | سِئارُ | a jackal | noun alternate | <p350:e17b
p585:e18b | nā̃hī̃ | نانهِين | is not |  |  | contraction of <i>na ãhī̃</i>
# the book prints "a." for some nouns and "n." for some adjectives; the diminutive of an adjective is one too
p67:e10 | ḇaghu | ٻَگهُہ | a crane | noun
p22:e5 | agho | اَگهو | weak, feeble, sick | adj | =961
p172:e10:derived:1 | jaṭiṛo | جَٽِڙو | fat, stout | adj diminutive | +p172:e10 | diminutive of <i>jaṭo</i>
# an alternate that CDIAL has under another entry, or that is another formation, has a row of its own
p5:e3:derived:3:variant:1 | oṭhāru | اوٺار | a camelman | noun | =2388 | = <i>uṭhero</i>
p205:e6b | cambo | چَنبو | the name of a flower tree ("Michelia Champaca") | noun | =4678
# "See X" is another spelling of X; what stands "under" X has the meaning that it is given there
p187:e16 | jharu jhaṅgu | جَهرُ جهنگُ | a jungle | noun multiword-expression alternate | <p190:e1
p187:e16b | jhara jhora | جَهرَ جهورَ | in abundance | adv multiword-expression
p391:e1b | kācu | ڪاچُ | glass | noun alternate | <p395:e16
p612:e12 | vāg̠ū | واڳوُ | a crocodile, alligator, or any water monster | noun alternate | <p612:e15
p97:e19 | tumī | تميِ | a small gourd for supporting swimmers | noun | =5868
# the word inside the article is the inherited one, or both are
p120:e15 | ṭhag̠aṇu | ٺَڳَڻُ | to cheat, deceive, impose upon | verb tr | =5489
p120:e15:derived:4 | ṭhag̠u | ٺَڳُ | a cheat, imposter, deceiver; deceitful | noun adj | =5489
p98:e16 | tunaṇu | تُنَڻُ | to darn | verb tr | =5863
p98:e16:derived:2 | tuniyo | تنيو | a darner | noun uncertain | +p98:e16 | short vowels not printed, supplied by comparison
# forms of the headword; words that the article only names
p132:e16:inflection:1 | puj̄ito | پُڄِتو | to be finished, completed; to suffice; to arrive, reach; to equal, match, cope with | pp dialect:S:la:Lari | <p132:e16 | past participle of <i>puj̄aṇu</i>
p222:e4:inflection:1 | china | ڇِنَ | to pluck (fruit, flowers, &c.); to snap or break by plucking (a rope); to break (friendship, a match etc.) to detach; to separate | impv | <p222:e4 | imperative of <i>chinaṇu</i>
p14:e2:inflection:1 | uṛdābegī | اُڙدابيگيِ | an armed woman; a careless awkward woman | f uncertain | +p14:e2 | feminine of <i>uṛdābegu</i>; short vowels not printed, supplied by comparison
p180:e24:derived:1 | jūkhāī | جوُکائيِ | want of money | noun | +p180:e24 | noun of <i>jūkho</i>
p314:e19 | saṭho | سَٺو | to suffer, endure, bear, tolerate | pp pret | <p349:e16 | past tense of <i>sahaṇu</i>; past participle of <i>sahaṇu</i>
p350:e31c | suo | سُئو | to hear, listen | pp | =12714 | past participle of <i>suṇaṇu</i>
p286:e2 | rusāiṇu | رُسائِڻُ | to cause to sulk or be cross | verb caus | +p286:e13 | causative of <i>rusaṇu</i>
# the headword is the longer word: it comes from the verb that stands beside it and has an origin
p76:e2 | bhij̄āiṇu | ڀِڄائِڻ | to wet; soak, steep, mash, (tea); soften (another's heart) | verb tr | +p76:e2:derived:1
p76:e2:derived:1 | bhij̄aṇu | ڀِڄَڻُ | to get wet | verb intr | =9502
p293:e9 | roka | روڪَ | prevention, checking, a check, detention, impediment, obstacle | noun | +p293:e9:derived:1
# what the book says of a word's region, its use in a poem and its origin
p402:e26 | kuj̄āṛo | ڪُڄاڙو | what? | pron dialect:S:la:Lari
p39:e37 | īrā̃õ | اِيرانئَون | a pumpkin or gourd | noun dialect:S:mewaram1910-upper-sind:Upper%20Sind
p76:e4 | bhijhiro | ڀِجِهرو | a spinning wheel | noun |  | used in Shāh jo Risālo
p432:e15 | koli | ڪولِ | to, near | prep loanword loan:Balochi |  |  | marked “Biluchi”
p258:e26 | ḍ̠āmeju thiyalu | ڏاميجُ ٿِيَلُ | having a stain on one's character | adj multiword-expression loanword loan:English |  |  | corruption of English ‘damaged’
p387:e24 | qulbānu | قُلْبانُ | a sacrifice, victim, offering; my life for you! | alternate | <p386:e7 | corruption of <i>qurbānu</i>
p156:e24 | pej̄a | پيڄَ | rice water, gruel; pap for infants | noun | =8380 |  | from <i>piaṇu</i>
p7:e10 | ajoro | اَجورو | weak, powerless, feeble | adj |  |  | <i>azoro</i> اَزورو
p357:e10 | śabo | شَبو | tuberose—polianthus tuberosa | noun | +p53:e3 | used with <i>gulu</i> | from <i>śabu</i> and <i>būi</i>
# loans by Turner's word, although CDIAL lists them among the inherited words
p33:e26 | ūco | اُوچو | excellent, superior; high | adj loanword | ~id:1634
p68:e7 | ḇindu | ٻِندُ | semen virile | noun loanword | ~id:9240
p395:e16 | kā̃cu | ڪانچُ | glass | noun loanword | ~id:3007
p129:e14 | putilī | پُتِليِ | the pupil of the eye; the frog of a horse's hoof; an image; a doll, puppet; small gold ornaments hung round the neck; five rupees | noun loanword | ~id:8269
# ٽ stands for Turner's ṭr too; a section of an entry
p1:e6:derived:2 | ubatāiṇu | اُبتائڻ | to invert | verb tr | =2071-2
p603:e20 | nihoṛaṇu | نِهوڙَڻُ | to seize one with force, to snatch away, carry off (as a sickness does); to close up a piṛu by burying the tabuts | verb tr | =7227-2
# meanings: a subject label, a meaning for compounds only, "the same" written out, a remark, a misprint of the book, a name
p18:e14 | akṭu | اَڪٽُ | (law) an act | noun
p246:e20 | dū | دوُ | (in compounds) two, double | adj
p59:e31 | behī | بيهي | of, or prepared with bihu | adj
p674:e33 | ḇāvanu | ٻاوَنُ | (literally 52) capot (in whist) | noun
p275:e1 | ḍhaḍharu | ڍَڍَرُ | the body or bulb of a vessel; the inner part of the nose ring (natha) covered by the spiral part; a hollow in the trunk of a tree; the piece of metal, &c., fixed on the handle of a sword to be grasped in the hand | noun | =5577
p72:e27 | ḇelī | ٻيليِ | a servant, attendant; O friend! | noun interj
# the end of the article stands in print beside another one, and DSAL has typed it there; an article that DSAL ran on
p132:e9 | papiho | پَپِهو | the black and white crested cuckoo | noun | =8204
p374:e2 | ʿużvo | عُضْوو | a limb, a member (of the body); fancy, idea | noun
p409:e26 | kiriṅghu | ڪِرِنگهُہ | a kind of millet—panicum italicum | noun
"""


@pytest.mark.parametrize("example", [line for line in EXAMPLES.strip().splitlines() if not line.startswith("#")])
def test_rows(example):
    place, form, native, gloss, tags, links, notes, etymology = (example.split(" | ") + [""] * 3)[:8]
    line = row(place)
    assert (line["Form"], line["Native"], line["Gloss"], line["Tags"]) == (form, native, gloss, tags)
    assert (line["Notes"], line["Etymology"]) == (notes, etymology)
    shown = {"=": line["Parameter_ID"], "~": line["Borrowed_From_Key"], "<": line["Variant_Of_Key"]}
    assert " ".join([sign + end for sign, end in shown.items() if end] + ["+" + end for end in parents(line)]).replace(f"{KEY}:", "") == links


@pytest.mark.parametrize("place, etymon, kind, status", [
    ("p33:e22b", "f_74qaiduid4nha", "borrowed", "accepted"),                   # ojho 'teacher', a word of Hindi
    ("p173:e14b", "f_3nzudnlooagpa", "borrowed", "uncertain"),                 # jaraṇu 'to burn', by its sounds a word of Panjabi
])
def test_links_of_the_sidecar(place, etymon, kind, status):
    assert [(found["Etymon_ID"], found["Kind"], found["Status"]) for found in OWN if found["Form_ID"] == FORM_IDS[f"{KEY}:{place}"]] == [(etymon, kind, status)]


def test_look_alikes_have_no_link():
    for place in ("p50:e6", "p576:e3b", "p420:e16b", "p205:e6"):               # bagu 'albinism' is not bagu 'crane' (9115)
        line = row(place)
        assert not (line["Parameter_ID"] or line["Borrowed_From_Key"] or FORM_IDS[line["Entry_Key"]] in {found["Form_ID"] for found in OWN}), place
    assert AUDIT["50.6"]["links"]["p50:e6"]["rejected"] == ["9115 bagu 'crane'"]


# ------------------------------------------------------------------ from the script to the letters


# what stands for a vowel that the word does not show is "?"
READINGS = """
پَسائِڻُ = pasāiṇu
مُئَو = muo
ڏيِئَو = ḍ̠īo
سانئَون = sā̃õ
ٿِئَي = thie
مُجِرَو = mujiro
ڀَڳَو = bhag̠o
جَهو = jhau
نَوْ = nau
ٺَنڀَڻُ = ṭhambhaṇu
سيِنگارُ = sī̃gāru
مِينهُن = mī̃hũ
ٻِيو = ḇiyo
سَوْرُ = sauru
گهوٽُ = ghoṭu
جَهازُ = jhāzu
پَئِسو = paiso
چَوَڻُ = cavaṇu
ڳَئُون = g̠aū̃
اَئيِن = aī̃
ٻيڙيِ = ḇeṛī
سِيويِ = sīvī
دعويٰ = d?ʿ?vā
ڳَنڍِڻيِ = g̠aṇḍhiṇī
سُئيِ = suī
ڳَڙَهڻُ = g̠aṛhaṇu
پڙَهڻُ = p?ṛhaṇu
کَنَهڻُ = khanhaṇu
جَهپُ = jhapu
اَکِہ = akhi
لَڱُہ = laṅu
نہ = n?
عِلْمُہ = ʿilmu
ڳالِهہ = g̠ālhi
مالَهہ = mālha
ڏَنگُہ = ḍ̠aṅgu
سَنجهِہ = sañjhi
جُؤا = juā
جُؤاريِ = juārī
ڪُنؤار = kũār?
ڪنؤارو = kũāro
چَؤپَنُ = caupanu
سَؤُ = saü
پَؤڻو = paüṇo
پانؤُ = pā̃u
ڀَنؤُرُ = bhãüru
وَنئُرو = vãüro
خوشيِٴ = xośīa
سَنهو = sanho
ٻانهو = ḇānho
ٻانهن = ḇā̃h?̃
مُنهُن = mũhũ
نَنهُن = nãhũ
زَنگيِ = zaṅgī
اُونڌَڻُ = ū̃dhaṇu
لؤنگيِ = laüṅgī
بداِخلاق = b?dix?lāq?
تِيراَندازُ = tīrandāzu
نااُميديِ = nā-umedī
نِنڊَ اَچَڻُ = niṇḍa acaṇu
گانيِٴ = gā̃i
ڏانيِٴ = ḍ̠ā̃i
کَيِٴ = khai
هانيٴُ = hā̃u
زوريِءَ = zorīa
سَجهيِءُ = sajhīu
جيِيءُ = jīu
ڏيءُ = ḍ̠eu
بَٽَئَيِ = baṭaī
بَٽَئيِ = baṭaī
وِسْمَيٴ = vismai
اَللهُ = allāhu
ماشا اَللهُ = māśā allāhu
وَاَللهُ = va-allāhu
ڎُئيِ = ḍ̠uī
اِٽئيِ = iṭ?ī
چاڙُهو = cāṛho
ميڙِه = meṛhi
ڳالَهُ = g̠ālhu
ٻانِهيِ = ḇānhī
پَڙِهيو = paṛhiyo
ڳَرَهڻُ = g̠arah?ṇu
ماڻهوُ = māṇhū
ٺيلَهڻُ = ṭhelhaṇu
ڦولَهڻُ = pholhaṇu
اُلَهَڻُ = ulahaṇu
لَهَڻُ = lahaṇu
ملهڻ = m?lh?ṇ?
ساءٍ = sāĩ
مصلحتًا = m?ṣ?l?ḥ?tan
ڇيٽًَڪُ = cheṭaku
اَويرَ = avera
ڇانويرو = chā̃vero
پوياڙيِ = poyāṛī
سيوڪ = sev?k?
ذوُاَلْفَقارِ = ẕū-alfaqāri
نَہ تَہ = na ta
حق۾ = ḥ?q? mẽ
هيڪَوُڻائيِ = hekaūṇāī
شِوُ = śivu
نِوُن = nivũ
پُتْليِوُن = putliyū̃
يَتَيِمُ = yatīmu
سَجهيُءُ = sajhīu
کِنيَٴ = khĩa
ويِيُٴ = vīu
ڀانِئِڻُ = bhā̃iṇu
پوتيِو = potiyo
خُصْيِو = xuṣiyo
"""


@pytest.mark.parametrize("pair", READINGS.strip().splitlines())
def test_transliteration(pair):
    word, form = pair.split(" = ")
    assert sindhi.roman(word) == form


CONVERT = link.converter(ROOT)


@pytest.mark.parametrize("form, house", [
    ("g̠aṛhaṇu", "ɠaṛʰaṇu"), ("khanhaṇu", "kʰanʰaṇu"), ("ḇā̃h", "ɓā̃h"), ("ḍ̠aṅgu", "ᶑaŋgu"), ("bhij̄ihiro", "bʰiʄihiro"), ("ṭhāhaṇu", "ṭʰāhaṇu"),
    ("vãüro", "vãüro"), ("ʿużvo", "ʿuzvo"), ("xazāno", "xazāno"), ("moṭʹho", "moṭho"), ("chaḍ̠aṇu", "cʰaᶑaṇu"), ("mīrimunśī", "mīrimunśī"),
])
def test_sound_profile(form, house):
    assert CONVERT(form) == house


# ------------------------------------------------------------------ DSAL's text


def test_a_saved_page_is_read_into_articles(tmp_path):
    page = (f'<div class="{extract.START}"><div><hw><si>آبُ</si></hw> <i>n.</i> Water;&nbsp;lustre. <si>آبيِ</si> <i>a.</i> Aquatic.</div>'
            f'<div><hw><si>آباد</si></hw> <i>a.</i> Peopled.</div><div class="{extract.END}"></div>')
    (tmp_path / "00007.html").write_text(page, encoding="utf-8")
    assert list(extract.rows(tmp_path)) == [(7, 1, "‹آبُ› ¦ _n._ Water; lustre. ‹آبيِ›_a._ Aquatic."), (7, 2, "‹آباد› ¦ _a._ Peopled.")]


def test_corrections_of_the_text():
    typed = {(1, 1): "‹ا› ¦ _n_. A lether. ‹بب›_a_. Goud. ‹ت ‹", (1, 2): "‹ج› ¦ _n_. One. Two. ‹د› ¦ _n_. Three. ‹ه›", (1, 3): "‹و› ¦ To go."}
    table = {(1, 1): [dict(where="1", typed="بب", printed="ب"), dict(where="text", typed="Goud", printed="Good"),
                      dict(where="spelling", typed="lether", printed="letter"), dict(where="layout", typed=" ‹ت ‹", printed="")],
             (1, 2): [dict(where="text", typed="Two. ‹د› ¦ _n_.", printed="Two. ¶ ‹د› ¦ _n_.")],
             (1, 3): [dict(where="join", typed="", printed="1.2"), dict(where="inside", typed="", printed="1.1")]}
    typed[1, 2] = "‹ج› ¦ _n_. One. Two. ‹د› ¦ _n_. Three. ‹ه›"
    table[1, 2] = []
    printed, inside = articles.corrected(typed, table)
    assert printed[1, 1, ""] == "‹ا› ¦ _n_. A letter. ‹ب›_a_. Good." and inside == {(1, 3): (1, 1)}
    assert printed[1, 2, ""] == "‹ج› ¦ _n_. One. Two. ‹د› ¦ _n_. Three. ‹ه و› To go." and printed[1, 3, ""] == ""          # a phrase cut in two
    with pytest.raises(ValueError, match="string 0 is 'ا', not 'ب'"):
        articles.corrected(typed, {(1, 1): [dict(where="0", typed="ب", printed="پ")]})
    with pytest.raises(ValueError, match="occurs 0 times"):
        articles.corrected(typed, {(1, 1): [dict(where="text", typed="Bad", printed="Good")]})


def test_an_article_that_dsal_ran_on_is_parted():
    printed, _ = articles.corrected({(1, 1): "‹ا› ¦ _n_. One. ‹ب›_n_. Two."}, {(1, 1): [dict(where="1", typed="ب", printed="›. ¶ ‹ب")]})
    assert list(printed) == [(1, 1, ""), (1, 1, "b")] and printed[1, 1, "b"].startswith("‹ب› ¦ _n_. Two")


def test_strings_that_were_keyed_from_right_to_left():
    assert parse.uncross([("S", "ٻيو .هِڪُ")]) == [("S", "هِڪُ"), ("T", ". "), ("S", "ٻيو")]
    assert parse.alternates("ٻيو ، هِڪُ") == ["هِڪُ", "ٻيو"]
    assert parse.dashed("ڪَمُ ڪَرَڻُ–ٿِيَڻُ") == ["ڪَمُ ڪَرَڻُ", "ڪَمُ ٿِيَڻُ"]


def test_corrections_have_kinds_that_the_reader_knows():
    table = read(PKG / "corrections.csv")
    assert Counter("string" if line["where"].isdigit() else line["where"] for line in table) == {
        "string": 3540, "layout": 595, "inside": 473, "text": 444, "spelling": 382, "join": 12}
    assert all(line["typed"] != line["printed"] for line in table)


@pytest.mark.parametrize("printed, senses", [
    ("A nod, a sign. To nod (the head). Hence, assent", ["A nod, a sign", "To nod (the head)", "Hence, assent"]),
    ("Food brought up from the crop by birds, &c., to feed them. A kind of bread", ["Food brought up from the crop by birds, &c., to feed them", "A kind of bread"]),
    ("A bird, esp. a hawk. The 1st of the month", ["A bird, esp. a hawk", "The 1st of the month"]),
    ("Alas! Woe!", ["Alas!", "Woe!"]), ("Public; well-known. Mr. Smith", ["Public", "well-known", "Mr. Smith"]),
])
def test_senses(printed, senses):
    assert meaning.senses(printed) == senses


# ------------------------------------------------------------------ from articles to rows


@pytest.fixture
def small(tmp_path):
    """Makes the rows of a small dictionary, by the end of their Entry_Key and without empty cells, and its texts."""
    (tmp_path / "vowels.csv").write_text("page,entry,word,roman,evidence,confidence\n", encoding="utf-8")
    linker = SimpleNamespace(link=lambda *_: link.Link(), root=lambda x: x.split("-")[0], spelled=lambda x: link.MATCH.spelling(CONVERT(x)))

    def made(*typed, decisions=None):
        say = readings.Readings(tmp_path / "vowels.csv")
        texts = {(1, number, ""): text for number, text in enumerate(typed, 1)}
        book = model.Book({at: parse.parse(*parse.article(text)) for at, text in texts.items()}, {}, say, decisions or {})
        book.follow()
        found = rows.Rows(book, say, linker)
        found.build()
        short = {line["Entry_Key"]: {name: value.replace(f"{KEY}:p1:", "") for name, value in line.items() if value} for line in found.forms}
        return ({key.split(":", 2)[2]: {name: value for name, value in line.items() if name not in ("Language_ID", "Source", "Entry_Key")}
                 for key, line in short.items()}, [(text["Entry_Key"].split(":", 2)[2], text["Kind"], text["Content"]) for text in found.texts])

    return made


def test_words_of_an_article(small):
    found, _ = small("‹جوهَرُ› ¦ _n_. Essence; gem, jewel. ‹جوهَريِ› or ‹جوهَرِيو›_n_. A jeweller.")
    assert list(found) == ["e1", "e1:derived:1", "e1:derived:1:variant:1"]
    assert found["e1"] == {"Form": "joharu", "Native": "جوهَرُ", "Gloss": "essence; gem, jewel", "Tags": "noun"}
    assert found["e1:derived:1"] == {"Form": "joharī", "Native": "جوهَريِ", "Gloss": "a jeweller", "Derivation_Parent_Keys": "e1", "Tags": "noun"}
    assert found["e1:derived:1:variant:1"] == {
        "Form": "johariyo", "Native": "جوهَرِيو", "Gloss": "a jeweller", "Variant_Of_Key": "e1:derived:1", "Tags": "noun alternate"}


def test_references(small):
    found, _ = small("‹مَڌُ› ¦ _n_. Liquor, wine.", "‹مَنڌُ› ¦ _See_‹مَڌُ›.")
    assert found["e2"] == {"Form": "mandhu", "Native": "مَنڌُ", "Gloss": "liquor, wine", "Variant_Of_Key": "e1", "Tags": "noun alternate"}
    # the word is the one that the other article explains: one row, in the place of its own article
    found, _ = small("‹اَمَليِ› ¦ _See_ under ‹اَمَلُ›.", "‹اَمَلُ› ¦ _n_. Intoxication. ‹اَمَليِ›_a_. Addicted to intoxication.")
    assert list(found) == ["e1", "e2"] and found["e1"]["Gloss"] == "addicted to intoxication" and found["e1"]["Derivation_Parent_Keys"] == "e2"


def test_forms_of_a_word(small):
    found, _ = small("‹ڇِنَڻُ› ¦ _v. t_. To pluck. _imper_. ‹ڇِنَ›.", "‹پُٽُ› ¦ _n_. A son. _dim_. ‹پُٽِڙو›.", "‹اَچَڻُ› ¦ _v. i_. To come. (_p. p_. ‹آيو›).")
    assert found["e1:inflection:1"] == {
        "Form": "china", "Native": "ڇِنَ", "Gloss": "to pluck", "Notes": "imperative of <i>chinaṇu</i>", "Variant_Of_Key": "e1", "Tags": "impv"}
    assert (found["e2:derived:1"]["Notes"], found["e2:derived:1"]["Derivation_Parent_Keys"]) == ("diminutive of <i>puṭu</i>", "e2")
    # the book names the verb of āyo 'came', although the letters differ
    assert found["e3:inflection:1"] == {
        "Form": "āyo", "Native": "آيو", "Gloss": "to come", "Notes": "past participle of <i>acaṇu</i>", "Variant_Of_Key": "e3", "Tags": "pp"}


def test_a_causative_comes_from_the_simple_verb(small):
    found, _ = small("‹ڀِڄائِڻُ› ¦ _v. t_. To wet. ‹ڀِڄَڻُ›_v. i_. To get wet. ‹ڀِڄَ›_n_. Wetness.")
    assert (found["e1"]["Form"], found["e1"]["Derivation_Parent_Keys"], found["e1"]["Link_Source"]) == ("bhij̄āiṇu", "e1:derived:1", link.CLAUDE)
    assert found["e1:derived:1"]["Form"] == "bhij̄aṇu" and "Derivation_Parent_Keys" not in found["e1:derived:1"]


def test_labels_and_remarks(small):
    found, _ = small("‹ڀِڄِهِرو› ¦ _a_. Damp. (Shah).", "‹ڪُڄاڙو› ¦ _pron_. What? (L. S.)", "‹ڪولِ› ¦ _prep_. (Biluchi). To, near.",
                     "‹ڪِٽِليِ› ¦ _cor_. of Kettle.", "‹اَجايو› ¦ _a_. Useless. _adv_. In vain.", "‹ڪارو› ¦ _a_. Black; (_fig_.) wicked.")
    assert (found["e1"]["Gloss"], found["e1"]["Notes"]) == ("damp", "used in Shāh jo Risālo")
    assert (found["e2"]["Gloss"], found["e2"]["Tags"]) == ("what?", "pron dialect:S:la:Lari")
    assert (found["e3"]["Gloss"], found["e3"]["Etymology"]) == ("to, near", "marked “Biluchi”")
    assert (found["e4"]["Gloss"], found["e4"]["Etymology"]) == ("kettle", "corruption of English ‘kettle’")
    assert (found["e5"]["Gloss"], found["e5"]["Tags"]) == ("useless; in vain", "adj adv")
    assert found["e6"]["Gloss"] == "black; (figurative) wicked"


def test_phrases_go_into_the_entry_text(small):
    found, texts = small("‹سَرائيِ› ¦ _n_. A needle. A stitch. ‹سَرائيِ هَڻَڻُ› To stitch.")
    assert list(found) == ["e1"] and texts == [("e1", "usage", "*sarāī haṇaṇu* سَرائيِ هَڻَڻُ ‘to stitch’")]
    found, texts = small("‹دانُ› ¦ (In _comp_.) Knowing, (as ‹فارِسيِ دانُ› Persian knowing).")
    assert found["e1"]["Gloss"] == "(in compounds) knowing" and texts == [("e1", "usage", "*fārisī dānu* فارِسيِ دانُ ‘Persian knowing’")]


def test_a_vowel_that_nothing_settles_is_marked(small):
    found, _ = small("‹قُلبانُ› ¦ _n_. A sacrifice.")
    assert (found["e1"]["Form"], found["e1"]["Tags"], found["e1"]["Notes"]) == ("qul?bānu", "noun uncertain", rows.UNSURE)
    assert not any("?" in line["Form"] for line in ROWS)                       # in the dictionary, vowels.csv settles all of them


def test_a_decision_by_hand(small):
    article = "‹ٻيرِ› ¦ _n_. The Jujuba tree. (_Fruit_‹ٻيرُ›)."
    found, _ = small(article)
    assert (found["e1:derived:1"]["Gloss"], found["e1:derived:1"]["Notes"]) == ("the Jujuba tree", "the fruit of <i>ḇeri</i>")
    found, _ = small(article, decisions={(1, 1, ""): [("ٻيرُ", "gloss", "the jujube")]})
    assert found["e1:derived:1"]["Gloss"] == "the jujube"


def test_decisions_have_reasons():
    table = read(PKG / "decisions.csv")
    assert Counter(line["what"] for line in table) == {
        "gloss": 541, "same": 113, "class": 113, "ref": 102, "parent": 212, "split": 44, "of": 38, "brackets": 31, "none": 19, "sense": 10, "fem": 1, "pp": 1}
    assert all(line["reason"] for line in table) and all(line["reason"] for line in read(PKG / "links.csv"))


def test_spellings_of_one_word():
    for one, other in (("ڪِفارَتَ", "ڪِفارو"), ("جوهَريِ", "جوهَرِيو"), ("سُنگهارو", "سِنگهر")):
        assert model.alike(one, other), (one, other)
    for one, other in (("اَچَڻُ", "آيو"), ("گانِڊوُ", "ڪارو"), ("مَڌُ", "شَرابُ")):
        assert not model.alike(one, other), (one, other)


# ------------------------------------------------------------------ vowels that the book leaves out


def test_supplied_vowels_name_their_evidence():
    table = read(PKG / "vowels.csv")
    assert {line["evidence"] for line in table} == {
        "read", "article", "elsewhere, same meaning", "elsewhere", "Turner", "function word", "model", "open"}
    for line in table:
        assert not line["confidence"] or 0 <= float(line["confidence"]) <= 1, line
        assert ("?" in line["roman"]) <= (line["evidence"] == "open"), line
    doubtful = {entry for entry, record in AUDIT.items() for reasons in record.get("uncertain", {}).values() if "vowels" in reasons}
    assert all(any(float(said[2] or 1) < readings.SURE for said in AUDIT[entry]["vowels"].values()) for entry in doubtful)


# ------------------------------------------------------------------ the review


def test_the_last_sample_was_reviewed_without_errors(again):
    drawn = read(PKG / "sample.csv")
    assert len(drawn) == 20 and {unit["Material_Error"] for unit in drawn} == {"no"}
    verdicts = {line["Unit_ID"]: line for line in read(PKG / "sample-review.csv")}
    assert outputs.sample(again.rows, again.printed, verdicts, MANIFEST["seeded_sample"]["seed"]) == drawn          # still the rows that were read
    assert [unit["Unit_ID"] for unit in drawn] == MANIFEST["seeded_sample"]["unit_ids"] and set(verdicts) == set(MANIFEST["seeded_sample"]["unit_ids"])
    assert MANIFEST["seeded_sample_history"] == outputs.REVIEWS and MANIFEST["seeded_sample_history"][-1]["material_errors"] == 0


# ------------------------------------------------------------------ compiled tables


@pytest.fixture(scope="module")
def compiled():
    """The nodes of this source in cldf/, their Entry_Keys and the edges that start there."""
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            pytest.skip("cldf/forms.csv is not downloaded")
        handle.seek(0)
        nodes = {line["ID"]: line for line in csv.DictReader(handle) if line["Source"].startswith(f"{KEY}[") and line["Status"] != "entry"}
    if not nodes:
        pytest.skip("cldf/ was built before this source was added")
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        idents = {line["Source_Key"]: line["Form_ID"] for line in csv.DictReader(handle) if line["Source_Key"].startswith(f"{KEY}:") and line["Status"] == "active"}
    edges = {}
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for edge in csv.DictReader(handle):
            if edge["Child_ID"] in nodes:
                edges.setdefault(edge["Child_ID"], set()).add((edge["Kind"], edge["Parent_ID"]))
    return nodes, idents, edges


def test_every_row_survives_the_build(compiled):
    nodes, idents, _ = compiled
    assert set(idents) == set(BY_KEY) and set(idents.values()) == set(nodes)
    for key, line in BY_KEY.items():
        node = nodes[idents[key]]
        assert all(node[name] == line[name] for name in ("Language_ID", "Native", "Source")), key
        assert public_gloss(node["Gloss"], KEY) == public_gloss(line["Gloss"], KEY), key
        assert "marked borrowing" not in node["Tags"] and set(line["Tags"].split()) <= set(node["Tags"].split()), key


def test_every_link_survives_the_build(compiled):
    _, idents, edges = compiled
    sidecar = {}
    for found in OWN:
        sidecar.setdefault(found["Form_ID"], set()).add((found["Kind"], found["Etymon_ID"]))
    for key, line in BY_KEY.items():
        if curated_links(idents[key]) - {(parent, kind) for kind, parent in sidecar.get(idents[key], ())}:
            continue                                                           # linked since, in the sidecar or in a cognate set of Jambu's own
        expected = (
            {("reflex", line["Parameter_ID"])} if line["Parameter_ID"] else {("borrowed", line["Borrowed_From_Key"][3:])} if line["Borrowed_From_Key"] else
            {("variant", idents[line["Variant_Of_Key"]])} if line["Variant_Of_Key"] else
            {("derived" if len(parents(line)) == 1 else "component", idents[part]) for part in parents(line)} or sidecar.get(idents[key], set()))
        assert edges.get(idents[key], set()) == expected, key
