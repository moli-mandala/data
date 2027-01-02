"""Dates of words from the texts that their dictionaries cite (attestations.py, data/texts/)."""
import csv
import gzip
import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

import attestations
import tags

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/other/forms/raw_data"
KINDS = {"text", "commentary", "inscription", "grammar", "lexicon", "poetics", "corpus", "genre"}


@pytest.fixture(scope="module")
def catalogue():
    return attestations.Catalogue(ROOT)


@pytest.fixture(scope="module")
def bibliography():
    bib = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    return set(re.findall(r"^@\w+\{([^,\s]+),", bib, re.M))


# ---------------------------------------------------------------- the two tables

def test_every_date_is_a_range_of_years_with_a_published_source(bibliography):
    rows = list(attestations.table(ROOT / attestations.TEXTS))
    assert [row["ID"] for row in rows] == sorted({row["ID"] for row in rows})
    languages = {row["ID"] for row in attestations.table(ROOT / "cldf/languages.csv")}
    for row in rows:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", row["ID"]), row
        assert row["Title"] and row["Kind"] in KINDS and row["Language_ID"] in languages, row
        assert bool(row["From"]) == bool(row["To"]) == bool(row["Date_Source"]), row
        assert row["Circa"] in {"", "c."}, row
        if row["From"]:
            start, end = int(row["From"]), int(row["To"])
            assert start <= end and 0 not in (start, end), row
        for source in filter(None, row["Date_Source"].split(";")):
            key = re.fullmatch(r"([\w-]+)(\[[^\[\]]+\])?", source)
            assert key and key[1] in bibliography, row


def test_no_text_is_listed_twice_and_titles_share_one_romanisation(catalogue):
    titles = Counter((text["Title"], text["Author"]) for text in catalogue.texts.values())
    assert not [title for title, count in titles.items() if count > 1]
    for text in catalogue.texts.values():
        shown = " ".join((text["Title"], text["Author"], text["Note"]))
        assert "ṃ" not in shown, text  # ṁ and r̥, as in Turner; ṛ is the flap of Bengali baṛa, after a vowel
        assert not re.search(r"(?<![aāiīuūeo])ṛ", shown), text


def test_every_sign_names_a_text_or_says_why_not(catalogue):
    rows = list(attestations.table(ROOT / attestations.SIGLA))
    repeated = Counter((row["Source"], row["Siglum"], row["Language_ID"]) for row in rows)
    assert not [sign for sign, count in repeated.items() if count > 1]
    for row in rows:
        assert row["Text_ID"] in catalogue.texts or (not row["Text_ID"] and row["Note"]), row
        if row["Siglum"] == "*":
            assert row["Text_ID"] and row["Language_ID"], row
    assert set(catalogue.texts) == {row["Text_ID"] for row in rows if row["Text_ID"]}


def test_every_text_tag_of_the_dictionaries_has_a_sign(catalogue):
    turner = {tag for tag in tags.SOURCE_TAGS - tags.SHETH_SOURCE_TAGS if tag != "[page"}
    assert len(turner) > 200
    assert not turner - set(catalogue.signs["CDIAL"])
    for name in ("20260914-sheth", "20261231-sheth-complex"):
        with (ROOT / f"data/other/forms/{name}.csv").open(encoding="utf-8", newline="") as stream:
            sheth = {tag.removeprefix("Sheth:") for row in csv.reader(stream) for tag in row[14].split()
                     if tag.startswith("Sheth:")}
        assert len(sheth) > 200
        assert not sheth - set(catalogue.signs["sheth1923"])


def test_every_text_that_the_kannada_dictionary_quotes_has_a_rule(catalogue):
    """KEED's words name their texts in the ``Source`` cell; its other references are to dictionaries and handbooks."""
    handbooks = {"keed-" + name for name in """bia cb dcv dhvanyalo g gz iht imp jenu-kuruba kks kpn ksr lush m r sd
                 st-pl t te""".split()}
    with (ROOT / "data/other/forms/20260912-keed.csv").open(encoding="utf-8", newline="") as stream:
        named = {key for row in csv.reader(stream) for key in re.findall(r"keed-[\w-]+(?=\[)", " ".join(row))}
    assert len(named) > 50
    assert named - handbooks == {source for source, _ in catalogue.whole if source.startswith("keed-")}


def test_a_tamil_commentary_is_not_taken_for_the_text_that_it_explains(catalogue):
    """One citation in seven of the Tamil Lexicon names a commentary (உரை, வ்யா., அரும்.) or an editor's note
    (குறிப்பு), which can be a thousand years younger than the text."""
    marked = {sign: text for sign, text in catalogue.signs["madras-tamil-lexicon"].items()
              if re.search("உரை|வ்யா|அரும்|குறிப்பு", sign)}
    assert len(marked) > 200
    assert {catalogue.texts[text]["Kind"] for text in marked.values() if text} == {"commentary"}


@pytest.mark.parametrize("source", attestations.READERS)
def test_every_citation_of_the_older_importers_has_a_sign(catalogue, source):
    signs = catalogue.signs[source]
    citations = Counter(citation.siglum for citation in attestations.READERS[source](ROOT, signs))
    assert sum(citations.values()) > 10_000
    assert not set(citations) - set(signs)


# ---------------------------------------------------------------- reading CDIAL's entries

@pytest.mark.parametrize("entry, texts", [
    ("saptá '7' RV.", ["RV"]),
    ("agní¹ m. 'fire'. RV.", ["RV"]),
    ("áśva m. 'horse', áśvā- f. RV., aśvaká- m. 'small horse' VS., °vikā- f. 'small mare' Pāṇ.", ["RV"]),
    ("ghárṣati 'rubs' tr. Suśr., 'rubs oneself' MBh. 2. *ghr̥ṣati.", ["Suśr"]),
    ("caritá n. 'course, behaviour' RV., AV. [~ calitá-. — √car]", ["RV", "AV"]),
    ("dā́rḍhya n. 'firmness' Pāṇ. Suśr. 2. *dārdhiya-.", ["Pāṇ", "Suśr"]),
    # more than one meaning, but all of the same word
    ("mahiṣá 'great, powerful', m. 'buffalo', máhiṣī- f. 'buffalo cow' RV.", ["RV"]),
    ("rā́jan m. 'chieftain, king', rājaká- m. 'petty chief' RV. [√rāj²]", ["RV"]),
    ("anyá 'other', °aká- 'another' RV. [ana-]", ["RV"]),
    ("káḍāra 'having projecting teeth', karāla- 'gaping' R.", []),
    ("adhikaraṇī́ f. '*anvil', adhikaraṇa- n. 'receptacle, support' TUp. [√kr̥¹]", []),
    # a bracket before the meaning speaks of a by-form
    ("arcís n. (f. ŚBr.), arcí- m. 'ray, flame, lustre' RV. [√arc]", ["RV"]),
    ("piśācá m. (°cí- m. RV.), °cī́- f. 'demon' AV., piśācaka- m. MBh.", ["AV"]),
    # the commentary on a text and the word lists to Pāṇini are other works
    ("dāta² 'mowed' Pāṇ.com. [√dō]", ["com"]),
    ("kāṁsyakāra m. 'worker in brass' Yājñ. com., kaṁsakāra- m. BrahmavP.", ["com"]),
    ("kṣudralá 'small, insignificant' Pāṇ. gaṇa.", ["gaṇa"]),
    ("sūpī́ya 'suitable for soup' Pāṇ.gaṇa, sū́pya- 'id.' Car.", ["gaṇa"]),
    # an abbreviation without a sign still counts as the first text
    ("vāpana n. 'sowing' SaṁhUp., 'shaving' ŚBr.", []),
    ("laghiṣṭha 'lightest', cf. rághu- RV.", []),
    ("kēndu m. 'ebony'", []),
])
def test_first_texts_of_an_entry(catalogue, entry, texts):
    assert attestations.FirstTexts(catalogue.signs["CDIAL"])(entry) == texts


def test_entry_text_leaves_out_the_number_and_the_addenda():
    html = "<number>4 2</number> <b>áśva</b> m. 'horse' &lt; RV.<!--addendum--><b>x</b> AV."
    assert attestations.entry_text(html) == " áśva m. 'horse' < RV."


def test_a_text_tag_from_a_commentary_does_not_date_by_the_text():
    assert attestations.meant("Pāṇ", "dāta² 'mowed' Pāṇ.com. [√dō]") == "com"
    assert attestations.meant("Pāṇ", "cármika- Pāṇ. gaṇa.") == "gaṇa"
    assert attestations.meant("KātyŚr", "palya n. 'sack' KātyŚr., pallī- f. 'measure' KātyŚr. com.") == "KātyŚr"
    assert attestations.meant("R", "bhāra- m. 'load' KātyŚR. com., R.") == "R"
    assert attestations.meant("Apte", "lalana m. 'child' Apte") == "Apte"


# ---------------------------------------------------------------- the rule for a word

@pytest.fixture
def tiny(tmp_path):
    """A repository with two texts per case and a handful of words."""
    def put(path, *rows):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        data = "".join(",".join(row) + "\n" for row in rows).encode()
        (tmp_path / path).write_bytes(gzip.compress(data) if path.endswith(".gz") else data)

    text = lambda name, language, start="", end="": (name, name, "", language, "text", start, end, "", "", "")
    put("data/texts/texts.csv", attestations.TEXT_COLUMNS[:-2],
        text("early", "OH", "-300", "300"), text("late", "OH", "1", "200"), text("awadhi", "OAw", "1574", "1574"),
        text("songs", "MB", "1501", "1800"), text("undated", "OH"), text("graffiti", "OSi", "701", "1000"),
        text("veda", "Indo-Aryan", "-1500", "-1000"), text("grammar", "Indo-Aryan", "-500", "-101"),
        text("commentary", "Indo-Aryan"))
    put("data/texts/sigla.csv", ("Source", "Siglum", "Text_ID", "Language_ID", "Note"),
        ("new", "E.", "early", "", ""), ("new", "L.", "late", "", ""), ("new", "U.", "undated", "", ""),
        ("new", "Dict.", "", "", "a handbook"), ("callewaert2009", "K", "late", "", ""),
        ("callewaert2009", "T", "awadhi", "", ""), ("sen1971bengali", "Skk", "songs", "", ""),
        ("graffiti", "*", "graffiti", "OSi", ""), ("CDIAL", "RV", "veda", "", ""),
        ("CDIAL", "Pāṇ", "grammar", "", ""), ("CDIAL", "com", "commentary", "", ""))
    raw = "data/other/forms/raw_data/"
    put(raw + "new_1999/citations.csv.gz", ("Entry_Key", "Siglum", "Locator", "Role"),
        ("new:1", "L.", "4", ""), ("new:1", "E.", "7", ""), ("new:1", "U.", "", ""), ("new:2", "U.", "", ""),
        ("new:3", "Dict.", "", ""), ("new:4", "E.", "", "compound"), ("new:5:v2", "L.", "", ""),
        ("new:5", "E.", "", ""), ("new:6", "Q.", "", ""))
    put(raw + "callewaert_bhakti_2009/audit.csv.gz", ("Entry_Keys", "Citations"),
        ("callewaert2009:1:oh|callewaert2009:1:oaw", "T1;2;3 K45;2 ?;3"))
    put(raw + "sen_bengali_1971/audit.csv", ("Record", "Entry_Keys"),
        ("9", "sen1971bengali:9 sen1971bengali:9:v2"))
    put(raw + "sen_bengali_1971/records.csv", ("Record", "Sources"), ("9", "Skk 12; Skk (1786)"))
    put(raw + "20260805-gandhari-org-audit.csv", ("Entry_Key", "Attestations_Raw"))
    put(raw + "sircar_ieg_1966/audit.csv", ("Entry_Keys", "Citations"))

    keys = ["new:1", "new:2", "new:3", "new:4", "new:5", "new:5:v2", "new:5:v3", "new:6"]
    words = [(f"w{number}", key, "new", "OH") for number, key in enumerate(keys, 1)]
    words += [("hindi", "callewaert2009:1:oh", "callewaert2009", "OH"),
              ("awadhi", "callewaert2009:1:oaw", "callewaert2009", "OAw"),
              ("bengali", "sen1971bengali:9", "sen1971bengali", "MB")]
    put("data/form-identities.csv", ("Form_ID", "Source_Key", "Source", "Language_ID", "Status"),
        *[(word, key, f"{source}[p. 1]", language, "active") for word, key, source, language in words],
        ("gone", "new:1", "new[p. 1]", "OH", "retired"))
    entry = "<number>1</number> <b>agní</b> m. 'fire' RV.; agnika- Pāṇ.com."
    put("cldf/forms.csv", ("ID", "Language_ID", "Form", "Tags", "Source", "Etymology", "Redirect"),
        ("1", "Indo-Aryan", "agní", "m", "CDIAL", entry, ""), ("f_a", "Indo-Aryan", "agnika", "Pāṇ", "CDIAL", "", ""),
        ("2", "Indo-Aryan", "*agna", "RV", "CDIAL", entry, ""), ("g", "OSi", "g", "", "graffiti", "", ""),
        ("h", "Si", "h", "", "graffiti", "", ""), ("i", "DM", "i", "RV", "thesis", "", ""),
        ("j", "OSi", "*j", "", "graffiti", "", ""), ("k", "OSi", "k", "", "thesis[p. 3];graffiti[12]", "", ""))
    put("cldf/edges.csv", ("Child_ID", "Parent_ID"), ("f_a", "1"))
    return tmp_path


def test_a_word_is_dated_by_the_earliest_text_that_cites_it(tiny):
    dater = attestations.Dater(tiny)
    dater.read_keyed()
    dater.read_forms()
    words = {row[0]: tuple(row[1:]) for row in dater.word_rows()}
    assert words == {
        # by 200 at the latest, and perhaps as early as the text that may be from -300
        "w1": (-300, 200, "late", "late early undated"),
        "w2": ("", "", "", "undated"),
        # w3 is cited from a handbook, w4 only in a compound, w8 with a sign that nobody has listed
        "w5": (-300, 300, "early", "early"),
        "w6": (1, 200, "late", "late"),         # a variant with a citation of its own
        "w7": (-300, 300, "early", "early"),    # one without: those of its entry
        "hindi": (1, 200, "late", "late"),      # one row per language, each with its own texts
        "awadhi": (1574, 1574, "awadhi", "awadhi"),
        "bengali": (1501, 1786, "songs", "songs"),  # one quotation gives its own year
        "1": (-1500, -1000, "veda", "veda"),
        "f_a": ("", "", "", "commentary"),      # tagged Pāṇ, but its entry has Pāṇ.com.
        "g": (701, 1000, "graffiti", "graffiti"),
        "k": (701, 1000, "graffiti", "graffiti"),   # a dictionary's word, with the text as its second source
        # no rows for 2 and j: a reconstructed word is in no text, even if its entry names one
    }
    assert dater.unknown == {("new", "Q."): 1}
    texts = {row[0]: row for row in dater.text_rows()}
    assert texts["early"][-1] == 3 and texts["grammar"][-2:] == ["Pāṇ", 0]


# ---------------------------------------------------------------- the Old Marathi citations

@pytest.fixture(scope="module")
def tulpule():
    spec = importlib.util.spec_from_file_location("tulpule_citations", RAW / "tulpule_citations.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("words, citations", [
    (" Jñā. 9.40;", [("Jñā", "9.40")]),
    (" Jñā. 13.1139; LP. 50;", [("Jñā", "13.1139"), ("LP", "50")]),
    (" (contempt.) JñāGā. 292", [("JñāGā", "292")]),
    (" Veḷāpūr SI. IV. 1. 18; RS. 840", [("Veḷāpūr SI IV", "1. 18"), ("RS", "840")]),
    (" Rājpurī SI., l. 12", [("Rājpurī SI", "l. 12")]),
    (" a singer.", []),
    (" cf. Jñā. 9.40", []),
])
def test_signs_after_a_quotation(tulpule, words, citations):
    assert tulpule.read(words, tulpule.Signs())[0] == citations


def test_nearly_all_old_marathi_words_have_a_citation(catalogue):
    rows = list(attestations.table(RAW / "tulpule_1999/citations.csv.gz"))
    assert len(rows) == 45_075
    assert {row["Siglum"] for row in rows} <= set(catalogue.signs["tulpule1999"])
    cited = {row["Entry_Key"] for row in rows}
    assert len(cited) == 19_876 + 210                                         # entries, and the idioms inside them
    installed = set()
    for stem in ("20260810-tulpule-old-marathi", "20270101-tulpule-old-marathi-rest"):
        with (ROOT / f"data/other/forms/{stem}.csv").open(encoding="utf-8", newline="") as stream:
            installed |= {re.sub(r":v\d+$", "", row[10]) for row in csv.reader(stream)}
    assert len(installed) == 20_089 and len(installed - cited) == 30


# ---------------------------------------------------------------- on the compiled tables

def test_known_words_of_the_compiled_tables(catalogue):
    dater = attestations.Dater(ROOT)
    dater.read_keyed()
    dater.read_forms()
    assert not dater.unknown
    words = {row[0]: row for row in dater.word_rows()}
    assert len(words) > 130_000
    assert words["13139"][1:] == [-1500, -1000, "rigveda", "rigveda"]       # saptá '7' RV.
    assert words["635"][3] == words["10679"][3] == "rigveda"                 # arcís (f. ŚBr.) … RV., rā́jan
    assert words["6256"][1:] == ["", "", "", "commentaries"]                 # dāta 'mowed' Pāṇ.com.
    assert words["12949"][3] == "apastamba-sutras"                           # saṁprayōga Āpast., MBh.
    assert words["f_4udthkxhacvyy"][1:] == [941, 941, "pampa-bharata", "pampa-bharata"]  # jāyila 'dog' Pb.10.76
    assert not words.keys() & {row["ID"] for row in attestations.table(ROOT / "cldf/forms.csv")
                               if row["Form"].startswith("*")}
    texts = {row[0]: dict(zip(attestations.TEXT_COLUMNS, row)) for row in dater.text_rows()}
    assert texts["rigveda"]["Tags"] == "RV" and texts["rigveda"]["Words"] > 2_000
    assert texts["asoka-inscriptions"]["Words"] > 1_000
