"""The sources on the languages of Sindh and Kutch installed since 2026-12-31: rebuilds, registration, origins, readings.

One file for the batch, because its importers share ``raw_data/sindh_batch_2026/sindh_sources.py``.
Nothing here needs rebuilt tables.
"""
import csv
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

import pytest
from segments.tokenizer import Tokenizer

import tags
from source_meta import SourceMeta

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
RAW = FORMS / "raw_data"

# Package -> (file, records in the source, installed rows, inherited words, loans).
PACKAGES = {
    "grainger_sind_1980": ("20261231-grainger-sind", 2681, 2350, 1841, 229),
    "grierson_sindhi_1919": ("20261231-grierson-sindhi", 1803, 1243, 818, 89),
    "grierson_odki_1922": ("20261231-grierson-odki", 293, 236, 164, 8),
    "amin_lasi_2021": ("20261231-amin-lasi", 114, 107, 67, 14),
    "memoni_living_2026": ("20261231-memoni-living", 505, 486, 257, 169),
    "neela_halai_1977": ("20261231-neela-halai", 3152, 2807, 1597, 879),
    "rohra_kachi_1966": ("20261231-rohra-kachi", 2174, 1414, 985, 275),
    "jahdhami_oman_2017": ("20261231-jahdhami-oman", 100, 34, 10, 13),
    "baloch_jatki_1990": ("20261231-baloch-jatki", 129, 131, 100, 2),
    "ial_swadesh_2026": ("20270101-ial-swadesh", 2484, 2820, 2056, 400),
    "junejo_lari_dictionary_2008": ("20270101-junejo-lari-dictionary", 647, 653, 155, 26),
    "raknai_river_2007": ("20270101-raknai-river", 818, 849, 300, 55),
    "junejo_prem_thar_1994": ("20270101-junejo-prem-thar", 1425, 1404, 979, 142),
    "prem_utradi_1995": ("20270102-prem-utradi", 610, 616, 290, 118),
    "memon_shikarpur_1993": ("20270102-memon-shikarpur", 406, 409, 263, 69),
    "meghwar_dhatki_2022": ("20270102-meghwar-dhatki", 262, 262, 217, 14),
    "meghwar_dhatki_2008": ("20270102-meghwar-dhatki-2008", 77, 77, 66, 6),
    "piyasi_thar_1995": ("20270102-piyasi-thar", 281, 281, 200, 57),
    "allana_gujar_2001": ("20270102-allana-sentences", 115, 115, 107, 4),
    "thalho_lari_2019": ("20270101-thalho-lari", 1047, 1068, 434, 194),
}
STEMS = [stem for stem, *_ in PACKAGES.values()]
# These have a 16th column, Link_Source.
CITED = {"20270101-junejo-lari-dictionary", "20270101-raknai-river", "20270101-junejo-prem-thar",
         "20270102-prem-utradi", "20270102-memon-shikarpur", "20270102-meghwar-dhatki", "20270102-meghwar-dhatki-2008",
         "20270102-piyasi-thar", "20270102-allana-sentences", "20270101-thalho-lari"}
# Some links in these are newer than the source, and only those rows have it.
LATER = {"20261231-grainger-sind", "20261231-grierson-sindhi", "20261231-grierson-odki", "20261231-amin-lasi",
         "20261231-memoni-living", "20261231-neela-halai", "20261231-rohra-kachi", "20261231-baloch-jatki",
         "20270101-ial-swadesh"}
NEW_LANGUAGES = {"lasi", "memoni", "kachi_koli", "parkari_koli", "vaghri", "od", "jatki_sindh", "aer"}


def load(path):
    name = "_".join(path.relative_to(RAW).with_suffix("").parts)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def rows(stem):
    with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@cache
def installed():
    return {row[10]: row for stem in STEMS for row in rows(stem)}


def entry(key):
    return installed()[key]


def table(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def links(package):
    return table(RAW / package / "links.csv")


@cache
def entries_of_turner():
    """Number in the Comparative Dictionary -> headword."""
    with (ROOT / "data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
        return {row[0]: row[1] for row in csv.reader(stream)}


@cache
def settings(stem):
    return SourceMeta([FORMS / f"{stem}.yaml"])


@cache
def profile(name):
    return Tokenizer(str(ROOT / f"conversion/{name}.txt"))


def house(row, stem):
    """The form in Jambu's letters, as make_cldf.py writes it."""
    rule = settings(stem).transcription_rule(row[7].split("[")[0], f"{stem}.csv", row[0])
    printed = row[5] if rule.get("input") == "phonemic" and row[5] else row[2]
    if not rule.get("preserve_hyphens"):
        printed = printed.strip("-")
    form = profile(rule["profile"])(unicodedata.normalize("NFC", printed), column="IPA")
    return unicodedata.normalize("NFC", form.replace(" ", "").replace("#", " "))


@pytest.mark.parametrize("package", PACKAGES)
def test_importer_rebuilds_the_installed_files(package, monkeypatch):
    importer = load(RAW / package / "import_source.py")
    shared = sys.modules["sindh_sources"]
    built = []

    def compare(stem, here, name, new, audit, *, install, **options):
        summary = shared.finish(stem, here, name, new, audit, install=False, **options)
        assert new == rows(stem)
        assert [{k: v for k, v in item.items() if k[0] != "_"} for item in audit] == shared.read_jsonl(
            here / f"{name}-audit.jsonl")
        assert summary == json.loads((here / f"{name}-manifest.json").read_text(encoding="utf-8"))
        assert shared.sample(new, audit, options["seed"]) == json.loads(
            (here / f"{name}-sample.json").read_text(encoding="utf-8"))
        built.append((stem, *(summary[name] for name in ("source_records", "installed_rows", "inherited", "borrowed"))))
        return summary

    monkeypatch.setattr(importer, "finish", compare)
    monkeypatch.setattr(sys, "argv", ["import_source.py"])
    importer.main()
    assert built == [PACKAGES[package]]


@pytest.mark.parametrize("stem", STEMS)
def test_rows_use_registered_languages_dialects_tags_and_references(stem):
    languages = {item["ID"] for item in table("cldf/languages.csv")}
    dialects = {item["Tag"]: item["Language_ID"] for item in table("cldf/dialects.csv")}
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    allowed = tags.GRAMMATICAL_TAGS | tags.GENDER_TAGS | {"loanword", "uncertain"}
    keys = {row[10] for row in rows(stem)}
    cited = {citation.split("[")[0] for row in rows(stem) for citation in row[7].split(";")}
    assert len(keys) == len(rows(stem)) and {len(row) for row in rows(stem)} == ({16} if stem in CITED else {15, 16} if stem in LATER else {15})
    # Two citation keys belong to older files of Jambu, which have their settings.
    assert cited == set(settings(stem).sources) or cited in ({"grierson1922lsi11"}, {"zadjali"})
    assert all(re.search(rf"^@\w+\{{{re.escape(key)},$", bibliography, re.M) for key in cited)
    for row in rows(stem):
        assert row[0] in languages and row[2] and row[3]
        assert all(re.fullmatch(r"[\w-]+\[[^\[\]]+\]", citation) for citation in row[7].split(";")), row[7]
        assert {parent for parent in [row[11], *row[13].split("|")] if parent} <= keys
        for tag in row[14].split():
            if tag.startswith("dialect:"):
                assert dialects[tag] == row[0]
            else:
                assert tag in allowed or tag.startswith("loan:"), tag


@pytest.mark.parametrize("stem", STEMS)
def test_text_has_no_open_brackets_or_editors_marks(stem):
    for row in rows(stem):
        for text in (row[3], row[6], row[9]):
            for opening, closing in ("()", "[]", "“”"):
                assert text.count(opening) == text.count(closing), (row[10], text)
            assert not re.search(r"\?\?|``|''|\\|_|[<>^{}|]|^[,;.) ]|[,;(]$", text), (row[10], text)


@pytest.mark.parametrize("stem", STEMS)
def test_a_word_that_a_source_lists_twice_is_one_row(stem):
    seen = Counter((row[0], *row[2:6], frozenset(tag for tag in row[14].split() if tag.startswith("dialect:")))
                   for row in rows(stem))
    assert not [word for word, times in seen.items() if times > 1]


@pytest.mark.parametrize("stem", STEMS)
def test_the_profiles_know_every_letter(stem):
    for row in rows(stem):
        form = house(row, stem)
        assert form and "\ufffd" not in form, (row[10], row[2], form)
        assert not re.search("[ʌɪʊəʈɖɳɽɭʃʒɗ]h|[ʌɪʊəʈɖɳɽɭʃʒ:]", form), (row[10], row[2], form)


def test_readings_in_jambus_letters():
    def read(package, key):
        return house(entry(key), PACKAGES[package][0])

    # Survey: ʌ ɪ ʊ are short and a i u long. The short vowels at the end of Sindhi words stay raised.
    assert read("grainger_sind_1980", "grainger1980sind:1:2") == "akʰⁱ"
    assert read("grainger_sind_1980", "grainger1980sind:79:19") == "kerī"
    # Linguistic Survey: gg is an implosive in Sindhi, and tt an ordinary double consonant in Khetrani.
    assert read("grierson_sindhi_1919", "grierson1919lsi8:lari:46") == "ɠīṭī"
    assert read("grierson_sindhi_1919", "grierson1919lsi8:khetrani:15") == "puttā"
    assert read("grierson_odki_1922", "grierson1922lsi11:list:85:odki") == "dʰōṛ"
    # The theses on Kachchhi write ə for short and a for long a.
    assert read("neela_halai_1977", "neela1977halai:312:1") == "akasmāt"
    assert read("rohra_kachi_1966", "rohra1966kachi:337:2") == "aīyā̃"
    # Jatki: š is ś, δ is ð, and ɗ is the retroflex implosive that Sindhi writes ڏ.
    assert read("baloch_jatki_1990", "baloch1990sindhi:15") == "śāṛō"
    # The Sindhi books write every nasal before a stop as n; the importers give it the place of the stop.
    assert read("junejo_lari_dictionary_2008", "junejo2008dictionary:lari:48:22") == "kīñjʰar"
    assert read("raknai_river_2007", "raknai2007:1327:148") == "aŋgor"
    assert read("raknai_river_2007", "raknai2007:1314:1") == "daryāh jo peṭ"
    assert read("thalho_lari_2019", "thalho2019:39:9") == "ɓumbʰā"
    assert read("prem_utradi_1995", "prem1995utradi:85:1") == "pañji"
    assert read("memon_shikarpur_1993", "memon1993shikarpur:93:4") == "ḍramb"
    assert read("meghwar_dhatki_2022", "meghwar2022dhatki:159:24") == "biṛʰaṇ"
    assert read("meghwar_dhatki_2008", "meghwar2008dhatki:2:4") == "aveḷā"
    assert read("piyasi_thar_1995", "piyasi1995thar:74:9") == "jañjīr"
    assert read("allana_gujar_2001", "allana2001gujar:552:3") == "mañjʰārā̃"
    # Marwari and Gujarati have an ḷ, for which the Sindhi letters of the book on Thar use l, lh, r or ṛ.
    assert read("junejo_prem_thar_1994", "junejoprem1994thar:basic:14:marwari") == "kāḷo"
    assert read("junejo_prem_thar_1994", "junejoprem1994thar:basic:88:marwari") == "ṭɔŋg"


def test_origins_are_entries_or_lenders():
    turner, known = entries_of_turner(), sys.modules["sindh_sources"].addresses()
    lenders = Counter()
    for package, (stem, _, _, inherited, borrowed) in PACKAGES.items():
        listed = links(package)
        assert len({link["Entry_Key"] for link in listed}) == len(listed) == inherited + borrowed
        origin = {link["Entry_Key"]: link for link in listed}
        # Nothing else has an origin. A second form takes that of its main form and has no line.
        assert {row[10] for row in rows(stem) if row[1] or "loanword" in row[14].split()} == set(origin)
        for key, link in origin.items():
            row, lender = entry(key), link["Borrowed_From"]
            named = row[14].split()
            assert not row[11] and ("uncertain" in named or not (lender or link["Parameter_ID"]).endswith("?"))
            if lender:
                assert not row[1] and link["Why_Borrowed"] and row[9].endswith(link["Why_Borrowed"])
                assert {"loanword", f"loan:{lender.removesuffix('?')}"} <= set(named)
                assert row[12] in ("", f"id:{link['Parameter_ID']}")
                lenders[lender.removesuffix("?")] += 1
            else:
                number = link["Parameter_ID"].removesuffix("?")
                assert row[1] == number and not row[12] and "loanword" not in named and link["Same_Word"]
                if row[0] == "Brahui":  # a Dravidian language
                    assert re.fullmatch(r"d\d+", number)
                elif row[0] == "Bal":  # an Iranian one
                    assert number.startswith("cheung-ediv-")
                else:  # e54 and the like are Indo-Aryan words that Turner lacks and Jambu has as entries
                    assert number.split("-")[0] in turner or re.fullmatch(r"e\d+|family-.+", number) and number in known
    assert set(lenders) == {"Arabic", "Balochi", "English", "Gujarati", "Hindi", "Indo-Aryan", "Marathi", "Marwari",
                            "Munda", "Panjabi", "Persian", "Portuguese", "Sanskrit", "Sindhi", "Siraiki"}


def test_the_newer_links_say_who_made_them():
    """Link_Source: the works that support a link, then the version of Claude that made it; for a second form, the book.

    A loan whose source word Jambu lacks has no link, so it names nobody; its reason cites the work.
    """
    bibliography = (ROOT / "cldf/sources.bib").read_text(encoding="utf-8")
    cited = set()
    for package, (stem, *_) in PACKAGES.items():
        if stem not in CITED:
            continue
        reasons = {link["Entry_Key"]: f"{link['Same_Word']}; {link['Why_Borrowed']}" for link in links(package)}
        for row in rows(stem):
            address = row[1] or row[12].removeprefix("id:")
            if row[11]:
                assert row[15] == row[7]
            elif address:
                *works, version = row[15].split(";")
                assert version == "claude-opus-5-6"
                assert ["platts1884" in row[15], "mcgregor" in row[15]] == [
                    bool(re.search(rf"{work} pp?\.", reasons[row[10]])) for work in ("Platts", "McGregor")]
                assert (f"CDIAL[{address.split('-')[0]}]" in works) == address[:1].isdigit()
                cited |= {work.split("[")[0] for work in row[15].split(";")}
            else:
                assert not row[15]
    assert cited == {"CDIAL", "claude-opus-5-6", "dedr", "grierson-lsi1928", "jukes1900jatki", "mcgregor", "platts1884"}
    assert all(re.search(rf"^@\w+\{{{re.escape(key)},$", bibliography, re.M) for key in cited)
    # bādal 'cloud' is a loan from Hindi: Turner says so (11567), and Platts has the Hindi word.
    assert entry("junejoprem1994thar:basic:21:sindhi:2")[15] == "CDIAL[11567];platts1884[p. 119];claude-opus-5-6"


def test_links_added_or_corrected_later_say_so_too():
    """later-links.csv names the links of the older sources that are newer than the sources, and what they were before."""
    later = {line["Entry_Key"]: line for line in table("data/other/forms/raw_data/sindh_batch_2026/later-links.csv")}
    named = {row[10]: row for stem in set(STEMS) - CITED for row in rows(stem) if len(row) != 15}
    unlinked = {key for key in later if not key.startswith("zubair:")} - set(named)
    assert set(named) <= set(later) and len(unlinked) == 5
    for key in unlinked:  # loans whose source word Jambu lacks
        assert "loanword" in entry(key)[14].split() and not entry(key)[12]
    for key, row in named.items():
        lender = [tag.removeprefix("loan:") for tag in row[14].split() if tag.startswith("loan:")]
        assert len(row) == 16 and row[15].split(";")[-1] == later[key]["Version"] == "claude-opus-5-6"
        assert "<".join([row[1] or row[12].removeprefix("id:"), *lender]) not in ("", later[key]["Before"])
    # The l of Kachchhi jalṇū 'to hold' goes back to ll, as in Sindhi jhalaṇu; a single l would be r.
    assert (named["rohra1966kachi:364:2"][1], later["rohra1966kachi:364:2"]["Before"]) == ("5351-2", "5351")
    assert entry("grainger1980sind:21:22")[15] == "CDIAL[9455];dbia[p. 62];claude-opus-5-6"


def test_learned_sanskrit_words_name_their_source_word():
    """A word learned from Sanskrit hangs on the entry of its source word: sūryōdaya on sūra, paradēśa on paradēśa."""
    def bare(word):  # without the accents, which make ś an s as well
        return re.sub("[\u0300\u0301]", "", unicodedata.normalize("NFD", word)).strip("*-, ").lower()

    heads = {number: bare(word) for number, word in entries_of_turner().items()}
    learned = {key: row for key, row in installed().items() if "loan:Sanskrit" in row[14].split() and row[12]}
    assert len(learned) > 350
    # dānapuṇya 'charity' is the one compound that hangs on its second member.
    assert learned.pop("neela1977halai:371:7")[2] == "danpun"
    for row in learned.values():
        source = bare(re.search(r"learned word from Sanskrit ([^ :;]+)", row[9])[1])
        assert source[:2] == heads[row[12].removeprefix("id:")][:2], row


def test_gujarati_words_in_kachchhi_are_loans():
    """Kachchhi and Sindhi have r or ṛ for an old l between vowels, so ḷ shows a word from Gujarati."""
    halai = [row for row in rows("20261231-neela-halai") if "ḷ" in row[2]]
    inherited = {row[10].split(":", 1)[1] for row in halai if row[1]}
    # 'half', 'small' and, marked uncertain, 'trunk' have it for ḍ or ṛ.
    assert len(halai) > 90 and inherited == {"315:7", "375:6", "369:21"}
    hair = entry("neela1977halai:418:24:2")
    assert hair[2:4] == ["waḷ", "hair"] and {"loanword", "loan:Gujarati"} <= set(hair[14].split())
    assert hair[9].endswith("Gujarati vāḷ: has ḷ, where Kachchhi has r or ṛ in inherited words")
    assert entry("rohra1966kachi:405:22")[1] == "11572"  # var 'hair', the Kachchhi word


def test_the_survey_of_1980():
    survey = [row for row in rows("20261231-grainger-sind")]
    assert {row[0] for row in survey} == {
        "S", "srk", "thar", "Marw", "G", "kachi_koli", "parkari_koli", "WK", "od", "bagri_fatehabad", "vaghri", "Sansi",
        "Bal", "Brahui"}
    # A word that several places share is one row with all their dialects.
    eye = entry("grainger1980sind:1:2")
    assert eye[1:4] == ["43", "ʌkhᶦ", "eye"] and eye[14].count("dialect:S:") == 2
    # Item 56 is headed "sand" like item 55, but every answer is a word for stone.
    stones = [row for row in survey if row[10].split(":")[1] == "56"]
    assert len(stones) > 15 and {row[3] for row in stones} == {"stone"}
    assert {row[3] for row in survey if row[10].split(":")[1] == "55"} == {"sand"}
    # Verbs were asked as "he takes"; the row has the verb alone, its note the whole answer.
    take = entry("grainger1980sind:107:16")
    assert take[1:4] == ["4236-3", "gehe", "to take"] and take[6] == "Asked as “he takes”: “o gehe pɪla” (Shikarpur)."
    assert entry("grainger1980sind:1:22")[1] == "d1159"  # Brahui xan 'eye'


def test_a_word_stands_under_the_same_section_in_every_list():
    """Turner's entries have sections, one for each form of a word; all modern words for 'star' are in 5798-4."""
    for meaning, section in (("star", "5798-4"), ("four", "4655-2"), ("one", "2462-2")):
        entries = {row[1] for row in installed().values() if row[3] == meaning and row[1][:1].isdigit()}
        assert entries == {section}, meaning


def test_keri_mango_may_come_from_munda():
    """As Jambu explains the word in other languages: Munda first, the caper bush (Turner 2805) second."""
    mango = entry("grainger1980sind:79:19")
    assert mango[0:4] == ["vaghri", "", "keri", "mango"]
    assert mango[14].split()[-3:] == ["loanword", "loan:Munda", "uncertain"] and "Turner 2805 karīra" in mango[9]


def test_the_linguistic_survey_adds_what_jambu_did_not_have():
    audit = sys.modules["sindh_sources"].read_jsonl(RAW / "grierson_sindhi_1919/grierson-sindhi-audit.jsonl")
    had = [item for item in audit if item["status"].startswith("in Jambu from")]
    assert len(had) == 439  # the standard column, which the comparative vocabulary of 1928 repeats
    assert {item["record"].rsplit(":", 1)[1] for item in had} <= {"standard", "lari", "kachchhi"}
    assert entry("grierson1919lsi8:list:1:lasi")[:4] == ["lasi", "2462-2", "hēkṛō", "one"]
    # Lari is a dialect of Sindhi, Lasi a language beside it.
    assert all("dialect:S:la:Lari" in row[14] for key, row in installed().items() if key.startswith("grierson1919lsi8:lari:"))
    # Odki dhū 'daughter' and ēk 'one' stand with Turner's words, and its stop is no implosive.
    assert [entry(f"grierson1922lsi11:list:{item}:odki")[1:3] for item in (1, 56, 85)] == [
        ["2462-2", "ēk"], ["6481", "dhū"], ["6766", "dhōṛ"]]


def test_khetrani_words_stand_where_turner_put_them():
    """Turner took his Khetrani words from the list in the Survey, so their entries are known."""
    def bare(word):
        return re.sub("[^a-z]", "", unicodedata.normalize("NFD", word.lower()))

    def words(meaning):
        return set(re.findall("[a-z]+", meaning.lower())) - {"to", "a", "the", "of", "be", "or", "in", "is"}

    with (ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as stream:
        turner = [(bare(row[2]), words(row[3]), row[1]) for row in csv.reader(stream) if row[0] == "khet"]
    compared = 0
    for key, row in installed().items():
        if key.startswith("grierson1919lsi8:khetrani:") and not row[11]:
            same = {number for form, meaning, number in turner if form == bare(row[2]) and meaning & words(row[3])}
            if same:
                compared += 1
                assert row[1].split("-")[0] in same, (row, same)
    assert compared == 60


def test_the_theses_on_kachchhi():
    audit = sys.modules["sindh_sources"].read_jsonl
    halai = Counter(item["status"] for item in audit(RAW / "neela_halai_1977/neela-halai-audit.jsonl"))
    assert halai == {"ingested": 2756, "not installed: the stem of an infinitive in the list": 388,
                     "not installed: a proper name": 8}
    # One printed entry with two words: poṛo 'lump of clay' and poṛo 'broad'.
    clay, broad = entry("neela1977halai:387:3"), entry("neela1977halai:387:3:2")
    assert (clay[2], clay[3], broad[2], broad[3], broad[1]) == ("poṛo", "lump of clay", "poṛo", "broad, wide", "8361")
    # Turner's Addenda put jalṇū 'to hold' under the second form of his entry, *jhall-.
    assert {row[1] for row in installed().values() if row[0] == "kcch" and row[3].startswith("to hold")} == {"5351-2"}
    # Turner has gharḍo 'old' only in his Addenda.
    assert entry("neela1977halai:342:9")[1:4] == ["4347a", "ghəḍpəṇ", "old age"]
    assert {row[0] for stem in ("20261231-neela-halai", "20261231-rohra-kachi") for row in rows(stem)} == {"kcch"}


def test_zadjali_is_complete_now():
    """The article has a list of 100 words; Jambu's old file has 65 rows from it and stays as it is."""
    typed = sys.modules["sindh_sources"].tabbed(RAW / "jahdhami_oman_2017/words.tsv")
    assert [item["Number"] for item in typed] == [str(number) for number in range(1, 101)]
    added = {row[10].split(":")[1] for row in rows("20261231-jahdhami-oman")}
    assert added == {item["Number"] for item in typed if not item["Older_Row"]} and len(added) == 34
    # The word that links Zadjali with Kholosi: old j is d in 'tongue'.
    assert entry("zadjali:44")[:4] == ["Zadj", "5228", "dim", "tongue"]


def test_jatki_of_sindh():
    jatki = rows("20261231-baloch-jatki")
    assert Counter(row[0] for row in jatki) == {"jatki_sindh": 122, "S": 8, "thar": 1}
    # An old s between vowels is z or δ, where Sindhi has h.
    meat = entry("baloch1990sindhi:30")
    assert (meat[1], meat[2], meat[3], meat[4]) == ("9982", "māz", "meat", "ماز")
    assert [row[1] for row in jatki if row[2] == "ɗaz"] == ["6227"]
    assert [row[1] for row in jatki if row[2] == "vīz"] == ["11616"]
    # ک is kh and ڪ is k, as in Sindhi.
    assert [(row[2], row[3]) for row in jatki if row[4] in ("کاڙو", "ڪِيني")] == [("kʰāṛō", "what?"), ("kīnē", "whither?")]


def test_the_word_list_of_the_ial_trust():
    words = rows("20270101-ial-swadesh")
    assert Counter(row[10].split(":")[1] for row in words) == {
        "balochi": 219, "punjabi": 252, "saraiki": 234, "marwari-n": 270, "sindhi": 232, "dhatki": 288,
        "kachi-koli": 247, "marwari-s": 256, "odki": 245, "parkari-koli": 251, "tharadari-koli": 233, "aer": 93}

    def read(key):
        return house(entry(f"ial2026swadesh:{key}"), "20270101-ial-swadesh")

    # ə ɪ ʊ are the short vowels and ɑ i u the long ones. In letters an unwritten short vowel is read a.
    assert [read(f"{name}:154") for name in ("marwari-n", "kachi-koli")] == ["samundar", "samū̃ɗar"]
    # Verbs of Aer stand in sentences like "he is eating"; the row has the participle.
    eat = entry("ial2026swadesh:aer:093")
    assert eat[1:4] == ["3865", "kʰɑto", "to eat"] and eat[6] == "The list has a sentence, “u kʰɑt̪o hoɛ”."
    # Two answers of Parkari stand in the column of Dhatki.
    assert entry("ial2026swadesh:parkari-koli:123")[3] == "to tell a lie"
    assert not {"ial2026swadesh:dhatki:123", "ial2026swadesh:dhatki:130"} & set(installed())
    # The letters and the phonetic spelling of one cell can hold two words.
    assert [entry(f"ial2026swadesh:balochi:057{rest}")[2] for rest in ("", ":2")] == ["ɾutəɡ", "ʤəɽ"]


def test_the_dictionary_of_lari_words():
    words = rows("20270101-junejo-lari-dictionary")
    assert all(row[0] == "S" and "dialect:S:la:Lari" in row[14].split() for row in words)
    assert {citation for row in words for citation in row[7].split(";")} == {
        f"junejo2008dictionary[p. {page}]" for page in range(32, 62)}
    # An entry with two spellings is a word and its second form.
    worry, second = entry("junejo2008dictionary:lari:33:2"), entry("junejo2008dictionary:lari:33:2:also")
    assert (worry[2], second[2], second[11]) == ("urkʰur", "urkur", worry[10])
    # The one place where the page has a vowel sign that the publisher's typed text lacks.
    assert entry("junejo2008dictionary:lari:33:7")[1:5] == ["831", "ulahaṇ", "to set (of the sun)", "اُلَهڻ"]


def test_the_speech_of_the_river():
    words = rows("20270101-raknai-river")
    typed = sys.modules["sindh_sources"].tabbed(RAW / "raknai_river_2007/words.tsv")
    assert len(typed) == len(words)
    # The book leaves most short vowels out. Where no dictionary has the word, its row says that they are a guess.
    guessed = {row[10] for row in words if "so they are a guess" in row[6]}
    assert guessed == {f"raknai2007:{item['Number']}" for item in typed if item["Vowels"] == "guessed"} and len(guessed) == 181
    # What the book names and nothing explains is listed beside the importer and not installed.
    left = sys.modules["sindh_sources"].tabbed(RAW / "raknai_river_2007/left-out.tsv")
    assert len(left) == 106 and {item["Chapter"] for item in left} <= {item["Chapter"] for item in typed}
    # A name of a list of fish is explained by a field guide, and its note says so.
    shark = entry("raknai2007:1327:147")
    assert shark[2:4] == ["pāɠās", "large shark, of more than 140 cm"] and "Bianchi 1985, p. 117, writes Paggas." in shark[6]
    # The one misprint that is corrected: ملين for ملس.
    assert entry("raknai2007:1325:52")[2:5] == ["milis", "camel's hair", "ملس"]


def test_the_book_on_thar():
    words = rows("20270101-junejo-prem-thar")
    typed = sys.modules["sindh_sources"].tabbed(RAW / "junejo_prem_thar_1994/words.tsv")
    assert Counter(row[0] for row in words) == {
        "S": 209, "thar": 703, "Marw": 211, "G": 187, "parkari_koli": 63, "lasi": 25, "kcch": 6}
    # A word that the book gives twice for one variety is one row, which cites both places.
    assert sum(row[7].count(";") for row in words) == len(typed) - len(words) == 29
    assert entry("junejoprem1994thar:basic:78:dhatki")[7] == (
        "junejoprem1994thar[p. 81, no. 78];junejoprem1994thar[p. 138, no. 268]")
    # The table of basic words: one meaning in Sindhi, Dhatki, Marwari and Gujarati.
    assert [entry(f"junejoprem1994thar:basic:169:{name}")[2] for name in ("sindhi", "dhatki", "marwari")] == ["ṭe", "ṭin", "tīn"]
    # An answer that belongs to another meaning keeps its own, and the note names the question.
    cat = entry("junejoprem1994thar:basic:25:gujarati")
    assert cat[2:4] == ["ɓilāṛī", "cat"] and cat[6].startswith("Given for 'cut'")
    guessed = [row for row in words if "so they are a guess" in row[6]]
    assert len(guessed) == sum(item["Vowels"] == "guessed" for item in typed) == 71
    left = sys.modules["sindh_sources"].tabbed(RAW / "junejo_prem_thar_1994/left-out.tsv")
    assert len(left) == 37 and all(item["Reason"] for item in left)


def test_thalhos_dictionary_of_lari():
    words = rows("20270101-thalho-lari")
    package = RAW / "thalho_lari_2019"
    typed = {f"thalho2019:{item['Number']}": item for item in sys.modules["sindh_sources"].tabbed(package / "words.tsv")}
    assert [row[10] for row in words] == list(typed)
    # Every page of the dictionary has words; one that stands on two pages with one meaning is one row.
    pages = {row[10]: re.findall(r"thalho2019\[p\. (\d+)\]", row[7]) for row in words}
    assert {int(page) for listed in pages.values() for page in listed} == set(range(25, 145))
    assert sum(len(listed) > 1 for listed in pages.values()) == 39
    # Whom the book names decides the dialect, and what the Jats say is Jatki.
    jats = {key for key, item in typed.items() if "Jats" in item["Speakers"]}
    assert jats == {row[10] for row in words if row[0] == "jatki_sindh"} and len(jats) == 18
    assert all(row[0] == "S" for row in words if row[10] not in jats)
    places = Counter(tag.split(":")[2] for row in words for tag in row[14].split() if tag.startswith("dialect:"))
    assert places == {"la": 1037, "thalho-jatki-coast": 18, "thalho-s-coast": 13, "thalho-s-rehri": 8}
    # The Jats say z for an old s between vowels, and have other pronouns than Sindhi.
    assert [entry(f"thalho2019:{number}")[1:4] for number in ("42:3", "26:6", "44:6")] == [
        ["2245", "ɓez", "sit!"], ["992", "año", "I"], ["5889", "atū̃", "you (singular)"]]
    # Where neither the book nor a dictionary has the short vowels, the row says that they are a guess.
    guessed = {row[10] for row in words if "so they are a guess" in row[6]}
    assert guessed == {key for key, item in typed.items() if item["Vowels"] == "guessed"} and len(guessed) == 154
    # Names of clans, rivers, places and people are not in.
    left = sys.modules["sindh_sources"].tabbed(package / "left-out.tsv")
    assert len(left) == 422 and all(item["What_It_Is"] for item in left)


@pytest.mark.parametrize("package, source, guesses, left_out, languages, places", [
    ("prem_utradi_1995", "prem1995utradi", 59, 3,
     {"S": 535, "Bal": 32, "Brahui": 31, "kcch": 12, "srk": 6},
     {"mewaram1910-upper-sind": 501, "la": 23, "memon-s-shikarpur": 13}),
    ("memon_shikarpur_1993", "memon1993shikarpur", 14, 13,
     {"S": 396, "thar": 8, "kcch": 5},
     {"memon-s-shikarpur": 354, "la": 24, "mewaram1910-upper-sind": 20, "brohi-thar-thari": 8, "brohi-s-machki": 4,
      "brohi-s-jaghdali": 4, "baloch-s-kohistan": 4, "brohi-s-firaki": 4}),
    ("meghwar_dhatki_2022", "meghwar2022dhatki", 10, 14,
     {"thar": 221, "kcch": 28, "parkari_koli": 10, "S": 3}, {"brohi-thar-thari": 2, "la": 3}),
    ("meghwar_dhatki_2008", "meghwar2008dhatki", 2, 13, {"thar": 77}, {}),
    ("piyasi_thar_1995", "piyasi1995thar", 0, 6,
     {"thar": 172, "Marw": 104, "parkari_koli": 5}, {"brohi-thar-thari": 66}),
    ("allana_gujar_2001", "allana2001gujar", 0, 7,
     {"jatki_sindh": 31, "S": 29, "Zadj": 29, "lasi": 26}, {"baloch-s-kohistan": 29, "allana-zadj-jadgali": 29}),
])
def test_books_and_articles_of_several_varieties(package, source, guesses, left_out, languages, places):
    words = rows(PACKAGES[package][0])
    typed = {f"{source}:{item['Number']}": item for item in sys.modules["sindh_sources"].tabbed(RAW / package / "words.tsv")}
    assert [row[10] for row in words] == list(typed)
    # Whom the book names decides the language and the dialect.
    assert Counter(row[0] for row in words) == languages
    assert Counter(tag.split(":")[2] for row in words for tag in row[14].split() if tag.startswith("dialect:")) == places
    guessed = {row[10] for row in words if "so they are a guess" in row[6]}
    assert guessed == {key for key, item in typed.items() if item["Vowels"] == "guessed"} and len(guessed) == guesses
    left = sys.modules["sindh_sources"].tabbed(RAW / package / "left-out.tsv")
    assert len(left) == left_out and all(item["What_It_Is"] for item in left)


def test_what_sets_northern_sindhi_apart():
    def word(key):
        return entry(key)[1:4]

    # It keeps the r of old tr and dr, and says 'I shall …' with -m.
    assert word("prem1995utradi:31:1") == ["8265", "puṭr", "son"]
    assert word("memon1993shikarpur:39:1") == ["8265", "puṭru", "son"]
    assert word("memon1993shikarpur:39:16") == ["11387", "vāḍʰr", "leather rope"]
    assert word("memon1993shikarpur:53:1") == ["2534", "īndum", "I shall come"]
    # Balochi and Brahui have such words from their neighbours. Three words of Brahui are its own, from Dravidian.
    others = [row for row in rows("20270102-prem-utradi") if row[0] in ("Bal", "Brahui")]
    assert {row[2]: row[1] for row in others if row[1]} == {"bare": "d5270", "kaniŋg": "d1957", "der": "d5151"}
    assert Counter("loanword" in row[14].split() for row in others if not row[1]) == {True: 46, False: 14}


def test_meghwar_corrects_the_list_of_1994():
    """Each correction names the word that the book of 1994 has at that number, and that word stays as it was."""
    printed = {}
    for row in rows("20270101-junejo-prem-thar"):
        number = re.fullmatch(r"junejoprem1994thar:basic:(\d+):dhatki(?::\d+)?", row[10])
        if number:
            printed.setdefault(int(number[1]), set()).add(row[2])
    words = rows("20270102-meghwar-dhatki")
    corrected = {}
    for row in words:
        note = re.search(r"Corrects no\. (\d+) of the list in Junejo and Prem 1994, (?!whose|which)(.+?)\.(?: |$)", row[6])
        if note:
            corrected[row[10]] = int(note[1])
            assert set(note[2].split(" and ")) == printed[int(note[1])] and row[2] not in printed[int(note[1])], row[10]
    assert len(corrected) == 77 and sum("1994, which has it too" in row[6] for row in words) == 5
    # 'Child' is ɓāḷ in Dhatki, not ɓāḷo.
    assert entry("meghwar2022dhatki:159:1")[1:4] == ["9216", "ɓāḷ", "child"]


def test_the_article_of_2008_adds_to_the_one_of_2022():
    words = rows("20270102-meghwar-dhatki-2008")
    # A word is in only once: no row repeats the form and the sense of one of 2022.
    dhatki = {(row[2], row[3]) for row in rows("20270102-meghwar-dhatki") if row[0] == "thar"}
    assert not {(row[2], row[3]) for row in words} & dhatki
    # The library's text has no page numbers, so a row cites the part of the article.
    assert entry("meghwar2008dhatki:4:11")[7] == "meghwar2008dhatki[on Grierson's third sample]"
    # Dhatki keeps tr and s, which Sindhi has lost in ṭūhu 'colocynth'.
    assert entry("meghwar2008dhatki:5:10")[1:4] == ["5993", "turūs", "colocynth"]


def test_allanas_sentences():
    words = rows("20270102-allana-sentences")
    sentences = Counter()
    for row in words:
        quoted = re.match(r"In (.+?')(?:\.|$| The| Printed)", row[6])
        for sentence in quoted[1].split("; ") if quoted else []:
            said, meaning = re.fullmatch(r"(.+?) '(.+?)'", sentence).groups()
            assert row[2] in said.rstrip("?").split(), row[10]
            sentences[row[0], said] += 1
    # Nine sentences in each of four varieties; every word of them has a row, but for three that are not clear.
    assert Counter(language for language, _ in sentences) == {"jatki_sindh": 9, "S": 9, "Zadj": 9, "lasi": 9}
    assert all(count == len([word for word in said.rstrip("?").split() if word != "…"])
               for (_, said), count in sentences.items())
    assert sum("…" in said for _, said in sentences) == 3
    # The sign of the present tense is to in Jatki, Kohistani and Lasi, as tʰo in Sindhi, and so in Jadgali.
    assert [(row[0], row[1]) for row in words if row[2] == "so"] == [("Zadj", "13768")]


def test_piyasis_sentences():
    sentences, words = Counter(), rows("20270102-piyasi-thar")
    for row in words:
        quoted = re.match(r"(?:The essay names no single dialect for it\. )?In (.+? ‘.+?’)(?=\.(?: [A-Z]|$))", row[6])
        for sentence in quoted[1].split("’; ") if quoted else []:
            said = re.fullmatch(r"(.+?) ‘(.+?)’?", sentence)[1]
            assert re.search(rf"(?<!\S){re.escape(row[2])}(?!\S)", re.sub("[,.!?…]", "", said)), (row[10], said)
            sentences[row[0], "brohi-thar-thari" in row[14], said] += len(row[2].split())
    # Every word of the 54 sentences has a row, but for three names and a word that is not clear.
    assert Counter(language for language, *_ in sentences) == {"thar": 31, "Marw": 22, "parkari_koli": 1}
    unread = {word for (language, thari, said), _ in sentences.items() for word in re.sub("[,.!?…]", "", said).split()
              if not any(word in row[2].split() for row in words)}
    assert unread == {"māṛɓo", "murdʰar", "śiv"}
    # The words for the sounds of Thari stand beside the Sindhi ones.
    beside = [row for row in words if "Given beside Sindhi" in row[6]]
    assert len(beside) == 31 and all("dialect:thar:brohi-thar-thari:Thari" in row[14] for row in beside)
    # Two sources have Dhatki words for the colocynth, and both keep the s of Sanskrit trapusa.
    assert [entry(key)[1:3] for key in ("piyasi1995thar:84:2", "meghwar2008dhatki:5:10")] == [["5993", "tos"], ["5993", "turūs"]]


def test_new_languages_are_placed():
    languages = {item["ID"]: item for item in table("cldf/languages.csv")}
    for name in NEW_LANGUAGES:
        assert languages[name]["Latitude"] and languages[name]["Longitude"] and languages[name]["Clade"]
    assert {languages[name]["Clade"] for name in ("lasi", "memoni", "jatki_sindh", "S", "kcch")} == {"Sindhic"}
    # Glottolog has no entry for the Jatki of Sindh.
    assert [name for name in sorted(NEW_LANGUAGES) if not languages[name]["Glottocode"]] == ["jatki_sindh"]


def test_inherited_words_can_stay_inherited():
    """The build turns every link from outside the Indo-Aryan clades to an Indo-Aryan entry into a loan."""
    import ast

    tree = ast.parse((ROOT / "unify_cldf.py").read_text(encoding="utf-8"))
    clades = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and getattr(node.targets[0], "id", "") == "INDO_ARYAN_CLADES")
    languages = {item["ID"]: item["Clade"] for item in table("cldf/languages.csv")}
    inherited = {row[0] for row in installed().values() if row[1][:1].isdigit() and "loanword" not in row[14].split()}
    assert {languages[name] for name in inherited} <= set(clades)
    assert languages["Sansi"] == "Punjabic"
    assert {item["Clade"] for item in table("cldf/dialects.csv") if item["Language_ID"] == "Sansi"} == {"Punjabic"}
