import csv
import glob
import importlib.util
import io
import os
import sys
import unicodedata
from pathlib import Path

from segments.tokenizer import Tokenizer

DATA_DIR = Path(__file__).parents[1]
sys.path.insert(0, str(DATA_DIR))

from utils import mapping
import form_corrections
import make_cldf
import source_meta


STRAND_SCRIPT = DATA_DIR / "data/other/forms/raw_data/strand.py"
STRAND_SPEC = importlib.util.spec_from_file_location("strand_profile_source", STRAND_SCRIPT)
assert STRAND_SPEC and STRAND_SPEC.loader
strand_source = importlib.util.module_from_spec(STRAND_SPEC)
STRAND_SPEC.loader.exec_module(strand_source)


# These imports already supply a canonical CLTS/IPA column alongside the source
# transcription, so routing them through a Jambu source-orthography profile
# would discard upstream analysis rather than add normalization.
EXCLUDED_FILES = {
    "20260813-tagin-puroik.csv",
}

CHECKED_PROFILE_FILES = {
    "orissa-munda": ["20261231-orissa-munda.csv"],
    "odia-tribal": [("20261231-odia-tribal.csv", {"AdivasiOriya", "Bhunjia", "Gondi", "NDu", "Or", "Sadri"}),
                    ("20270101-odia-tribal-courses.csv", {"Bhatri", "Bhunjia", "Gondi", "NDu", "Or", "Sadri"})],
    "odia-tribal-sounds": [(name, {
        "Koya", "Kui", "Kurux", "Kuwi", "gt", "gu", "ho", "ju", "kh", "mu", "re", "so"})
        for name in ("20261231-odia-tribal.csv", "20270101-odia-tribal-courses.csv")],
    "olchiki-santali": [("20270101-odia-tribal-courses.csv", {"sa"})],
    "osada-turi": ["20261231-osada-turi.csv"],
    "mohan-nihali": ["20261231-mohan-nihali.csv"],
    "desilva-vedda": ["20261231-desilva-vedda.csv"],
    "parker-ceylon": ["20270101-parker-ceylon.csv"],
    "sunny-yasin": ["20270101-sunny-yasin.csv"],
    "munshi-srinagar": ["20270101-munshi-srinagar.csv"],
    "biddulph-nager": ["20270101-biddulph-nager.csv"],
    "biddulph-khowar": [("20270101-biddulph-hindukush.csv", {"Kho", "Kt", "Yid"})],
    "biddulph-torwali": [("20270101-biddulph-hindukush.csv", {"Tor", "Bshk"})],
    "biddulph-shina": [("20270101-biddulph-hindukush.csv", {"Sh", "Chil", "Gowro", "Gaw"})],
    "gazetteers-indo-aryan": [("20270102-balochistan-gazetteers.csv", {"khet", "lasi", "S", "srk"})],
    "gazetteers-pashto": [("20270102-balochistan-gazetteers.csv", {"Bal", "Brahui", "Psht", "wne"})],
    "lorimer-yasin": ["20270101-lorimer-yasin.csv"],
    "zarubin-yasin": ["20270101-zarubin-yasin.csv"],
    "hayward-burushaski": [("20270102-hayward-dardistan.csv", {"Bur"})],
    "hayward-shina": [("20270102-hayward-dardistan.csv", {"Sh"})],
    "hayward-khowar": [("20270102-hayward-dardistan.csv", {"Kho", "Wkh", "Shgh"})],
    "kobayashi-kherwarian": ["20261231-kobayashi-kherwarian.csv"],
    "nagaraja-korku": ["20261231-nagaraja-korku.csv"],
    "mahapatra-gta": ["20261231-mahapatra-gta.csv"],
    "minegishi-santali": ["20261231-minegishi-santali.csv"],
    "campbell-santali": ["20261231-campbell-santali.csv"],
    "majhi-santali": ["20270102-majhi-santali.csv"],
    "bhaduri-mundari": ["20261231-bhaduri-mundari.csv"],
    "burrows-ho": ["20261231-burrows-ho.csv"],
    "ramamurti-sora": ["20270101-ramamurti-sora.csv"],
    "tickell-ho": ["20270101-tickell-ho.csv"],
    "mla-sora": ["20261231-donegan-stampe-sora.csv"],
    "mla-gutob": ["20261231-donegan-stampe-gutob.csv"],
    "mla-korku": ["20261231-donegan-stampe-korku.csv"],
    "mla-juang": ["20261231-donegan-stampe-juang.csv"],
    "mla-remo": ["20261231-donegan-stampe-remo.csv"],
    # The Gtaʔ dictionary is left out here: its j-spellings are converted from their Phonemic form.
    "munda-living": [f"20261231-{name}-living.csv" for name in ("gutob", "remo", "ho", "sora", "korku")],
    "santali-living": ["20261231-santali-living.csv"],
    "peterson-kharia": ["20261231-peterson-kharia.csv"],
    "carter-sinhala": ["20261231-carter-sinhala.csv"],
    "pts-pali": ["20261231-pts-pali.csv"],
    "sheth-ddsa": ["20260914-sheth.csv", "20260914-sheth-sanskrit.csv"],
    "jukes-jatki": ["20261231-jukes-jatki.csv"],
    "mewaram-sindhi": ["20261231-mewaram-sindhi.csv"],
    "kholosi-source": ["20220913-kholosi.csv"],
    "sil-ho": ["20260914-sil-ho.csv"],
    "sil-bhumij": ["20260914-sil-bhumij.csv"],
    "sil-dhurwa-2021": ["20260914-sil-dhurwa.csv"],
    "zoller-2023": ["20260913-zoller-linguistic-data.csv"],
    "house": [
        "20220913-dhivehi.csv", "20220913-gawri.csv",
        "20220913-khetrani.csv", "20220913-konkani.csv",
        "20220913-kundalshahi.csv", "20220913-kvari.csv", "20220913-zadjali.csv",
        "20230403-arora.csv", "20230519-punjabi.csv", "20230524-sindhic.csv",
        "20230705-pashai.csv", "20260726-paranavitana-sigiri.csv",
        "20260813-wolf-kota.csv",
        ("20220913-kalkoti.csv", {"Phal"}),
    ],
    "tulpule-old-marathi": ["20260810-tulpule-old-marathi.csv", "20270101-tulpule-old-marathi-rest.csv"],
    # The Kalkoti file carries its own source transcription plus four comparanda
    # in other languages that the build keeps on the preservation profile, so
    # each set is checked against the profile it is actually routed through.
    "kalkoti": [("20220913-kalkoti.csv", {"Kalk"}),
                ("20260825-hultman-kalkoti.csv", {"Kalk"})],
    "drasi": ["20260725-drasi.csv"],
    "yoshioka": ["20260726-yoshioka-eastern-burushaski.csv"],
    "gandhari": ["20260805-gandhari-org.csv", "20270101-gandhari-by-meaning.csv"],
    "kullui": ["20260813-kullui-org.csv"],
    "toda": ["20260813-bhaskararao-toda.csv"],
    "rabha": ["20260813-rabha.csv"],
    "yamphu": ["20260813-yamphu.csv"],
    "eastern-magar": ["20260813-eastern-magar.csv"],
    "western-tamang": ["20260813-western-tamang.csv"],
    "humla": ["20260813-humla.csv"],
    "gurung": ["20260813-gurung.csv"],
    "dotyali": ["20260813-dotyali.csv"],
    "kudiya": ["20260813-kudiya.csv"],
    "brahui": ["20260813-ali-kobayashi-brahui.csv"],
    "emeneau-brahui": ["20260819-emeneau-brahui-1997.csv"],
    "southworth-marathi": ["20260818-southworth-marathi.csv"],
    "hajong-survey": ["20260813-hajong.csv"],
    "santali-cluster": ["20260813-santali-cluster.csv"],
    "sampang": ["20260813-sampang.csv"],
    "mewahang": ["20260813-mewahang.csv"],
    "chhulung": ["20260813-chhulung.csv"],
    "magahi-survey": ["20260813-magahi.csv"],
    "ghatage": ["20260817-ghatage-marati-kasargod.csv"],
    "vaagri": ["20220913-vaagri.csv"],
    "nihali": [
        "20260817-mundlay-nihali.csv",
        "20260817-nagaraja-nihali-wiktionary.csv",
        "20260817-nihali-database-bhattacharya.csv",
    ],
    "nihali-konow": ["20260817-nihali-database-konow.csv"],
    "badaga-hockings": ["20260818-hockings-badaga.csv"],
    "nured": ["20260818-nured-org.csv"],
    "buddruss-grangali": ["20260819-buddruss-grangali.csv"],
    "buddruss-waigali": ["20260824-buddruss-waigali.csv"],
    "buddruss-wama": ["20260824-buddruss-wama.csv"],
    "buddruss-shina": ["20260828-buddruss-shina-raetsel.csv"],
    "merriam-reconstruction": ["20260718-merriam-dravidian-db.csv"],
    "pinnow-munda": ["20260828-pinnow-munda.csv"],
    "munda-proto-kherwarian": ["20260828-munda-proto-kherwarian.csv"],
    "zide-sora-juray": ["20260828-zide-sora-juray.csv"],
    "bhattacharya-bonda": ["20260828-bhattacharya-bonda.csv"],
    "bahl-korwa": ["20260828-bahl-korwa.csv"],
    "pinnow-juang": ["20260828-pinnow-juang.csv"],
    "sil-irula": ["20260828-sil-nilgiri-irula.csv"],
    "sil-kurumba-2012": ["20260828-sil-kurumba.csv"],
    "sil-northern-dhule-bhils": ["20260829-sil-northern-dhule-bhils.csv"],
    "sil-noira": ["20260829-sil-noira.csv"],
    "sil-adi": ["20260829-sil-adi.csv"],
    "sil-gadaba": ["20260828-sil-mudhili-gadaba.csv"],
    "sil-jaunsari": ["20260828-sil-jaunsari.csv"],
    "sil-bareli-pauri": ["20260828-sil-bareli-pauri.csv"],
    "sil-nimadi": ["20260828-sil-nimadi.csv"],
    "sil-malvi": ["20260828-sil-malvi.csv"],
    "sil-dogri": ["20260828-sil-dogri.csv"],
    "sil-lahul": ["20260828-sil-lahul.csv"],
    # Volume 4 is the newly decoded legacy-font source covered here. The older
    # volume-2 rehabilitation predates this exhaustive profile fixture.
    "ssnp": ["20260828-ssnp04.csv"],
    "sil-pahari-pothwari": ["20260828-sil-pahari-pothwari.csv"],
    "sil-haryanvi": ["20260828-sil-haryanvi.csv"],
    "sil-western-tharu": ["20230530-tharu2.csv"],
    "sil-koya-literal": ["20260828-sil-koya.csv"],
    "sil-kullu": ["20260828-sil-kullu.csv"],
    "sil-bagheli": ["20260828-sil-bagheli.csv"],
    "sil-korwa-kodaku": ["20260828-sil-korwa-kodaku.csv"],
    "sil-amri-karbi": ["20260828-sil-amri-karbi.csv"],
    "sil-bishnupriya": ["20260828-sil-bishnupriya.csv"],
    "sil-meitei": ["20260828-sil-meitei.csv"],
    "sil-bangladesh": [
        "20260828-sil-war-jaintia.csv",
        "20260828-sil-kuki-chin-bangladesh.csv",
    ],
    "kusunda-aaley-bodt": ["20260901-aaley-bodt-kusunda.csv"],
    "kusunda-watters": ["20260901-watters-kusunda.csv"],
    "kusunda-gipan": ["20260901-aaley-kusunda-gipan.csv"],
    "cheung-ediv": [(
        "20261025-cheung-ediv.csv",
        {"Asht", "Bakht", "Bal", "Bashk", "Gazic", "Gil", "Gur", "Ishk", "JHam", "Kavir", "Khuns",
         "Kumz", "Kurd", "Lasg", "Lur", "Maz", "Mj", "Natz", "Nayin", "Orm", "Oss", "Par", "Pers",
         "Psht", "Rosh", "Sang", "Sangs", "Sar", "Semn", "Shgh", "Shmz", "Siv", "Soic", "SorkhA",
         "Taj", "Tal", "Tati", "Vafsi", "Wj", "Wkh", "X", "Yazgh", "Yghn", "Yid", "Zaza", "ZorYzd",
         "wne"},
    )],
}
# The second part of Sheth's dictionary: its compounds, verb forms and articles of many senses.
CHECKED_PROFILE_FILES["sheth-ddsa"] += ["20261231-sheth-complex.csv", "20261231-sheth-complex-sanskrit.csv"]
# VanBik 2009 keeps the spelling of each language, so one file goes through nine profiles.
CHECKED_PROFILE_FILES.update({profile: [("20270101-vanbik-kuki-chin.csv", languages)] for profile, languages in {
    "vanbik-lai": {"HakhaChin", "FalamChin", "ThadoChin"}, "vanbik-mizo": {"Mizo", "PaiteChin"},
    "vanbik-tedim": {"TedimChin"}, "vanbik-mara": {"MaraChin"}, "vanbik-sizang": {"SizangChin"},
    "vanbik-mindat-cho": {"MindatCho"}, "vanbik-asho": {"AshoChin"}, "vanbik-khumi": {"KhumiChin"},
    "vanbik-ipa": {"DaaiChin", "KaangChin", "MatuChin", "Pangkhua"}}.items()})


def convert(profile: str, value: str) -> str:
    tokenizer = Tokenizer(f"conversion/{profile}.txt")
    return unicodedata.normalize(
        "NFC",
        tokenizer(unicodedata.normalize("NFC", value), column="IPA")
        .replace(" ", "")
        .replace("#", " "),
    )


def test_every_installed_source_has_an_explicit_sound_profile():
    import source_meta
    meta = source_meta.load()
    profiles = {
        os.path.splitext(os.path.basename(path))[0]
        for path in glob.glob("conversion/*.txt")
    }
    for path in sorted(glob.glob("data/other/forms/*.csv")):
        basename = os.path.basename(path)
        if basename in EXCLUDED_FILES:
            continue
        with open(path, encoding="utf-8", newline="") as stream:
            first_row = next(csv.reader(stream), None)
        if first_row is None:
            # The historical Schmidt placeholder is empty, but its later replacement uses the
            # same filename key and is explicitly registered below.
            assert mapping["schmidt"] == "schmidt-kashmiri"
            continue
        key = os.path.splitext(basename)[0].split("-")[1]
        source_key = first_row[7].split("[", 1)[0]
        configured, convert = meta.transcription(source_key, path, first_row[0])
        if configured is not None:
            assert configured in profiles, f"{basename} has no configured sound profile"
            continue
        if meta.transcription_rule(source_key, path, first_row[0]).get('convert') is False:
            continue
        if source_key in {"regmi2017angika", "chalise2014majhi", "bhat1971koraga", "census2002orissa"}:
            profile = {"regmi2017angika":"selected-angika", "chalise2014majhi":"selected-majhi", "bhat1971koraga":"selected-koraga", "census2002orissa":"selected-orissa"}[source_key]
        elif source_key in {"shackle", "shackle-auto"}:
            profile = "cdial"
        elif source_key == "liljegren-hindukush":
            profile = "liljegren-hindukush"
        elif source_key == "zoller2023":
            profile = "zoller-2023"
        elif source_key == "buddruss-waigali1992":
            profile = "buddruss-waigali"
        elif source_key == "buddruss-wama2006":
            profile = "buddruss-wama"
        elif source_key == "herin2012domari":
            profile = "domari-aleppo"
        elif source_key == "woods2019halbi":
            profile = "halbi-woods"
        elif source_key == "buddruss-shina1996":
            profile = "buddruss-shina"
        elif source_key == "rezaibaghbidi2003zargari":
            profile = "zargari"
        elif source_key in {"varghese-mathew2015idukki", "varghese2015palakkad"}:
            # both SIL India Appendix B3 wordlists share one survey-IPA profile
            profile = "sil-survey"
        elif source_key == "ernest-oleary-kelsall2018irula":
            profile = "sil-irula"
        elif source_key == "blairetal2012kurumba":
            profile = "sil-kurumba-2012"
        elif source_key == "watters2013northerndhule":
            profile = "sil-northern-dhule-bhils"
        elif source_key == "varghesekumar2015noira":
            profile = "sil-noira"
        elif source_key == "padung-sako2015adi":
            profile = "sil-adi"
        elif source_key == "varenkamp2024ho":
            profile = "sil-ho"
        elif source_key == "baileymaggard2015bhumij":
            profile = "sil-bhumij"
        elif source_key == "josephmichael2021dhurwa":
            profile = "sil-dhurwa-2021"
        elif source_key == "sheth1923":
            profile = "sheth-ddsa"
        elif source_key == "adimathara2019mudhili":
            profile = "sil-gadaba"
        elif source_key == "john2008jaunsari":
            profile = "sil-jaunsari"
        elif source_key == "varkey-vunnamatla2018bareli":
            profile = "sil-bareli-pauri"
        elif source_key == "vunnamatla-john-samuvel2012nimadi":
            profile = "sil-nimadi"
        elif source_key == "varghese-john-samuel2009malvi":
            profile = "sil-malvi"
        elif source_key == "brightbill-turner2007dogri":
            profile = "sil-dogri"
        elif source_key == "chamberlain-chamberlain2019lahul":
            profile = "sil-lahul"
        elif source_key == "hallberg1992pashto":
            profile = "ssnp"
        elif source_key == "lothers-lothers2010pahari":
            profile = "sil-pahari-pothwari"
        elif source_key == "webster2024haryanvi":
            profile = "sil-haryanvi"
        elif source_key == "webster":
            profile = "sil-western-tharu"
        elif source_key == "devagnanavaram-et-al2021koya":
            profile = "sil-koya"
        elif source_key == "blair2021kullu":
            profile = "sil-kullu"
        elif source_key == "koshy2022bagheli":
            profile = "sil-bagheli"
        elif source_key == "behera2022korwakodaku":
            profile = "sil-korwa-kodaku"
        elif source_key == "abraham-daimary2021amrikarbi":
            profile = "sil-amri-karbi"
        elif source_key == "behera2021desia":
            profile = "sil-desia"
        elif source_key == "stahl2021korku":
            profile = "sil-korku"
        elif source_key == "blair-george2012kondadora":
            profile = "sil-konda-dora"
        elif source_key == "mathew-chamberlain2022bonda-didayi":
            profile = "sil-bonda-didayi"
        elif source_key == "mathew2022bonda-further":
            profile = "sil-bonda-further"
        elif source_key == "hugoniot-polster-ahmad-rajan2023easterngujari":
            profile = "sil-eastern-gujari"
        elif source_key == "kim-kim2008bishnupriya":
            profile = "sil-bishnupriya"
        elif source_key == "kim-kim2008meitei":
            profile = "sil-meitei"
        elif source_key in {
            "brightbill-kim-kim2007warjaintia",
            "kim-roy-sangma2011kukichin",
        }:
            profile = "sil-bangladesh"
        elif source_key == "kondakov2011koch":
            # Tibeto-Burman survey IPA: same house conventions plus tone marks and ̚
            profile = "sil-koch"
        elif source_key == "kim-ahmad-kim-sangma2011kurux":
            profile = "sil-kurux"
        elif source_key in {
            "kim-ahmad-kim-sangma2011kochbd", "kim-kim-sangma2012garo", "kim-kim-sangma-ahmad2011tripura",
        }:
            profile = "sil-bangladesh"
        elif source_key == "abraham-sako-kinny-zeliang2018":
            # Same Western Arunachal survey-IPA convention as Abraham & Sako's
            # later Tagin/Puroik report; keep source IPA in Phonemic and convert
            # only the display form.
            profile = "tagin-puroik"
        elif source_key == "aaley-bodt2020kusunda":
            profile = "kusunda-aaley-bodt"
        elif source_key == "watters2006kusunda":
            profile = "kusunda-watters"
        elif source_key == "aaley2021kusundagipan":
            profile = "kusunda-gipan"
        elif source_key == "cheung2007ediv":
            # Old/Middle Iranian rows keep their transliteration; modern rows (YAML
            # `languages:`) use the Cheung display profile.
            profile = "cheung-ediv"
        else:
            profile = mapping.get(key, key)
        assert profile in profiles, f"{basename} has no sound profile"


def test_preservation_profile_repairs_only_known_legacy_notation():
    assert convert("house", "iⁿdо̄li") == "iⁿdōli"
    assert convert("house", "ic̣ī") == "iʦ̣ī"
    # plain h after a stop is aspiration in the house-routed IAST sources (ASPIRATE_H)
    assert convert("house", "nat̪he") == "natʰe"
    # Paranavitana's Sigiri glossary: a comma read for the dot below, and the letter read twice
    assert convert("house", "abaranņa") == "abaraṇa" and convert("house", "kakuļayu") == "kakuḷayu"
    assert convert("house", "-abi (obl.)") == "-abi (obl.)"


def test_new_source_profiles_cover_source_specific_transcription():
    assert convert("kusunda-aaley-bodt", "ɐ̃ː.ʤi") == "ɐ̄̃ji"
    assert convert("kusunda-aaley-bodt", "mʲɛ̰kʰ") == "mʸɛ̰kʰ"
    assert convert("kusunda-aaley-bodt", "d̪əj.ʤiː") == "dəyjī"
    assert convert("kusunda-watters", "əraχ") == "ərax"
    assert convert("kusunda-watters", "n̩") == "n̩"
    assert convert("kusunda-gipan", "əmbyak") == "əmbyak"
    assert convert("kusunda-gipan", "khaṅgu") == "kʰaŋgu"
    assert convert("merriam-reconstruction", "kaṭ-/kaḍ-") == "kaṭ-/kaḍ-"
    assert convert("merriam-reconstruction", "agáḍ-") == "agáḍ-"
    assert convert("pinnow-munda", "(ə-)ˈlʔuːd-ən") == "(ə-)ˈlʔūd-ən"
    assert convert("pinnow-munda", "ɔr- (ɔɽ-?) (C-F)") == "ɔr- (ɔṛ-?) (C-F)"
    assert convert("munda-proto-kherwarian", "*(a-)pì/ɛ̀") == "*(a-)pì/ɛ̀"
    assert convert("munda-proto-kherwarian", "*sɛ̀da(ɛ)") == "*sɛ̀da(ɛ)"
    assert convert("zide-sora-juray", "ʌb-ʌsin-") == "ʌb-ʌsin-"
    assert convert("zide-sora-juray", "R-lʌŋ") == "R-lʌŋ"
    assert convert("bhattacharya-bonda", "a?a?") == "aʔaʔ"
    assert convert("bahl-korwa", "gũːgiaː-kin") == "gū̃giā-kin"
    assert convert("pinnow-juang", "ɔ[b]ɽɔg-") == "ɔ[b]ṛɔg-"
    assert convert("ghatage", "tã:ŋkɨ") == "tā̃ŋkɨ"
    assert convert("ghatage", "pɛ:ṇṭɛ") == "pɛ̄ṇṭɛ"
    assert convert("ghatage", "goṭṭe") == "goṭṭe"
    assert convert("ghatage", "ǰagrutɛ") == "jāgrutɛ"
    assert convert("southworth-marathi", "phaḷ") == "pʰaḷ"
    assert convert("southworth-marathi", "āi") == "āī"
    assert convert("southworth-marathi", "māṇḍi") == "māṇḍī"
    assert convert("southworth-marathi", "niṭ") == "nīṭ"
    assert convert("southworth-marathi", "bāḷant(iṇ)") == "bāḷant(īṇ)"
    assert convert("southworth-marathi", "ḍokə") == "ḍoka"
    assert convert("southworth-marathi", "buṭṭ@") == "buṭṭā"
    assert convert("emeneau-brahui", "bēg̲h̲-") == "bēɣ-"
    assert convert("emeneau-brahui", "hōg̲h̲-") == "hōɣ-"
    assert convert("emeneau-brahui", "taṛifing") == "taṛifing"
    assert convert("ghatage", "tilače te:lɨ") == "tilāce tēlɨ"
    assert convert("vaagri", "iga:ri") == "igāri"
    assert convert("vaagri", "iJaḷbiJaḷ") == "ijaḷbijaḷ"
    assert convert("vaagri", "ašna:y") == "aśnāy"
    assert convert("vaagri", "phu:k") == "pʰūk"
    assert convert("vaagri", "ũ:ṭɨ") == "ū̃ṭɨ"
    assert convert("vaagri", "o:Rɨ") == "ōʀɨ"
    assert convert("lsi", "tʃʰiː") == "cʰī"
    assert convert("lsi", "pʰʌn̪tʃʰ") == "pʰancʰ"
    assert convert("lsi", "prʌː¹²") == "prā¹²"
    assert convert("nihali", "caːgo") == "cāgo"
    assert convert("nihali", "ãːpo") == "ā̃po"
    assert convert("nihali", "dhāblā") == "dʰāblā"
    assert convert("nihali", "aɖɖo") == "aḍḍo"
    assert convert("nihali", "aᵑgarako") == "aŋgarako"  # Bhattacharya's ᵑ is his ṅ (aᵑga)
    assert convert("nihali", "ičhā") == "icʰā"
    assert convert("nihali", "cacǔko") == "cacuko"
    assert convert("nihali", "ápa") == "ápa"  # Mundlay's stress is kept
    assert convert("nihali", "ʈoːl") == "ṭōl"
    # Konow follows the Linguistic Survey: ch is c, chh is cʰ; his ē/ō are kept as printed
    assert convert("nihali-konow", "charāw-kēɖinī") == "carāv-kēḍinī"
    assert convert("nihali-konow", "chhirī") == "cʰirī"
    assert convert("nihali-konow", "mēŋgē") == "mēŋgē"
    assert convert("drasi", "ó:ʃ") == "ṓś"
    assert convert("drasi", "ʧhúp") == "cʰúp"
    assert convert("yoshioka", "aabáad") == "ābā̂d"
    assert convert("yoshioka", "aaqhér") == "āqʰér"
    assert convert("gandhari", "aṭ́hi") == "aṭṭʰi"
    assert convert("gandhari", "maj̄a") == "majja"
    assert convert("gandhari", "kiṣ̄a") == "kiṣṇa"
    assert convert("kullui", "dzʰaɽna") == "ʣʰāṛnā"
    assert convert("kullui", "rɔng") == "rɔŋg"
    assert convert("toda", "aḏïyi ïḏ") == "aḏɨyi ɨḏ"
    assert convert("toda", "teːsts̱") == "tēsts̱"
    # Kondakov writes ɑ for the only a-vowel of Koch and Rabha
    assert convert("rabha", "kɑ́n") == convert("sil-koch", "kɑ́n") == "kán"
    assert convert("rabha", "kɑnɡɑnd͡ʒi") == convert("sil-koch", "kɑnɡɑnd͡ʒi") == "kanganji"
    assert convert("rabha", "tʃ̑ɑskɑm") == convert("sil-koch", "t͡ʃɑskɑm") == "caskam"
    assert convert("yamphu", "dʒʌɾa") == "jarā"
    assert convert("yamphu", "tsʌŋak̚") == "ʦaŋāk̚"
    assert convert("sampang", "tˢʰʌ̃wara") == "ʦʰãvārā"
    assert convert("sampang", "pʌmtᶳʱu") == "pamcʰu"
    assert convert("sampang", "dᶽʰara") == "jʰārā"
    assert convert("mewahang", "tˢʰebruŋwa") == "ʦʰebruŋvā"
    assert convert("mewahang", "mimtᶳʰa") == "mimcʰā"
    assert convert("mewahang", "pɨ:ʔma") == "pɨ̄ʔmā"
    assert convert("chhulung", "dzʰarak") == "ʣʰarak"
    assert convert("chhulung", "ŋa?lasi") == "ŋaʔlasi"
    assert convert("chhulung", "hərd̪i") == "hərdi"
    assert convert("magahi-survey", "kəpar") == "kapār"
    assert convert("magahi-survey", "jʰãɽa") == "jʰā̃ṛā"
    assert convert("magahi-survey", "pʰut̺əl") == "pʰutal"
    assert convert("eastern-magar", "midʒaŋ") == "mijāŋ"
    assert convert("eastern-magar", "tuk̚tʃʲo") == "tuk̚cʸo"
    assert convert("western-tamang", "dʑiu") == "jiu"
    assert convert("western-tamang", "tɕⁱam") == "cⁱām"
    assert convert("western-tamang", "ʔa:tɕabel") == "ʔācābel"
    assert convert("humla", "tsʲʰerwa") == "ʦʸʰerva"
    assert convert("humla", "tɻ̥a") == "tr̥a"
    assert convert("gurung", "mõɾaa") == "mõrā"
    assert convert("gurung", "tʃʰʲaa") == "cʰʸā"
    assert convert("dotyali", "tʃʰɑti") == "cʰāti"
    assert convert("dotyali", "kɑ̃ɖɑ̃") == "kā̃ḍā̃"
    assert convert("kudiya", "tʃaɭu") == "caḷu"
    assert convert("kudiya", "maᶚe") == "maṛ̆e"
    assert convert("brahui", "zunḍ-ing") == "zunḍ-ing"
    assert convert("brahui", "ḍʰāḍarī") == "ḍʰāḍarī"
    assert convert("badaga-hockings", "Eḍeka:ḍu") == "Eḍekāḍu"
    assert convert("badaga-hockings", "ka:ḷu") == "kāḷu"
    assert convert("nured", "ačẽ́") == "acẽ́"
    assert convert("nured", "puṇḍrë́/-í") == "puṇḍrë́/-í"
    assert convert("buddruss-grangali", "cōr") == "ʦōr"
    assert convert("buddruss-grangali", "čar") == "car"
    assert convert("buddruss-grangali", "ãc̣") == "ãʦ̣"
    assert convert("buddruss-grangali", "kaširə") == "kaśirə"
    assert convert("buddruss-grangali", "goā́t") == "goā́t"
    assert convert("buddruss-grangali", "naṅacə́") == "naŋaʦə́"
    assert convert("buddruss-grangali", "brəṣpā̃re") == "brəṣpā̃re"
    assert convert("buddruss-waigali", "čipičipun'i") == "cipicipun'i"
    assert convert("buddruss-waigali", "ǰentab'ār") == "jentab'ār"
    assert convert("buddruss-waigali", "šüwal'a") == "śüval'a"
    assert convert("buddruss-wama", "cima-karā") == "ʦima-karā"
    assert convert("buddruss-wama", "čital") == "cital"
    assert convert("buddruss-wama", "žatə̄rə") == "źatə̄rə"
    assert convert("magar-2024", "sṳm") == "sṳm"
    assert convert("pyangaun-newar", "ṳ") == "ṳ"
    assert convert("tagin-puroik", "ʃĕandəkhau") == "śeandəkʰau"
    assert convert("rajasthani", "ʂɐgɭaji") == "ṣagḷāyī"
    assert convert("markodi", "nakʰːam") == "nakkʰam"
    assert convert("strand", "uː") == "ū"
    assert convert("sil-irula", "muɲʤi") == "muñjī"
    assert convert("sil-irula", "t̪ʌlɛ") == "talɛ"
    assert convert("sil-irula", "kʌɖlʌɪ kʌɪ") == "kaḍlai kai"
    assert convert("sil-kurumba-2012", "su:rjʌn") == "sūryan"
    assert convert("sil-kurumba-2012", "ku:rʌ'") == "kūra'"
    assert convert("sil-kurumba-2012", "aɽɽja") == "āṛṛyā"
    assert convert("sil-kurumba-2012", "aβɨ palliɣe") == "āβɨ pāllīɣe"
    assert convert("sil-kurumba-2012", "na':") == "nā':"
    assert convert("sil-northern-dhule-bhils", "ɖil") == "ḍil"
    assert convert("sil-northern-dhule-bhils", "tʃju") == "cyu"
    # aspiration: plain h after a voiceless stop or affricate, ɦ after a voiced stop
    assert convert("sil-northern-dhule-bhils", "t̪s̪hoʈipʌr-ɖahaɖu") == "ʦʰoṭipar-ḍāhāḍu"
    assert convert("sil-northern-dhule-bhils", "kʌlɪχ") == "kalix"
    assert convert("sil-noira", "tʃʌvi") == "cavi"
    assert convert("sil-noira", "ɑːkhɔ") == "ākʰɔ"
    assert convert("sil-noira", "oʔõ") == "oʔõ"
    assert convert("sil-adi", "t̪aləŋ") == "taləŋ"
    assert convert("sil-adi", "dʒadʒi") == "jaji"
    assert convert("sil-adi", "jaːɾi") == "yāri"
    assert convert("sil-adi", "d̪oːmɯɾ") == "dōmur"
    assert convert("sil-adi", "huupe?") == "huupe"
    assert convert("sil-adi", "kapə?") == "kapə"  # the question mark is a doubt
    assert convert("sil-amri-karbi", "kʌ̆tʃɾeŋ") == "kăcreŋ"
    assert convert("sil-amri-karbi", "dʒʌ̆ŋ") == "jăŋ"
    assert convert("sil-gadaba", "kʌɳɖu") == "kaṇḍu"
    assert convert("sil-gadaba", "t̪ʌlːu") == "tallu"
    assert convert("sil-gadaba", "mʌⁱgabulːu") == "maigabullu"
    assert convert("sil-jaunsari", "çʌɾiɾ") == "śarir"
    assert convert("sil-jaunsari", "d̪ant̪") == "dant"
    assert convert("sil-jaunsari", "jɛ dʒɛ") == "yɛ jɛ"
    assert convert("sil-bareli-pauri", "bɦuklu tʃe, bɦuklu hʌtɔ̪") == "bʰūklū ce, bʰūklū hatɔ"
    assert convert("sil-bareli-pauri", "pats̪[") == "paʦ["
    assert convert("sil-bareli-pauri", "βid̪zʌ̪we") == "βīʣave"
    assert convert("sil-nimadi", "bʱuklʌgi, bʱuklʌgti̪tʰ̪i") == "bʰūklagi, bʰūklagtitʰi"
    assert convert("sil-nimadi", "sʌBhi") == "sabʰi"
    assert convert("sil-nimadi", "sʌbⁱ") == "sabi"
    assert convert("sil-malvi", "kʰʌⁱlo, ɠʰajlijo") == "kʰailo, gʰaylīyo"
    assert convert("sil-malvi", "vʌdʒʌndɑ̻ɾ") == "vajandār"
    assert convert("sil-malvi", "mʌtʃːi") == "maccī"
    assert convert("sil-dogri", "d͡ʒɪsɘm") == "jisam"
    assert convert("sil-dogri", "t͡ʃɪʈːə") == "ciṭṭa"
    assert convert("sil-dogri", "teɾkman, indɾadʰənʊʃ") == "terkman, īndradʰanuś"
    assert convert("sil-lahul", "ɾəɳdʒ.kɾiɳdʒ") == "rəṇjkriṇj"
    assert convert("sil-lahul", "ŋɐʒɐtshʌmtʃe") == "ŋaźaʦʰamce"
    assert convert("sil-lahul", "k̚ t̪ɐ") == "k̚ ta"
    assert convert("sil-bishnupriya", "dʰiɾɛ dʰiɾɛ") == "dʰīrɛ dʰīrɛ"
    assert convert("sil-bishnupriya", "tʃãd") == "cãd"
    assert convert("sil-bishnupriya", "mou̯") == "mou̯"
    assert convert("sil-meitei", "nɔːŋthɐːŋkupːɐʔ") == "nɔ̄ŋtʰāŋkuppaʔ"
    assert convert("sil-meitei", "laŋʃoi̯") == "laŋśoi̯"
    assert convert("sil-meitei", "ʐʑ") == "źj"
    assert convert("sil-bangladesh", "tʃɨnoŋ") == "cɨnoŋ"
    assert convert("sil-bangladesh", "kʰɔɲ") == "kʰɔñ"
    assert convert("sil-bangladesh", "kiʃprĩ") == "kiśprĩ"
    assert convert("sil-bangladesh", "əthɔu̯") == "ətʰɔu̯"
    assert convert("sil-western-tharu", "tʌɾʌi + ja") == "taraī + yā"
    assert convert("sil-western-tharu", "pʌtʰːʌɾ") == "pattʰar"
    assert convert("sil-western-tharu", "tʌĩ") == "taī̃"


def test_munda_profiles_give_each_source_its_own_letters():
    """Capitals differ from file to file of the Munda Lexical Archive, and j is /j/ or /dʒ/."""
    for profile, source, house in [
        ("orissa-munda", "paDa:utan honko", "paḍāutan honko"),
        ("orissa-munda", "ruMgO", "ruŋgɔ"),
        ("orissa-munda", "lag?", "lagʔ"),
        ("orissa-munda", "arjM`", "arjñ"),
        ("orissa-munda", "u?phe", "uʔpʰe"),
        ("orissa-munda", "che:ne:", "cēnē"),  # its own chapter has /ceNe/: ch is the plain c
        ("osada-turi", "jaṅ kaṭu", "jaŋ kaṭu"),
        ("odia-tribal-sounds", "malaṁ", "mɔlɔŋ"),  # Ho 'forehead', moloŋ in the other sources
        ("odia-tribal-sounds", "gulāṁbuï", "gulaṁbui"),  # the nasal before t, d, c, j, p, b stays open
        ("odia-tribal-sounds", "rāṁ ri’tāṁg", "raŋ riʔtaŋg"),
        ("odia-tribal-sounds", "r̥ṅkub", "ruŋkub"),
        ("odia-tribal", "kʰaṇ-kʰaṇ", "kʰaṇ-kʰaṇ"),
        ("odia-tribal", "saṁgawārī", "saṁgavārī"),
        ("odia-tribal", "sān pïusī", "sān piusī"),
        ("olchiki-santali", "ṭʰẽgṛi jaṅ", "ṭʰẽgṛi jaŋ"),
        ("olchiki-santali", "kạṭup’", "kəṭup'"),
        ("olchiki-santali", "ḍạ̃ḍa", "ḍə̃ḍa"),
        ("olchiki-santali", "jʰapṭaw", "jʰapṭav"),
        ("osada-turi", "boˀ", "boʔ"),
        ("kobayashi-kherwarian", "guɳˈɖɛ", "guṇḍɛ"),
        ("kobayashi-kherwarian", "muːʧʰ", "mūcʰ"),
        ("kobayashi-kherwarian", "apaˈrob˺", "aparob'"),
        ("nagaraja-korku", "kheʈikaːma-iʈhaːc", "kʰeṭikāma-iṭʰāc"),
        ("mahapatra-gta", "biŋ.biŋ", "biŋ-biŋ"),
        ("mahapatra-gta", "=ci", "-ci"),
        ("minegishi-santali", "seṃdra", "seṁdra"),
        ("minegishi-santali", "rẽgec˺", "rẽgec'"),
        ("minegishi-santali", "jarwa", "jarva"),
        ("campbell-santali", "ạ̃ṛic̓", "ə̃ṛic'"),
        ("campbell-santali", "ḍhiṅkạ", "ḍʰiŋkə"),
        ("campbell-santali", "ńãwạ̃i", "ñãvə̃i"),
        ("majhi-santali", "cāpaa", "capɔ"),  # Campbell's capo
        ("majhi-santali", "nạ̃tu", "nə̃tu"),
        ("majhi-santali", "kiriñāḥ", "kiriñak'"),
        ("majhi-santali", "māṇḍiāw", "maṇḍiav"),
        ("bhaduri-mundari", "chhaṭ-paṭāo", "cʰaṭ-paṭāo"),
        ("bhaduri-mundari", "ā̃chal", "ā̃cal"),
        ("bhaduri-mundari", "āingā", "āiŋgā"),
        ("bhaduri-mundari", "ārā'", "ārāʔ"),
        ("bhaduri-mundari", "ākid'", "ākid'"),
        ("bhaduri-mundari", "biswās", "bisvās"),
        ("burrows-ho", "chánḍu", "cānḍu"),
        ("burrows-ho", "chimtang", "cimtaŋ"),
        ("burrows-ho", "siiṇ", "siĩ"),
        ("burrows-ho", "engá", "eŋgā"),
        # Barred j is /j/ and plain j is /y/; a ring marks a checked sound, or the flap of 'dog'.
        ("ramamurti-sora", "ˈɟaːŋ-ən", "jāŋ-ən"),
        ("ramamurti-sora", "jaːŋ-ən", "yāŋ-ən"),
        ("ramamurti-sora", "ˈtʊdʊˑd̥-ən", "tuduˑd'-ən"),
        ("ramamurti-sora", "soːd̥-ən", "sōṛ-ən"),
        ("ramamurti-sora", "büd-", "bɨd-"),
        # Tickell writes as an Englishman hears: oo is /u/, u is /a/, and ȳ is /ai/.
        ("tickell-ho", "booroo", "būrū"),
        ("tickell-ho", "sukám", "sakām"),
        ("tickell-ho", "mȳoom", "maiūm"),
        ("tickell-ho", "hattoo", "hatū"),
        ("tickell-ho", "kwid", "kvid"),
        ("mla-sora", "J[An][r]Am", "ñənrəm"),
        ("mla-sora", "yar-DoG", "yar-ḍoŋ"),
        ("mla-gutob", "me'n", "meʔn"),
        ("mla-gutob", "bolia.bolia loTei", "bolia-bolia loṭei"),
        ("mla-korku", "pota'", "potaʔ"),
        ("mla-korku", "rukho", "rukʰo"),
        ("mla-korku", "tuGan", "tuŋan"),
        ("mla-juang", "baitaLu", "baitaḷu"),
        ("mla-juang", "Debena bOrsO", "ḍebena bɔrsɔ"),
        ("mla-remo", "urai~", "uraĩ"),
        ("mla-remo", "jur=gA=ta", "jur-gə-ta"),
        ("munda-living", "kiɽaʔ ʤati", "kiṛaʔ jati"),
        ("munda-living", "ɟaŋ", "jaŋ"),
        ("munda-living", "kuɖ̚", "kuḍ'"),
        ("munda-living", "rowa", "rova"),
        ("santali-living", "hɑ̃ɽu", "hãṛu"),
        ("peterson-kharia", "boɖhay", "boḍʰay"),
        ("peterson-kharia", "suruˀb", "suruʔb"),
        ("peterson-kharia", "jawab", "javab"),
    ]:
        assert convert(profile, source) == house, (profile, source)


def test_new_profiles_cover_every_installed_source_form():
    root = Path("data/other/forms")
    settings = source_meta.load()
    corrections = form_corrections.load()
    for profile, filenames in CHECKED_PROFILE_FILES.items():
        tokenizer = Tokenizer(f"conversion/{profile}.txt")
        for entry in filenames:
            filename, languages = entry if isinstance(entry, tuple) else (entry, None)
            with (root / filename).open(encoding="utf-8", newline="") as stream:
                for row_number, row in enumerate(csv.reader(stream), 1):
                    if languages is not None and row[0] not in languages:
                        continue
                    # Convert the column that the build converts.
                    rule = settings.transcription_rule(row[7].split(";")[0].split("[")[0], root / filename, row[0]) or {}
                    column = 5 if rule.get("input") == "phonemic" and row[5] else 2
                    # A corrected word is converted in its corrected spelling.
                    correction = corrections.get(row[10]) if len(row) > 10 else None
                    if correction and correction.new_form and row[column] == correction.form:
                        row[column] = correction.new_form
                    source = unicodedata.normalize("NFC", row[column])
                    # The build makes a row of each alternant between commas.
                    key = row[7].split(";")[0].split("[")[0]
                    if settings.flag(key, "forms", "split_alternates", True) is not False:
                        source = source.replace(",", "")
                    result = tokenizer(source, column="IPA")
                    assert ("�" in result) == ("�" in source), (
                        filename,
                        row_number,
                        source,
                        result,
                    )


def test_every_build_routed_form_converts_without_replacement(monkeypatch):
    """Exercise the exact routing and preprocessing used by the complete CLDF build."""
    monkeypatch.setattr(make_cldf, "tqdm", lambda iterable, **_kwargs: iterable)
    files = [
        DATA_DIR / "data/cdial/cdial.csv",
        DATA_DIR / "data/munda/forms.csv",
        DATA_DIR / "data/dedr/dedr_new.csv",
        DATA_DIR / "data/dedr/pdr.csv",
        *sorted((DATA_DIR / "data/other/forms").glob("*.csv")),
        DATA_DIR / "data/dbia/forms.csv",
    ]
    param_counter = {}
    converted = 0
    for file_number, path in enumerate(files):
        errors = io.StringIO()
        _, stats = make_cldf.parse_file(
            str(path.relative_to(DATA_DIR)),
            errors,
            file_num=file_number,
            param_counter=param_counter,
        )
        assert not errors.getvalue(), (path.name, errors.getvalue().splitlines()[:10])
        converted += stats["for_conversion"]

    # Guard against a path-selection mistake turning this into a vacuous test.
    assert converted > 500_000


def test_every_build_routed_parameter_converts_without_replacement():
    checked = 0
    with Path("data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            headword = (
                row[1]
                .replace("ˊ", "́")
                .replace("`", "̀")
                .replace(" --", "-")
                .replace("-- ", "-")
                .strip(".,;-: ")
                .replace("<? >", "")
                .lower()
                .replace("˜", "̃")
                .split(",", 1)[0]
                .strip()
            )
            if " " in headword or "˚" in headword:
                continue
            result = make_cldf.convertors["cdial"](
                headword.strip("-123456,;"), column="IPA"
            )
            assert "�" not in result, ("cdial", row[0], headword, result)
            checked += 1

    aliases = {"extensions_ia": "cdial", "strand3": "strand"}
    for path in sorted(Path("data/other/params").glob("*.csv")):
        raw_name = path.stem
        convertible = raw_name in make_cldf.convertors or raw_name in aliases
        profile = aliases.get(raw_name, raw_name)
        if not convertible:
            continue
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                value = row[2]
                if profile == "strand":
                    if row[1] in {"PNur", "PA"}:
                        value = "*" + value
                    value = value.replace("′", "ʹ").replace("-", "")
                result = make_cldf.convertors[profile](
                    value.strip("-123456,;"), column="IPA"
                )
                assert "�" not in result, (path.name, row[0], value, result)
                checked += 1

    assert checked > 17_000


def test_strand_phonemic_profile_covers_every_legacy_form():
    tokenizer = Tokenizer("data/other/forms/ipa/strand.txt")
    for filename in ("20220913-strand.csv", "20220913-strand2.csv"):
        path = Path("data/other/forms") / filename
        with path.open(encoding="utf-8", newline="") as stream:
            for row_number, row in enumerate(csv.reader(stream), 1):
                source = strand_source.normalize_legacy_stress(row[2])
                result = tokenizer(source, column="IPA")
                assert "�" not in result, (filename, row_number, source, result)
                assert "�" not in row[5], (filename, row_number, row[5])


def test_sound_profiles_have_unique_graphemes():
    for path in sorted(Path("conversion").glob("*.txt")):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream, delimiter="\t"))
        graphemes = [row[0] for row in rows[1:] if row]
        assert len(graphemes) == len(set(graphemes)), path.name


def test_installed_form_inputs_have_no_replacement_characters():
    paths = [
        Path("data/cdial/cdial.csv"),
        Path("data/munda/forms.csv"),
        Path("data/dedr/dedr_new.csv"),
        Path("data/dedr/pdr.csv"),
        *sorted(Path("data/other/forms").glob("*.csv")),
        Path("data/dbia/forms.csv"),
    ]
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            for row_number, row in enumerate(csv.reader(stream), 1):
                assert all("�" not in value for value in row), (path.name, row_number, row)


def test_legacy_survey_placeholders_and_ocr_intrusions_are_not_forms():
    with Path("data/other/forms/20230521-rajasthani.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rajasthani = list(csv.reader(stream))
    assert all(row[2].casefold() != "no entry" for row in rajasthani)
    assert all(not (row[2].startswith("(") and row[2].endswith(")")) for row in rajasthani)
    small_axe = next(
        row for row in rajasthani
        if row[0] == "mewati_akera" and row[2] == "tʃãʈja" and row[3] == "axe"
    )
    assert (small_axe[2], small_axe[6]) == ("tʃãʈja", "(small)")

    with Path("data/other/forms/20230517-chattisgarhi.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        chattisgarhi = list(csv.reader(stream))
    assert any(row[2] == "ɐnɐ̆̃" for row in chattisgarhi)
    assert all("another" not in row[2] for row in chattisgarhi)


def test_lsi_profile_covers_every_upstream_phonemic_form():
    tokenizer = Tokenizer("conversion/lsi.txt")
    path = Path("data/other/forms/20260813-grierson-lsi.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        for row_number, row in enumerate(csv.reader(stream), 1):
            source = unicodedata.normalize("NFC", row[5])
            result = tokenizer(source, column="IPA")
            assert "�" not in result, (row_number, source, result)


def test_every_profile_writes_the_cdial_house_transcription():
    """Vowel quality unreinterpreted, length as a macron, Indological consonants: every profile
    agrees with conversion/cdial.txt on its output alphabet (profile_policy.py)."""
    import profile_policy

    findings = profile_policy.audit(profile_policy.source_inventory())
    assert findings == {}, {name: rows[:5] for name, rows in findings.items()}


def test_pahari_pothwari_long_aspirated_affricate():
    tokenizer = Tokenizer('conversion/sil-pahari-pothwari.txt')
    assert tokenizer('mʌčʰˑi', column='IPA').replace(' ', '') == 'maccʰī'
    assert tokenizer('ʌčʰˑa', column='IPA').replace(' ', '') == 'accʰā'


def test_a_front_rounded_vowel_is_no_glide():
    """These lists write [y] for the vowel of German "über"; the glide is j there."""
    assert convert("liljegren-hindukush", "syri") == "süri"
    assert convert("liljegren-hindukush", "dyː") == "dṻ"
    assert convert("liljegren-hindukush", "jɛk") == "yɛk"
    assert convert("tagin-puroik", "rygijo") == "rügiyo"
    assert convert("sil-lahul", "jyl") == "yül"
    assert convert("north-gorkha", "ʃy") == "śü"


def test_a_plain_j_is_the_affricate_where_y_is_the_glide():
    """The survey prints ǰ in "tongue" and y in "moon" (SSNP 3, pp. 212 and 260); the word lists type j for ǰ."""
    assert convert("ssnp", "jib") == "jīb"
    assert convert("ssnp", "yun") == "yūn"
    assert convert("ssnp", "pʌnj") == "panj"
    assert convert("torwali-student", "ji:b") == "jīb"
    assert convert("torwali-student", "yun") == "yun"
    assert convert("weinreich-domaaki", "jon") == "jon"
    assert convert("sil-dhurwa-2021", "jaʈi") == convert("sil-dhurwa-2021", "dʒaʈi") == "jāṭī"


def test_house_policy_examples():
    import profile_policy as pp

    assert pp.house_output("ə", "a") == "ə"
    assert pp.house_output("ʌ", "a") == "ʌ"
    assert pp.house_output("a", "ā") == "a"
    assert pp.house_output("ɪ", "i") == "ɪ"
    assert pp.house_output("ã", "ā̃") == "ã"
    assert pp.house_output("aː", "aa", {"a": "a"}) == "ā"
    assert pp.house_output("ʌː", "ā", {"ʌ": "ʌ"}) == "ā"
    assert pp.house_output("ɛː", "ē", {"ɛ": "ɛ"}) == "ɛ̄"
    assert pp.house_output("kː", "k", {"k": "k"}) == "kk"
    assert pp.house_output("kʰː", "kʰ", {"kʰ": "kʰ"}) == "kkʰ"
    assert pp.house_output("tʃ", "č") == "c"
    assert pp.house_output("ʒ", "ž") == "ź"
    assert pp.house_output("ʱ", "h") == "ʰ"
    assert pp.house_output("bʱ", "bh") == "bʰ"
    assert pp.house_output("w", "w") == "v"
    assert pp.house_output("ṅ", "ṅ") == "ŋ"
    # the dotted letters are the retroflex affricates, so a palatal one cannot have them
    assert pp.house_output("tɕ", "ʦ̣") == "c"
    assert pp.house_output("d͡ʑʰ", "ʣ̣ʰ") == "jʰ"
    assert pp.house_output("tɕʰː", "ʦ̣ʰ", {"tɕʰ": "cʰ"}) == "ccʰ"
    assert pp.house_output("ʈʂʰ", "ʦ̣ʰ") == "ʦ̣ʰ"
    # source orthography with non-house marks is the profile author's call
    assert pp.house_output("â", "ā") == "ā"
    assert pp.house_output("ü", "ɨ") == "ɨ"


def test_literal_colon_is_not_inferred_as_ipa_length():
    import profile_policy
    assert ':' not in profile_policy.length_marks('cuj-asur')
    assert 'ː' in profile_policy.length_marks('cuj-asur')
    tokenizer = Tokenizer('conversion/cuj-asur.txt')
    assert tokenizer('aː', column='IPA').replace(' ', '') == 'ā'
    assert tokenizer('चाबा:', column='IPA').replace(' ', '') == 'चाबा:'
