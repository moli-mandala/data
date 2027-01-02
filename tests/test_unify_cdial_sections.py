import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from unify_cldf import (
    _REPLACED_BY,
    _ref_form,
    derivation_morpheme,
    derived_headword,
    ext_morpheme,
    is_derivation_section,
    load_section_headwords,
    section_flags,
    section_kind,
)


def test_generic_derivation_sections_are_tags_not_promoted_entries():
    assert is_derivation_section("Deriv. vbs")
    assert derivation_morpheme("Deriv. vbs") is None
    assert section_kind("Deriv. vbs") == (None, None, None)
    assert section_flags("Deriv. vbs") == ["derived"]


def test_only_a_whole_form_replaces_the_headword():
    def replacement(heading):
        return _ref_form(_REPLACED_BY.search(heading))

    assert replacement("replaced by MIA. <i>*nibhukka</i>- in") == "*nibhukka"
    assert replacement("Replaced by MIA. caus. form in -<i>āvēi</i> (see <smallcaps>chādana</smallcaps>-)") is None
    assert replacement("Replaced by MIA. formation from caus. st. (see <smallcaps>chādayati</smallcaps>¹) in -<i>āpana</i>-") is None


def test_derivation_sections_with_explicit_morphemes_remain_branches():
    label = "Deriv. adj. with -<i>la</i>-"
    assert derivation_morpheme(label) == "-la-"
    assert section_kind(label) == ("deriv-morph", "-la-", "ext:la")
    assert section_flags(label) == ["derived"]

    historical = "Deriv. with -<i>er</i>- &lt; -<i>a-tara</i>-"
    assert derivation_morpheme(historical) == "-er-"
    assert section_kind(historical) == ("deriv-morph", "-er-", "ext:er")


def derived(base, suffix):
    return derived_headword(base, suffix, "Indo-Aryan")


def test_a_derived_word_keeps_the_ending_of_its_verb_and_the_sounds_of_its_base():
    assert derived("drávati", "-ḍ-") == "*dravaḍati"
    assert derived("lipyátē", "-ṭṭ-") == "*lipyaṭṭatē"
    assert derived("vícinati", "-ḍa-") == "*vicinaḍati"
    assert derived("jā́ti", "-kk-") == "*jātikk-"
    assert derived("káṭu", "-kk-") == "*kaṭukk-"
    assert derived("kṓśa", "-ṭṭ-") == "*kōśaṭṭ-"
    assert derived("uccá", "-akka-") == "*uccakka-"
    assert derived("*laṭṭʰ", "-ḍ-") == "*laṭṭʰaḍ-"


def test_a_suffix_takes_the_place_of_aya():
    assert derived("piccáyati", "-kk-") == "*piccakkati"  # Hindi picaknā 'is pressed flat'
    assert derived("daráyati", "-al-") == "*daralati"
    assert derived("ḍáyatē", "-kk-") == "*ḍayakkatē"  # here -ay- belongs to the root


def test_a_derived_word_loses_the_last_consonant_of_its_base_as_prakrit_did():
    assert derived("hástin", "-l-") == "*hastil-"
    assert derived("váhas", "-ḍ-") == "*vahaḍ-"  # Prakrit vahaḍa
    assert derived("kakúd", "-ḍa-") == "*kakuḍa-"  # Prakrit kaüḍa
    assert derived("bálavant", "-kk-") == "*balavakk-"  # Kati balok
    assert derived("śyāyant", "-ḍ-") == "*śyāyantaḍ-"  # Kashmiri hạndurᵘ
    assert derived("nápāt", "-kk-") == "*napātakk-"
    assert derived("mātŕ̩", "-ḍ-") == "*mātr̩ḍ-"  # r̩ is a vowel


def test_a_causative_is_a_verb_in_apayati():
    assert section_kind("Caus.") == ("caus", "-āpaya-", "caus")
    causatives = {
        "cárati": "*carāpayati",  # Pali carāpēti, Hindi carānā
        "pacyátē": "*pacyāpayati", "jānā́ti": "*jānāpayati", "śr̩ṇṓti": "*śr̩ṇāpayati", "jā́grati": "*jāgrāpayati",
        "māráyati": "*mārāpayati", "*utsukya": "*utsukyāpayati", "pinaddʰa": "*pinaddʰāpayati", "*bōll": "*bōllāpayati",
    }
    assert {base: derived(base, "-āpaya-") for base in causatives} == causatives


def test_the_headwords_given_by_hand_belong_to_headings():
    with open("data/cdial/cdial.csv", newline="", encoding="utf-8") as handle:
        headings = {(row[1], row[8].partition(":")[2]) for row in csv.reader(handle)}
    with open("data/cdial/inferred-extensions.csv", newline="", encoding="utf-8") as handle:
        inferred = {(row["Parameter_ID"], f"-{row['Morpheme']}-") for row in csv.DictReader(handle)}
    sections = {(entry, section_kind(heading)[1]): heading for entry, heading in headings if section_kind(heading)[0]}
    given = load_section_headwords()
    assert not set(given) - set(sections) - inferred
    assert all(row["Headword"].startswith("*") and (row["Morpheme"] or row["Note"]) for row in given.values())
    # "With anal. -tt-" is no suffix: the consonant of the etymon itself is double
    doubled = {key for key, heading in sections.items() if re.match(r"(?i)with anal\.", heading)}
    assert doubled and not [key for key in doubled if key not in given or given[key]["Morpheme"]]


def test_no_suffix_is_inferred_from_an_ending_or_from_an_old_text():
    with open("data/cdial/inferred-extensions.csv", newline="", encoding="utf-8") as handle:
        inferred = {(row["Language_ID"], row["Original"]) for row in csv.DictReader(handle)}
    assert len(inferred) > 1000
    for word in [
        ("gir", "chudaka"),  # kṣudraka in Aśoka's inscription
        ("K", "muċarun"), ("Garh", "pilɔṇu"),  # causatives
        ("mag", "hakai"),  # Turner: -kh- remained in the emphatic verb
        ("Kt", "paŕ"),  # pāṇí
    ]:
        assert word not in inferred, word


def test_a_group_whose_origin_turner_doubts_is_uncertain():
    for heading in ("poss.", "or poss. &lt; *amaulya-,", "Here also prob", "Connexion, if any, with",
                    "Doubtful conn. with", "Relationship of these not clear with", "More doubtful are", "H →?"):
        assert section_flags(heading) == ["uncertain"], heading
    # possessive forms, and a doubt that a bracket casts on something else
    for heading in ("Possessive adj.", "with -<i>e</i>- (rather than any direct connexion with <i>x</i>)", "3."):
        assert "uncertain" not in section_flags(heading), heading


def test_with_morpheme_headers_are_extensions_only_for_pleonastic_suffixes():
    # Turner's "with -X-" phrasing of an extended stem, alongside "ext. -X-" and bare "-X-"
    assert ext_morpheme("ext. -<i>kk</i>-") == "-kk-"
    assert ext_morpheme("-<i>kk</i>-") == "-kk-"
    assert ext_morpheme("with -<i>ḍa</i>-") == "-ḍa-"
    assert ext_morpheme("With -<i>ll</i>-") == "-ll-"
    assert ext_morpheme("with anal. -<i>kk</i>-") == "-kk-"
    assert ext_morpheme("With unexpl. -<i>r</i>- (&lt; *pragāḍa- ?)") == "-r-"
    assert ext_morpheme("-<i>kk</i>- (?)") == "-kk-"
    assert section_kind("-<i>l</i>- or -<i>ll</i>-") == ("ext", "-l-", "ext:l")
    # sound substitutions, compounds, negations and non-pleonastic suffixes are not extensions
    assert ext_morpheme("With -<i>kk</i>- for -<i>tt</i>- (after MIA. type muccaï)") is None
    assert ext_morpheme("With -<i>r</i>- in place of -<i>ḍ</i>-") is None
    assert ext_morpheme("-<i>uḍa</i>- (&lt; *<smallcaps>kuḍa</smallcaps>-¹?") is None
    assert ext_morpheme("Without -<i>kka</i>-") is None
    assert ext_morpheme("with caus. suffix -<i>l</i>-") is None
    assert ext_morpheme("onom. with -<i>k</i>-, -<i>g</i>-") is None
    assert ext_morpheme("with -<i>ima</i>- after <smallcaps>paścimá</smallcaps>-") is None


def test_the_suffix_behind_ext_is_the_extension():
    # 9767 names a change of sounds first; the bracket at 13448 is about the headword
    assert ext_morpheme("Forms in which -<i>t</i>- &gt; -<i>l</i>-, or ext. -<i>ll</i>-") == "-ll-"
    assert ext_morpheme("<b>sukumāra-</b> [Perh. ← MIA. <i>suhuma</i>- with ext. -<i>la</i>-]") is None


def test_compiled_generic_derivatives_are_flattened_and_explicit_morphemes_are_not():
    with open("cldf/forms.csv", newline="", encoding="utf-8") as handle:
        forms = list(csv.DictReader(handle))
    by_id = {row["ID"]: row for row in forms}
    with open("cldf/edges.csv", newline="", encoding="utf-8") as handle:
        edges = list(csv.DictReader(handle))
    rank1 = {
        edge["Child_ID"]: edge
        for edge in edges
        if edge["Rank"] == "1" and edge["Kind"] in {"reflex", "borrowed", "variant"}
    }

    assert not any(row["Form"].endswith(" (deriv.)") for row in forms)

    section_rows = [
        row for row in forms
        if ":" in row["Cognateset"]
        and is_derivation_section(row["Cognateset"].split(":", 1)[1])
    ]
    explicit = [
        row for row in section_rows
        if derivation_morpheme(row["Cognateset"].split(":", 1)[1])
    ]
    generic = [row for row in section_rows if row not in explicit]

    assert len(explicit) == 8
    assert all("derived" in row["Tags"].split() for row in section_rows)
    assert all("CDIAL section:" in row["Etymology"] for row in generic)
    with open("cldf/languages.csv", newline="", encoding="utf-8") as handle:
        nuristani = {row["ID"] for row in csv.DictReader(handle) if row["Clade"] == "Nuristani"}
    # An inherited Nuristani word stands under its Proto-Indo-Iranian form, not Turner's entry.
    parent_languages = {
        by_id[rank1[row["ID"]]["Parent_ID"]]["Language_ID"]
        for row in generic
        if row["Language_ID"] not in nuristani
    }
    assert parent_languages == {"Indo-Aryan"}

    branch_ids = {rank1[row["ID"]]["Parent_ID"] for row in explicit}
    assert len(branch_ids) == 2
    assert all("derived" in by_id[branch]["Tags"].split() for branch in branch_ids)
    component_parents = {
        branch: {edge["Parent_ID"] for edge in edges if edge["Child_ID"] == branch and edge["Kind"] == "component"}
        for branch in branch_ids
    }
    assert all(len(parents) == 2 for parents in component_parents.values())
