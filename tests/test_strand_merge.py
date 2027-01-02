import csv
import unicodedata

import pytest
from bs4 import BeautifulSoup

from make_cldf import Row, convertors, merge_redundant_strand_rows, move_strand_accents
from unify_cldf import apply_strand_oia_redirects
from data.other.forms.raw_data.strand import (
    clean_strand_text,
    parse_legacy_entry,
    strand_definition_tags,
    strand_pos_tags,
    strand_row as build_strand_row,
)


def strand_row(input_file, language, parameter, form, gloss, ipa=""):
    row = Row(
        [language, parameter, form, gloss, "", ipa, "", "strand"],
        id=f"{input_file}:{language}:{parameter}:{form}",
    )
    row.input_file = input_file
    return row


def shown(spelling):
    """A spelling of Strand's as the tables show it."""
    sounds = convertors["strand"](move_strand_accents(unicodedata.normalize("NFC", spelling)), column="IPA")
    return unicodedata.normalize("NFC", sounds.replace(" ", ""))


@pytest.mark.parametrize("spelling, form", [
    ("l′uka", "lúka"),  # the newer lexicon
    ("lʹuka", "lúka"),  # the older one
    ("i′uz", "iúz"),  # between two vowels the sign belongs to the second
    ("bʹuːt", "bū́t"),
    ("bʹâːs", "bā́s"),
    ("phâʹg", "pʰǎg"),  # Palula has a second accent, on the end of a long vowel
    ("ph`ar", "pʰár"),  # Khowar has two, and the profile keeps the first
    ("ph´al", "pʰal"),
])
def test_strand_accents_stand_on_the_vowel_that_they_precede(spelling, form):
    assert shown(spelling) == form


def test_every_accent_of_the_newer_lexicon_is_kept():
    with open("data/other/forms/20221003-strand3.csv", encoding="utf-8", newline="") as stream:
        words = [row[2] for row in csv.reader(stream) if "′" in row[2]]

    assert len(words) > 3000
    assert [word for word in words if "\u0301" not in unicodedata.normalize("NFD", shown(word))] == []


def test_row_drops_the_retired_inherited_tag_from_legacy_imports():
    values = ["Kho", "1", "word", "gloss", "", "", "", "source"]
    values.extend(["", "", "", "", "", "", "noun inherited"])
    row = Row(values, id="legacy-inherited")
    assert row.tags == "noun"


def test_strand3_etymology_wins_for_an_exact_form_duplicate():
    old = strand_row("20220913-strand.csv", "Kam", "7621", "puk", "ripening", "puk")
    new = strand_row("20221003-strand3.csv", "Kam", "n88", "puk", "ripening")

    rows, merged = merge_redundant_strand_rows([old, new])

    assert merged == 1
    assert rows == [new]
    assert new.param == "n88"
    assert new.ipa == "puk"


def test_an_older_copy_adds_only_what_the_newer_row_lacks():
    """The spelling gives a word its permanent ID, so another accent sign or a hyphen must not be added to it."""
    palm = strand_row("20221003-strand3.csv", "Kam", "n1", "dāśpā́r̆", "palm of hand")
    older_palm = strand_row("20220913-strand.csv", "Kam", "8030", "dāśpā́r̆", "palm (of hand)")
    kidney = strand_row("20221003-strand3.csv", "Kam", "n2", "pɨṇɨ́", "calf (muscle)")
    older_kidney = strand_row("20220913-strand.csv", "Kam", "8377", "pɨṇɨ́", "calf (muscle); kidney")
    palm.old_form, older_palm.old_form = "dâśp′âř", "dâśpʹâř"
    kidney.old_form, older_kidney.old_form = "püṇ′ü", "püṇʹu"
    ending = strand_row("20221003-strand3.csv", "Kt", "n3", "sta", "")
    older_ending = strand_row("20220913-strand.csv", "Kt", "8031", "sta", "of, from")
    ending.old_form, older_ending.old_form = "-sta", "sta"

    rows, merged = merge_redundant_strand_rows([older_palm, older_kidney, older_ending, palm, kidney, ending])

    assert merged == 3
    assert rows == [palm, kidney, ending]
    assert (palm.gloss, palm.old_form) == ("palm of hand", "dâśp′âř")
    assert (kidney.gloss, kidney.old_form) == ("calf (muscle); kidney", "püṇ′ü; püṇʹu")
    assert (ending.gloss, ending.old_form) == ("of, from", "-sta")


def test_strand_homophones_merge_only_when_the_gloss_selects_one_etymon():
    old = strand_row("20220913-strand.csv", "nis", "11235", "maṭa", "agnate")
    lineage = strand_row(
        "20221003-strand3.csv", "nis", "n498", "maṭa", "share; division; agnatic lineage"
    )
    agnate = strand_row("20221003-strand3.csv", "nis", "n499", "maṭa", "agnate")

    rows, merged = merge_redundant_strand_rows([old, lineage, agnate])

    assert merged == 1
    assert rows == [lineage, agnate]
    assert agnate.param == "n499"


def test_ambiguous_strand_homophones_are_not_automatically_merged():
    old = strand_row("20220913-strand.csv", "Kam", "8656", "pr̆e", "hit; touch")
    give = strand_row("20221003-strand3.csv", "Kam", "n1443", "pr̆e", "give")
    give_away = strand_row("20221003-strand3.csv", "Kam", "n1529", "pr̆e", "gives away")

    rows, merged = merge_redundant_strand_rows([old, give, give_away])

    assert merged == 0
    assert rows == [old, give, give_away]


def test_strand_grammatical_codes_become_canonical_tags():
    assert strand_pos_tags("VT") == "verb tr"
    assert strand_pos_tags("(via Pashto) VI") == "verb intr"
    assert strand_pos_tags("NF") == "noun f"
    assert strand_pos_tags("NQt") == "num"
    assert strand_pos_tags("AjQt") == "adj num"
    assert strand_pos_tags("Pn?An") == "pron interr"
    assert strand_pos_tags("VTAn") == "verb tr"
    assert strand_pos_tags("VIAn") == "verb intr"
    assert strand_pos_tags("NPd2?Pl") == "pron pl interr"
    assert strand_pos_tags("NQtFPl") == "num f pl"
    assert strand_pos_tags("ModeNeg") == "part neg"
    assert strand_pos_tags("LTm") == "spatial temporal"
    assert strand_pos_tags("LObj") == "spatial"
    assert strand_pos_tags("Stat") == "part interr"
    assert strand_pos_tags("(via MIA) N") == "noun"
    assert strand_pos_tags("NPl") == "noun pl"
    assert strand_pos_tags("NSb|I") == "noun interj"
    assert strand_pos_tags("Man") == "adv manner"


def test_legacy_strand_definition_uses_analysis_boundary_not_first_period():
    entry = BeautifulSoup(
        '<p class="dic"><span class="l">karʹâṛu</span> '
        '<b>[</b><span class="dic">-a</span><b>]</b> N. Leopard [m.]. '
        '[<span class="dic">karʹâṛ-u</span>] <b>[</b>OIA. '
        '<span class="dic">kʹaḍâra-</span> ‘having projecting teeth’ T. 2655<b>]</b></p>',
        "html.parser",
    ).p

    assert parse_legacy_entry(entry) == {
        "word": "karʹâṛu",
        "pos": "N",
        "definition": "leopard [m.]",
        "turner": "2655",
    }


def test_legacy_strand_definition_strips_inline_markup():
    entry = BeautifulSoup(
        '<p class="dic"><span class="l">x</span> N. Compare '
        '<span class="dic">y</span>, etc. [<span class="dic">x</span>] T. 12</p>',
        "html.parser",
    ).p

    assert parse_legacy_entry(entry)["definition"] == "compare y, etc"


def test_strand_source_line_wrapping_becomes_spaces():
    assert clean_strand_text("vâř′o \n  mânaři") == "vâř′o mânaři"


def test_strand_definition_genders_become_tags_and_leave_lexical_glosses():
    assert strand_definition_tags("leopard [m.]") == ("leopard", ["m"])
    assert strand_definition_tags("jackal [f]; fox?") == ("jackal; fox?", ["f"])
    assert strand_definition_tags("cat [m./f.]") == ("cat", ["m", "f"])
    assert strand_definition_tags("baby [fem.; not usually used]") == (
        "baby [fem.; not usually used]", ["f"]
    )
    assert strand_definition_tags("wane [moon]") == ("wane [moon]", [])


def test_strand_row_combines_pos_and_definition_gender_tags():
    row = build_strand_row("Phal", "2655", "karʹâṛu", "leopard [m.]", "", "", "strand", "N", "Phal")
    assert row[3] == "leopard"
    assert row[14].split() == ["noun", "m", "dialect:Palula"]


def test_strand_locations_become_dialect_tags():
    row = build_strand_row("Kam", "n1", "x", "test", "", "", "strand", "N", "Kmkt.km")

    assert row[14].split() == ["noun", "dialect:Kamviri"]


def test_strands_indo_aryan_forms_may_lead_to_a_headword_with_a_suffix():
    def row(key, origin=""):
        return [key, "Indo-Aryan", *[""] * 9, origin, *[""] * 5]

    entries, words = [row("10896"), row("n2059")], [row("lúka", "n2059")]
    counts = apply_strand_oia_redirects(entries, words, {"n2059": "10896-5"}, [row("10896-5", "10896")])

    assert counts == (1, 1)
    assert [entry[0] for entry in entries] == ["10896"]
    assert words[0][11] == "10896-5"
