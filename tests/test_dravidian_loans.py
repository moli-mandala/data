"""The table of loan sets, and the build step that turns them into loan links."""
import csv
import re
import unicodedata
from copy import deepcopy
from pathlib import Path

import pytest

from dravidian_loans import (
    FIELDS, TABLE, TEXT_POSITION, drop_replaced_comparisons, link_loans, move_texts, read_loan_sets,
)
from edges_build import validate_edge_dicts
from etymology_assignments import read_assignments

ROOT = Path(__file__).resolve().parents[1]
DONORS = ROOT / "data/other/params/20261231-dravidian-loan-donors.csv"


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def plain(headword):
    letters = unicodedata.normalize("NFD", headword.replace("ʰ", "h").casefold())
    return "".join(c for c in letters if c.isalpha())


def test_every_set_of_dbia_and_the_dedr_appendix_has_one_decision():
    dbia = [row[0] for row in rows("data/dbia/params.csv")]
    appendix = [row[0] for row in rows("data/dedr/params.csv") if re.fullmatch(r"da\d+", row[0])]
    assert (len(dbia), len(appendix)) == (343, 61)

    sets = read_loan_sets(ROOT)
    assert list(sets) == dbia + appendix
    assert sum(row["Decision"] == "loan" for row in sets.values()) == 390
    # These sets say in the table why they are not recorded as loans.
    assert {i for i, row in sets.items() if row["Decision"] == "open"} == {
        "dbia28", "dbia73", "dbia80", "dbia104", "dbia134", "dbia141", "dbia181", "dbia184",
        "dbia196", "dbia332", "dbia336", "da24", "da32", "da33",
    }


def test_set_sources_are_the_printed_places():
    sets = read_loan_sets(ROOT)
    printed = {row[0]: row[1] for row in rows("data/dedr/entry-references.csv")}
    for dbia_id, number, letter, page, *_rest in rows("data/dbia/parse_audit.csv")[1:]:
        printed[dbia_id] = f"dbia[p. {page}, no. {number}{letter}]"
    assert {i: row["Source"] for i, row in sets.items()} == {i: printed[i] for i in sets}


def test_donors_are_entries_of_turner_or_of_the_donor_file():
    turner = {row[0]: row[1] for row in rows("data/cdial/params.csv")}
    own = {row[0]: row for row in rows(DONORS)}
    sets = read_loan_sets(ROOT)
    named = {i: row for i, row in sets.items() if row["Donor_ID"]}

    for set_id, row in named.items():
        headword = turner.get(row["Donor_ID"]) or own[row["Donor_ID"]][2]
        assert plain(row["Donor_Form"]) in plain(headword), set_id
    # Each donor that Turner lacks is written for one set, whose number and source it carries,
    # or for a single word that DEDR calls a loan, which its sidecar links to the donor.
    for_words = {i for i in own if re.match(r"loan-dedr-\d", i)}
    assert {i: row["Donor_ID"] for i, row in named.items() if row["Donor_ID"] in own} == {
        "dbia" + i[10:] if i.startswith("loan-dbia-") else "da" + i[14:]: i
        for i in own.keys() - for_words
    }
    linked = {row[5] for row in rows("data/dedr/etymologies.csv")
              if row[2] == "borrowed" and row[1].startswith("f_")}
    assert {re.match(r"dedr\[entry \d+", own[i][4])[0] + "]" for i in for_words} <= linked
    assert all(language and gloss and source for _id, language, _form, gloss, source in own.values())
    for set_id, row in named.items():
        if row["Donor_ID"] in own:
            assert own[row["Donor_ID"]][4] == row["Source"], set_id


def test_words_of_a_second_source_word_lead_to_it():
    """An article such as DBIA 102 has words from kīrtí and from kīrtana. The set names only the first."""
    sets, turner = read_loan_sets(ROOT), {row[0] for row in rows("data/cdial/params.csv")}
    places = {row["Source"]: set_id for set_id, row in sets.items()}
    own, words = {}, {row[0]: row for row in rows("cldf/forms.csv")}
    source, second = words["ID"].index("Source"), read_assignments([ROOT / "data/dbia/etymologies.csv"])
    for row in second:
        place, _, entry = row["Source"].partition(";")
        assert (row["Kind"], row["Rank"], row["Status"]) == ("borrowed", "1", "accepted"), row
        assert entry == f"CDIAL[{row['Etymon_ID']}]" and row["Etymon_ID"] in turner, row
        assert place in words[row["Form_ID"]][source].split(";"), row
        set_id = places[place]
        assert sets[set_id]["Decision"] == "loan" and sets[set_id]["Donor_ID"] != row["Etymon_ID"], row
        own.setdefault((set_id, row["Etymon_ID"]), set()).add(row["Notes"].split(" < ")[0])
    assert (len(second), len(own)) == (59, 12)
    assert own["dbia102", "3199"] >= {"kīrttaṉam", "kīrttaṉai", "kīrtane"}
    assert own["dbia285", "9793"] >= {"maturam", "madʰura", "modɨra"}
    assert (own["dbia219", "6569"], own["dbia219", "6574"]) == (
        {"taivam", "teyvam", "daiva", "daivamu"}, {"devva", "devvu"})


def test_an_uncertain_link_says_who_doubts_it():
    uncertain = [row for row in read_assignments() if row["Status"] == "uncertain"]
    assert uncertain
    assert all(row["Source"] and row["Notes"] for row in uncertain)


@pytest.mark.parametrize("change, message", [
    ({"Set_ID": "d5"}, "invalid or repeated set"),
    ({"Decision": "maybe"}, "invalid decision"),
    ({"Donor_ID": ""}, "has no donor"),
    ({"Decision": "open"}, "needs a note"),
    ({"Source": "Emeneau"}, "invalid source"),
])
def test_a_row_that_cannot_be_applied_is_an_error(tmp_path, change, message):
    row = dict(zip(FIELDS, ["dbia1", "loan", "991", "ahaṁkāra", "", "dbia[p. 9, no. 1]", ""]))
    (tmp_path / "data").mkdir()
    for values, expected in (({}, None), (change, message)):
        with (tmp_path / TABLE).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS)
            writer.writeheader()
            writer.writerow({**row, **values})
        if expected is None:
            assert read_loan_sets(tmp_path) == {"dbia1": row}
        else:
            with pytest.raises(ValueError, match=expected):
                read_loan_sets(tmp_path)


def test_words_that_a_list_only_marks_as_loans_lead_to_turner():
    headwords = {row[1] for row in rows("data/cdial/cdial.csv")}
    links = {}
    for source, stem in {
        "ali-kobayashi2024": "20260813-ali-kobayashi-brahui",
        "kolipakam2018dravlex": "20260911-dravlex",
        "andronov1995koya": "20260925-andronov-koya-numerals",
        "john2013pottangiollargadaba": "20260925-john-pottangi-ollar-gadaba-numerals",
        "kujur-perumalsamy2018kisan": "20260925-kisan-odisha-numerals",
        "mini2018khirwar": "20260925-mini-khirwar-numerals",
        "penny2017adilabadgondi": "20260925-penny-adilabad-gondi-numerals",
        "riezen2013easternmuria": "20260925-riezen-eastern-muria-numerals",
    }.items():
        for row in read_assignments([ROOT / f"data/other/forms/etymologies/{stem}.csv"]):
            if not row["Source"].startswith(source) or "claude-" in row["Source"]:
                continue  # Emeneau's two notes on Brahui words, and links of words that the list does not mark
            assert row["Kind"] == "borrowed" and row["Rank"] == "1", row
            assert row["Source"].endswith(f";CDIAL[{row['Etymon_ID']}]"), row
            assert row["Etymon_ID"].split("-")[0] in headwords, row
            word = re.search(r"; (.+?) < ", row["Notes"])[1]
            links.setdefault((source, word), set()).add(row["Etymon_ID"])
    assert sum(source == "ali-kobayashi2024" for source, _ in links) == 116
    for source, word, etymon in (
        ("kolipakam2018dravlex", "sūryan", "13574-2"),
        ("kolipakam2018dravlex", "hakki", "7636"),
        ("kujur-perumalsamy2018kisan", "dassēṭa", "6227"),
        ("mini2018khirwar", "bisgo", "11616"),
        ("andronov1995koya", "kōṛek", "3503"),  # 'twenty' from the word for a score
        ("ali-kobayashi2024", "guṛ", "4182"),
        ("ali-kobayashi2024", "lālec", "11029"),
    ):
        assert links[source, word] == {etymon}, word
    # Persian hazār 'thousand' and Arabic xarc 'expense' are not in Turner.
    assert not {"hɑjarɑgo", "hojāre", "hajar", "xaṛc"} & {word for _, word in links}


def test_words_without_a_stated_origin_lead_to_the_entry_that_they_match():
    headwords = {row[0] for row in rows("data/cdial/params.csv")}
    merged = {row[0] for row in rows("cldf/merges.csv")}
    # The sidecars name the donors that Turner lacks by their permanent IDs.
    donors = {new: old for old, new in rows("cldf/form-id-aliases.csv") if old.startswith("loan-")}
    reasons = (
        "No origin in the source; ",
        "The dictionary refers to this article of DBIA",
        "The source itself names a Sanskrit, Hindi or Tamil word; ",
        "The dictionary itself compares ",
        "The dictionary refers to this entry of DEDR's appendix; ",
    )
    links, count = {}, 0
    for path in sorted((ROOT / "data/other/forms/etymologies").glob("*.csv")):
        for row in read_assignments([path]):
            if not row["Notes"].startswith(reasons):
                continue
            count += 1
            entry = row["Etymon_ID"]
            assert row["Kind"] == "borrowed" and row["Rank"] == "1", row
            assert entry in donors or entry.split("-")[0] in headwords, row
            assert entry.split("-")[0] not in merged, row
            assert entry in donors or f"CDIAL[{entry}]" in row["Source"].split(";"), row
            # DEDR (4316) calls Kannada būdi 'ashes' only probably a loan.
            assert row["Status"] == "uncertain" if entry == "9553" else row["Status"], row
            word = re.search(r"; ([^;]+?) < ", row["Notes"])[1]
            links.setdefault((path.stem[9:], word), set()).add(donors.get(entry, entry))
    # Four of them are the second answer of a cell, Kurukh śui 'needle' beside śuc.
    assert count == 6966
    for source, word, etymon in (
        ("gondi-beine", "abar", "549"),
        ("gondi-beine", "juno", "5260"),  # 'old', Hindi jūnā
        ("gondi-beine", "reti", "10816"),  # 'sand', not its derivative *rētraḍ-
        ("sil-palakkad", "madyanam", "9818"),
        ("sil-kurux", "jinhor", "10434"),  # 'maize'
        ("hockings-badaga", "manasu", "9822"),
        ("hockings-badaga", "pūje", "8317"),  # the noun, not pūjáyati 'honours'
        ("hockings-badaga", "lajje", "10910"),  # the dictionary compares Skt. lajjā
        ("bhaskararao-toda", "sōty", "5185"),  # 'caste', with "Skt. jāti" in the meaning
        ("sircar-ieg", "haṇa", "7715"),
        ("bhaskararao-toda", "sōpm", "12393"),
        ("bhaskararao-toda", "sōpt-", "12393"),  # its oblique stem
        ("grierson-lsi", "bʰaŋgāry", "loan-dbia-234"),  # not in Turner
        ("bhaskararao-toda", "sotɨrm", "13363"),  # 'inn', Skt. sattra-
        ("bhaskararao-toda", "kōs̱t-", "3084"),  # oblique stem of kōs̱m 'time'
        ("wolf-kota", "cākm", "12393"),  # 'curse', beside cāpm
        ("kurux-nepal", "dahaṛe", "5523-5"),  # 'path', Hindi ḍahar
        ("hockings-badaga", "oppa", "2556"),  # the dictionary names DEDR's appendix, 19
        ("keed", "gamana", "4027"),
        ("vijayan-eravallan-numerals", "āi̯rɔ̃", "13307"),  # 'thousand', Tamil āyiram
    ):
        assert links[source, word] == {etymon}, word
    # Persian sāl 'year' and māh 'month' are not in Turner. DEDR has Gondi kanḍike 'meat' (1175), Kurux
    # mamus 'mother's brother' (4813), Gondi mansal 'man' (4791), Kurux partā 'mountain' (4567) and Toda
    # muḷigy 'radish' (5004) among the Dravidian words.
    # The loan set of Badaga gaddige 'seat' is open: Turner takes the Indo-Aryan word from Dravidian.
    native = {"sāl", "sal", "mahina", "mahīna", "kanḍike", "mamus", "mansal", "gaddige", "partā", "muḷigy"}
    assert not native & {word for _, word in links}


def test_words_that_turner_does_not_list_lead_to_another_word_of_the_tables():
    came = re.compile(r"Came through (?:Hindi or a neighbouring Indo-Aryan language|Bengali); (.+) < (.+)")
    named = re.compile(r"Not in Turner; .+; (.+) < (.+)")
    donors, headwords, elsewhere, count = {}, {}, set(), [0, 0]
    for row in read_assignments():
        through = came.fullmatch(row["Notes"]) or named.fullmatch(row["Notes"])
        if not through:
            elsewhere |= {row["Etymon_ID"]} if row["Kind"] == "borrowed" else set()
            continue
        count[through.re is named] += 1
        assert (row["Kind"], row["Rank"], row["Status"]) == ("borrowed", "1", "accepted"), row
        assert re.fullmatch(r"f_[a-z2-7]{13}", row["Etymon_ID"]) and row["Source"], row
        donors.setdefault(through[1], set()).add(row["Etymon_ID"])
        headwords.setdefault(row["Etymon_ID"], set()).add(through[2])
    assert count == [489, 14]
    assert all(len(words) == 1 for words in headwords.values())
    for word, hindi, donor in (
        ("hapta", "hafta", "f_s4nms4eshmvdm"),
        ("mahina", "mahīnā", "f_n4lkgn2ws3cvw"),
        ("sal", "sāl", "f_thgcjhj7vr5i2"),
        ("dupar", "dupahar", "f_pqghvk5xbgj24"),
        ("garam", "garam", "f_cdko5w5xxg5qg"),
        ("poz̡ōrm", "bāzār", "f_hnrvqsehfdk5s"),
    ):
        assert donors[word] == {donor} and headwords[donor] == {hindi}, word
        assert donor in elsewhere  # the lists of Indo-Aryan languages lead to the same word
    assert donors["tohoni"] == {"f_sttfx62nfksli"}  # 'elbow', as in the lists of Tharu and Danuwar


def loan_set(set_id, donor, decision="loan", uncertain=""):
    return dict(Set_ID=set_id, Decision=decision, Donor_ID=donor, Donor_Form="", Note="",
                Uncertain=uncertain, Source=f"dbia[no. {set_id[4:]}]")


def form(form_id, language, status="", redirect="", tags=""):
    return dict(ID=form_id, Language_ID=language, Tags=tags, Status=status, Redirect=redirect)


def edge(child, parent, kind="reflex", rank="1", source=""):
    return dict(Child_ID=child, Parent_ID=parent, Kind=kind, Rank=rank, Pos="", Source=source, Note="")


def small_build():
    """Set 1 is a loan, 2 an uncertain one with a donor of its own, 3 is open."""
    sets = {s["Set_ID"]: s for s in (
        loan_set("dbia1", "991"), loan_set("dbia2", "loan-dbia-2", uncertain="yes"),
        loan_set("dbia3", "992", decision="open"),
    )}
    forms = [
        form("991", "Indo-Aryan", "entry"), form("992", "Indo-Aryan", "entry"),
        form("f_agati", "Indo-Aryan", "entry"), form("d1", "PDr", "entry"),
        form("f_set1", "PDr", "entry"), form("f_set2", "PDr", "entry"), form("f_set3", "PDr", "entry"),
        form("ta1", "Ta"), form("te1", "Te"), form("ta2", "Ta", tags="noun"), form("ta3", "Ta"),
        form("ta4", "Ta"), form("ka4", "Ka"), form("hi4", "H"), form("ta5", "Ta"),
    ]
    edges = [
        edge("ta1", "f_set1"), edge("te1", "f_set1", source="keed"), edge("ta2", "f_set2"),
        edge("ta3", "f_set3"), edge("ta4", "992"), edge("ka4", "992", rank="2"),
        edge("ka4", "d1"), edge("hi4", "992"), edge("ta5", "ta1", kind="variant"),
    ]
    aliases = {"dbia1": "f_set1", "dbia2": "f_set2", "dbia3": "f_set3", "loan-dbia-2": "f_agati",
               "dbia2-ia": "f_old"}
    return forms, edges, sets, aliases


def link(forms, edges, sets, aliases):
    return link_loans(forms, edges, sets, aliases, {"PDr", "Ta", "Te", "Ka"}, {"Indo-Aryan", "H"})


def test_words_of_a_loan_set_are_borrowed_from_its_donor():
    forms, edges, sets, aliases = small_build()
    changed = link(forms, edges, sets, aliases)
    links = {(e["Child_ID"], e["Parent_ID"]): e for e in edges}
    by_id = {row["ID"]: row for row in forms}

    assert dict(changed) == {"loan set": 3, "direct link": 2}
    # The word's own source stays; a link without one is credited to the set.
    assert links["ta1", "991"] == edge("ta1", "991", "borrowed", source="dbia[no. 1]")
    assert links["te1", "991"] == edge("te1", "991", "borrowed", source="keed")
    assert links["ta2", "f_agati"]["Kind"] == "borrowed"
    assert (by_id["ta1"]["Tags"], by_id["ta2"]["Tags"]) == ("", "noun uncertain")
    # The numbered sets, and the public ID of a donor of earlier builds, lead to the donors.
    assert [(by_id[i]["Redirect"], by_id[i]["Status"]) for i in ("f_set1", "f_set2")] == [
        ("991", "entry"), ("f_agati", "entry")]
    assert aliases["dbia2-ia"] == aliases["f_old"] == "f_agati"
    # A variant follows its word, and an open set keeps its words.
    assert links["ta5", "ta1"]["Kind"] == "variant"
    assert links["ta3", "f_set3"]["Kind"] == "reflex" and not by_id["f_set3"]["Redirect"]
    validate_edge_dicts(edges, {row["ID"]: row["Status"] for row in forms})


def test_a_compound_leads_to_the_donor_of_its_borrowed_part_without_being_a_loan():
    forms, edges, sets, aliases = small_build()
    forms.append(form("ka6", "Ka"))
    edges += [{**edge("ka6", "d1", kind="component"), "Pos": "1"},
              {**edge("ka6", "f_set2", kind="component"), "Pos": "2"}]
    changed = link(forms, edges, sets, aliases)
    assert changed["part of a compound"] == 1
    assert [(e["Parent_ID"], e["Kind"], e["Pos"]) for e in edges if e["Child_ID"] == "ka6"] == [
        ("d1", "component", "1"), ("f_agati", "component", "2")]
    assert forms[-1]["Tags"] == ""
    validate_edge_dicts(edges, {row["ID"]: row["Status"] for row in forms})


def test_no_dravidian_word_is_inherited_from_indo_aryan():
    forms, edges, sets, aliases = small_build()
    link(forms, edges, sets, aliases)
    kinds = {(e["Child_ID"], e["Parent_ID"]): e["Kind"] for e in edges}
    assert kinds["ta4", "992"] == "borrowed"
    assert kinds["ka4", "992"] == "borrowed"  # a second hypothesis as well
    assert kinds["ka4", "d1"] == "reflex"
    assert kinds["hi4", "992"] == "reflex"

    before = deepcopy(edges)
    assert not link(forms, edges, sets, aliases)
    assert edges == before


@pytest.mark.parametrize("damage, message", [
    (lambda f, e, s, a: a.pop("dbia1"), "No entry dbia1"),
    (lambda f, e, s, a: s["dbia1"].update(Donor_ID="990"), "No entry 990"),
    (lambda f, e, s, a: s["dbia1"].update(Donor_ID="d1"), "is Dravidian"),
    (lambda f, e, s, a: f[0].update(Redirect="992"), "is a redirect"),
    (lambda f, e, s, a: e.append(edge("hi4", "f_set1")), "Unexpected link"),
    (lambda f, e, s, a: e.append(edge("ka4", "f_set1", "variant")), "Unexpected link"),
])
def test_a_loan_that_cannot_be_linked_stops_the_build(damage, message):
    build = small_build()
    damage(*build)
    with pytest.raises(ValueError, match=message):
        link(*build)


def test_source_texts_and_dedr_remarks_move_to_the_donor():
    sets = small_build()[2]
    compared = lambda entry, source: dict(  # noqa: E731
        ID=f"{entry}:{source}", Entry_ID=entry, Compared_Entry_ID="991", Source=source,
        Evidence=f"{entry} in {source}")
    comparisons = [compared("dbia1", "CDIAL[991]"), compared("dbia2", "dedr[2]"),
                   compared("dbia3", "dbia[no. 3]"), compared("d1", "dedr[1]")]
    kept, notes = drop_replaced_comparisons(comparisons, sets)
    assert [row["Entry_ID"] for row in kept] == ["dbia3", "d1"]
    assert notes == {"dbia2": ["comparison", "text", "dbia2 in dedr[2]", "dedr[2]"]}

    article = ["comparison", "html", "<p>Ta. x</p>", "dbia[no. 1]"]
    texts = [["d1", 1, "entry", "text", "x", "dedr"], ["dbia1", 1, *article],
             ["dbia3", 1, "entry", "html", "y", "dbia"]]
    assert list(move_texts(texts, sets, notes)) == [
        texts[0], texts[2], ["991", TEXT_POSITION + 1, *article],
        ["loan-dbia-2", TEXT_POSITION + 2, *notes["dbia2"]],
    ]
    with pytest.raises(ValueError, match="more than one source text"):
        list(move_texts([texts[1], texts[1]], sets, {}))
