"""Jambu's own reconstructions (data/reconstructions, reconstructions.py)."""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import burushaski_cognates as B  # noqa: E402
import reconstructions as R  # noqa: E402
from etymology_assignments import ACCEPTED, read_assignments  # noqa: E402

MUNDA, DRAVIDIAN, BURUSHASKI, BODO_GARO = R.FAMILIES
OPUS = "claude-opus-5-6"  # which worked out all of these forms so far
BRANCHES = {"PSG": {"so", "go"}, "PGR": {"gu", "re"}, "PKJ": {"kh", "ju"}}


def address(row):
    """What a link to a new set names: its own ID, or the permanent one that the first build gives its entry."""
    return R.entries()[row["ID"]]["Form_ID"] if row["ID"] in R.entries() else row["ID"]


def test_the_lists_are_sound_and_the_sources_follow_them():
    assert R.check() == []


def test_a_link_is_the_only_origin_of_its_word_and_names_a_source():
    rows = read_assignments()
    origins = Counter(row["Form_ID"] for row in rows if row["Rank"] == "1" and row["Status"] in ACCEPTED)
    keys = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))
    for family, least in ((MUNDA, 2000), (BODO_GARO, 7500)):
        own = [row for row in rows if row["Notes"].startswith(family.mark)]
        assert len(own) > least
        assert {origins[row["Form_ID"]] for row in own} == {1}
        assert {row["Source"] for row in own} == {f"{family.source};{OPUS}"} and {family.source, OPUS} <= keys


@pytest.fixture
def decided(monkeypatch):
    """The real list, with a decision on one proposal of each kind."""
    rows = [dict(row, Decision="") for row in R.proposals(MUNDA)]
    chosen = {}
    for row in rows:
        if row["Form"] and not row["Level"] and row["Kind"] not in chosen:
            chosen[row["Kind"]] = row
            row["Decision"] = "accepted"
    monkeypatch.setattr(R, "proposals", lambda family: rows if family is MUNDA else [])
    return rows, chosen


def test_nothing_reaches_the_sources_without_a_yes(monkeypatch):
    rows = [dict(row, Decision="rejected" if row["Form"] else "") for row in R.proposals(MUNDA)]
    monkeypatch.setattr(R, "proposals", lambda family: rows if family is MUNDA else [])
    assert set(R.source_files(MUNDA, R.language_names()).values()) == {None}
    assert R.respelling_rows(MUNDA) == []
    new = {address(row) for row in rows if row["Kind"] == "new"}
    assert not new & {link["Etymon_ID"] for link in R.link_rows(MUNDA, R.language_names())}


def test_an_accepted_form_is_marked_as_jambus_own(decided):
    rows, chosen = decided
    assert set(chosen) == {"published", "none", "new"}
    names = R.language_names()
    forms = list(csv.reader(R.source_files(MUNDA, names)[R.FORMS / f"{MUNDA.stem}.csv"].splitlines()))
    assert {tuple(row[i] for i in (0, 1, 2, 7, 14)) for row in forms} == {
        ("PMu", row["ID"], row["Form"], f"jambu2026munda;{OPUS}", "jambu-reconstruction") for row in chosen.values()}
    assert all(len(row) == 15 for row in forms)
    # only the new set needs an entry; the other two entries get a new headword and keep their address
    assert [row[:3] for row in R.entry_rows(MUNDA)] == [[chosen["new"]["ID"], "PMu", chosen["new"]["Form"]]]
    assert {row["Original"] for row in R.respelling_rows(MUNDA)} == {chosen[kind]["Form"] for kind in ("published", "none")}
    # each entry says what its form rests on, and which published form it replaces
    texts = {row[0]: row[4] for row in R.text_rows(MUNDA, names)[1:]}
    assert set(texts) == {row["ID"] for row in chosen.values()}
    for row in chosen.values():
        assert texts[row["ID"]].startswith(f"{row['Form']} is Jambu’s own form") and row["Reason"] in texts[row["ID"]]
    assert f"in place of {chosen['published']['Head']}." in texts[chosen["published"]["ID"]]
    linked = {link["Etymon_ID"] for link in R.link_rows(MUNDA, names)}
    assert linked & {address(row) for row in rows if row["Kind"] == "new"} == {address(chosen["new"])}


def test_a_level_without_a_language_cannot_be_accepted(monkeypatch):
    rows = [dict(row, Decision="accepted") if row["Level"] else row for row in R.proposals(MUNDA)]
    monkeypatch.setattr(R, "proposals", lambda family: rows if family is MUNDA else [])
    problems = [problem for problem in R.check(files=False) if problem.startswith("munda: ")]
    assert len(problems) == sum(1 for row in rows if row["Level"]) > 0
    assert all("no language of its own" in problem for problem in problems)


def build_row(ident, form, tags="", source="", language="PMu"):
    return {"ID": ident, "Language_ID": language, "Form": form, "Tags": tags, "Source": source}


@pytest.mark.parametrize("head, head_tags, entry_source, sources, own_tags, dropped", [
    # a published form stays below, with its row
    ("*siiˀ", "verb", "", "rau;jambu2026munda", "verb jambu-reconstruction", set()),
    # a cited word gives way
    ("kaʔ", "not-reconstructed", "pinnow1959versuch[set V6]", "pinnow1959versuch[set V6];jambu2026munda",
     "jambu-reconstruction", {"head"}),
    # so does a blank
    ("", "", "", "jambu2026munda", "jambu-reconstruction", set()),
])
def test_an_accepted_form_heads_its_entry(head, head_tags, entry_source, sources, own_tags, dropped):
    entry = {"ID": "e", "Language_ID": "PMu", "Name": head, "Source": entry_source}
    rows = [build_row("head", head, head_tags, "rau")] if head else []
    rows += [build_row("own", "*aˀk", R.OWN_TAG, "jambu2026munda"), build_row("word", "ak'", language="sa")]
    assert R.select_own_headwords([entry], {"e": rows}) == dropped
    assert (entry["Name"], entry["Source"]) == ("*aˀk", sources)
    assert next(row["Tags"] for row in rows if row["ID"] == "own") == own_tags
    # a second run finds nothing to do
    assert R.select_own_headwords([entry], {"e": rows}) == set()


def test_a_published_form_without_a_row_of_its_own_is_not_lost():
    entry = {"ID": "e", "Language_ID": "PMu", "Name": "*siiˀ", "Source": "rau"}
    with pytest.raises(ValueError, match="would be lost"):
        R.select_own_headwords([entry], {"e": [build_row("own", "*siˀ", R.OWN_TAG, "jambu2026munda")]})


def test_an_entry_without_an_own_form_is_left_alone():
    entry = {"ID": "e", "Language_ID": "PMu", "Name": "kaʔ", "Source": "x"}
    assert R.select_own_headwords([entry], {"e": [build_row("head", "kaʔ", "not-reconstructed")]}) == set()
    assert entry["Name"] == "kaʔ"


def test_only_jambus_own_dravidian_forms_get_a_row():
    decided = {row["ID"]: row for row in R.accepted(DRAVIDIAN)}
    assert {row["Kind"] for row in decided.values()} == {"published", "none", "chosen"}
    own = {key: row for key, row in decided.items() if row["Kind"] != "chosen"}
    names = R.language_names()
    forms = list(csv.reader(R.source_files(DRAVIDIAN, names)[R.FORMS / f"{DRAVIDIAN.stem}.csv"].splitlines()))
    assert {tuple(row[i] for i in (0, 1, 2, 7, 14)) for row in forms} == {
        (row["Language_ID"], key, row["Form"], f"jambu2026dravidian;{OPUS}", "jambu-reconstruction") for key, row in own.items()}
    # the entries of DEDR exist and keep their numbers
    assert R.entry_rows(DRAVIDIAN) == R.respelling_rows(DRAVIDIAN) == []
    # a published form that heads its entry is the author's, and is no form of Jambu's
    chosen = R.chosen_heads()
    assert chosen.keys() | own.keys() == decided.keys() and not chosen.keys() & own.keys()
    texts = {row[0]: row[4] for row in R.text_rows(DRAVIDIAN, names)[1:]}
    assert texts.keys() == decided.keys()
    for key, row in chosen.items():
        assert texts[key].startswith(f"{row['Form']} is the form of {R.AUTHORS[row['Source']]}")
        assert "Jambu’s own" not in texts[key]
        assert R.bare(row["Form"]) == R.bare(row["Printed"]) or f"who writes {row['Printed']}." in texts[key]
    for key, row in own.items():
        assert texts[key].startswith(f"{row['Form']} is Jambu’s own form")
        # a word of one branch is not passed off as Proto-Dravidian
        assert ("no other branch has the word" in texts[key]) == (row["Language_ID"] != "PDr")


def test_a_form_of_one_munda_branch_rests_on_its_two_languages():
    branch = [row for row in R.proposals(MUNDA) if row["Language_ID"] != "PMu"]
    assert Counter(row["Language_ID"] for row in branch) == {"PSG": 203, "PGR": 49, "PKJ": 26}
    assert {(row["Kind"], row["Decision"]) for row in branch} == {("new", "accepted")}
    words, names = R.words(MUNDA), R.language_names()
    below = {word["Form_ID"]: word for word in words if word["Form_ID"] in {row["ID"] for row in branch}}
    texts = {row[0]: row[4] for row in R.text_rows(MUNDA, names)[1:]}
    for row in branch:
        code = row["Language_ID"]
        assert row["ID"].startswith(code.lower() + "-")
        assert set(f"{row['Regular']} {row['Irregular']}".split()) == BRANCHES[code]
        # Juray, which the tables have as a language of its own, goes with Sora
        found = {word["Language_ID"].replace("Juray", "so") for word in words if word["ID"] == row["ID"]}
        assert found == BRANCHES[code] or found == {"go"} and "stand" in row["Reason"] and "in Jambu as" in row["Reason"]
        alone = f"It is {names[code]}, because no other branch has the word."
        assert (alone in texts[row["ID"]]) == (row["ID"] not in below) and f"It is {names[code]}" in texts[row["ID"]]
    # a few hang on an older entry; one of them on a form that is not accepted yet
    assert Counter(R.is_branch(row) for row in branch) == {True: 278} and len(below) == 6
    notes = {row["Form_ID"]: row["Notes"] for row in R.link_rows(MUNDA, names)}
    waiting = {row["ID"] for row in R.proposals(MUNDA) if row["Kind"] == "new" and row["Decision"] != "accepted"}
    for word in below.values():
        assert word["Fit"].startswith("because ")
        assert (word["Form_ID"] in notes or address({"ID": word["Form_ID"]}) in notes) == (word["ID"] not in waiting)


def test_a_language_called_regular_has_a_word_that_fits():
    """`Regular` and `Irregular` sum up what the list of words says of each language or variety."""
    for family in (MUNDA, BODO_GARO):
        fits, below = defaultdict(list), set()
        for word in R.words(family):
            if word["Fit"].startswith("because "):
                below.add(word["Form_ID"])
            else:
                language = word.get("Variety") or word["Language_ID"].replace("Juray", "so")
                fits[word["ID"], language].append("irregular" not in word["Fit"])
        for row in R.proposals(family):
            if family is MUNDA and not R.is_branch(row):
                continue
            regular, irregular = row["Regular"].split(), row["Irregular"].split()
            for language in regular + irregular:
                found = fits.get((row["ID"], language))
                if found is None:
                    assert "stand" in row["Reason"] and "in Jambu as" in row["Reason"], (row["ID"], language)
                elif row["ID"] in below and language in regular:
                    continue  # words that fit may stand at the older entry
                else:
                    assert any(found) == (language in regular), (row["ID"], language)
            assert {language for key, language in fits if key == row["ID"]} <= {*regular, *irregular}, row["ID"]


def test_a_link_says_what_the_sound_laws_make_of_the_form(monkeypatch):
    word = {"Form_ID": next(iter(R.registry())), "Language_ID": "Koch", "Variety": "Chapra", "Form": "ram", "By": OPUS}
    said = {
        "regular": "is what the sound laws make of *lam",
        "with -bu": "is what the sound laws make of *lam, with -bu",
        "irregular: ran": "belongs to *lam, but the sound laws give another outcome: ran",
        "with -bu, irregular: ran": "belongs to *lam, with -bu, but the sound laws give another outcome: ran",
        "because Pinnow puts it here": "belongs to *lam, because Pinnow puts it here",
    }
    form = {"ID": "pbg-way", "Kind": "new", "Form": "*lam", "Decision": "accepted"}
    monkeypatch.setattr(R, "proposals", lambda family: [form])
    for fit, sentence in said.items():
        monkeypatch.setattr(R, "words", lambda family: [dict(word, ID="pbg-way", Fit=fit)])
        assert [row["Notes"] for row in R.link_rows(BODO_GARO, {})] == [f"jambu2026bodogaro: Chapra ram {sentence}"]


def test_burlings_forms_stand_below_those_that_jambu_changes():
    burling = {row[1]: row for row in csv.reader((R.FORMS / f"{BODO_GARO.published}.csv").open(encoding="utf-8"))}
    rows = R.proposals(BODO_GARO)
    assert Counter((row["Kind"], row["Decision"]) for row in rows) == {("published", "accepted"): 49, ("new", "accepted"): 105}
    for row in rows:
        assert (row["Kind"] == "published") == (row["ID"] in burling)
        if row["Kind"] == "published":
            assert (row["Head"], row["Head_Source"]) == (burling[row["ID"]][2], "burling1959protobodo")
            assert row["Form"] != row["Head"]
            assert f"in place of {row['Head']} (Burling 1959)" in R.note(row, R.language_names())
    # only the new sets need an entry of ours, and no entry has an address yet that a new headword could change
    assert {row[0] for row in R.entry_rows(BODO_GARO)} == {row["ID"] for row in rows if row["Kind"] == "new"}
    sets = {word["ID"] for word in R.words(BODO_GARO)}
    assert sets == burling.keys() | {row["ID"] for row in rows} and len(sets) == 192


def test_a_variety_of_bodo_garo_is_one_of_those_that_have_sound_laws():
    """The language of a word is that of the tables; the variety is the one whose laws it is compared with."""
    wider = {"Garo": {"", "A’tong"}, "Rabha": {""}, "Kokborok": {"", "Debbarma", "Riang", "Usoi"},
             "Koch": {"Tintekiya", "Harigaya", "Wanang", "Margan", "Chapra", "Koch-Rabha"}}
    found = {(word["Language_ID"], word["Variety"]) for word in R.words(BODO_GARO)}
    assert found == {(language, variety) for language, varieties in wider.items() for variety in varieties}
    assert {variety for _, variety in found if variety} == set(BODO_GARO.varieties)
    laws = (ROOT / "sound_laws/bodo-garo.laws").read_text(encoding="utf-8").replace("'", "’")
    assert all(re.search(rf"^# \w\w {variety or language}( Koch)?$", laws, re.M) for language, variety in found if variety != ""
               or language != "Kokborok")


def test_an_accepted_burushaski_form_heads_the_entry_of_its_set():
    catalog = B.load_catalog()
    proposed = {row["ID"].removeprefix(B.ENTRY_PREFIX): row for row in R.proposals(BURUSHASKI)}
    decided = {key: row for key, row in proposed.items() if row["Decision"] == "accepted"}
    sets = {item["Set_ID"]: item for item in R.load_burushaski_catalog()}
    assert {key: item["Proto_Form"] for key, item in sets.items() if item.get("Proto_Form")} == {
        key: row["Form"] for key, row in decided.items()}
    assert all((sets[key]["Tags"], sets[key]["Source"]) == (
        f"{R.OWN_TAG} loanword" if row["Reason"].startswith("Old loan:") else R.OWN_TAG, f"{BURUSHASKI.source};{OPUS}")
        and "blank" not in sets[key]["Notes"] for key, row in decided.items())
    # the other sets stay as they are, and only an accepted form makes a new one
    assert [item for key, item in sets.items() if key not in decided] == [
        item for item in catalog if item["Set_ID"] not in decided]
    assert sets.keys() - {item["Set_ID"] for item in catalog} == {
        key for key, row in decided.items() if row["Kind"] == "new" or key.startswith(B.COMPARISON_PREFIX)}
    # the forms need no source file of their own, only a text on each entry
    files = R.source_files(BURUSHASKI, R.language_names())
    assert [path for path, text in files.items() if text] == [R.TEXTS / f"{BURUSHASKI.stem}.csv"]
    assert {row[0] for row in R.text_rows(BURUSHASKI, R.language_names())[1:]} == {B.ENTRY_PREFIX + key for key in decided}


@pytest.fixture(scope="module")
def berger():
    """Berger's words, and the word that each of them is derived from."""
    rows = {row.key: row for path in (B.BERGER, B.BERGER_HAND) for row in B.read_rich_rows(path)}
    base = {row[10]: row[13] for path in (B.BERGER, B.BERGER_HAND) for row in csv.reader(path.open(encoding="utf-8"))}
    return rows, base


def dialects(row):
    return set(re.findall(r"dialect:Bur:Berger-(\w+)", row.tags))


def test_a_new_burushaski_set_holds_a_derived_word_and_its_yasin_forms(berger):
    rows, base = berger
    in_catalog = {key for item in B.load_catalog() for key in item["Evidence_Keys"].split("|")}
    new = [row for row in R.proposals(BURUSHASKI) if row["Kind"] == "new" and row["Language_ID"] == "PBr"]
    assert len(new) > 150
    for row in new:
        head, *yasin = row["Evidence_Keys"].split("|")
        assert base[head] and "loanword" not in rows[head].tags.split() and not in_catalog & {head, *yasin}
        assert yasin and all(B.is_yasin(rows[key]) and rows[key].parent_key == head for key in yasin)
        assert not B.is_yasin(rows[head]) and row["Gloss"] == rows[head].gloss
    assert not any(row["Evidence_Keys"] for row in R.proposals(BURUSHASKI)
                   if row["Kind"] == "none" and not row["ID"].startswith(B.ENTRY_PREFIX + B.COMPARISON_PREFIX))


def test_a_form_of_proto_hunza_nager_has_words_of_these_two_and_none_of_yasin(berger):
    rows, _ = berger
    yasin = {row.parent_key for row in rows.values() if B.is_yasin(row)}
    branch = [row for row in R.proposals(BURUSHASKI) if row["Language_ID"] == B.HUNZA_NAGER]
    assert len(branch) == 315 and {row["Kind"] for row in branch} == {"new"}
    claimed = Counter(key for row in R.proposals(BURUSHASKI) for key in row["Evidence_Keys"].split("|") if key)
    for row in branch:
        head, *others = row["Evidence_Keys"].split("|")
        assert head not in yasin and "loanword" not in rows[head].tags.split() and row["Gloss"] == rows[head].gloss
        assert all(rows[key].parent_key == head and not dialects(rows[key]) & dialects(rows[head]) for key in others)
        # NH is one informant from Hunza
        assert {"HZ", "NG"} <= set().union(*(dialects(rows[key]) for key in (head, *others))) <= {"HZ", "NG", "NH"}
        assert {claimed[key] for key in (head, *others)} == {1}
        text = R.note(row, R.language_names())
        assert "It is Proto-Hunza-Nager, because no other branch has the word. Regular in Hunza and Nager." in text
    names = R.language_names()
    assert names[B.HUNZA_NAGER] == "Proto-Hunza-Nager"


def test_an_old_loan_is_marked_as_one(berger):
    loans = [row for row in R.proposals(BURUSHASKI) if row["Reason"].startswith("Old loan:")]
    sets = {item["Set_ID"]: item for item in R.load_burushaski_catalog()}
    assert len(loans) == 20 and {row["Language_ID"] for row in loans} == {"PBr"}
    for row in loans:
        item = sets[row["ID"].removeprefix(B.ENTRY_PREFIX)]
        assert item["Tags"].split() == [R.OWN_TAG, "loanword"] and "may be a loan" not in item["Notes"]
        text = R.note(row, R.language_names())
        assert "It is an old loan: " in text and "Old loan:" not in text
        assert text.endswith(row["Reason"].partition(". ")[2]) or row["Alternatives"]
        assert "Yasin" in row["Regular"].split() and {"Hunza", "Nager"} & set(row["Regular"].split())
    assert not any("loanword" in item.get("Tags", "") for key, item in sets.items()
                   if B.ENTRY_PREFIX + key not in {row["ID"] for row in loans})


def test_an_accepted_burushaski_form_needs_its_set(monkeypatch):
    lost = dict(R.proposals(BURUSHASKI)[0], ID="pbsk-berger-gone", Kind="none", Decision="accepted")
    monkeypatch.setattr(R, "proposals", lambda family: [lost])
    with pytest.raises(ValueError, match="without a Proto-Burushaski set: .*berger-gone"):
        R.load_burushaski_catalog()
