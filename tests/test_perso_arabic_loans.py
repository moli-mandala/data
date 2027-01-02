"""Where the Persian and Arabic loanwords come from: the table of raw_data/persian_arabic_loans_2027."""

import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pytest

import compiled
from etymology_assignments import read_assignments, sidecar_for_source

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "data/other/forms/raw_data/persian_arabic_loans_2027"
CLAUDE = "claude-opus-5-6"

source = compiled.persian_arabic_loans()


@pytest.fixture(scope="module")
def links():
    """Every link of the table. Raises if a word is gone or no longer has the form that the table gives."""
    return source.links()


def test_etymology_files_hold_the_table(links):
    origins = {row["Etymon_ID"] for own in links.values() for row in own}
    for stem, own in links.items():
        words = {source.words()[line["Word"]].address: line["Kind"] for line in source.table() if line["File"] == stem}
        installed = [row for row in read_assignments([sidecar_for_source(stem)]) if row["Form_ID"] in words]
        # A word that the table calls not Persian may have an origin of another kind by now.
        rest = [row for row in installed if words[row["Form_ID"]] != "none"]
        assert sorted(map(str, (dict(row) for row in rest))) == sorted(map(str, own)), stem
        assert not [row for row in installed if words[row["Form_ID"]] == "none" and row["Etymon_ID"] in origins], stem


def test_a_word_has_one_origin(links):
    found = defaultdict(list)
    for own in links.values():
        for row in own:
            found[row["Form_ID"]].append(row)
    for word, rows in found.items():
        assert word not in {row["Etymon_ID"] for row in rows}
        # Only a compound or phrase leads to several words: its parts, numbered in order.
        assert [row["Pos"] for row in rows] == ([""] if len(rows) == 1 else [str(n) for n in range(1, len(rows) + 1)]), word
        assert {row["Kind"] for row in rows} == {"component"} if len(rows) > 1 else rows[0]["Kind"] != "component", word


def test_no_word_leads_back_to_itself(links):
    above = defaultdict(set)
    for own in links.values():
        for row in own:
            above[row["Form_ID"]].add(row["Etymon_ID"])
    for path in {sidecar_for_source(stem) for stem in links}:
        for row in read_assignments([path]):
            above[row["Form_ID"]].add(row["Etymon_ID"])
    for word in {row["Form_ID"] for own in links.values() for row in own}:
        seen, todo = set(), set(above[word])
        while todo:
            step = todo.pop()
            assert step != word, word
            if step not in seen:
                seen.add(step)
                todo |= above.get(step, set())


def test_every_link_says_who_stands_behind_it():
    keys = {line.partition("{")[2].strip().rstrip(",") for line in (ROOT / "cldf/sources.bib").open(encoding="utf-8")
            if line.startswith("@")}
    assert CLAUDE in keys
    for line in source.table():
        cited = line["Source"].split(";")
        # The dictionary alone where it names the word itself; what Claude worked out names the version, and it comes last.
        assert cited in (["own"], [CLAUDE]) or cited[-1] == CLAUDE or line["File"] == "20270101-steingass-persian", line
        assert all(part.partition("[")[0] in keys for part in cited if part != "own"), line
        assert line["Kind"] != "none" or cited == [CLAUDE], line


def test_representative_words():
    of = {(line["File"][9:], unicodedata.normalize("NFC", line["Form"]), line["Word"]): line for line in source.table()}

    def origin(file, form, word):
        line = of[file, unicodedata.normalize("NFC", form), word]
        return line["Kind"], line["From_Form"], line["Source"], line["Note"]

    # The dictionary names the Persian word. The form that was borrowed is jilwa, which Steingass has beside jalwat.
    assert origin("mcgregor-hindi", "jalvā", "mcgregor:p362:e9") == ("borrowed", "jilwa", "own", "")
    # ‘Terror’ and not ḥaul ‘changing’, which sounds the same.
    assert origin("candrakanta-assamese", "huladil", "candrakanta1987:p915:e5") == ("component", "haul + dil", "own", "")
    # Molesworth names hijrat ‘flight’, but the era is hijrī.
    assert origin("molesworth-marathi", "hij̈rī", "molesworth1857:p900:e47") == ("borrowed", "hijrī", f"own;{CLAUDE}", "")
    # Turner derives ‘free, gratis’ from ulfat ‘friendship’; it is ʻulfa ‘rations’.
    assert origin("turner-nepali", "ulphā", "turner1931:p54:e25") == ("borrowed", "ʻulfa", f"own;{CLAUDE}", "Turner names ulfat")
    # Tamil took the word from Urdu.
    akku = of["tamil-lexicon", "akku", "tamil-lexicon:p7:e8"]
    assert (akku["From"], akku["From_Form"]) == ("platts1884:p0479:e004", "ḥaqq")
    # Praharaj calls ‘snare’ Persian, but it is Turner's 13813.
    assert origin("praharaj-odia", "phanda", "praharaj1931:p5208:e12") == ("none", "", CLAUDE, "CDIAL 13813")
    # An older source had brought the Persian word along: it is the same as Steingass's.
    dil = of["sen-bengali", "dil", "sen1971bengali:donor:Pers:dil"]
    assert (dil["Kind"], dil["From"]) == ("variant", "steingass1892:p0531:e001")
    kinds = Counter(line["Kind"] for line in source.table())
    assert kinds == {"borrowed": 30827, "variant": 2269, "component": 979, "derived": 26, "none": 225}


def test_built_tables_hold_the_links(links):
    """Except for those in files that have changed since the tables were built."""
    for own in links.values():
        for row in own:
            link = row["Etymon_ID"], row["Kind"]
            assert (any((built["Parent_ID"], built["Kind"]) == link for built in compiled.links_of(row["Form_ID"]))
                    or (row["Form_ID"], *link) in compiled.awaiting_rebuild()), row
