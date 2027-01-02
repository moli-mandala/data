"""Links of Munda words through Stampe's "Munda Etyma" (raw_data/munda_etyma_1985)."""
import csv
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMS = ROOT / "data/other/forms"
FOLDER = FORMS / "raw_data/munda_etyma_1985"
sys.path[:0] = [str(FOLDER), str(ROOT)]
import link  # noqa: E402
import read_sets  # noqa: E402
import source_meta  # noqa: E402


@cache
def sets():
    return link.load_sets()


def table(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


@cache
def entries():
    return {row[0]: row for row in table(link.ENTRIES)}


@cache
def entry_names():
    """The own name of every entry that a link may point to, also by the permanent ID that a build writes instead."""
    names = {row[0]: row[0] for path in (ROOT / "data/munda/params.csv", link.ENTRIES, link.KHERWARIAN_ENTRIES)
             for row in table(path)}
    return names | {row["Form_ID"]: row["Legacy_ID"] for row in link.read_csv(ROOT / "cldf/form-id-aliases.csv")
                    if row["Legacy_ID"] in names}


@cache
def links():
    """Every sidecar row that the linker wrote, with the source file it belongs to and the name of its etymon."""
    return [(path.stem, row | {"Etymon_ID": entry_names().get(row["Etymon_ID"])})
            for path in sorted((FORMS / "etymologies").glob("*.csv"))
            for row in link.read_csv(path) if row["Notes"].startswith(link.MARK)]


def test_the_table_has_every_set_of_the_file():
    printed = read_sets.read_sets()
    listed = [row for row in sets() if row["Page"]]
    assert [row["Set"] for row in listed] == [str(s["set"]) for s in printed]
    assert len(printed) == 1184
    # the last set has "V???" in the file
    assert [row["Set"] for row, s in zip(listed, printed) if set(row["numbers"]) != set(s["pinnow"])] == ["1184"]
    assert all(row["Page"] == str(s["page"]) for row, s in zip(listed, printed))


def test_a_set_reads_as_words_with_language_and_meaning():
    bow = read_sets.read_sets()[1]
    assert (bow["gloss"], bow["pinnow"], bow["munda"]) == ("bow", ["V6"], [99, 132])
    assert [(l, f) for l, f, _ in bow["words"]][:6] == [
        ("so", "ñəŋa"), ("gu", "olmbaʔ"), ("re", "wa'"), ("re", "wak'"), ("re", "oya'"), ("re", "oyak'")]


def test_sets_name_entries_that_exist():
    named = {e for row in sets() for e in [row["deep"], *row["kherwarian"]] if e}
    assert named <= set(entry_names())
    # every entry of this package stands for at least one set, and no Proto-Kherwarian form has two parents
    assert set(entries()) <= named
    assert len(link.parents(sets())) == 232


def test_the_entries_are_headed_by_a_cited_word():
    rows = table(link.HEADS)
    assert rows == link.head_rows()
    assert len(rows) == 260
    for language, entry, head, gloss, *_, tags in rows:
        assert (language, tags) == ("PMu", "not-reconstructed")
        assert head and gloss and not head.startswith("*")
        assert entries()[entry][2:4] == [head, gloss]
    # the other two are reconstructions of Munda 1968 that Jambu's copy of the thesis lacks
    assert [(row[1], row[2]) for row in entries().values() if row[1] != "PMu"] == [("PKher", "*ɡuɽɡu"), ("PKher", "*liwɛd")]
    # the citation names the set that the entry comes from
    by_place = {link.set_citation(row): [row["deep"], *row["kherwarian"]] for row in sets() if row["Page"]}
    for entry, _, _, _, source in entries().values():
        assert all(entry in by_place.get(part, [entry]) for part in source.split(";"))
        assert "stampe1985etyma[" in source or entry.startswith("pinnow-")


def test_the_build_shows_the_heads_as_they_are():
    """They are in house spelling; Pinnow's sound profile, which reads his IPA, must not touch them."""
    for _, _, head, _, _, _, _, source, *_ in table(link.HEADS):
        assert source_meta.load().transcription(source.split("[")[0], link.HEADS.stem, "PMu") == (None, False)
        assert not re.search("[ɪʊʌːɖʈɽɳɲɟɡ]", head)


def word(form, gloss, language="sa", key="", source="CSED"):
    return {"ID": form + gloss, "Key": key, "Language_ID": language, "Form": form, "Gloss": gloss, "Source": source}


def test_a_word_needs_the_same_form_and_a_common_meaning():
    cited, pinnow = link.gather(sets())
    above = link.parents(sets())

    def etymon(*args, **kwargs):
        found = link.match([word(*args, **kwargs)], cited, pinnow, above)
        return next(iter(found.values()), (None, "not found"))[:2]

    assert etymon("aʔ", "bow", "kh") == (None, "not found")            # Kharia has kaʔ
    assert etymon("kaʔ", "a bow", "kh") == ("pinnow-v6", "same word")
    assert etymon("kaʔ", "eight", "kh") == (None, "not found")         # same sound, another meaning
    assert etymon("aʔ", "bow, for shooting arrows")[0] == "pkh-761-108"
    # a sister language's word is evidence among the Kherwarian languages only
    assert etymon("urgum", "warm", "Mahali") == ("pkh-231-67", "sister language")
    assert etymon("urgum", "warm", "ju") == (None, "not found")


def test_refused_words_stay_without_a_link():
    cited, pinnow = link.gather(sets())
    with (FOLDER / "not_linked.tsv").open(encoding="utf-8") as handle:
        refused = [word(r["Form"], r["Gloss"], r["Language"]) for r in csv.DictReader(handle, delimiter="\t")]
    assert len(refused) == 20
    assert link.match(refused, cited, pinnow, link.parents(sets())) == {}


def test_links_have_one_parent_and_a_place_in_a_source():
    children = Counter(row["Form_ID"] for path in (FORMS / "etymologies").glob("*.csv")
                       for row in link.read_csv(path) if row["Rank"] == "1" and row["Status"] == "accepted")
    keys = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))
    for stem, row in links():
        assert children[row["Form_ID"]] == 1, (stem, row)
        assert (row["Kind"], row["Rank"], row["Status"]) == ("reflex", "1", "accepted")
        assert {part.split("[")[0] for part in row["Source"].split(";")} <= keys
        assert row["Etymon_ID"], (stem, row)
    assert len(links()) > 13_000


def test_the_two_words_for_elastic_are_apart():
    """SEAlang's copy of Munda 1968 has *lakuɟ and *liwɛd 'elastic', but the second without its reconstruction."""
    source = {row[10]: row[1] for row in table(FORMS / "20260828-munda-proto-kherwarian.csv")}
    assert source["munda1968proto:C:c1.p274.i71"] == "pkh-274-71"
    assert source["munda1968proto:C:c1.p37.i53"] == ""
    under = Counter(row["Etymon_ID"] for stem, row in links() if stem == "20260828-munda-proto-kherwarian")
    assert (under["stampe-734"], under["stampe-352"]) == (2, 2)


def test_pinnows_words_for_sweep_and_wipe_are_apart():
    """Rau prints V190, 'sweep', for V189, 'wipe'; the words follow Pinnow."""
    audit = link.read_csv(FORMS / "raw_data/20260828-pinnow-munda-audit.csv")
    assert {row["Parameter_ID"] for row in audit if row["Pinnow_Set"] == "V189"} == {"m29"}
    cited, pinnow = link.gather(sets())
    sweep = {pinnow[row["Entry_Key"]][3] for row in audit if row["Pinnow_Set"] == "V190" and row["Entry_Key"] in pinnow}
    above = link.parents(sets())
    assert {above.get(etymon, etymon) for etymon in sweep} == {"m31"}
