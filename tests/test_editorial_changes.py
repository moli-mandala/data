"""The table of entries that are one set, words that stand twice and new meanings, and the build step that reads it."""
import csv
from pathlib import Path

import pytest

from edges_build import EDGES_HEADER
from editorial_changes import ADD_DELIM, FIELDS, TABLE, apply_to_build, is_entry, join_sources, old_numbers, read_changes

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["ID", "Language_ID", "Form", "Gloss", "Native", "Phonemic", "Description", "Tags", "Source", "Etymology",
           "Redirect", "Status"]
TEXTS = ["Form_ID", "Position", "Kind", "Format", "Content", "Source"]
COMPARISONS = ["ID", "Entry_ID", "Compared_Entry_ID", "Source", "Notes"]


def word(form_id, language="H", status="", **columns):
    return {**dict.fromkeys(COLUMNS, ""), "ID": form_id, "Language_ID": language, "Source": "CDIAL", "Status": status,
            **columns}


def entry(form_id, **columns):
    return word(form_id, "Indo-Aryan", "entry", **columns)


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def join(tmp_path):
    """Run the step on small tables: links are "child kind rank parent" or "child kind rank parent source"."""
    def run(forms, links, merges, texts=(), comparisons=(), aliases=()):
        cldf = tmp_path / "cldf"
        write(tmp_path / TABLE, FIELDS, [{"Source": "me", **merge} for merge in merges])
        edges = []
        for link in links:
            child, kind, rank, parent, *source = link.split()
            part = 1 + sum(e["Child_ID"] == child and e["Kind"] == kind for e in edges) if kind == "component" else ""
            edges.append({"Child_ID": child, "Kind": kind, "Rank": rank, "Parent_ID": parent, "Pos": part,
                          "Source": "".join(source)})
        write(cldf / "edges.csv", EDGES_HEADER, edges)
        write(cldf / "entry-texts.csv", TEXTS, texts)
        write(cldf / "comparisons.csv", COMPARISONS, comparisons)
        count = apply_to_build(forms, cldf, dict(aliases), tmp_path)
        after = [" ".join(filter(None, (e["Child_ID"], e["Kind"], e["Rank"], e["Parent_ID"], e["Source"])))
                 for e in read(cldf / "edges.csv")]
        return count, after, {row["ID"]: row for row in forms}, cldf
    return run


def test_a_word_under_two_entries_keeps_one_address_and_its_other_origin(join):
    """Turner has Lahnda cāvaṇ 'to lift' under 4753 and under 4941."""
    forms = [entry("4753-2"), entry("4941"), word("f_heaped", "L", Gloss="to lift", Tags="alternate f"),
             word("f_moved", "L", Gloss="to remove, lift", Tags="contaminated"), word("f_loan", "P")]
    count, links, rows, _ = join(forms, [
        "f_heaped reflex 1 4753-2", "f_moved reflex 1 4941", "f_loan borrowed 1 f_heaped singh"],
        [dict(ID="f_heaped", Into="f_moved", Note="also of boxes")])
    assert count == {"word": 1}
    assert links == ["f_loan borrowed 1 f_moved singh", "f_moved reflex 1 4941", "f_moved reflex 2 4753-2 CDIAL[4753]"]
    assert (rows["f_heaped"]["Redirect"], rows["f_heaped"]["Status"]) == ("f_moved", "entry")
    kept = rows["f_moved"]
    assert (kept["Gloss"], kept["Description"], kept["Tags"]) == ("to remove, lift", "also of boxes", "contaminated f")


@pytest.mark.parametrize("language, kept, gone, tags", [
    ("Sh", "dialect:Sh:koh:Kohistani m", "dialect:Sh:gur:Guresi", "m dialect:Sh:koh:Kohistani dialect:Sh:gur:Guresi"),      # ālos 'I came'
    ("Sh", "", "dialect:Sh:gil:Gilgit f", "f dialect:Sh:gil:Gilgit"),
    # Bengali ākʰ 'sugar-cane' is a word of Manbhum in one place and of all Bengali in the other
    ("B", "dialect:B:cdial-B-manbhum:Manbhum", "", ""),
    ("Ku", "m", "f dialect:Ku:gng:Gangoi", "m"),
])
def test_a_word_has_the_gender_and_the_dialects_of_both_its_copies(join, language, kept, gone, tags):
    forms = [entry("1"), entry("2"), word("f_gone", language, Tags=gone), word("f_kept", language, Tags=kept)]
    _, _, rows, _ = join(forms, ["f_gone reflex 1 1", "f_kept reflex 1 2"], [dict(ID="f_gone", Into="f_kept")])
    assert rows["f_kept"]["Tags"] == tags


def test_the_reason_for_the_home_of_a_word_stands_beside_its_other_origin(join):
    """Marathi tātāvṇẽ 'to be worried' stands under taptá and tāntá, and its ā comes from the second."""
    forms = [entry("5679"), entry("5763"), word("f_hot", "M"), word("f_faint", "M")]
    _, _, _, cldf = join(forms, ["f_hot reflex 1 5679", "f_faint reflex 1 5763"],
                         [dict(ID="f_hot", Into="f_faint", Reason="Its sounds fit this origin less well.")])
    assert [(e["Parent_ID"], e["Rank"], e["Note"]) for e in read(cldf / "edges.csv")] == [
        ("5763", "1", ""), ("5679", "2", "Its sounds fit this origin less well.")]
    assert not read(cldf / "entry-texts.csv")


def test_the_second_possibilities_of_both_copies_count_on_from_two(join):
    forms = [entry(i) for i in ("1", "2", "3", "4")] + [word("f_a"), word("f_b"), word("f_c")]
    _, links, _, _ = join(forms, [
        "f_a reflex 1 1", "f_a reflex 2 2", "f_b reflex 1 2", "f_b reflex 2 4 singh", "f_c reflex 1 3"],
        [dict(ID="f_a", Into="f_b"), dict(ID="f_c", Into="f_b")])
    assert links == ["f_b reflex 1 2", "f_b reflex 2 4 singh", "f_b reflex 3 1 CDIAL[1]", "f_b reflex 4 3 CDIAL[3]"]


def test_what_the_word_comes_from_anyway_is_no_second_possibility(join):
    """A part of an entry, its copy, and a spelling of a copy have the same origin."""
    forms = [entry("4255"), word("4093", "Indo-Aryan"), word("f_ox"), word("f_bull"), word("f_ox2"), word("f_bull2")]
    _, links, _, _ = join(forms, [
        "4093 reflex 1 4255", "f_ox reflex 1 4255", "f_bull reflex 1 4093", "f_ox2 variant 1 f_ox",
        "f_bull2 variant 1 f_bull"],
        [dict(ID="f_ox", Into="f_bull"), dict(ID="f_ox2", Into="f_bull2")])
    assert links == ["4093 reflex 1 4255", "f_bull reflex 1 4093", "f_bull2 variant 1 f_bull"]


def test_an_entry_that_the_word_comes_from_anyway_is_no_second_possibility_after_a_merge(join):
    """Hindi ponā stands under *prōtayati, a part of 8785; Turner has it under 8627 too, which goes into 8785."""
    forms = [entry("8627"), entry("8785"), word("j479", "Indo-Aryan"), entry("7869"), word("f_pona")]
    _, links, _, _ = join(forms, [
        "j479 reflex 1 8785", "f_pona reflex 1 j479", "f_pona reflex 2 8627", "f_pona reflex 3 7869"],
        [dict(ID="8627", Into="8785", Reason="One verb.")])
    assert links == ["f_pona reflex 1 j479", "f_pona reflex 2 7869", "j479 reflex 1 8785"]


def test_a_word_without_an_origin_takes_that_of_its_copy(join):
    forms = [entry("1"), word("f_a", Gloss="gate", Native="a"), word("f_b", status="unlinked"), word("f_c")]
    _, links, rows, _ = join(forms, ["f_a reflex 1 1 singh", "f_a derived 1 f_c"], [dict(ID="f_a", Into="f_b")])
    assert links == ["f_b derived 1 f_c", "f_b reflex 1 1 singh"]
    assert (rows["f_b"]["Status"], rows["f_b"]["Gloss"], rows["f_b"]["Native"]) == ("", "gate", "a")


def test_the_words_of_an_entry_go_to_the_page_that_has_the_texts_of_both(join):
    forms = [entry("8666", Etymology="*pradura", Source="CDIAL;dedr"), entry("8633", Etymology="pratōlī", Source="CDIAL"),
             entry("6423"), entry("99", Redirect="8666"), word("f_paur"), word("f_paul"), word("f_both")]
    texts = [dict(Form_ID=form_id, Position="1", Kind="etymology", Format="html", Content=content, Source="x")
             for form_id, content in (("8666", "of *pradura"), ("8633", "of pratōlī"))]
    comparisons = [dict(ID="c1", Entry_ID="8666", Compared_Entry_ID="8633"),
                   dict(ID="c2", Entry_ID="8666", Compared_Entry_ID="6423"),
                   dict(ID="c3", Entry_ID="8633", Compared_Entry_ID="6423")]
    count, links, rows, cldf = join(forms, [
        "8666 component 1 6423", "8633 derived 1 8666", "f_paur reflex 1 8666", "f_paul reflex 1 8633",
        "f_both reflex 1 8666", "f_both reflex 2 8633 CDIAL[8633]"],
        [dict(ID="8666", Into="8633", Reason="They are one.")], texts, comparisons)
    assert count == {"entry": 1}
    assert links == ["f_both reflex 1 8633", "f_paul reflex 1 8633", "f_paur reflex 1 8633"]
    assert (rows["8666"]["Redirect"], rows["99"]["Redirect"]) == ("8633", "8633")
    assert (rows["8633"]["Etymology"], rows["8633"]["Source"]) == (f"pratōlī{ADD_DELIM}*pradura", "CDIAL;dedr")
    assert [(t["Form_ID"], t["Content"], t["Source"]) for t in read(cldf / "entry-texts.csv")] == [
        ("8633", "of pratōlī", "x"), ("8633", "of *pradura", "x"), ("8633", "They are one.", "me")]
    assert [(c["ID"], c["Entry_ID"]) for c in read(cldf / "comparisons.csv")] == [("c2", "8633")]


def test_the_author_of_a_reconstruction_stays_the_last_of_the_sources():
    assert join_sources("dedr[entry 1148];merriam[DEDR 1148];starostin", "dedr[entry 1144];dedr") == (
        "dedr[entry 1148];dedr[entry 1144];merriam[DEDR 1148];starostin")


def test_a_compound_with_parts_of_its_own_does_not_go_along_with_its_entry(join):
    """Prakrit piukula is pitŕ̥ and kúla; Turner withdrew the entry that it stood in, whose other words are paitrika."""
    forms = [entry("8175", Form="pituḥkula"), entry("8390"), entry("8179"), entry("3330"),
             word("f_piukula", "Pk"), word("f_pəku", "bhad")]
    _, links, _, _ = join(forms, [
        "f_piukula reflex 1 8175", "f_piukula component 1 8179", "f_piukula component 1 3330", "f_pəku reflex 1 8175"],
        [dict(ID="8175", Into="8390", Reason="One set.")])
    assert links == ["f_piukula component 1 8179", "f_piukula component 1 3330", "f_pəku reflex 1 8390"]


def test_an_old_address_in_the_table_still_finds_its_row(join):
    forms = [entry("1"), word("f_a"), word("f_b")]
    _, links, rows, _ = join(forms, ["f_a reflex 1 1", "f_b reflex 1 1"], [dict(ID="f_old", Into="f_b")],
                             aliases={"f_old": "f_a"})
    assert links == ["f_b reflex 1 1"] and rows["f_a"]["Redirect"] == "f_b"


def test_entries_that_the_build_has_joined_already_are_passed_over(join):
    forms = [entry("2668"), entry("14348", Redirect="2668"), word("f_a", "Md")]
    count, links, _, cldf = join(forms, ["f_a reflex 1 2668"], [dict(ID="14348", Into="2668", Reason="Turner adds it.")])
    assert not count and links == ["f_a reflex 1 2668"] and not read(cldf / "entry-texts.csv")


def test_words_that_their_source_has_joined_already_are_passed_over(join):
    count, links, rows, _ = join([entry("1"), word("f_a")], ["f_a reflex 1 1"], [dict(ID="f_b", Into="f_a")], aliases={"f_b": "f_a"})
    assert not count and links == ["f_a reflex 1 1"] and not rows["f_a"]["Redirect"]


def test_a_number_that_the_dictionary_does_not_have_leads_to_the_right_one(join, tmp_path):
    """Turner's 12643 śṓṣa 'drying up' was 12642-2 in Jambu, and Bengali śoṣa still names that number."""
    forms, rename = [entry("12643", Form="śṓṣa")], [
        dict(ID="12642-2", Into="12643", Source="me", Reason="It is 12643 in the book.")]
    join(forms, [], [dict(ID="12643", Gloss="drying up", Reason="So it means.")])
    assert old_numbers(forms, tmp_path) == []
    write(tmp_path / TABLE, FIELDS, rename)
    [old] = old_numbers(forms, tmp_path)
    assert (old["ID"], old["Form"]) == ("12642-2", "śṓṣa") and old_numbers([*forms, old], tmp_path) == []
    _, links, rows, _ = join([*forms, old, word("f_a", "B")], ["f_a borrowed 1 12642-2"], rename)
    assert links == ["f_a borrowed 1 12643"] and rows["12642-2"]["Redirect"] == "12643"


def test_an_entry_can_have_another_meaning_and_its_page_says_why(join):
    """What the words of Turner's 9085 mean is 'fly' and 'mosquito'; 'insignificant' is his guess at their origin."""
    forms = [entry("9085", Gloss="insignificant"), word("f_fly", "Bshk", Gloss="fly")]
    count, links, rows, cldf = join(forms, ["f_fly reflex 1 9085"],
                                    [dict(ID="9085", Gloss="fly, mosquito", Reason="So its words mean.")],
                                    texts=[dict(Form_ID="9085", Position="1", Content="*phutta 'insignificant'.")])
    assert count == {"meaning": 1} and links == ["f_fly reflex 1 9085"]
    assert (rows["9085"]["Gloss"], rows["9085"]["Redirect"]) == ("fly, mosquito", "")
    assert [text["Content"] for text in read(cldf / "entry-texts.csv")] == [
        "*phutta 'insignificant'.", "So its words mean."]


@pytest.mark.parametrize("merges, error", [
    ([dict(ID="f_a", Into="f_b"), dict(ID="f_b", Into="f_c")], "goes and stays"),
    ([dict(ID="f_a", Into="f_b"), dict(ID="f_a", Into="f_c")], "two places"),
    ([dict(ID="f_a", Into="f_b", Source="")], "a source"),
    ([dict(ID="1", Into="2")], "needs a reason"),
    ([dict(ID="1", Gloss="fly")], "a meaning and a reason"),
    ([dict(ID="f_a", Gloss="fly", Reason="So it is.")], "no entry"),
    ([dict(ID="f_a", Into="1")], "two of a kind"),
    ([dict(ID="f_a", Into="f_marathi")], "two of a kind"),
    ([dict(ID="f_a", Into="f_lost")], "there is no f_lost"),
    ([dict(ID="3", Into="2", Reason="They are one.")], "another address already"),
])
def test_a_row_that_cannot_be_followed_stops_the_build(join, merges, error):
    forms = [entry("1"), entry("2"), entry("3", Redirect="1"), word("f_a"), word("f_b"), word("f_c"),
             word("f_marathi", "M")]
    with pytest.raises(ValueError, match=error):
        join(forms, [], merges)


def test_the_table_says_in_sentences_why_entries_are_one_and_names_every_word():
    merges = read_changes(ROOT)
    for row in merges:
        assert row["Word"] and row["Source"].split(";")[-1].startswith("claude-"), row["ID"]
        assert bool(row["Into"]) == bool(row["Into_Word"]), row["ID"]
        if row["ID"].startswith("f_"):
            # one word of one language
            assert row["Word"].split()[0] == row["Into_Word"].split()[0] and row["Into"].startswith("f_")
        else:
            assert row["Reason"].endswith(".") and row["Source"].split(";")[0].endswith("]"), row["ID"]


def test_what_the_tables_have_joined_has_no_links_of_its_own():
    merges = {row["ID"]: row["Into"] for row in read_changes(ROOT) if row["Into"]}
    wanted = set(merges) | set(merges.values())
    forms = {row["ID"]: row for row in read(ROOT / "cldf/forms.csv") if row["ID"] in wanted}
    # a row that is newer than the tables waits for the next build, which stops if it cannot follow one
    done = {gone: into for gone, into in merges.items() if forms.get(gone, {}).get("Redirect") == into}
    if not done:
        pytest.skip("the tables are older than the table of changes")
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as stream:
        assert not [row for row in csv.reader(stream) if row[0] in done or row[1] in done]
    assert all(is_entry(forms[gone]) == is_entry(forms[into]) for gone, into in done.items())
