"""Curated links in data/other/forms/etymologies: the file that each belongs to, and those that wait for a build."""

import cognate_sets
import etymology_assignments as overlay


def word(legacy_id, source, **more):
    return {"Form_ID": "f_word", "Legacy_ID": legacy_id, "Source_Key": "", "Source": source, "Original": "", "Gloss": "", "Status": "active"} | more


def test_the_source_word_of_a_loan_belongs_to_the_file_that_lists_it():
    """Hindi sastā cites Platts, whom many other files cite too."""
    def file_of(**row):
        return overlay.SidecarResolver([word(**row)]).path_for("f_word").name

    assert file_of(legacy_id="loan-munda-sasta", source="platts1884[p. 660, s.v. sastā]") == "20261231-munda-loan-donors.csv"
    assert file_of(legacy_id="cheung-ediv-bar", source="cheung2007") == "20261025-cheung-ediv.csv"


def test_a_set_of_our_own_that_is_a_part_of_an_entry_of_turner_has_its_link_beside_his():
    resolver = overlay.SidecarResolver([])
    assert resolver.path_for("j479") == resolver.path_for("8785-2") == overlay.CDIAL_SIDECAR


def test_a_word_that_jambu_moves_has_its_origins_from_there_alone():
    def link(file, kind, rank, etymon):
        return overlay.AssignmentRow(Form_ID="f_word", Etymon_ID=etymon, Kind=kind, Rank=rank, path=file)

    def parents(*rows):
        return [row["Etymon_ID"] for row in overlay.in_force(rows)]

    source, own = overlay.sidecar_for_source("sheth"), cognate_sets.FOLDER / "moved-words.csv"
    theirs = [link(source, "reflex", "1", "8175"), link(source, "reflex", "2", "8390"), link(source, "derived", "1", "f_base")]
    parts = [link(own, "component", "1", "8179"), link(own, "component", "1", "3330")]
    assert parents(*theirs) == parents(*map(dict, theirs)) == ["8175", "8390", "f_base"]
    assert parents(*theirs, link(own, "reflex", "1", "8179")) == ["f_base", "8179"]
    assert parents(*theirs, link(own, "borrowed", "1", "f_lent"), link(own, "reflex", "2", "8175")) == ["f_base", "f_lent", "8175"]
    assert parents(*theirs, *parts) == ["8179", "3330"]                                   # what it is formed from
    assert parents(*theirs, link(own, "reflex", "2", "8179")) == ["8175", "8390", "f_base", "8179"]


def test_only_a_file_that_changed_since_the_build_may_hold_links_that_the_tables_lack(tmp_path, monkeypatch):
    files = {name: tmp_path / f"{name}.csv" for name in ("old", "changed", "new", "removed")}
    for name in ("old", "changed", "removed"):
        overlay.write_file(files[name], [{"Form_ID": "f_word", "Etymon_ID": "1", "Kind": "reflex"}])
    monkeypatch.setattr(overlay, "ROOT", tmp_path)
    monkeypatch.setattr(overlay, "BUILT_FILES", tmp_path / "built")
    monkeypatch.setattr(overlay, "assignment_files", lambda: sorted(tmp_path.glob("*.csv")))
    overlay.record_built_files()
    assert overlay.changed_since_build() == []
    files["removed"].unlink()
    for name in ("changed", "new"):
        overlay.write_file(files[name], [{"Form_ID": "f_word", "Etymon_ID": "2", "Kind": "reflex"}])
    assert overlay.changed_since_build() == [files["changed"], files["new"]]


def test_an_importer_that_runs_again_keeps_the_version_and_the_later_links(tmp_path):
    """The importer names only the work; who worked the link out stands in the file alone."""
    def link(form, etymon, source):
        return {"Form_ID": form, "Etymon_ID": etymon, "Kind": "reflex", "Rank": "1", "Status": "accepted", "Source": source, "Notes": "", "Pos": ""}

    path = tmp_path / "book.csv"
    overlay.write_file(path, [
        link("f_a", "1", "CDIAL[1];claude-opus-5-6"), link("f_b", "2", "claude-opus-5-5"), link("f_c", "3", "CDIAL[3];claude-opus-5-6"),
        link("f_d", "4", "dedr[4]"), link("f_later", "5", "CDIAL[5];claude-opus-5-6")])
    again = [link("f_a", "1", "CDIAL[1]"), link("f_b", "2", ""), link("f_c", "3-1", "CDIAL[3]"), link("f_d", "4", "dedr[4]")]
    kept = [dict(row) for row in overlay.with_later_rows(again, path)]
    assert [(row["Form_ID"], row["Source"]) for row in kept] == [
        ("f_a", "CDIAL[1];claude-opus-5-6"), ("f_b", "claude-opus-5-5"), ("f_c", "CDIAL[3]"),  # the link of f_c is another one now
        ("f_d", "dedr[4]"), ("f_later", "CDIAL[5];claude-opus-5-6")]
    assert again[0]["Source"] == "CDIAL[1]"


def test_an_importer_that_runs_again_keeps_what_turner_lists_himself(tmp_path):
    """Such a link may stand on a word that the importer links as well, here or in its CSV; any other may not."""
    def link(form, etymon, rank="1", notes=""):
        return {"Form_ID": form, "Etymon_ID": etymon, "Kind": "reflex", "Rank": rank, "Status": "accepted", "Source": "CDIAL", "Notes": notes, "Pos": ""}

    path, turner = tmp_path / "book.csv", "Turner has the same word: khaśa ‘itch’"
    stands, falls = [link("f_a", "3854", "2", turner), link("f_csv", "3883", notes=turner)], [link("f_a", "9"), link("f_csv", "9")]
    overlay.write_file(path, [link("f_a", "3853"), *stands, *falls])
    assert [dict(row) for row in overlay.with_later_rows([link("f_a", "3853")], path, ["f_csv"])] == [link("f_a", "3853"), *stands]
    assert [dict(row) for row in overlay.with_later_rows([link("f_a", "3854")], path, ["f_csv"])] == [link("f_a", "3854"), stands[1]]
