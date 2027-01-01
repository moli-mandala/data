"""Curated links in data/other/forms/etymologies: the file that each belongs to, and those that wait for a build."""

import etymology_assignments as overlay


def word(legacy_id, source, **more):
    return {"Form_ID": "f_word", "Legacy_ID": legacy_id, "Source_Key": "", "Source": source, "Original": "", "Gloss": "", "Status": "active"} | more


def test_the_source_word_of_a_loan_belongs_to_the_file_that_lists_it():
    """Hindi sastā cites Platts, whom many other files cite too."""
    def file_of(**row):
        return overlay.SidecarResolver([word(**row)]).path_for("f_word").name

    assert file_of(legacy_id="loan-munda-sasta", source="platts1884[p. 660, s.v. sastā]") == "20261231-munda-loan-donors.csv"
    assert file_of(legacy_id="cheung-ediv-bar", source="cheung2007") == "20261025-cheung-ediv.csv"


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
