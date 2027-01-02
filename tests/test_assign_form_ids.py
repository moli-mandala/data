from collections import Counter

import pytest

import cognate_sets
import etymology_assignments as overlay
from assign_form_ids import (
    EDGES_FIELDS,
    RESPELLINGS,
    apply_assignments,
    assign_ids,
    drop_repeated_assignments,
    drop_stale_subentry_assignments,
    fingerprint,
    has_dictionary_entry_id,
    is_retired_subentry,
    lead_to_living_words,
    new_aliases,
    read_rows,
    validate_assignments,
    write_rows,
)
from source_key_aliases import apply_source_key_aliases


def form(legacy_id, original, *, rendered=None, gloss="water", relation="local"):
    # relation kept as a fixture parameter; the edge-model row carries only Status
    status = {"local": "unlinked", "": "entry"}.get(relation, "")
    return {
        "ID": legacy_id,
        "Language_ID": "x",
        "Form": rendered or original,
        "Gloss": gloss,
        "Native": "",
        "Original": original,
        "Source": "example-source",
        "Redirect": "",
        "Status": status,
    }


def test_overlay_variant_replaces_ancestry_and_is_idempotent(tmp_path):
    import csv
    from assign_form_ids import EDGES_FIELDS, validate_assignments, write_rows

    forms = [form("head", "phulgobi", relation=""),
             form("old", "gobi", relation=""), form("survey", "fulgobi")]
    assignments = [dict(Form_ID="survey", Etymon_ID="head", Kind="variant",
                        Rank="1", Status="accepted", Source="example-source")]
    validate_assignments(forms, assignments)
    path = tmp_path / "edges.csv"
    write_rows(path, EDGES_FIELDS, [dict(Child_ID="survey", Parent_ID="old",
                                       Kind="reflex", Rank="1", Pos="", Source="", Note="")])
    assert apply_assignments(path, forms, assignments) == 2
    with path.open() as handle:
        edges = list(csv.DictReader(handle))
    assert [(e["Child_ID"], e["Parent_ID"], e["Kind"]) for e in edges] == [
        ("survey", "head", "variant")]
    assert forms[-1]["Status"] == ""
    assert apply_assignments(path, forms, assignments) == 0


def test_overlay_derivative_can_target_base_assigned_in_same_batch(tmp_path):
    import csv
    from assign_form_ids import EDGES_FIELDS, validate_assignments
    from edges_build import validate_edge_dicts

    forms = [form("root", "cut", relation=""), form("base", "chhin"),
             form("passive", "chhinjil")]
    assignments = [
        dict(Form_ID="passive", Etymon_ID="base", Kind="derived", Rank="1", Status="accepted"),
        dict(Form_ID="base", Etymon_ID="root", Kind="reflex", Rank="1", Status="accepted"),
    ]
    validate_assignments(forms, assignments)
    path = tmp_path / "edges.csv"
    path.write_text(",".join(EDGES_FIELDS) + "\n")
    apply_assignments(path, forms, assignments)
    with path.open() as handle:
        edges = list(csv.DictReader(handle))
    validate_edge_dicts(edges, {f["ID"]: f["Status"] for f in forms})
    assert {(e["Child_ID"], e["Parent_ID"], e["Kind"]) for e in edges} == {
        ("passive", "base", "derived"), ("base", "root", "reflex")}
    assert apply_assignments(path, forms, assignments) == 0


def test_overlay_derivative_may_hang_on_a_word_without_origin_but_not_on_its_own_derivative():
    from assign_form_ids import validate_assignments

    forms = [form("root", "cut", relation=""), form("base", "chhin"),
             form("passive", "chhinjil")]
    derivative = dict(Form_ID="passive", Etymon_ID="base", Kind="derived", Rank="1", Status="accepted")
    for base_assignment in [
        [],
        [dict(Form_ID="base", Etymon_ID="root", Kind="reflex", Rank="1", Status="rejected")],
        [dict(Form_ID="base", Etymon_ID="root", Kind="reflex", Rank="2", Status="accepted")],
    ]:
        validate_assignments(forms, [derivative] + base_assignment)
    circle = dict(Form_ID="base", Etymon_ID="passive", Kind="derived", Rank="1", Status="accepted")
    with pytest.raises(ValueError, match="missing etymon"):
        validate_assignments(forms, [derivative, circle])


def test_all_but_a_reflex_may_lead_to_a_word_without_a_known_origin():
    """A Korku word of a word list lends to Nihali although nobody has explained it, just as importers
    link such words with Borrowed_From_Key, Variant_Of_Key and Derivation_Parent_Keys."""
    from assign_form_ids import validate_assignments

    forms = [form("lender", "juna"), form("loan", "juna"), form("other", "junā"), form("phrase", "juna mandi")]
    loan = dict(Form_ID="loan", Etymon_ID="lender", Kind="borrowed", Rank="1", Status="accepted")
    validate_assignments(forms, [loan])
    for kind in ("variant", "derived"):
        other = dict(Form_ID="other", Etymon_ID="loan", Kind=kind, Rank="1", Status="accepted")
        validate_assignments(forms, [other])
        validate_assignments(forms, [other, loan])
    part = dict(Form_ID="phrase", Kind="component", Rank="1", Status="accepted")
    validate_assignments(forms, [part | {"Etymon_ID": "lender", "Pos": "1"}, part | {"Etymon_ID": "other", "Pos": "2"}])
    # descent still needs an ancestor that is settled
    with pytest.raises(ValueError, match="missing etymon"):
        validate_assignments(forms, [loan | {"Kind": "reflex"}])
    # two words that would be loans of each other have no origin at all
    circle = dict(Form_ID="lender", Etymon_ID="loan", Kind="borrowed", Rank="1", Status="accepted")
    with pytest.raises(ValueError, match="missing etymon"):
        validate_assignments(forms, [loan, circle])
    with pytest.raises(ValueError, match="missing etymon"):
        validate_assignments(forms, [loan | {"Etymon_ID": "nowhere"}])


def test_a_retired_id_can_follow_a_target_without_a_source_key(tmp_path):
    """Dictionary entries and donor records have an ID or a name, but no key of a source row."""
    from source_key_aliases import apply_source_key_aliases

    path = tmp_path / "aliases.csv"
    header = "Retired_Form_ID,Target_Source_Key,Target_ID,Reason\n"
    path.write_text(header + "f_a,,5490,entry\nf_b,,donor-1,record\nf_c,key-1,,word\n")
    previous = [{"Source_Key": "", "Form_ID": name} for name in ("f_a", "f_b", "f_c")]
    current = [{"Source_Key": "key-1", "Form_ID": "f_word", "Status": "active"}]
    active = {"5490", "f_donor", "f_word"}
    aliases = {"donor-1": "f_donor"}
    assert apply_source_key_aliases(aliases, previous, current, active, [path]) == 3
    assert aliases == {"donor-1": "f_donor", "f_a": "5490", "f_b": "f_donor", "f_c": "f_word"}
    for line in ("f_a,,5491,no such entry", "f_a,key-1,5490,two targets", "f_a,,,no target"):
        path.write_text(header + line + "\n")
        with pytest.raises(ValueError):
            apply_source_key_aliases({}, previous, current, active, [path])


def test_registry_survives_reordering_and_profile_changes():
    first = [form("8-1", "pani", rendered="pāni"), form("8-2", "ag", gloss="fire")]
    initial_mapping, registry = assign_ids(first, [])

    rebuilt = [
        form("11-40", "ag", rendered="aɡ", gloss="fire"),
        form("11-41", "pani", rendered="pɑːni"),
    ]
    rebuilt_mapping, next_registry = assign_ids(rebuilt, registry)

    assert rebuilt_mapping["11-40"] == initial_mapping["8-2"]
    assert rebuilt_mapping["11-41"] == initial_mapping["8-1"]
    assert {row["Status"] for row in next_registry} == {"active"}


def test_active_identity_wins_when_retired_tombstone_reuses_legacy_id():
    original = form("8-1", "pani")
    initial_mapping, registry = assign_ids([original], [])
    active_id = initial_mapping["8-1"]
    retired = dict(registry[0])
    retired.update({
        "Form_ID": "f_retired",
        "Fingerprint": "different",
        "Original": "other",
        "Status": "retired",
    })

    corrected = form("8-1", "pani", gloss="drinking water")
    mapping, _ = assign_ids([corrected], [registry[0], retired])

    assert mapping["8-1"] == active_id


def test_graph_assignment_patches_edges(tmp_path):
    import csv

    from assign_form_ids import EDGES_FIELDS, migrate_assignment_schema, validate_assignments

    local = form("f_example", "pani")
    etymon = form("123", "*paniya", relation="")
    forms = [local, etymon]
    edges_path = tmp_path / "edges.csv"
    with edges_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EDGES_FIELDS)
        writer.writeheader()

    assignments = [
        {"Form_ID": "f_example", "Etymon_ID": "123", "Relation": "reflex", "Status": "accepted"}
    ]
    migrate_assignment_schema(assignments)
    validate_assignments(forms, assignments)
    changed = apply_assignments(edges_path, forms, assignments)

    assert changed == 2  # new rank-1 edge + Status cleared
    assert local["Status"] == ""
    with edges_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == [
        {
            "Child_ID": "f_example", "Parent_ID": "123", "Kind": "reflex", "Rank": "1",
            "Pos": "", "Source": "", "Note": "",
        }
    ]


def test_derived_assignment_survives_reapplication(tmp_path):
    import csv
    from assign_form_ids import EDGES_FIELDS, validate_assignments

    local = form("f_needle", "sīlan")
    parent = form("13444", "sīvyati", relation="")
    forms = [local, parent]
    path = tmp_path / "edges.csv"
    with path.open("w", newline="") as handle:
        csv.DictWriter(handle, fieldnames=EDGES_FIELDS).writeheader()
    assignments = [dict(Form_ID="f_needle", Etymon_ID="13444", Kind="derived",
                        Rank="1", Status="accepted", Source="CDIAL",
                        Notes="Deverbal noun; suffix uncertain.")]
    validate_assignments(forms, assignments)
    assert apply_assignments(path, forms, assignments) == 2
    assert apply_assignments(path, forms, assignments) == 0
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 1
    assert rows[0]["Kind"] == "derived"
    assert rows[0]["Note"] == assignments[0]["Notes"]
    assert local["Status"] == ""


def test_only_the_cognate_part_of_an_accepted_links_notes_goes_into_the_tables(tmp_path):
    forms = [form("pkc-809", "*nii", relation=""), form("f_sky", "kɨnni"), form("f_sun", "ni")]
    path = tmp_path / "edges.csv"
    path.write_text(",".join(EDGES_FIELDS) + "\n")
    notes = {"f_sky": "cognate part: ni", "f_sun": "the same word as in VanBik"}
    assignments = [dict(Form_ID=word, Etymon_ID="pkc-809", Kind="reflex", Rank="1", Status="accepted",
                        Source="example", Notes=note) for word, note in notes.items()]
    assert apply_assignments(path, forms, assignments) == 4
    assert apply_assignments(path, forms, assignments) == 0
    _, edges = read_rows(path)
    assert {edge["Child_ID"]: edge["Note"] for edge in edges} == {"f_sky": "cognate part: ni", "f_sun": ""}


def test_rejected_assignment_deletes_generated_alternate(tmp_path):
    import csv

    from assign_form_ids import EDGES_FIELDS, migrate_assignment_schema, validate_assignments

    # already attested (it carries the rank-1 edge below), so Status is empty rather than
    # `unlinked` — a parentless Status alongside an accepted edge is a state the pipeline
    # never produces, and apply_assignments now rejects it.
    local = form("f_example", "pani", relation="reflex")
    forms = [local, form("123", "*paniya", relation=""), form("456", "*panya", relation="")]
    edges_path = tmp_path / "edges.csv"
    with edges_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EDGES_FIELDS)
        writer.writeheader()
        writer.writerow({
            "Child_ID": "f_example", "Parent_ID": "123", "Kind": "reflex", "Rank": "1",
            "Pos": "", "Source": "", "Note": "",
        })
        writer.writerow({
            "Child_ID": "f_example", "Parent_ID": "456", "Kind": "reflex", "Rank": "2",
            "Pos": "", "Source": "", "Note": "review:auto-alternate",
        })

    assignments = [
        {"Form_ID": "f_example", "Etymon_ID": "456", "Kind": "reflex", "Rank": "2",
         "Status": "rejected"}
    ]
    migrate_assignment_schema(assignments)
    validate_assignments(forms, assignments)
    changed = apply_assignments(edges_path, forms, assignments)

    assert changed == 1
    with edges_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["Parent_ID"] for r in rows] == ["123"]


def test_what_jambu_says_itself_stands_above_the_file_of_the_source(tmp_path):
    """Punjabi cāuṇā 'to lift' hangs on 4753 in its source and on 4941 here; the word for 'gums' loses its origin."""
    def row(path, form_id, etymon_id, rank="1", status="accepted", kind="reflex"):
        return overlay.AssignmentRow(
            {"Form_ID": form_id, "Etymon_ID": etymon_id, "Kind": kind, "Rank": rank, "Status": status, "Source": "me"}, path=path)

    sidecar, own = overlay.sidecar_for_source("singh"), cognate_sets.FOLDER / "moved-words.csv"
    edges_path = tmp_path / "edges.csv"
    write_rows(edges_path, EDGES_FIELDS, [
        {"Child_ID": "f_lift", "Parent_ID": "4753", "Kind": "reflex", "Rank": "1"},
        {"Child_ID": "f_gums", "Parent_ID": "7699", "Kind": "reflex", "Rank": "1"}])
    forms = [{"ID": number, "Status": "entry"} for number in ("4753", "4941", "7699", "9028")] + [
        {"ID": word, "Status": "", "Tags": ""} for word in ("f_lift", "f_gums")]
    assignments = [
        row(own, "f_lift", "4941"), row(own, "f_lift", "4753", rank="2"), row(own, "f_gums", "7699", status="rejected"),
        row(sidecar, "f_lift", "4753"), row(sidecar, "f_lift", "9028", rank="2"), row(sidecar, "f_gums", "9028")]
    validate_assignments(forms, assignments)
    apply_assignments(edges_path, forms, assignments)
    assert [(edge["Child_ID"], edge["Parent_ID"], edge["Rank"]) for edge in read_rows(edges_path)[1]] == [
        ("f_lift", "4941", "1"), ("f_lift", "4753", "2")]
    assert {row["ID"]: row["Status"] for row in forms[4:]} == {"f_lift": "", "f_gums": "unlinked"}
    assert apply_assignments(edges_path, forms, assignments) == 0


def test_fingerprint_ignores_generated_transcription_and_graph_assignment():
    before = form("1-2", "kaal", rendered="kāl")
    after = form("99-8", "kaal", rendered="kɑːl", relation="reflex")

    assert fingerprint(before) == fingerprint(after)


def test_fingerprint_ignores_reference_locators_and_reference_order():
    before = form("1-2", "kaal")
    before["Source"] = "dictionary-a;dictionary-b"
    after = form("99-8", "kaal")
    after["Source"] = "dictionary-b[p. 42, col. 2]; dictionary-a[entry 17]"

    assert fingerprint(before) == fingerprint(after)


def test_immutable_source_key_survives_source_text_correction_and_reordering():
    initial = [form("4-1", "mistakn", gloss="old gloss")]
    first_mapping, registry = assign_ids(initial, [], {"4-1": "dictionary-entry-72"})
    corrected = [form("18-90", "mistaken", gloss="corrected gloss")]

    next_mapping, _ = assign_ids(corrected, registry, {"18-90": "dictionary-entry-72"})

    assert next_mapping["18-90"] == first_mapping["4-1"]


def test_only_cdial_and_dedr_entries_keep_source_ids():
    cdial = form("3643", "*kakka", relation="reflex")
    cdial.update(Language_ID="Indo-Aryan", Source="CDIAL")
    dedr = form("d142", "*kāk-", relation="reflex")
    dedr.update(Language_ID="PDr", Source="krishnamurti")
    nuristani = form("n42", "*kaka", relation="")
    nuristani.update(Language_ID="PNur", Source="")
    proto_ii = form("pii-42", "*kaka", relation="")
    proto_ii.update(Language_ID="Indo-ir", Source="")
    cdial_reflex = form("3643-2-reflex", "kakka", relation="reflex")
    cdial_reflex.update(Language_ID="Indo-Aryan", Source="CDIAL")

    mapping, _ = assign_ids([cdial, dedr, nuristani, proto_ii, cdial_reflex], [])

    assert has_dictionary_entry_id(cdial)
    assert has_dictionary_entry_id(dedr)
    assert "3643" not in mapping
    assert "d142" not in mapping
    assert mapping["n42"].startswith("f_")
    assert mapping["pii-42"].startswith("f_")
    assert mapping["3643-2-reflex"].startswith("f_")


def whole_step(tmp_path, monkeypatch, forms, registry, aliases):
    """A function that runs assign_form_ids.py on small tables and returns the words' IDs and the old addresses."""
    import csv
    import sys

    import assign_form_ids

    def write(name, fields, rows):
        path = tmp_path / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", restval="")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def read(path):
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    forms = write("forms.csv", list(forms[0]), forms)
    registry = write("registry.csv", assign_form_ids.REGISTRY_FIELDS, registry)
    aliases = write("aliases.csv", ["Legacy_ID", "Form_ID"],
                    [{"Legacy_ID": old, "Form_ID": new} for old, new in aliases.items()])
    write("edges.csv", ["Child_ID", "Parent_ID", "Kind", "Rank", "Pos", "Source", "Note"], [])
    monkeypatch.setattr(sys, "argv", [
        "assign_form_ids.py", "--forms", str(forms), "--registry", str(registry),
        "--aliases", str(aliases), "--assignments", str(tmp_path / "assignments.csv"),
        "--source-keys", str(tmp_path / "source-keys.csv"),
    ])
    monkeypatch.setattr("nuristani_origins.apply_to_build", lambda *args: Counter())
    monkeypatch.setattr(
        "dravidian_loans.apply_to_build", lambda *args: {"loan set": 0, "direct link": 0})
    monkeypatch.setattr("editorial_changes.apply_to_build", lambda *args: {"entry": 0, "word": 0, "meaning": 0})
    monkeypatch.setattr("source_key_aliases.apply_source_key_aliases", lambda *args: None)

    def run():
        assign_form_ids.main()
        return [row["ID"] for row in read(forms)], {row["Legacy_ID"]: row["Form_ID"] for row in read(aliases)}

    return run


def test_lettered_dedr_entries_get_their_dictionary_id_back_and_old_links_still_resolve(tmp_path, monkeypatch):
    entries = [form(form_id, form_id, relation="") for form_id in ("d583A", "d4896(a)")]
    for row in entries:
        row.update(Language_ID="PDr", Source="dedr", Status="entry", Redirect="")
        assert has_dictionary_entry_id(row)
    addendum = dict(entries[0], ID="da12")
    assert not has_dictionary_entry_id(addendum)

    # The previous build published d583A under an opaque ID.
    opaque = "f_sqb2ndl3tvi5u"
    run = whole_step(tmp_path, monkeypatch, entries, [
        {"Form_ID": opaque, "Legacy_ID": "d583A", "Status": "active", "Language_ID": "PDr"}], {"d583A": opaque})
    for _ in range(2):  # and it stays that way on the next build
        assert run() == (["d583A", "d4896(a)"], {opaque: "d583A"})


def test_only_addresses_that_somebody_can_know_are_kept(tmp_path, monkeypatch):
    """Two million positions of single builds had gathered in the table by the end of 2026."""
    words = [form("0-1", "āj"), form("0-2", "kal"), form("20270101-platts-0", "pānī"),
             form("loan-7", "haftā", relation=""), form("loan-dameli-18-1", "dard", relation="")]
    # 0-1 was public as the address of another word, which still exists, and 0-9 as that of a lost one.
    public = {"0-1": "f_other", "0-9": "f_lost", "f_absorbed": "f_other"}
    run, within = whole_step(tmp_path, monkeypatch, words, [], public), {}
    monkeypatch.setattr("nuristani_origins.apply_to_build", lambda forms, edges, table: within.update(table) or Counter())
    (today, tomorrow, water, week, pain), addresses = run()
    assert addresses == {**public, "loan-7": week, "loan-dameli-18-1": pain}
    assert (within["0-2"], within["20270101-platts-0"], within["loan-7"]) == (tomorrow, water, week)


def test_an_old_address_follows_a_word_that_was_joined_with_another():
    addresses = {"40-10968": "f_cat2", "f_cat3": "f_cat2", "f_cat2": "f_cat", "f_scrap": "f_ended", "f_a": "f_b", "f_b": "f_a"}
    lead_to_living_words(addresses, {"f_cat"})
    assert addresses == {"40-10968": "f_cat", "f_cat3": "f_cat", "f_cat2": "f_cat", "f_scrap": "f_ended", "f_a": "f_b", "f_b": "f_a"}


def test_a_doubtful_link_leaves_its_mark_on_a_word_of_the_munda_archive(tmp_path, monkeypatch):
    """The typing code of those files made the first import call words uncertain, so the build takes that tag off.
    A link that we ourselves call doubtful keeps it."""
    from assign_form_ids import ASSIGNMENT_FIELDS, read_rows, write_rows

    words = [dict(form("0-1", "bomli"), Source="DSGO[5830]", Tags=""),
             dict(form("0-2", "ili"), Source="DSGO[1]", Tags="uncertain"), form("j12", "bombī", relation="")]
    write_rows(tmp_path / "assignments.csv", ASSIGNMENT_FIELDS, [
        dict(Form_ID="0-1", Etymon_ID="j12", Kind="borrowed", Rank="1", Status="uncertain")])
    whole_step(tmp_path, monkeypatch, words, [], {})()
    assert [row["Tags"] for row in read_rows(tmp_path / "forms.csv")[1]] == ["uncertain", "", ""]


def test_an_assignment_on_a_retired_dictionary_subentry_is_dropped_not_redirected():
    """A recycled positional pre-ID must not capture a curated etymology.

    make_cldf mints pre-IDs as ``<file>-<row>``, which is the same shape as a
    dictionary sub-entry id such as CDIAL ``103-2`` under etymon ``103``.
    Inserting one source file re-issues every later pre-ID, so a retired
    sub-entry id can be handed to an unrelated row and then aliased to it.
    Zargari ``pani`` 'water' acquired CDIAL 103 ``aŋkapāli`` 'embrace' that way.
    """
    live = {"103", "103-2x", "10005", "10005-2", "f_zargari"}
    retired = {"Form_ID": "103-2", "Etymon_ID": "103", "Kind": "reflex", "Rank": "1"}
    still_there = {"Form_ID": "10005-2", "Etymon_ID": "10005", "Kind": "reflex", "Rank": "1"}
    # A curated assignment on an ordinary source row happens to share the shape
    # but does not name a sub-entry of its own etymon, so it is left alone.
    positional = {"Form_ID": "22-13", "Etymon_ID": "5678", "Kind": "reflex", "Rank": "1"}
    opaque = {"Form_ID": "f_zargari", "Etymon_ID": "103", "Kind": "reflex", "Rank": "1"}

    assert is_retired_subentry(retired, live)
    assert not is_retired_subentry(still_there, live)
    assert not is_retired_subentry(positional, live)
    assert not is_retired_subentry(opaque, live)

    kept, stale = drop_stale_subentry_assignments(
        [retired, still_there, positional, opaque], live
    )
    assert stale == [retired]
    assert kept == [still_there, positional, opaque]


def test_a_link_that_two_words_had_before_they_became_one_is_kept_once():
    def line(word, etymon, kind="reflex", pos="", note=""):
        return {"Form_ID": word, "Etymon_ID": etymon, "Kind": kind, "Rank": "1", "Pos": pos, "Notes": note}

    lines = [
        line("f_one", "12", note="led on"), line("f_one", "12", note="its own"),
        line("f_two", "7", "component", "1"), line("f_two", "8", "component", "2"),
        line("f_two", "7", "component", "1"), line("f_two", "8", "component", "2"),
        line("f_one", "f_one", "variant"), line("f_one", "14"),
        line("f_two", "9"), line("f_two", "9"),
    ]
    kept = drop_repeated_assignments(lines, {0, 4, 5, 6, 7})
    assert [(row["Form_ID"], row["Etymon_ID"], row["Notes"]) for row in kept] == [
        ("f_one", "12", "its own"), ("f_two", "7", ""), ("f_two", "8", ""), ("f_one", "14", ""),
        # The same line written twice by hand is no matter of joined words.
        ("f_two", "9", ""), ("f_two", "9", ""),
    ]


def test_the_dictionary_self_reference_assignments_all_point_at_live_sub_entries():
    """Guards the corpus against the same capture recurring."""
    import csv
    import re
    from pathlib import Path

    from etymology_assignments import read_assignments

    root = Path(__file__).parents[1]
    forms_path = root / "cldf/forms.csv"
    if not forms_path.exists():
        return
    with forms_path.open(encoding="utf-8", newline="") as stream:
        live = {row["ID"] for row in csv.DictReader(stream)}
    assignments = read_assignments()
    captured = [row for row in assignments if is_retired_subentry(row, live)]
    assert captured == []
    # Every surviving self-reference names a sub-entry that still exists.
    self_refs = [
        row for row in assignments
        if row["Etymon_ID"]
        and re.fullmatch(re.escape(row["Etymon_ID"]) + r"-\d+[a-z]*", row["Form_ID"])
    ]
    assert len(self_refs) == 2592
    assert all(row["Form_ID"] in live for row in self_refs)


def test_self_referential_assignment_is_rejected():
    """The regression that dropped 14,506 CDIAL headwords: legacy stored a headword as an entry
    row plus an attested row beneath it, both of which collapse onto one node here, so the
    importer resolved the pair into a link from the node to itself."""
    import pytest

    from assign_form_ids import migrate_assignment_schema, validate_assignments

    etymon = form("9011", "prōñchati", relation="")
    assignments = [{"Form_ID": "9011", "Etymon_ID": "9011", "Kind": "reflex", "Rank": "1",
                    "Status": "accepted"}]
    migrate_assignment_schema(assignments)
    with pytest.raises(ValueError, match="points at itself"):
        validate_assignments([etymon], assignments)


def test_patched_edge_table_is_revalidated(tmp_path):
    """apply_assignments is the last writer of cldf/edges.csv, so overlay-only breakage must not
    slip past the invariants `edges_build` enforces when it first derives the graph."""
    import csv

    import pytest

    from assign_form_ids import EDGES_FIELDS

    etymon = form("9011", "prōñchati", relation="")
    edges_path = tmp_path / "edges.csv"
    with edges_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EDGES_FIELDS)
        writer.writeheader()
        writer.writerow({"Child_ID": "9011", "Parent_ID": "9011", "Kind": "reflex",
                         "Rank": "1", "Pos": "", "Source": "", "Note": ""})

    with pytest.raises(ValueError, match="self-edge"):
        apply_assignments(edges_path, [etymon], [])


def test_rank1_assignment_clears_a_sub_entry_headword_status(tmp_path):
    """A CDIAL sub-entry re-homed onto its article head stops being a parentless headword, so
    forms.csv must stop calling it one — otherwise it says `entry` while edges.csv says reflex."""
    import csv

    from assign_form_ids import EDGES_FIELDS, migrate_assignment_schema, validate_assignments

    head = form("9017", "prṓṣati", relation="")
    section = form("9017-2", "plṓṣati", relation="")
    assert section["Status"] == "entry"
    edges_path = tmp_path / "edges.csv"
    with edges_path.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=EDGES_FIELDS).writeheader()

    assignments = [{"Form_ID": "9017-2", "Etymon_ID": "9017", "Kind": "reflex", "Rank": "1",
                    "Status": "accepted"}]
    migrate_assignment_schema(assignments)
    validate_assignments([head, section], assignments)
    apply_assignments(edges_path, [head, section], assignments)

    assert section["Status"] == ""
    assert head["Status"] == "entry"


def test_an_uncertain_assignment_links_the_child_and_tags_it(tmp_path):
    """A loan that its source only calls probable is linked like any other, and says so itself."""
    import csv

    import pytest

    from assign_form_ids import EDGES_FIELDS, validate_assignments

    word, entry = form("f_sil", "sil"), form("d1909", "kūval", relation="")
    word["Tags"] = "noun"
    forms = [word, entry, form("5052", "*chilla", relation="")]
    assignments = [dict(Form_ID=child["ID"], Etymon_ID="5052", Kind="borrowed", Rank="1",
                        Status="uncertain", Source="dedr[entry 2585]") for child in (word, entry)]
    validate_assignments(forms, assignments)
    path = tmp_path / "edges.csv"
    path.write_text(",".join(EDGES_FIELDS) + "\n")
    assert apply_assignments(path, forms, assignments) == 4  # two links, two parentless Statuses
    assert apply_assignments(path, forms, assignments) == 0
    with path.open(encoding="utf-8") as handle:
        edges = list(csv.DictReader(handle))
    assert [(e["Child_ID"], e["Parent_ID"], e["Kind"], e["Rank"]) for e in edges] == [
        ("d1909", "5052", "borrowed", "1"), ("f_sil", "5052", "borrowed", "1")]
    assert (word["Tags"], entry["Tags"]) == ("noun uncertain", "uncertain")

    with pytest.raises(ValueError, match="is not rank 1"):
        validate_assignments(forms, [{**assignments[0], "Rank": "2"}])


def test_curated_links_lead_where_the_build_lets_them():
    """The build stops, after some minutes, at the first link whose target it does not allow.

    Here its rule runs on the committed tables. What they lack waits for a rebuild and counts as an entry.
    """
    import csv
    from pathlib import Path
    from assign_form_ids import overlay, validate_assignments

    with (Path(__file__).resolve().parents[1] / "cldf/forms.csv").open(encoding="utf-8", newline="") as stream:
        forms = [{"ID": row["ID"], "Status": row["Status"]} for row in csv.DictReader(stream)]
    links = overlay.read_assignments()
    waiting = {link[end] for link in links for end in ("Form_ID", "Etymon_ID")} - {row["ID"] for row in forms}
    validate_assignments(forms + [{"ID": name, "Status": "entry"} for name in waiting], links)


def test_no_curated_link_names_a_withdrawn_word():
    """45 Munda loans did, when two pull requests met. Some led back to themselves, and the build stopped."""
    from etymology_assignments import read_assignments, withdrawn_links

    assert [(link["Form_ID"], link["Etymon_ID"]) for link in withdrawn_links(read_assignments())] == []


def test_overlay_components_roundtrip_and_require_all_parts(tmp_path):
    import csv
    import pytest
    from assign_form_ids import ASSIGNMENT_FIELDS, EDGES_FIELDS, validate_assignments, write_rows, read_rows

    forms = [form('root', 'twenty', relation=''), form('two', 'two', relation=''),
             form('forty', 'two-twenty'), form('forty-two', 'two-and-forty')]
    assignments = [dict(Form_ID=child, Etymon_ID=parent, Kind='component', Rank='1',
                        Pos=str(pos), Status='accepted', Source='example', Notes='composition')
                   for child, parents in [('forty-two', ['two', 'forty']), ('forty', ['two', 'root'])]
                   for pos, parent in enumerate(parents, 1)]
    overlay = tmp_path / 'assignments.csv'
    write_rows(overlay, ASSIGNMENT_FIELDS, assignments)
    _, readback = read_rows(overlay)
    validate_assignments(forms, readback)
    edges = tmp_path / 'edges.csv'
    edges.write_text(','.join(EDGES_FIELDS) + '\n')
    apply_assignments(edges, forms, readback)
    rows = list(csv.DictReader(edges.open()))
    assert [(r['Parent_ID'], r['Pos']) for r in rows if r['Child_ID']=='forty-two'] == [('two', '1'), ('forty', '2')]
    assert apply_assignments(edges, forms, readback) == 0
    for f in forms:
        if f['ID'] in ['forty', 'forty-two', 'root']: f['Status'] = 'unlinked'
    validate_assignments(forms, assignments)  # twenty has no origin itself, and is a part all the same
    with pytest.raises(ValueError, match='missing etymon'):
        validate_assignments(forms[1:], assignments)
    forms[0]['Status'] = 'entry'
    bad = [dict(a) for a in assignments]
    bad[1]['Pos'] = '1'
    with pytest.raises(ValueError, match='not contiguous'):
        validate_assignments(forms, bad)


def test_same_fingerprint_nodes_keep_their_ids_when_a_row_above_them_is_removed():
    # DEDR 2628 prints Gondi rēka 'chironji' for two dialects: two nodes, one fingerprint.
    # Dropping a misparsed row above them shifts both generated positions down by one.
    before = [form("d1-6", "Roxb", gloss="]"), form("d1-7", "rēka"), form("d1-8", "rēka")]
    initial_mapping, registry = assign_ids(before, [])

    after = [form("d1-6", "rēka"), form("d1-7", "rēka")]
    mapping, next_registry = assign_ids(after, registry)

    assert mapping["d1-6"] == initial_mapping["d1-7"]
    assert mapping["d1-7"] == initial_mapping["d1-8"]
    status = {row["Form_ID"]: row["Status"] for row in next_registry}
    assert status[initial_mapping["d1-6"]] == "retired"


def test_a_folded_survey_node_keeps_its_id_when_a_profile_change_splits_it():
    # make_cldf folds two survey sites with the same display form into one node whose
    # Original joins their source forms; the node's legacy ID is the first site's
    folded = form("9-5", "ʊna; una", rendered="una")
    folded["Source"] = "survey[site a];survey[site b]"
    initial_mapping, registry = assign_ids([folded], [])
    node_id = initial_mapping["9-5"]

    # a transcription change makes the sites distinct again: the site at the old position
    # keeps the public ID, the other is minted afresh, nothing is retired by accident
    split = [
        form("9-5", "ʊna", rendered="una"),
        form("9-6", "una", rendered="ūna"),
    ]
    for row in split:
        row["Source"] = "survey[site a]"
    mapping, next_registry = assign_ids(split, registry)
    assert mapping["9-5"] == node_id
    assert mapping["9-6"] != node_id
    assert {row["Form_ID"]: row["Status"] for row in next_registry}[node_id] == "active"


def test_sites_folded_into_another_node_are_aliased_to_the_survivor():
    separate = [
        form("9-5", "kivaɖa", rendered="kīvaḍa"),
        form("9-7", "kivaɖə", rendered="kīvaḍə"),
    ]
    separate[0]["Source"] = "survey[site a]"
    separate[1]["Source"] = "survey[site b]"
    initial_mapping, registry = assign_ids(separate, [])

    # ə → a now makes both sites the same display form and make_cldf folds them
    folded = form("9-5", "kivaɖa; kivaɖə", rendered="kīvaḍa")
    folded["Source"] = "survey[site a];survey[site b]"
    mapping, next_registry = assign_ids([folded], registry)
    assert mapping["9-5"] == initial_mapping["9-5"]
    # the absorbed site's ID redirects to the survivor so its curated etymology follows it
    assert mapping[initial_mapping["9-7"]] == initial_mapping["9-5"]
    assert {row["Form_ID"]: row["Status"] for row in next_registry}[initial_mapping["9-7"]] == "retired"


def test_copies_of_one_printed_word_are_aliased_to_the_one_that_stays():
    # CDIAL prints a loan once behind "Bhoj. H."; the parser used to store it for each of the two
    before = [form("0-10", "akhāṛo"), form("0-12", "akhāṛo"), form("0-15", "akhāṛo"), form("0-900", "akhāṛo")]
    initial_mapping, registry = assign_ids(before, [])

    mapping, next_registry = assign_ids([form("0-10", "akhāṛo")], registry)
    kept = initial_mapping["0-10"]
    assert mapping["0-10"] == kept
    assert mapping[initial_mapping["0-12"]] == mapping[initial_mapping["0-15"]] == kept
    # the same word far away stood in another entry
    assert initial_mapping["0-900"] not in mapping
    status = {row["Form_ID"]: row["Status"] for row in next_registry}
    assert [status[initial_mapping[f"0-{n}"]] for n in (10, 12, 15, 900)] == ["active"] + ["retired"] * 3


def test_homographs_keep_their_ids_when_a_row_is_added_above_them():
    """A neighbour's old position is not a word's identity: the gloss that did not change is."""
    before = [
        form("0-10", "vās", gloss="scent"),
        form("0-11", "vās", gloss="restingplace"),
        form("0-12", "ās", gloss="hope"),
        form("0-13", "ās", gloss="hope"),
    ]
    mapping, registry = assign_ids(before, [])

    after = [
        form("0-10", "ajja", gloss="today"),
        form("0-11", "vās", gloss="scent"),
        form("0-12", "vās", gloss="restingplace"),
        form("0-13", "ās", gloss="hope"),
        form("0-14", "ās", gloss="hope"),
    ]
    remapped, _ = assign_ids(after, registry)
    assert [remapped[f"0-{n}"] for n in (11, 12, 13, 14)] == [mapping[f"0-{n}"] for n in (10, 11, 12, 13)]
    assert remapped["0-10"] not in mapping.values()


def test_a_new_row_does_not_take_the_id_of_the_same_word_at_its_old_place():
    # Pfeiffer gives *cīr for two entries. When another form comes to head the first of them, his
    # form becomes a new row there, above the row of the second entry that has always had the ID.
    before = [form("d2625-46", "*cīr", gloss="")]
    mapping, registry = assign_ids(before, [])
    after, registry = assign_ids(
        [form("d493-6", "*cīr", gloss=""), form("d2625-46", "*cīr", gloss="")], registry)
    assert after["d2625-46"] == mapping["d2625-46"]
    assert after["d493-6"] not in {"", mapping["d2625-46"]}


def test_a_corrected_gloss_does_not_move_an_id_to_another_entry():
    words = [
        record("d410-1", "iyoṇḍ", "this year (cf. 5153 Ta. yāṇṭu)", language="Konda"),
        record("d5153-1", "iyoṇḍ", "this year", language="Konda"),
    ]
    mapping, registry = assign_ids(words, [])
    # A word before them has gone, or a new one has come, so that the positions do not help.
    after = [{**row, "ID": row["ID"][:-1] + "2", "Gloss": "this year"} for row in words]
    remapped, _ = assign_ids(after, registry)
    assert [remapped["d410-2"], remapped["d5153-2"]] == [mapping["d410-1"], mapping["d5153-1"]]


def test_a_new_word_does_not_take_the_id_of_a_keyed_record_that_stood_there():
    keyed = record("d343-1", "āca", "sal tree", "keed[p. 74];dedr[343]", "Kannada")
    mapping, registry = assign_ids([keyed], [], {"d343-1": "keed:p74:e5"})
    new = record("d343-1", "āca", "the sal tree", "dedr", "Kannada")
    remapped, _ = assign_ids([new, {**keyed, "ID": "d343-2"}], registry, {"d343-2": "keed:p74:e5"})
    assert remapped["d343-2"] == mapping["d343-1"] != remapped["d343-1"]


def test_homonyms_with_one_source_key_keep_their_ids_when_the_rows_move():
    """Bashir numbers the homonyms of one article, and a village gives several of them under one key."""
    cell = dict(source="bashir2023", language="Khowar")
    before = [
        record("3-10", "baṣ¹", "suits", **cell), record("3-11", "baṣ¹", "suits", **cell),
        record("3-12", "baṣ²", "should", **cell), record("3-13", "baṣ³", "place in a river", **cell),
        record("3-14", "baṣ⁴", "light rain", **cell),
    ]
    mapping, registry = assign_ids(before, [], {row["ID"]: "bashir:baṣ" for row in before[1:]})
    # the row above them has gone, one of them has gone too, and the meaning of another is corrected
    after = [
        record("3-10", "baṣ¹", "suits", **cell), record("3-11", "baṣ³", "place in a river", **cell),
        record("3-12", "baṣ⁴", "drizzle", **cell),
    ]
    remapped, _ = assign_ids(after, registry, {row["ID"]: "bashir:baṣ" for row in after})
    assert [remapped[f"3-{n}"] for n in (10, 11, 12)] == [mapping[f"3-{n}"] for n in (11, 13, 14)]


def test_a_published_positional_address_keeps_naming_its_word():
    published = {"0-10": "f_scent", "0-11": "f_place", "0-12": "f_gone"}
    mapping = {"0-10": "f_today", "0-11": "f_scent", "0-12": "f_place", "0-13": "f_hope", "f_folded": "f_place"}
    assert new_aliases(mapping, published) == {"0-12": "f_place", "0-13": "f_hope", "f_folded": "f_place"}


def test_a_respelled_word_keeps_its_id():
    import pytest

    mapping, registry = assign_ids([form("0-10", "accī˅", gloss="flame"), form("0-11", "acci", gloss="eye")], [])
    respellings = [{"Form_ID": mapping["0-10"], "Original": "accī", "Reason": "printed so"}]
    after = [
        form("0-10", "acci", gloss="flame"), form("0-11", "accī", gloss="flame"), form("0-12", "acci", gloss="eye"),
    ]
    remapped, registry = assign_ids(after, registry, None, respellings)
    assert remapped["0-11"] == mapping["0-10"]
    assert remapped["0-12"] == mapping["0-11"]
    assert remapped["0-10"] not in mapping.values()
    # The next build finds the new spelling in the registry and needs no help.
    assert assign_ids(after, registry, None, respellings)[0] == remapped
    # A list entry that names no generated word stops the build.
    with pytest.raises(ValueError, match="matches 0 generated rows"):
        assign_ids(after, registry, None, [{"Form_ID": mapping["0-10"], "Original": "accu", "Reason": ""}])


def record(legacy_id, original, gloss, source="dedr", language="Kolami"):
    return {**form(legacy_id, original, gloss=gloss), "Source": source, "Language_ID": language}


def test_a_respelled_dictionary_word_keeps_its_id_within_its_entry():
    import pytest

    before = [
        record("d7-1", "kan ( kanḍl)", "id.]"), record("d7-2", "kan ( kanḍl)", "id.]"),
        record("d9-1", "kan ( kanḍl)", "id.]"), record("d9-2", "araka", "plough", language="Tamil"),
    ]
    mapping, registry = assign_ids(before, [])
    respellings = [
        {"Form_ID": mapping[key], "Original": "kan (pl. kanḍl)", "Reason": "label"} for key in ("d7-2", "d7-1", "d9-1")
    ] + [{"Form_ID": mapping["d9-2"], "Original": "araka", "Language_ID": "Telugu", "Reason": "index of the book"}]
    after = [
        # the meaning was corrected too, and the entry has the word of a third dialect again
        record("d7-1", "kaṇ", "eye"), *(record(f"d7-{n}", "kan (pl. kanḍl)", "eye") for n in (2, 3, 4)),
        record("d9-1", "kan (pl. kanḍl)", "stone"), record("d9-2", "araka", "plough", language="Telugu"),
    ]
    remapped, registry = assign_ids(after, registry, None, respellings)
    for now, then in (("d7-2", "d7-1"), ("d7-3", "d7-2"), ("d9-1", "d9-1"), ("d9-2", "d9-2")):
        assert remapped[now] == mapping[then]
    assert {remapped["d7-1"], remapped["d7-4"]}.isdisjoint(mapping.values())
    # The next build finds the new spelling in the registry and needs no help.
    assert assign_ids(after, registry, None, respellings)[0] == remapped
    # Two old words cannot share the one word that the entry has now.
    mapping, registry = assign_ids(before, [])
    with pytest.raises(ValueError, match="matches 1 generated rows"):
        assign_ids(after[:2], registry, None, respellings[:2])


def test_old_positions_tell_a_respelled_word_from_equal_ones():
    """Eight villages say sɐt̪ 'seven', and the list had one of them as sɐt ̪ (Bundeli)."""
    import pytest

    village = [form(f"30-{n}", "sɐt̪", gloss="seven") for n in range(4)]
    village[2]["Original"] = "sɐt ̪"
    mapping, registry = assign_ids(village, [])
    after = [form(f"30-{n}", "sɐt̪", gloss="seven") for n in range(4)]
    respellings = [{"Form_ID": mapping["30-2"], "Original": "sɐt̪", "Reason": "mark put back on its letter"}]
    assert assign_ids(after, registry, None, respellings)[0] == mapping
    # Once the rows have moved, nothing tells which of them is meant.
    moved = [form("30-0", "sɐt̪", gloss="seven"), *(form(f"30-{n}", "sɐt̪", gloss="seven") for n in (11, 12, 13))]
    with pytest.raises(ValueError, match="matches"):
        assign_ids(moved, registry, None, respellings)


def test_the_answers_of_one_cell_keep_their_ids_when_the_rows_move():
    """"bəɾət̪ / bərəo" 'it burns': both words have the spelling of the cell, and here its meaning too (Bundeli)."""
    def cell(row, second=True):
        return [form(f"30-{row}{answer}", "bəɾət̪ / bərəo", gloss="it burns", rendered=shown)
                for answer, shown in (("", "barat"), (".2", "barao"))[:1 + second]]

    village = [form("30-2500", "dʒəɾət̪", gloss="it burns"), *cell(2501), *cell(2502)]
    mapping, registry = assign_ids(village, [])
    moved = [*cell(2500), *cell(2501)]
    remapped, _ = assign_ids(moved, registry)
    for now, then in (("2500", "2501"), ("2500.2", "2501.2"), ("2501", "2502"), ("2501.2", "2502.2")):
        assert remapped[f"30-{now}"] == mapping[f"30-{then}"]

    # The list of respelled words names the cell by its first answer, also while the cell still was one word.
    before = [form("30-2500", "x"), *(
        {**cell(row, second=False)[0], "Original": "bəɾət ̪ / bərəo", "Gloss": "it burns/it burned"}
        for row in (2501, 2502)
    )]
    mapping, registry = assign_ids(before, [])
    respellings = [
        {"Form_ID": mapping[f"30-{row}"], "Original": "bəɾət̪ / bərəo", "Gloss": "it burns", "Reason": "mark put back"}
        for row in (2501, 2502)
    ]
    remapped, _ = assign_ids(moved, registry, None, respellings)
    assert (remapped["30-2500"], remapped["30-2501"]) == (mapping["30-2501"], mapping["30-2502"])
    assert {remapped["30-2500.2"], remapped["30-2501.2"]}.isdisjoint(mapping.values())


def cell(row, village, item, *answers, gloss="tongue"):
    """The rows of one cell of a survey, whose Source cites village and item and whose Original holds all answers."""
    return [
        form(f"40-{row}{f'.{n}' if n > 1 else ''}", " / ".join(answers), gloss=gloss, rendered=answer)
        | {"Source": f"survey[{village}, item {item}]"} for n, answer in enumerate(answers, 1)
    ]


def test_equal_words_of_several_villages_keep_their_ids_by_the_item_they_cite():
    """All say jib 'tongue'. One more village says so after a correction, and another one no longer does."""
    mapping, registry = assign_ids([*cell(1, "A", 10, "zib"), *cell(2, "B", 10, "jib"), *cell(3, "C", 10, "jib"),
                                    *cell(4, "D", 10, "jib")], [])
    after = [*cell(1, "A", 10, "jib"), *cell(2, "B", 10, "zib"), *cell(3, "C", 10, "jib"), *cell(4, "D", 10, "jib")]
    remapped, registry = assign_ids(after, registry)
    assert (remapped["40-3"], remapped["40-4"]) == (mapping["40-3"], mapping["40-4"])
    # B's word has no line in the list of respelled words, so its address leads to the one equal word that is new.
    assert remapped["40-1"] == mapping["40-2"]
    assert assign_ids(after, registry)[0] == remapped

    # Both answers of a cell have its whole text as their spelling, and their numbers tell them apart.
    where = {"gloss": "where"}
    mapping, registry = assign_ids([*cell(1, "A", 11, "kidar", "kitʰe", **where), *cell(2, "B", 11, "kitʰe", **where)], [])
    after = [*cell(1, "Z", 11, "kidar", "kitʰe", **where), *cell(2, "A", 11, "kidar", "kitʰe", **where)]
    remapped, _ = assign_ids(after, registry)
    assert (remapped["40-2"], remapped["40-2.2"]) == (mapping["40-1"], mapping["40-1.2"])


def test_a_respelled_word_can_be_named_by_the_cell_that_it_stands_in():
    """A table line was divided again, so B's 'tongue' lost a word and its neighbour D got one back."""
    before = [
        *cell(1, "A", 10, "jib"), *cell(2, "B", 10, "jib khān"), *cell(3, "C", 10, "jib"),
        *cell(4, "B", 11, "a", "khā", gloss="eat!"), *cell(5, "C", 11, "pī", gloss="eat!"),
    ]
    mapping, registry = assign_ids(before, [])
    line = {"Form_ID": "", "Original": "", "Source": "", "Answer": "", "Reason": "the table line is divided again"}
    respellings = [
        line | {"Form_ID": mapping["40-2"], "Original": "jib", "Source": "survey[B, item 10]"},
        line | {"Form_ID": mapping["40-4"], "Original": "khān / khā", "Source": "survey[B, item 11]", "Answer": "2"},
        line | {"Form_ID": mapping["40-5"], "Original": "pī", "Source": "survey[C, item 12]"},
    ]
    after = [
        *cell(1, "A", 10, "jib"), *cell(2, "B", 10, "jib"), *cell(3, "C", 10, "jib"),
        *cell(4, "B", 11, "khān", "khā", gloss="eat!"), *cell(5, "C", 11, "khā", gloss="eat!"),
        *cell(6, "C", 12, "pī", gloss="drink!"),
    ]
    remapped, registry = assign_ids(after, registry, None, respellings)
    for now, then in (("1", "1"), ("2", "2"), ("3", "3"), ("4.2", "4"), ("6", "5")):
        assert remapped[f"40-{now}"] == mapping[f"40-{then}"]
    assert {remapped["40-4"], remapped["40-5"]}.isdisjoint(mapping.values())
    # The next build finds the words at their places, and a later correction may change them again.
    assert assign_ids(after, registry, None, respellings)[0] == remapped
    later = [row | {"Original": "jībh"} if row["ID"] == "40-2" else row for row in after]
    assert assign_ids(later, registry, None, respellings)[0]["40-3"] == mapping["40-3"]


@pytest.mark.parametrize("lines, message", [
    ([("40-1", "jīb", "A")], "matches 0 generated rows"),
    ([("40-1", "jib", "B"), ("40-2", "jib", "B")], "two respelled forms name one place"),
])
def test_a_cited_cell_must_hold_the_respelled_word(lines, message):
    mapping, registry = assign_ids([*cell(1, "A", 10, "zib"), *cell(2, "B", 10, "zib")], [])
    respellings = [
        {"Form_ID": mapping[row], "Original": word, "Source": f"survey[{village}, item 10]", "Answer": "", "Reason": "-"}
        for row, word, village in lines
    ]
    with pytest.raises(ValueError, match=message):
        assign_ids([*cell(1, "A", 10, "jib"), *cell(2, "B", 10, "jib")], registry, None, respellings)


def test_a_folded_word_leads_to_the_row_with_its_meaning():
    before = [
        record("7-1", "gal=gi", "eight", "DSGO[entry 1]"), record("7-2", "gal=gi", "seven", "DSGO[entry 2]"),
        record("7-3", "gal=gi", "eight", "DSGO[entry 3]"), record("7-4", "gal=gi", "seven", "DSGO[entry 4]"),
        record("7-5", "Da?a", "water", "DSGO[entry 5]"), record("7-6", "Da?a", "water", "DSGO[entry 5]"),
        record("d3-1", "māḍu", "to chide"), record("d4-1", "māḍu", "to do", "keed[p. 1];dedr"),
    ]
    mapping, registry = assign_ids(before, [])
    after = [
        record("7-1", "gal=gi", "eight", "DSGO[entry 1];DSGO[entry 3]"),
        record("7-2", "gal=gi", "seven", "DSGO[entry 2];DSGO[entry 4]"),
        record("7-3", "Da?a", "water", "DSGO[entry 5]"), record("d4-1", "māḍu", "to do", "keed[p. 1];dedr"),
    ]
    remapped, _ = assign_ids(after, registry)
    leads_to = {key: remapped.get(form_id, form_id) for key, form_id in mapping.items()}
    assert leads_to["7-3"] == remapped["7-1"] == mapping["7-1"]
    assert leads_to["7-4"] == remapped["7-2"] == mapping["7-2"]
    # Both records cite the same place, so the citation of the row that stays does not show that it holds two.
    assert leads_to["7-5"] == leads_to["7-6"] == remapped["7-3"]
    # The word of another entry in another dictionary is another word.
    assert leads_to["d3-1"] == mapping["d3-1"] != remapped["d4-1"]


def test_a_folded_word_leads_to_the_row_of_its_village():
    def sites(*names):
        return ";".join(f"survey[{name}, broom]" for name in names)

    before = [
        record("7-1", "jhaḍu", "broom", sites("a")), record("7-2", "jhaḍu", "broom", sites("a, again")),
        record("7-3", "jhaḍu", "broom", sites("b")), record("7-4", "jhaḍu", "Broom", sites("b, again")),
        record("7-5", "jhaḍu", "to sweep", sites("c")), record("7-6", "jhaḍu", "sweep", sites("c, again")),
    ]
    mapping, registry = assign_ids(before, [])
    after = [
        record("7-1", "jhaḍu", "broom", sites("a", "a, again")), record("7-3", "jhaḍu", "broom", sites("b", "b, again")),
        record("7-5", "jhaḍu", "to sweep", sites("c", "c, again")),
    ]
    remapped, _ = assign_ids(after, registry)
    for old, word in (("7-2", "7-1"), ("7-4", "7-3"), ("7-6", "7-5")):
        assert remapped[mapping[old]] == remapped[word] == mapping[word]


def test_the_lists_of_respelled_words_name_each_id_once():
    import csv

    rows = [row for path in RESPELLINGS for row in csv.DictReader(path.open(encoding="utf-8", newline=""))]
    ids = [row["Form_ID"] for row in rows]
    assert len(ids) == len(set(ids)) > 2_000
    assert all(row["Original"].strip() and row["Reason"].strip() for row in rows)


def test_a_retired_id_can_lead_to_a_word_without_a_source_key(tmp_path):
    path = tmp_path / "aliases.csv"
    path.write_text(
        "Retired_Form_ID,Target_ID,Target_Source_Key,Reason\n"
        "f_part,f_word,,part of its article\nf_other,,book:7,cut at a comma\n",
        encoding="utf-8",
    )
    before = [{"Form_ID": form_id, "Source_Key": ""} for form_id in ("f_part", "f_other", "f_word", "f_seven")]
    after = [
        {"Form_ID": "f_word", "Source_Key": "", "Status": "active"},
        {"Form_ID": "f_seven", "Source_Key": "book:7", "Status": "active"},
    ]
    aliases = {"d1-9": "f_part"}
    apply_source_key_aliases(aliases, before, after, {"f_word", "f_seven"}, paths=[path])
    assert aliases == {"d1-9": "f_word", "f_part": "f_word", "f_other": "f_seven"}


def test_a_respelled_word_can_also_change_its_language_and_meaning():
    def word(position, original, language, gloss):
        return form(position, original, gloss=gloss) | {"Language_ID": language}

    before = [
        word("0-10", "kvṇɪ", "ktg", "elbow"), word("0-11", "kanṛu", "ktg", "ear"),
        word("0-12", "ṛī", "H", "foal"),
        word("0-20", "ghvṇḍɪ", "ktg", "doll"), word("0-30", "ghvṇḍɪ", "ktg", "doll"),
    ]
    mapping, registry = assign_ids(before, [])
    respellings = [
        {"Form_ID": mapping["0-10"], "Original": "kʊṇɪ", "Language_ID": "", "Gloss": "", "Reason": ""},
        {"Form_ID": mapping["0-11"], "Original": "kanṛu", "Language_ID": "WPah", "Gloss": "", "Reason": ""},
        {"Form_ID": mapping["0-12"], "Original": "ghoṛī", "Language_ID": "", "Gloss": "horse", "Reason": ""},
        {"Form_ID": mapping["0-30"], "Original": "ghʊṇḍɪ", "Language_ID": "", "Gloss": "", "Reason": ""},
        {"Form_ID": mapping["0-20"], "Original": "ghʊṇḍɪ", "Language_ID": "", "Gloss": "", "Reason": ""},
    ]
    after = [
        word("0-9", "kʊṇɪ", "ktg", "elbow"), word("0-10", "kanṛu", "WPah", "ear"),
        word("0-11", "ghoṛī", "H", "horse"),
        word("0-18", "ghʊṇḍɪ", "ktg", "doll"), word("0-28", "ghʊṇḍɪ", "ktg", "doll"),
    ]
    remapped, registry = assign_ids(after, registry, None, respellings)
    assert [remapped[new] for new in ("0-9", "0-10", "0-11", "0-18", "0-28")] == list(mapping.values())
    assert assign_ids(after, registry, None, respellings)[0] == remapped
