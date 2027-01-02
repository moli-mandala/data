import csv
from collections import Counter
from pathlib import Path

import pytest

from burushaski_comparisons import (
    COMPARISON_FIELDS,
    append_comparisons,
    project_claims,
    review_anchor,
    reviewed_sample_candidates,
)
from compiled import awaits_rebuild, curated_links


ROOT = Path(__file__).parents[1]


def unified_row(
    form_id,
    language,
    form,
    gloss="",
    origin="",
    source="",
    relation="",
    variant_of="",
    etymology="",
):
    return [
        form_id, language, form, gloss, "", "", form, "", "", "", source,
        origin, etymology, relation, "", variant_of, "",
    ]


def test_projection_keeps_distinct_lexemes_and_preserves_internal_variants():
    cdial = unified_row("644", "Indo-Aryan", "ardʰá", "half")
    main = unified_row(
        "bur-1", "Bur", "áḍa", "remaining", "644", "berger", "reflex"
    )
    dialect = unified_row(
        "bur-2", "Bur", "áḍe", "", "644", "berger", "variant", "bur-1"
    )
    homonym = unified_row(
        "bur-3", "Bur", "qalt", "different", "644", "berger", "reflex"
    )
    rows = [cdial, main, dialect, homonym]

    proto, keys, comparisons, audit = project_claims(
        rows,
        {"Bur": "Burushaski", "PBr": "Burushaski", "Indo-Aryan": "OIA"},
        {"berger-entry-1": "bur-1", "berger-entry-1-dialect": "bur-2"},
        {"OIA"},
    )

    assert len(proto) == 2
    assert all(row[2] == row[6] == "" for row in proto)
    assert len(keys) == 2
    assert len(comparisons) == 2
    assert {row["Compared_Entry_ID"] for row in comparisons} == {"644"}
    assert {row["Relation"] for row in comparisons} == {"related"}
    assert {row["Direction"] for row in comparisons} == {"undetermined"}
    assert len({main[11], dialect[11], homonym[11]}) == 2
    assert main[13] == "reflex"
    assert (dialect[13], dialect[15]) == ("variant", "bur-1")
    assert homonym[13] == "reflex"
    assert {row["Status"] for row in audit} == {"converted"}


def test_projection_traces_indirect_cdial_path_without_retaining_cross_family_sibling():
    cdial = unified_row("4683", "Indo-Aryan", "cará", "moving")
    shina = unified_row("sh-1", "Sh", "ʦəri", "moving", "4683", "CDIAL", "reflex")
    bur = unified_row(
        "bur-1", "Bur", "ʦər", "moving", "sh-1", "CDIAL", "variant", "sh-1"
    )
    proto, _keys, comparisons, audit = project_claims(
        [cdial, shina, bur],
        {"Bur": "Burushaski", "PBr": "Burushaski", "Sh": "Shinaic", "Indo-Aryan": "OIA"},
        {},
        {"OIA", "Shinaic"},
        {"bur-1": "14406"},
    )

    assert len(proto) == len(comparisons) == len(audit) == 1
    assert comparisons[0]["Compared_Entry_ID"] == "4683"
    assert comparisons[0]["Source"] == "CDIAL[entry 14406]"
    assert "cross-reference chain resolves to CDIAL 4683" in comparisons[0]["Evidence"]
    assert audit[0]["Claim_Source_Entry_ID"] == "14406"
    assert (bur[11], bur[13], bur[15], bur[16]) == (proto[0][0], "reflex", "", "")


def test_an_accepted_form_heads_the_entry_of_a_comparison():
    def rows():
        return [
            unified_row("3138", "Indo-Aryan", "kā́sā", "cough"),
            unified_row("hunza", "Bur", "qʰus", "cough", "3138", "berger", "reflex"),
            unified_row("yasin", "Bur", "xos", "cough", "", "berger", "variant", "hunza"),
        ]

    clades = {"Bur": "Burushaski", "PBr": "Burushaski", "Indo-Aryan": "OIA"}
    keys = {"berger-1": "hunza", "berger-1:yasin": "yasin"}
    plain, _, _, _ = project_claims(rows(), clades, keys, {"OIA"})
    accepted = {
        "Set_ID": plain[0][0].removeprefix("pbsk-"), "Proto_Form": "*qʰús", "Evidence_Keys": "berger-1|berger-1:yasin",
        "Tags": "jambu-reconstruction loanword", "Source": "jambu2026burushaski",
    }
    other = {"Set_ID": "berger-2", "Proto_Form": "*áḍa", "Evidence_Keys": "berger-2|berger-2:yasin"}
    words = rows()
    proto, _, comparisons, _ = project_claims(words, clades, keys, {"OIA"}, catalog=[accepted, other])
    assert [row[0] for row in proto] == [plain[0][0]] and len(comparisons) == 1
    form, original, tags, source, note = (proto[0][index] for index in (2, 6, 9, 10, 12))
    assert (form, original, tags, source) == ("*qʰús", "*qʰús", accepted["Tags"], accepted["Source"])
    assert "No reconstruction is proposed" in plain[0][12] and "No reconstruction is proposed" not in note
    # both words hang on the entry, as in any other set with a form, and the Yasin one no longer on that of Hunza
    assert [(row[11], row[13], row[15]) for row in words[1:]] == [(proto[0][0], "reflex", "")] * 2
    with pytest.raises(ValueError, match="without an entry for their comparison: .*ia-1-gone"):
        project_claims(rows(), clades, keys, {"OIA"}, catalog=[accepted | {"Set_ID": "ia-1-gone"}])


def test_append_comparisons_replaces_only_prior_burushaski_projection(tmp_path):
    path = tmp_path / "comparisons.csv"
    retained = {
        "ID": "dedr:1:cdial:2", "Entry_ID": "1", "Compared_Entry_ID": "2",
        "Relation": "related", "Direction": "undetermined", "Confidence": "medium",
        "Source": "dedr", "Evidence": "retained",
    }
    stale = {
        "ID": "burushaski:old", "Entry_ID": "old", "Compared_Entry_ID": "2",
        "Relation": "related", "Direction": "undetermined", "Confidence": "low",
        "Source": "berger", "Evidence": "stale",
    }
    replacement = stale | {"ID": "burushaski:new", "Entry_ID": "new", "Evidence": "fresh"}
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows([retained, stale])

    append_comparisons([replacement], path)
    append_comparisons([replacement], path)

    assert dict_rows(path) == [replacement, retained]


def dict_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_compiled_burushaski_cdial_claims_are_comparisons_not_borrowings():
    forms = {row["ID"]: row for row in dict_rows(ROOT / "cldf/forms.csv")}
    edges = dict_rows(ROOT / "cldf/edges.csv")
    comparisons = [
        row for row in dict_rows(ROOT / "cldf/comparisons.csv")
        if row["ID"].startswith("burushaski:")
    ]
    audit = dict_rows(ROOT / "data/burushaski-indo-aryan-comparisons-audit.csv")

    assert comparisons
    projected = {
        form_id for form_id, row in forms.items()
        if row["Language_ID"] == "PBr"
        and "The CDIAL link is retained as a cross-family comparison" in row["Etymology"]
    }
    assert len(projected) == len({row["Proto_Burushaski_ID"] for row in audit})
    assert all("jambu-reconstruction" in forms[form_id]["Tags"].split()
               if forms[form_id]["Form"] or forms[form_id]["Original"]
               else "No reconstruction is proposed" in forms[form_id]["Etymology"] for form_id in projected)
    rank1 = {
        edge["Child_ID"]: edge["Parent_ID"]
        for edge in edges
        if edge["Rank"] == "1" and edge["Kind"] in {"reflex", "variant", "borrowed"}
    }

    def reaches_projected(form_id):
        seen = set()
        while form_id in rank1 and form_id not in seen:
            seen.add(form_id)
            form_id = rank1[form_id]
            if form_id in projected:
                return True
        return False

    compiled_descendants = sum(
        forms[form_id]["Language_ID"] == "Bur" and reaches_projected(form_id)
        for form_id in forms
    )
    # Each claim's word hangs on its placeholder. Dialect variants nested beneath such a word
    # inherit the grouping edge but do not independently assert the cross-family comparison.
    # An entry with an accepted form also has the other words that the form rests on.
    direct = {child for child, parent in rank1.items() if parent in projected}
    assert all(forms[child]["Language_ID"] == "Bur" for child in direct)
    # A word that was linked later because it is the same one (Berger's bras 'rice') is no claim of its source.
    claimed = {child for child in direct if not forms[rank1[child]]["Form"] and not curated_links(child)}
    assert len(claimed) <= len(audit) <= compiled_descendants
    assert {item for row in audit for item in row["Comparison_IDs"].split("|")} == {
        row["ID"] for row in comparisons
    }
    # A loan from Indo-Aryan that Jambu found itself, such as ganṭí 'pickaxe' in its set j145, is no claim of a source.
    assert not any(
        edge["Kind"] == "borrowed"
        and forms[edge["Child_ID"]]["Language_ID"] == "Bur"
        and forms[edge["Parent_ID"]]["Language_ID"] == "Indo-Aryan"
        and not curated_links(edge["Child_ID"])
        for edge in edges
    )
    for row in comparisons:
        assert forms[row["Entry_ID"]]["Language_ID"] == "PBr"
        assert forms[row["Compared_Entry_ID"]]["Language_ID"] == "Indo-Aryan"
        assert (row["Relation"], row["Direction"]) == ("related", "undetermined")
        assert row["Evidence"].strip()

    assert Counter(row["Status"] for row in audit) == {"converted": len(audit)}


def test_relationship_audit_and_review_sample_are_complete():
    audit = dict_rows(ROOT / "data/burushaski-indo-aryan-comparisons-audit.csv")
    sample = dict_rows(ROOT / "data/burushaski-indo-aryan-comparisons-sample.csv")

    # The build writes this audit. It grows with every Burushaski word that CDIAL or Berger gains.
    # The new reading of Berger took 61 rows out, words that stood there twice, and added 44 sets.
    # The new reading of CDIAL takes one more out: yom 'pair', which Turner names at 10493 only to reject it. So do his
    # Addenda (14547): biḍiro is the source of a Shina word that he deletes there.
    assert len(audit) >= 609
    assert len({row["Proto_Burushaski_ID"] for row in audit}) >= 414
    assert len({item for row in audit for item in row["Comparison_IDs"].split("|")}) >= 424
    assert sum(row["Claim_Source_Entry_ID"] != row["CDIAL_ID"] for row in audit) >= 13
    assert len(sample) == 20
    assert {row["Review"] for row in sample} == {"ok"}

    dictionary = {}
    for name in ("20260726-berger-auto.csv", "20220930-berger.csv"):
        with (ROOT / "data/other/forms" / name).open(encoding="utf-8", newline="") as handle:
            dictionary |= {row[10]: row for row in csv.reader(handle)}
    berger = [row for row in sample if row["Source_Key"]]
    assert len(berger) == 13
    for row in berger:
        word = dictionary[row["Source_Key"]]
        assert (word[1], word[3], word[7], word[9]) == (
            row["CDIAL_ID"], row["Gloss"], row["Source"], row["Claim_Evidence"]
        )
    if not awaits_rebuild("Berger 1998", (key for key in dictionary if ":yasin:" in key)):
        assert [review_anchor(row) for row in sample] == [
            review_anchor(row) for row in reviewed_sample_candidates(audit)
        ]
