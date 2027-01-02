import csv
from collections import Counter
from pathlib import Path

import pytest

from burushaski_comparisons import (
    COMPARISON_FIELDS,
    append_comparisons,
    load_same_words,
    project_claims,
    review_anchor,
    reviewed_sample_candidates,
)
from compiled import awaits_rebuild, curated_links, form_ids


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


CLADES = {"Bur": "Burushaski", "PBr": "Burushaski", "Indo-Aryan": "OIA"}


def same_word(cdial, form, key, source="CDIAL", comparison="kept"):
    return {"CDIAL_ID": cdial, "Source": source, "Form": form, "Berger_Key": key, "Comparison": comparison}


def quoted_words():
    """Two words that Turner quotes, each in Berger's dictionary as well: one is compared with another entry
    there, the other has a Yasin form and so an entry of the catalog."""
    return {row[0]: row for row in (
        unified_row("4199", "Indo-Aryan", "gōdhūma", "wheat"),
        unified_row("4287", "Indo-Aryan", "*gūra"),
        unified_row("1008", "Indo-Aryan", "ākāśá", "sky"),
        unified_row("1009", "Indo-Aryan", "*ākāsya"),
        unified_row("pbsk-berger-7", "PBr", "", "wheat", etymology="Berger's words."),
        unified_row("gur", "Bur", "gur", "wheat", "pbsk-berger-7", "berger", "reflex"),
        unified_row("gur-yasin", "Bur", "guri", "wheat", "pbsk-berger-7", "berger", "reflex"),
        unified_row("ayas", "Bur", "ayáś", "sky", "1009", "berger", "reflex"),
        unified_row("turner-gur", "Bur", "gūr", "wheat", "4287", "CDIAL", "borrowed"),
        unified_row("survey-gur", "Bur", "gur", "wheat", "4287", "backstrom1992", "borrowed"),
        unified_row("turner-ayas", "Bur", "aiyʌš", "sky", "1008", "CDIAL", "borrowed"),
    )}


QUOTED_KEYS = {"berger-7": "gur", "berger-7:yasin": "gur-yasin", "berger-9": "ayas"}
QUOTED = [same_word("4287", "gūr", "berger-7"), same_word("4287", "gur", "berger-7", "backstrom1992"),
          same_word("1008", "aiyʌš", "berger-9")]


def test_a_quoted_word_joins_the_entry_of_bergers_word():
    words = quoted_words()
    plain, _, _, _ = project_claims(list(words.values()), CLADES, QUOTED_KEYS, {"OIA"})
    assert len(plain) == 3  # without the table each of the two words has an entry of its own beside Berger's

    words = quoted_words()
    proto, keys, comparisons, audit = project_claims(
        list(words.values()), CLADES, QUOTED_KEYS, {"OIA"}, same_words=QUOTED)
    sky = words["ayas"][11]
    assert [row[0] for row in proto] == [sky] and [key for _, key in keys] == [
        "proto-burushaski:indo-aryan:" + sky.removeprefix("pbsk-")]
    assert words["turner-ayas"][11] == sky and sky in {row[0] for row in plain}  # the address of Berger's entry stays
    assert proto[0][3] == "sky"
    for word in ("turner-gur", "survey-gur", "turner-ayas"):
        assert (words[word][13], words[word][15], words[word][16]) == ("reflex", "", "")
    # the entry of the catalog takes the word in and says what the comparison is
    assert words["turner-gur"][11] == words["survey-gur"][11] == words["gur"][11] == "pbsk-berger-7"
    assert words["pbsk-berger-7"][12].startswith("Berger's words. No reconstruction is proposed. The CDIAL link is")
    # every comparison comes along, each with its own entry of Turner's and its own source
    assert {(row["Entry_ID"], row["Compared_Entry_ID"], row["Source"].split("[")[0]) for row in comparisons} == {
        ("pbsk-berger-7", "4287", "CDIAL"), ("pbsk-berger-7", "4287", "backstrom1992"),
        (sky, "1008", "CDIAL"), (sky, "1009", "berger"),
    }
    assert len({row["ID"] for row in comparisons}) == 4
    assert {row["Legacy_Form_ID"]: (row["CDIAL_ID"], row["Proto_Source_Key"]) for row in audit} == {
        "turner-gur": ("4287", "proto-burushaski:berger-7"), "survey-gur": ("4287", "proto-burushaski:berger-7"),
        "turner-ayas": ("1008", keys[0][1]), "ayas": ("1009", keys[0][1]),
    }


def test_a_comparison_that_turner_takes_back_goes_and_the_word_stays():
    words = quoted_words()
    lines = [*QUOTED[:2], QUOTED[2] | {"Comparison": "withdrawn"}]
    _, _, comparisons, audit = project_claims(list(words.values()), CLADES, QUOTED_KEYS, {"OIA"}, same_words=lines)
    assert words["turner-ayas"][11] == words["ayas"][11]
    assert "1008" not in {row["Compared_Entry_ID"] for row in comparisons} | {row["CDIAL_ID"] for row in audit}


@pytest.mark.parametrize("lines, message", [
    ([*QUOTED, same_word("4199", "gur", "berger-7")], "no comparison has these words.*4199"),
    (QUOTED[1:], "only some of its words"),
    ([QUOTED[0], QUOTED[1] | {"Berger_Key": "berger-9"}, QUOTED[2]], "names two of Berger's"),
    ([*QUOTED, same_word("1009", "ayáś", "berger-9", "berger")], "stand with Berger's ayáś already"),
])
def test_the_table_of_quoted_words_fits_the_comparisons(lines, message):
    with pytest.raises(ValueError, match=message):
        project_claims(list(quoted_words().values()), CLADES, QUOTED_KEYS, {"OIA"}, same_words=lines)


def test_a_build_without_bergers_words_leaves_the_quoted_ones_where_they_are():
    words = {key: row for key, row in quoted_words().items() if key not in {"pbsk-berger-7", "gur", "gur-yasin", "ayas"}}
    proto, _, comparisons, _ = project_claims(list(words.values()), CLADES, {}, {"OIA"}, same_words=QUOTED)
    assert len(proto) == 2 and {row["Compared_Entry_ID"] for row in comparisons} == {"4287", "1008"}


def test_a_quoted_word_needs_an_entry_to_join():
    words = quoted_words()
    words["gur"][11] = words["gur"][13] = ""
    with pytest.raises(ValueError, match="Berger's gur has no entry"):
        project_claims(list(words.values()), CLADES, QUOTED_KEYS, {"OIA"}, same_words=QUOTED)


def test_the_quoted_words_and_bergers_are_in_their_sources():
    words = {}
    for name in ("20260726-berger-auto.csv", "20220930-berger.csv"):
        with (ROOT / "data/other/forms" / name).open(encoding="utf-8", newline="") as handle:
            words |= {row[10]: row[2] for row in csv.reader(handle)}
    with (ROOT / "data/other/forms/20230416-northern.csv").open(encoding="utf-8", newline="") as handle:
        quoted = {("backstrom1992", row[1], row[2], row[3]) for row in csv.reader(handle)}
    with (ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as handle:
        # Turner's Werchikwar is the Burushaski of Yasin.
        quoted |= {("CDIAL", "", row[2], "") for row in csv.reader(handle) if row[0] in {"Bur", "Werch"}}
    table = load_same_words()
    assert len({(line["CDIAL_ID"], line["Source"], line["Form"]) for line in table}) == len(table) >= 39
    for line in table:
        assert words[line["Berger_Key"]] == line["Berger_Form"]
        survey = line["Source"] == "backstrom1992"
        assert (line["Source"], line["CDIAL_ID"] if survey else "", line["Form"], line["Gloss"] if survey else "") in quoted
        assert line["Comparison"] in {"kept", "withdrawn"}
        assert line["Note"] or line["Comparison"] == "kept"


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
    # A word that was linked later because it is the same one (Berger's bras 'rice') is no claim of its source,
    # nor is Berger's word in an entry that took in the same word of Turner's or of the survey.
    joined = {rank1.get(form_ids().get(line["Berger_Key"])) for line in load_same_words()}
    claimed = {child for child in direct if not forms[rank1[child]]["Form"] and not curated_links(child)
               and not (rank1[child] in joined and forms[child]["Source"].startswith("berger"))}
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
    # The new reading of CDIAL takes one more out: yom 'pair', which Turner names at 10493 only to reject it.
    # The survey of 1992 makes no claim any more with 66 rows that are plain loans from Urdu or other words.
    assert len(audit) >= 540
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
