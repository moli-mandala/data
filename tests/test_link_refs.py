import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parents[1]))

from link_refs import build_resolver, compute_merges, extract_derivations, extract_roots, linkify


def test_cf_bracket_is_not_parsed_as_an_etymology():
    params = [{
        "ID": "5550",
        "Description": (
            "<number>5550</number> <b>ḍimba</b> [Cf. <i>ḍimbikā</i>- — perh. belongs "
            'to group of *<smallcaps><a data-entry="5549a">ḍibba</a></smallcaps>-]'
        ),
    }]

    assert extract_derivations(params) == []


def test_non_cf_ancestry_after_commentary_is_still_parsed():
    params = [{
        "ID": "child",
        "Description": (
            '[possibly related — <smallcaps><a data-entry="parent">parent</a></smallcaps>-]'
        ),
    }]

    assert extract_derivations(params) == [("child", "parent")]


def test_cf_structured_dash_and_colon_suffixes_are_parsed():
    params = [
        {
            "ID": "compound-dash",
            "Description": (
                '[Cf. comparison. — <smallcaps><a data-entry="left">left</a></smallcaps>-, '
                '<smallcaps><a data-entry="right">right</a></smallcaps>-]'
            ),
        },
        {
            "ID": "compound-colon",
            "Description": (
                '[Cf. comparison: <smallcaps><a data-entry="left">left</a></smallcaps>-, '
                '<smallcaps><a data-entry="right">right</a></smallcaps>-]'
            ),
        },
        {
            "ID": "shared-smallcaps",
            "Description": (
                '[Cf. <smallcaps>comparison — <a data-entry="left">left</a>, '
                '<a data-entry="right">right</a></smallcaps>-]'
            ),
        },
        {
            "ID": "spaced-hyphen",
            "Description": (
                '[Cf. comparison - <smallcaps><a data-entry="left">left</a>, '
                '<a data-entry="right">right</a></smallcaps>-]'
            ),
        },
        {
            "ID": "bound-component-hyphen",
            "Description": (
                '[Cf. <smallcaps>comparison. -<a data-entry="left">left</a>, '
                '<a data-entry="right">right</a></smallcaps>]'
            ),
        },
    ]

    assert extract_derivations(params) == [
        ("compound-dash", "left"),
        ("compound-dash", "right"),
        ("compound-colon", "left"),
        ("compound-colon", "right"),
        ("shared-smallcaps", "left"),
        ("shared-smallcaps", "right"),
        ("spaced-hyphen", "left"),
        ("spaced-hyphen", "right"),
        ("bound-component-hyphen", "left"),
        ("bound-component-hyphen", "right"),
    ]


def test_cf_prose_suffix_is_not_parsed_even_when_it_contains_a_link():
    params = [{
        "ID": "child",
        "Description": (
            '[Cf. comparison. — See list s.v. '
            '<smallcaps><a data-entry="parent">parent</a></smallcaps>-]'
        ),
    }]

    assert extract_derivations(params) == []


def test_cf_root_requires_a_structured_suffix():
    params = [
        {
            "ID": "structured",
            "Description": "[Cf. comparison. — √<smallcaps>gam</smallcaps>]",
        },
        {
            "ID": "comparison-only",
            "Description": "[Cf. √<smallcaps>car</smallcaps>]",
        },
        {
            "ID": "root-before-prose",
            "Description": (
                "[Cf. <smallcaps>comparison: √gam</smallcaps> — Or possibly something else]"
            ),
        },
        {
            "ID": "semicolon-root",
            "Description": "[Cf. comparison; √<smallcaps>gam</smallcaps>]",
        },
    ]

    root_params, edges, _root_map = extract_roots(params)

    # The comparison-only root remains a link target, but creates no ancestry edge. Keeping it in
    # the root catalog also prevents later r… IDs from being renumbered.
    assert [row["Name"] for row in root_params] == ["√car", "√gam"]
    assert edges == [
        ("structured", "r2"),
        ("root-before-prose", "r2"),
        ("semicolon-root", "r2"),
    ]


def test_addenda_join_the_article_that_they_add_to():
    entries = {
        "103": "<b>aṅkapāli-, -ikā</b> f. 'embrace' lex.",
        "2245": "<b>úpaviśati</b> 'sits down' ŚBr. — Pp. <b>upaviṣṭa-</b> 'seated' KātyŚr.",
        "5401": "<b>*jhuṇṭa</b>² 'tangle'. 4. <b>*jhūṭa-</b>².",
        "5407": "<b>*jhūṭṭha</b> 'false'.",
        "6658": "<b>dvā́daśa</b> 'twelve' RV. 2. <b>duvā́daśa</b> RV.",
        "6659": "<b>dvādaśá</b> 'twelfth' VS.",
        "7027": "<b>náśyati</b> 'is lost' RV. 2. Pp. <b>naṣṭá-</b> RV.",
        "7028": "<b>*náśyatara</b> 'x'. 2. <b>náśyati</b>.",
        "7815": "<b>parijvalati</b> intr. 'burns' Kir.",
        "7817a": "<b>parijvalati</b>",
        "13000": "<b>siñcáti</b> 'sprinkles'. 2. <b>*siktra-</b>.",
        "13001": "<b>sikthá</b> 'wax'. 2. <b>*siktra-</b>.",
        "14199": "<b>aṅkapāli-</b>",
        "14327": "<b>upaviṣṭa-</b>",
        "14532": "<b>*jhūṭa-²</b>",
        "14636": "<b>dvā́daśa</b>",
        "14659": "<b>naśyati</b>",  # accents are often left out, and the first head-word comes first
        "14660": "<b>naṣṭá-</b>",
        "14674": "<b>parijvalati</b>",
        "14700": "<b>*siktra-</b>",  # two articles have it, so it stays by itself
        "14701": "<b>*jhūṭa-</b>",
    }
    rows = [{"ID": number, "Description": f"<number>{number}</number> {text}"} for number, text in entries.items()]
    assert compute_merges(rows) == {
        "14199": "103", "14327": "2245", "14532": "5401", "14636": "6658",
        "14659": "7027", "14660": "7027", "14674": "7815",
    }


def test_the_headword_of_a_joined_addendum_leads_to_its_article():
    entries = {
        "1707": "<b>utkaṇṭaka</b> 'horripilated' Hcar. [<smallcaps>káṇṭaka</smallcaps>-]",
        "2668": "<b>kaṇṭa</b>¹ m. 'thorn' BhP. 2. <b>káṇṭaka-</b> m. 'thorn' ŚBr.",
        "2670": "<b>kaṇṭin-</b> 'thorny' [<smallcaps>kaṇṭa</smallcaps>-]",
        "14347": "<b>kaṇṭa-¹</b>",
        "14348": "<b>káṇṭaka-</b>",
    }
    rows = [{"ID": number, "Description": f"<number>{number}</number> {text}"} for number, text in entries.items()]
    merges = compute_merges(rows)
    assert merges == {"14347": "2668", "14348": "2668"}
    resolve = build_resolver(rows, merges)
    linked = [dict(row, Description=linkify(row["Description"], resolve)[0]) for row in rows]
    assert extract_derivations(linked) == [("1707", "2668"), ("2670", "2668")]
