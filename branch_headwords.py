#!/usr/bin/env python3
"""Head a DEDR entry that has no Proto-Dravidian form with the reconstruction of its branch.

Where no book has a Proto-Dravidian form, ``unify_cldf.py`` can only put one of the words at the head of the entry (tag
``not-reconstructed``).  Nearly all of these entries have a reconstruction for one branch of the family, though.  This
step makes it the headword and its branch the language of the entry; the cited word stays in the list below it.  Aryaman
Arora accepted this on 2026-12-31.

    uv run python branch_headwords.py           # rewrites the tables; the build runs it after reconstruction_spelling.py
    uv run python branch_headwords.py --list    # what it decides for each entry, without writing anything

No language inherits from the reconstruction of another branch.  So a form comes to the head only where all words of the
entry, apart from loans, belong to its branch.  Elsewhere the cited word stays, and the note in
``cldf/pdr-headword-audit.csv`` names the languages that the form leaves out.  Where Aryaman accepted a form of Jambu's
own for the entry (``data/reconstructions/dravidian.csv``), no published one is considered.

The step needs the final links, since the etymology sidecars add words of other sources to these entries.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict

from edges_build import EDGES_HEADER, validate_edge_dicts
from edges_util import DRAVIDIAN_BRANCHES
from reconstruction_spelling import EDGES, FORMS, HEADWORDS, ROOT, nfc, write
from reconstructions import OWN_TAG, is_own
from unify_cldf import DRAVIDIAN_CLADES

WITHOUT_A_FORM = {"dedr-reflex", "unresolved"}  # the tiers of unify_cldf.py that this step can improve on

# Published forms that none of the words of their entry can come from; some stand under a wrong number in the database.
MISFITS = {
    "d345": "*j-",  # Kannada āni, Telugu āni-kāya: the other form of the entry, *āny-, fits
    "d349": "*lēṛ",  # Kannada āḍēlu, Telugu āṇṭalai
    "d2578": "*arí-",  # Kota jiv, Kannada jum, Telugu juvvu
}

csv.field_size_limit(2**31 - 1)


def below(entry_id: str, children: dict[str, list[str]]) -> set[str]:
    """The IDs of all rows that go back to this entry without a loan in between."""
    found, waiting = set(), [entry_id]
    while waiting:
        for child in children.get(waiting.pop(), ()):
            if child not in found:
                found.add(child)
                waiting.append(child)
    return found


def left_out(form: dict, rows: list[dict], clades: dict[str, str]) -> list[str]:
    """The Dravidian languages in these rows that lie outside the branch of this form."""
    inside = DRAVIDIAN_BRANCHES[form["Language_ID"]]
    return list(dict.fromkeys(
        row["Language_ID"] for row in rows
        if row["Language_ID"] not in DRAVIDIAN_BRANCHES and clades.get(row["Language_ID"]) in DRAVIDIAN_CLADES - inside
    ))


def choose(entry_id: str, rows: list[dict], clades: dict[str, str]) -> tuple[dict | None, bool]:
    """The best form for the head of an entry, and whether it can stand there.

    ``rows`` are the rows below the entry, in the order of the table.  Of several published forms the one for the widest
    branch wins, because the others can descend from it, and then the first one, as for Proto-Dravidian.  A form that
    its book gives for another number comes last: it may be of an entry that was joined with this one.
    """
    def of_another(row: dict) -> bool:
        number = re.search(r"DEDR (\d+)", row["Source"])
        return number is not None and f"d{number[1]}" != entry_id

    forms = [row for row in rows if row["Language_ID"] in DRAVIDIAN_BRANCHES and row["Form"].startswith("*")]
    forms = [row for row in forms if is_own(row)] or [row for row in forms if row["Form"] != MISFITS.get(entry_id)]
    forms.sort(key=lambda row: (-len(DRAVIDIAN_BRANCHES[row["Language_ID"]]), of_another(row)))
    for form in forms:
        if not left_out(form, rows, clades):
            return form, True
    return (forms[0] if forms else None), False


def put_at_head(entry: dict, form: dict, decision: dict, names: dict[str, str]) -> None:
    """Change the row of the entry and the decision on its headword.  The form keeps its own row."""
    printed = "*" + nfc(form["Original"]).lstrip("*") if form["Original"] else ""
    tags = [tag for tag in entry["Tags"].split() if tag != "not-reconstructed"]
    # a published form that its own source doubts ("*aṭ- (?)") is no surer at the head of the entry
    of_form = [OWN_TAG] if is_own(form) else [tag for tag in form["Tags"].split() if tag == "uncertain"]
    # the entry has cited the source of the word at its head beside its own number in DEDR
    sources = [source for source in entry["Source"].split(";") if source not in decision["Source"].split(";")]
    entry.update(
        Language_ID=form["Language_ID"], Form=form["Form"], Original=printed if printed != nfc(form["Form"]) else "",
        Tags=" ".join(dict.fromkeys([*tags, *of_form])),
        Source=";".join(dict.fromkeys([*sources, *form["Source"].split(";")])),
    )
    whose = "Jambu's own form" if is_own(form) else "The published form"
    decision.update(
        Headword=form["Form"], Strategy="jambu-branch" if is_own(form) else "merriam-branch", Source_Form_ID=form["ID"],
        Source_Language_ID=form["Language_ID"], Source=form["Source"], Tags=" ".join(of_form),
        Note=f"{whose} for {names[form['Language_ID']]}; no PDr reconstruction is available.",
    )


def head_entries(
    rows: dict[str, dict], edges: list[dict], audit: list[dict], clades: dict[str, str], names: dict[str, str]
) -> Counter:
    """Change the entries, the links of their reconstructions and the audit in place.  ``rows`` has the table's order."""
    children, links = defaultdict(list), defaultdict(list)
    for edge in edges:
        if edge["Rank"] == "1" and edge["Kind"] in ("reflex", "variant"):
            children[edge["Parent_ID"]].append(edge["Child_ID"])
            links[edge["Parent_ID"]].append(edge)
    order = {form_id: number for number, form_id in enumerate(rows)}
    done = Counter()
    for decision in audit:
        entry_id = decision["Parameter_ID"]
        entry = rows[entry_id]
        if decision["Strategy"] not in WITHOUT_A_FORM or entry.get("Redirect"):
            continue
        group = [rows[form_id] for form_id in sorted(below(entry_id, children), key=order.get)]
        form, fits = choose(entry_id, group, clades)
        if form is None:
            done["none"] += 1
        elif not fits:
            done["left out"] += 1
            missing = ", ".join(names[language] for language in left_out(form, group, clades))
            note = f"{form['Form']} for {names[form['Language_ID']]} leaves out {missing}."
            if note not in decision["Note"]:
                decision["Note"] += f" {note}"
        else:
            put_at_head(entry, form, decision, names)
            done[form["Language_ID"]] += 1
            inside = DRAVIDIAN_BRANCHES[form["Language_ID"]]
            for link in links[entry_id]:
                language = rows[link["Child_ID"]]["Language_ID"]
                # Only the form of a smaller branch can descend from the headword.  Any other is a rival of it.
                if language in DRAVIDIAN_BRANCHES and not DRAVIDIAN_BRANCHES[language] < inside:
                    link["Kind"] = "variant"
    return done


def main() -> None:
    with (ROOT / "cldf/languages.csv").open(encoding="utf-8", newline="") as handle:
        languages = list(csv.DictReader(handle))
    clades = {row["ID"]: row["Clade"] for row in languages}
    names = {row["ID"]: row["Name"] for row in languages}
    with HEADWORDS.open(encoding="utf-8", newline="") as handle:
        audit = list(csv.DictReader(handle))
    with FORMS.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns, rows = reader.fieldnames, {row["ID"]: row for row in reader}
    with EDGES.open(encoding="utf-8", newline="") as handle:
        edges = list(csv.DictReader(handle))

    done = head_entries(rows, edges, audit, clades, names)
    if "--list" in sys.argv[1:]:
        for row in audit:
            if row["Strategy"] in WITHOUT_A_FORM or row["Strategy"].endswith("-branch"):
                print(row["Parameter_ID"], row["Strategy"], row["Headword"], row["Note"], sep="\t")
        return
    write(FORMS, columns, rows.values())
    edges.sort(key=lambda edge: (
        edge["Child_ID"], edge["Kind"], int(edge["Rank"] or 1), int(edge["Pos"] or 0), edge["Parent_ID"]))
    validate_edge_dicts(edges, {form_id: row["Status"] for form_id, row in rows.items()})
    write(EDGES, EDGES_HEADER, edges)
    write(HEADWORDS, list(audit[0]), audit)
    kept = done.pop("none", 0), done.pop("left out", 0)
    print(f"{done.total()} DEDR entries headed by the form of a branch ({', '.join(f'{k} {n}' for k, n in done.most_common())}); "
          f"{kept[1]} keep a cited word because the form leaves out a language, {kept[0]} because there is none")


if __name__ == "__main__":
    main()
