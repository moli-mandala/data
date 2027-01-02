"""Record the words that Dravidian languages borrowed, mostly from Indo-Aryan, as loans.

Two works number such words in sets of their own: Emeneau and Burrow's *Dravidian Borrowings from
Indo-Aryan* (``dbiaN``) and the appendix of DEDR, a "Supplement to DBIA" (``daN``).  Both reach the
build as blank Proto-Dravidian entries, which files their words as inherited.
``data/dravidian-loan-sets.csv`` holds one decision for every set, read from its printed article:

    loan  every word of the set is ``borrowed`` from Donor_ID, and the set redirects to that entry
    open  the source leaves the donor or the direction open: the set stays as it is, and Donor_ID
          (if any) is only the Indo-Aryan entry it is compared with

A compound that cites such a set for one of its parts, as Badaga *hattu sa:vira* 'ten thousand' does
for *sa:vira*, is no loan itself: it keeps its link as a compound, and that part leads to the donor.

Word rows keep the set numbers of their books, on which permanent IDs depend, so the links are
rewritten after ID assignment.  The donors that Turner's dictionary lacks are entries in
``data/other/params/20261231-dravidian-loan-donors.csv``.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLE = "data/dravidian-loan-sets.csv"
FIELDS = ["Set_ID", "Decision", "Donor_ID", "Donor_Form", "Uncertain", "Source", "Note"]
# The text of the Nth set stands at this position + N on its donor, after every other source text.
TEXT_POSITION = 400_000
# The links of a compound or derived word to what it is made of.
PARTS = ("component", "derived")


def read_loan_sets(root="."):
    """Return the table as ``{Set_ID: row}``; a build without it has no loan sets."""
    path = Path(root) / TABLE
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path} columns are {reader.fieldnames!r}, expected {FIELDS!r}")
        rows = list(reader)
    sets = {}
    for row in rows:
        set_id = row["Set_ID"]
        if not re.fullmatch(r"(?:dbia|da)\d+[a-z]?", set_id) or set_id in sets:
            raise ValueError(f"{path}: invalid or repeated set {set_id!r}")
        if row["Decision"] not in {"loan", "open"} or row["Uncertain"] not in {"", "yes"}:
            raise ValueError(f"{path}: invalid decision for {set_id}")
        if row["Decision"] == "loan" and not row["Donor_ID"]:
            raise ValueError(f"{path}: loan set {set_id} has no donor")
        if row["Decision"] == "open" and (row["Uncertain"] or not row["Note"].strip()):
            raise ValueError(f"{path}: open set {set_id} needs a note, and only a loan is uncertain")
        if not re.fullmatch(r"(?:dbia|dedr)\[[^\]]+\]", row["Source"]):
            raise ValueError(f"{path}: invalid source for {set_id}: {row['Source']!r}")
        sets[set_id] = row
    return sets


def is_loan(sets, entry_id):
    return entry_id in sets and sets[entry_id]["Decision"] == "loan"


def drop_replaced_comparisons(comparisons, sets):
    """Return the comparisons that no loan link replaces, and what DEDR prints in the others.

    The notes are ``{Set_ID: [Kind, Format, Content, Source]}``.  Remarks quoted from Turner are
    left out, because the donor entry already shows Turner's whole text.
    """
    kept, notes = [], {}
    for row in comparisons:
        replaced = [i for i in (row["Entry_ID"], row["Compared_Entry_ID"]) if is_loan(sets, i)]
        if not replaced:
            kept.append(row)
        elif not row["Source"].startswith("CDIAL"):
            for set_id in replaced:
                notes.setdefault(set_id, ["comparison", "text", row["Evidence"], row["Source"]])
    return kept, notes


def move_texts(entry_texts, sets, notes):
    """Yield the entry-text rows with the text of every loan set placed on its donor."""
    moved = {}
    for form_id, position, *text in entry_texts:
        if not is_loan(sets, form_id):
            yield [form_id, position, *text]
        elif form_id in moved:
            raise ValueError(f"Loan set {form_id} has more than one source text")
        else:
            moved[form_id] = text
    for number, (set_id, row) in enumerate(sets.items(), 1):
        text = moved.get(set_id) or notes.get(set_id)
        if text and row["Decision"] == "loan":
            yield [row["Donor_ID"], TEXT_POSITION + number, *text]


def link_loans(forms, edges, sets, aliases, dravidian, indo_aryan):
    """Mutate forms, edges and aliases in place; return how many links changed, by reason.

    ``dravidian`` and ``indo_aryan`` are the language IDs of the two families.
    """
    by_id = {row["ID"]: row for row in forms}

    def entry(entry_id):
        row = by_id.get(entry_id) or by_id.get(aliases.get(entry_id))
        if row is None:
            raise ValueError(f"No entry {entry_id}, which {TABLE} names")
        return row

    loans = {}
    for set_id, row in sets.items():
        if row["Decision"] != "loan":
            continue
        donor = entry(row["Donor_ID"])
        if donor.get("Redirect") or donor["Language_ID"] in dravidian:
            raise ValueError(f"Donor {row['Donor_ID']} of {set_id} is a redirect or is Dravidian")
        donor = donor["ID"]
        loans[entry(set_id)["ID"]] = (donor, row)
        # Earlier builds had a source-local donor for some sets; its public ID leads to the donor.
        retired = aliases.get(f"{set_id}-ia")
        if retired and retired not in by_id:
            aliases[f"{set_id}-ia"] = aliases[retired] = donor

    changed = Counter()
    for edge in edges:
        child = by_id[edge["Child_ID"]]
        if edge["Parent_ID"] in loans:
            donor, row = loans[edge["Parent_ID"]]
            if child["Language_ID"] not in dravidian or edge["Kind"] not in ("reflex", *PARTS):
                raise ValueError(f"Unexpected link to loan set {row['Set_ID']}: {edge}")
            edge["Parent_ID"] = donor
            if edge["Kind"] in PARTS:
                changed["part of a compound"] += 1
                continue
            edge.update(Kind="borrowed", Source=edge["Source"] or row["Source"])
            if row["Uncertain"]:
                tags = child["Tags"].split()
                child["Tags"] = " ".join(dict.fromkeys([*tags, "uncertain"]))
            changed["loan set"] += 1
        elif (
            # The rule of unify_cldf.mark_cross_family_borrowings, for links an overlay added.
            edge["Kind"] == "reflex" and child["Language_ID"] in dravidian
            and by_id[edge["Parent_ID"]]["Language_ID"] in indo_aryan
        ):
            edge["Kind"] = "borrowed"
            changed["direct link"] += 1
    for entry_id, (donor, _row) in loans.items():
        by_id[entry_id].update(Redirect=donor, Status="entry")
    return changed


def apply_to_build(forms, edges_path, aliases, root=ROOT):
    """Final pipeline hook, after ID assignment, editorial overlays and the origins of Nuristani words."""
    from edges_build import EDGES_HEADER, validate_edge_dicts
    from unify_cldf import DRAVIDIAN_CLADES, INDO_ARYAN_CLADES, load_language_clades

    clades = load_language_clades(root / "cldf/languages.csv")
    with edges_path.open(encoding="utf-8", newline="") as stream:
        edges = list(csv.DictReader(stream))
    changed = link_loans(
        forms, edges, read_loan_sets(root), aliases,
        {language for language, clade in clades.items() if clade in DRAVIDIAN_CLADES},
        {language for language, clade in clades.items() if clade in INDO_ARYAN_CLADES},
    )
    edges.sort(key=lambda e: (
        e["Child_ID"], e["Kind"], int(e["Rank"] or 1), int(e["Pos"] or 0), e["Parent_ID"]))
    validate_edge_dicts(edges, {row["ID"]: row.get("Status", "") for row in forms})
    with edges_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EDGES_HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(edges)
    return changed
