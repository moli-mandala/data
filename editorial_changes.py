"""Join what stands twice: two entries that are one set, and the two copies of a word that its dictionary lists twice.

Turner's dictionary (CDIAL) and the DEDR have some sets in two entries, and some words under two entries.
``data/editorial-changes.csv`` joins them.  Each row leads one address to another one:

    ID, Word         the address that goes, and its word, for the reader
    Into, Into_Word  the address that stays
    Gloss            the meaning of the word that stays, where it lacks a part of it
    Note             what the dictionary says at the other place and the word that stays lacks
    Source           who joined them
    Reason           of two entries, why they are one: the page shows it.  Of a word, why the other entry is not its
                     home: it stands beside that origin, the second possibility

A row without ``Into`` joins nothing: it gives an entry the meaning in ``Gloss`` and says why.

The address that goes may also be a number that Jambu had by mistake, and that its dictionary does not have: 12642-2
for Turner's 12643.  Sources and links that came in before go on naming it, and ``unify_cldf.py`` makes an entry of it
for them (``old_numbers``), which is then joined like any other.

Both keep their row in ``cldf/forms.csv``.  The one that goes names the other one in ``Redirect``, so that its address
leads on, and it has no links any more.

* An entry: its words hang on the other entry, whose page has the texts of both, and the reason.  What the entry was
  formed from goes, because the text says it.  A compound among its words that names its own parts has its origin from
  them and stays behind: Prakrit ``piukula`` is ``pitŕ̥`` and ``kúla``.
* A word: what hangs on it hangs on the other copy.  If it had another origin, this is the second possibility there.

``assign_form_ids.py`` calls this last, because the table names permanent addresses, and words of any source may hang
on them.  Two words are joined only if they are one word of one source: a meaning of its own needs its own row.
Aryaman decides which entries are one.
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from edges_build import EDGES_HEADER, validate_edge_dicts
from edges_util import PROTO_LANGS

ROOT = Path(__file__).resolve().parent
TABLE = "data/editorial-changes.csv"
FIELDS = ["ID", "Word", "Into", "Into_Word", "Gloss", "Note", "Source", "Reason"]
# The link of a word to its origin, and those to the words that it is formed from.
ORIGIN = ("reflex", "borrowed", "variant")
FORMATION = ("component", "derived")
# The tags for gender and word class. A word has them from its copy if it has none.
WORD_CLASS = {"m", "f", "n", "noun", "verb", "adj", "adv", "num", "pron"}
# In these languages Turner names the dialect of most words. In any other a word without one belongs to the whole language.
IN_DIALECTS = {"As", "Kal", "Mai", "Pas", "Phal", "RomWel", "Sh"}
# The number of an entry of CDIAL, and that of its part: 314a, 8390-2.
CDIAL_ENTRY = re.compile(r"(\d+[a-z]?)(?:-\d+x?)?")
# The site makes a block of its own of each text behind this mark (unify_cldf.py).
ADD_DELIM = "<!--addendum-->"
# The texts that come from another entry stand after every text that the entry has of its own.
TEXT_POSITION = 500_000


def read_changes(root=ROOT):
    """The rows of the table.  A build without it joins nothing."""
    path = Path(root) / TABLE
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path} columns are {reader.fieldnames!r}, expected {FIELDS!r}")
        rows = list(reader)
    kept = {row["Into"] for row in rows if row["Into"]}
    for address, number in Counter(row["ID"] for row in rows).items():
        if number > 1:
            raise ValueError(f"{path}: {address} goes to two places")
        if address in kept:
            raise ValueError(f"{path}: {address} goes and stays")
    for row in rows:
        if not row["Source"]:
            raise ValueError(f"{path}: {row['ID']} needs a source")
        if not row["Into"] and not (row["Gloss"] and row["Reason"]):
            raise ValueError(f"{path}: {row['ID']} needs a place to go, or a meaning and a reason")
    return rows


def old_numbers(entries, root=ROOT):
    """An entry for each number that no dictionary has, like the one that it leads to."""
    by_id = {row["ID"]: row for row in entries}
    return [{**by_id[change["Into"]], "ID": change["ID"]} for change in read_changes(root)
            if change["ID"] not in by_id and change["Into"] in by_id]


def is_entry(row):
    """An entry of a dictionary, or a reconstruction; everything else is a word of a language."""
    return row["Language_ID"] in PROTO_LANGS


def pairs(forms, changes, aliases):
    """The rows of the tables that each row of the table names: [(the one that goes, the one that stays, row)], and
    [(entry, row)] for the new meanings."""
    by_id = {row["ID"]: row for row in forms}

    def find(address):
        row = by_id.get(address) or by_id.get(aliases.get(address))
        if row is None:
            raise ValueError(f"{TABLE}: there is no {address}")
        return row

    found, meanings = [], []
    for merge in changes:
        gone = find(merge["ID"])
        if not merge["Into"]:
            if not is_entry(gone):
                raise ValueError(f"{TABLE}: {merge['ID']} is no entry")
            meanings.append((gone, merge))
            continue
        kept = find(merge["Into"])
        if kept["ID"] in (gone["ID"], gone.get("Redirect")):
            continue  # they are one already: link_refs.py joins many of Turner's additions, and a source its double words
        if gone.get("Redirect") or kept.get("Redirect"):
            raise ValueError(f"{TABLE}: {merge['ID']} or {merge['Into']} leads to another address already")
        if is_entry(gone) != is_entry(kept) or not is_entry(gone) and gone["Language_ID"] != kept["Language_ID"]:
            raise ValueError(f"{TABLE}: {merge['ID']} and {merge['Into']} are not two of a kind")
        if is_entry(gone) and not merge["Reason"]:
            raise ValueError(f"{TABLE}: {merge['ID']} needs a reason")
        found.append((gone, kept, merge))
    return found, meanings


def rank(edge):
    return int(edge["Rank"] or 1)


def citation(word, origin):
    """Where the source of ``word`` gives this origin.  A dictionary's own links name no source, and a second
    possibility needs one."""
    keys, entry = word["Source"].split(";"), CDIAL_ENTRY.fullmatch(origin)
    if entry and "CDIAL" in keys:
        return f"CDIAL[{entry[1]}]"
    if origin.startswith("d") and "dedr" in keys:
        return f"dedr[entry {origin[1:]}]"
    return word["Source"]


def move_links(joined, edges):
    """The links after the merges: what led to an address that goes leads to the one that stays, and only once."""
    into = {gone["ID"]: kept["ID"] for gone, kept, _ in joined}
    entries = {gone["ID"] for gone, _, _ in joined if is_entry(gone)}
    compounds = {edge["Child_ID"] for edge in edges if edge["Kind"] == "component"}
    links, touched = defaultdict(list), set()
    for edge in edges:
        if edge["Parent_ID"] in entries and edge["Child_ID"] in compounds and edge["Kind"] in ORIGIN:
            continue
        if edge["Parent_ID"] in into:
            edge = {**edge, "Parent_ID": into[edge["Parent_ID"]]}
            touched.add(edge["Child_ID"])
        links[edge["Child_ID"]].append(edge)
    accepted = {word: edge for word, own in links.items() for edge in own if edge["Kind"] in ORIGIN and rank(edge) == 1}

    def ancestors(word):
        found = []
        while word in accepted and accepted[word]["Parent_ID"] not in found:
            word = accepted[word]["Parent_ID"]
            found.append(word)
        return found

    for gone, kept, change in joined:
        own = links.pop(gone["ID"], [])
        if is_entry(gone):
            continue
        # a word may be called a spelling of its own copy
        there = links[kept["ID"]] = [edge for edge in links[kept["ID"]] if edge["Parent_ID"] != kept["ID"]]
        known = {edge["Parent_ID"] for edge in there}.union(ancestors(kept["ID"]) if there else ())
        for edge in sorted(own, key=rank):
            # a spelling has its origin from its word
            while edge and edge["Kind"] == "variant":
                edge = accepted.get(edge["Parent_ID"])
            if edge and edge["Kind"] in ORIGIN and edge["Parent_ID"] not in known | {kept["ID"]}:
                known.add(edge["Parent_ID"])
                there.append({**edge, "Child_ID": kept["ID"], "Pos": "", "Note": change["Reason"],
                              "Source": edge["Source"] or citation(gone, edge["Parent_ID"]),
                              "Rank": str(1 + sum(link["Kind"] in ORIGIN for link in there))})
        if not any(edge["Kind"] in FORMATION for edge in there):
            there.extend({**edge, "Child_ID": kept["ID"]} for edge in own if edge["Kind"] in FORMATION)
        touched.add(kept["ID"])
    return [edge for word, own in links.items()
            for edge in (once(word, own, ancestors(word)) if word in touched else own)]


def once(word, links, ancestors):
    """One link to each parent, the best one; the second possibilities count on from 2.  What the word comes from
    anyway is none of them."""
    seen, found, number = set(), [], 1
    for edge in sorted(links, key=rank):
        key = "origin" if edge["Kind"] in ORIGIN else edge["Kind"], edge["Parent_ID"]
        second = edge["Kind"] in ORIGIN and rank(edge) > 1
        if edge["Parent_ID"] == word or key in seen or second and edge["Parent_ID"] in ancestors:
            continue
        seen.add(key)
        if second:
            number += 1
            edge = {**edge, "Rank": str(number)}
        found.append(edge)
    return found


def join_sources(*cells):
    """The citations of all, those of one work together, without a bare key beside one that names a place.

    So the last one of an entry of DEDR is still the author of its reconstruction."""
    parts = list(dict.fromkeys(part for cell in cells for part in cell.split(";") if part))
    works = [part.split("[")[0] for part in parts]
    parts.sort(key=lambda part: works.index(part.split("[")[0]))
    return ";".join(part for part in parts if not any(other.startswith(f"{part}[") for other in parts))


def join_tags(kept, gone):
    """The tags of a word that stands twice: its own, with the gender or word class and the dialect of its copy."""
    tags, others = kept["Tags"].split(), gone["Tags"].split()
    if not WORD_CLASS & set(tags):
        tags += [tag for tag in others if tag in WORD_CLASS]
    mine, theirs = ([tag for tag in each if tag.startswith("dialect:")] for each in (tags, others))
    everywhere = not (mine and theirs) and kept["Language_ID"] not in IN_DIALECTS
    return " ".join([tag for tag in tags if tag not in mine] + ([] if everywhere else list(dict.fromkeys(mine + theirs))))


def join_rows(joined):
    """The row that stays takes over what only the other one has."""
    for gone, kept, merge in joined:
        for column in ("Gloss", "Native", "Phonemic"):
            kept[column] = kept[column] or gone[column]
        kept["Gloss"] = merge["Gloss"] or kept["Gloss"]
        kept["Description"] = "; ".join(filter(None, (kept["Description"], merge["Note"])))
        kept["Source"] = join_sources(kept["Source"], gone["Source"])
        if not is_entry(gone):
            kept["Tags"] = join_tags(kept, gone)
        kept["Etymology"] = ADD_DELIM.join(dict.fromkeys(filter(None, (kept["Etymology"], gone["Etymology"]))))
        gone.update(Redirect=kept["ID"], Status="entry")


def move_texts(joined, meanings, texts):
    """The texts about what goes stand on the page of what stays, with the reason behind them."""
    into = {gone["ID"]: kept["ID"] for gone, kept, _ in joined}
    position = TEXT_POSITION
    found, moved = [], defaultdict(list)
    for text in texts:
        (moved[text["Form_ID"]] if text["Form_ID"] in into else found).append(text)
    for gone, kept, change in [*joined, *((entry, entry, change) for entry, change in meanings)]:
        reason = [dict(Kind="etymology", Format="markdown", Content=change["Reason"], Source=change["Source"])]
        for text in [*moved[gone["ID"]], *(reason if change["Reason"] and is_entry(kept) else [])]:
            position += 1
            found.append({**text, "Form_ID": kept["ID"], "Position": str(position)})
    return found


def move_comparisons(joined, comparisons):
    """Comparisons with what goes are comparisons with what stays; one between the two is settled."""
    into = {gone["ID"]: kept["ID"] for gone, kept, _ in joined}
    found, seen = [], set()
    for row in comparisons:
        one, other = (into.get(row[column], row[column]) for column in ("Entry_ID", "Compared_Entry_ID"))
        if (one, other) != (row["Entry_ID"], row["Compared_Entry_ID"]):
            if one == other:
                continue
            row = {**row, "Entry_ID": one, "Compared_Entry_ID": other}
        key = tuple(value for column, value in row.items() if column != "ID")
        if key not in seen:
            found.append(row)
        seen.add(key)
    return found


def _rewrite(path, change):
    """Rewrite a table of cldf/ with what ``change`` makes of its rows."""
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(change(rows))


def apply_to_build(forms, folder, aliases, root=ROOT):
    """Change the rows in ``forms`` and the tables in ``folder``; return how many entries and words went, and how many
    entries have another meaning."""
    joined, meanings = pairs(forms, read_changes(root), aliases)
    if not joined and not meanings:
        return Counter()
    links = {}

    def change(edges):
        rows = move_links(joined, edges)
        rows.sort(key=lambda e: (e["Child_ID"], e["Kind"], rank(e), int(e["Pos"] or 0), e["Parent_ID"]))
        links["rows"] = [{column: row[column] for column in EDGES_HEADER} for row in rows]
        return links["rows"]

    _rewrite(folder / "edges.csv", change)
    into = {gone["ID"]: kept["ID"] for gone, kept, _ in joined}
    for row in forms:
        row["Redirect"] = into.get(row.get("Redirect", ""), row.get("Redirect", ""))
    join_rows(joined)
    origins = {edge["Child_ID"] for edge in links["rows"] if edge["Kind"] in ORIGIN and edge["Rank"] == "1"}
    for _, kept, _ in joined:
        # a word without an origin has one now, if its copy had one
        if kept["ID"] in origins:
            kept["Status"] = ""
    validate_edge_dicts(links["rows"], {row["ID"]: row.get("Status", "") for row in forms})
    for entry, change in meanings:
        entry["Gloss"] = change["Gloss"]
    _rewrite(folder / "entry-texts.csv", lambda texts: move_texts(joined, meanings, texts))
    _rewrite(folder / "comparisons.csv", lambda comparisons: move_comparisons(joined, comparisons))
    return Counter(["entry" if is_entry(gone) else "word" for gone, _, _ in joined] + ["meaning"] * len(meanings))
