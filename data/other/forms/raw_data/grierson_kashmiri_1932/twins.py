"""One row for a word that the dictionary prints in two articles.

The entry ``ödidⁱ, i.q. ‹ödⁱ›`` says nothing that is not in the article ‹ödⁱ›, which prints ‹ödidⁱ› as well;
‹sŏgun› or ‹srŏgun›, to become cheap, is entered under both spellings; and ‹kŏla-dīph›, the glory of a family,
stands under ‹dīph› and under ‹kŏl›.  Two rows are joined only if they agree in form, Nāgarī and meaning; but
‹wara 1› {वर} in ‹aḍ-wara›, middle-aged (p. 10_b,_ l. 18), only points to the phrase that ‹aḍ› explains in full.
"""
from __future__ import annotations

import collections
from typing import Callable

CLASS = {"noun", "verb", "adj", "adv", "pron", "num", "ord", "conj", "interj", "postp", "suffix", "prefix", "participle"}


def article_of(key: str) -> str:
    return ":".join(key.split(":")[:3])


def agree(one, other) -> bool:
    """The same Nāgarī, or one of the two has none."""
    return not one.native or not other.native or one.native == other.native


def root(row, by_key: dict):
    seen = set()
    while row.variant_of and row.key not in seen:
        seen.add(row.key)
        row = by_key[row.variant_of]
    return row


def entered_twice(rows: list, by_key: dict) -> None:
    """Two entries that give each other's headword as a second spelling, with one meaning: the later is a spelling of the first."""
    spellings = collections.defaultdict(dict)                 # headword row -> form -> row
    for row in rows:
        if row.variant_of and article_of(row.key) == row.variant_of:
            spellings[row.variant_of].setdefault(row.form, row)
    heads = collections.defaultdict(list)
    for row in rows:
        if row.key == article_of(row.key) and not row.variant_of and not row.parents and row.gloss:
            heads[row.gloss].append(row)
    for group in heads.values():
        for number, later in enumerate(group):
            for first in group[:number]:
                there, here = spellings[first.key].get(later.form), spellings[later.key].get(first.form)
                if there and here and agree(there, later) and agree(here, first):
                    later.variant_of = first.key
                    later.tags = tuple(dict.fromkeys(later.tags + ("alternate",)))
                    break


def join(rows: list, by_key: dict, name: Callable) -> dict[str, str]:
    """Join the rows that ``name`` gives the same name if they stand in different articles: key given up -> key kept."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[name(row)].append(row)
    groups.pop(None, None)
    joined = {}
    for group in groups.values():
        if len({article_of(row.key) for row in group}) < 2:
            continue
        home = root(group[0], by_key)
        kept = min(group, key=lambda row: (row is not home, article_of(row.key) != article_of(home.key), not CLASS & set(row.tags), not row.native))
        for row in group:
            if article_of(row.key) == article_of(kept.key) or not agree(row, kept):
                continue
            joined[row.key] = kept.key
            kept.native, kept.etymology = kept.native or row.native, kept.etymology or row.etymology
            kept.notes = ". ".join(dict.fromkeys(filter(None, kept.notes.split(". ") + row.notes.split(". "))))
            kept.parents = tuple(dict.fromkeys(kept.parents + row.parents))
            if not CLASS & set(kept.tags):
                kept.tags = tuple(dict.fromkeys([tag for tag in row.tags if tag != "alternate"] + list(kept.tags)))
    return settled(rows, by_key, joined)


def settled(rows: list, by_key: dict, joined: dict[str, str]) -> dict[str, str]:
    """Take the joined rows out and point the others at the rows kept."""
    if joined:
        rows[:] = [row for row in rows if row.key not in joined]
        for key in joined:
            del by_key[key]
        for row in rows:
            row.variant_of = joined.get(row.variant_of, row.variant_of)
            row.parents = tuple(dict.fromkeys(joined.get(key, key) for key in row.parents if joined.get(key, key) != row.key))
    return joined


def loosely(form: str) -> str:
    """‹burza-watun› and ‹burza watun›, ‹bangi-ṭiryuwᵘ› and ‹bangi-ṭiryuvᵘ›: the pointer and the entry may differ in this."""
    return form.replace(" ", "-").replace("w", "v")


def explained_elsewhere(rows: list, by_key: dict, pointers: set[str]) -> dict[str, str]:
    """The row of a phrase that another article only points to gets the headword of that article as a further member."""
    full, joined = collections.defaultdict(list), {}
    for row in rows:
        if row.key not in pointers and (row.parents or row.variant_of):
            full[loosely(row.form)].append(row)
    for row in [row for row in rows if row.key in pointers]:
        found = [other for other in full[loosely(row.form)] if article_of(other.key) != article_of(row.key)]
        if found:
            kept = min(found, key=lambda other: (other.form != row.form, not other.native, bool(other.variant_of)))
            kept.parents = tuple(dict.fromkeys(kept.parents + row.parents))
            joined[row.key] = kept.key
    return settled(rows, by_key, joined)


def join_twins(rows: list, by_key: dict, pointers: set[str]) -> dict[str, str]:
    entered_twice(rows, by_key)
    joined: dict[str, str] = {}
    for found in (explained_elsewhere(rows, by_key, pointers),
                  join(rows, by_key, lambda row: (row.form, row.gloss) if row.parents and not row.variant_of and row.gloss else None),
                  join(rows, by_key, lambda row: (row.form, row.gloss, root(row, by_key).key))):
        joined = {**{key: found.get(kept, kept) for key, kept in joined.items()}, **found}
    return joined
