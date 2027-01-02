"""The link of each word: the word of Turner's that it is, or the words of the book from which it is made (links.csv)."""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).parent
PREFIX = "macdonell:"


def read(path: Path = HERE / "links.csv") -> dict[str, tuple[str, list[str], str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return {r["Entry_Key"]: (r["Kind"], r["Words"].split(" "), r["Source"]) for r in csv.DictReader(f)}


def apply(rows, table: dict[str, tuple[str, list[str], str]] | None = None) -> None:
    """Give each row its link. A variant leads to its main word, every other link to Turner or to the parts of the word."""
    table = dict(read() if table is None else table)
    keys = {r.key for r in rows}
    for row in rows:
        kind, words, source = table.pop(row.key.removeprefix(PREFIX), ("", [], ""))
        if not kind:
            assert not row.variant, f"{row.key} has no link in links.csv, but is another spelling of {row.variant}"
            continue
        named = [PREFIX + w for w in words]
        if kind == "same":
            assert len(words) == 1, row.key
            row.parameter, row.variant = words[0], ""                        # ‹grasta› beside ‹grasita›: Turner has both
        else:
            assert set(named) <= keys and row.key not in named, f"links.csv: {row.key} leads to {words}"
            assert len(words) == 1 if kind in ("variant", "derived") else kind == "component" and len(set(words)) > 1, f"links.csv: {row.key}, {kind}"
            if kind == "variant":
                assert row.variant in ("", named[0]), f"links.csv: {row.key} is another spelling of {row.variant}"
                row.variant = named[0]
            else:
                assert not row.variant, f"links.csv: {row.key} is another spelling of {row.variant}"
                row.parents = named
        row.link_source = source
    assert not table, f"links.csv names words that are not there: {sorted(table)[:20]}"


def circles(rows) -> list[list[str]]:
    """Words that are made from each other."""
    up = {r.key: [*r.parents, *([r.variant] if r.variant else [])] for r in rows}
    state: dict[str, int] = {}
    found = []
    for start in up:
        stack = [(start, iter(up[start]))] if start not in state else []
        if stack:
            state[start] = 1
        while stack:
            key, rest = stack[-1]
            following = next(rest, None)
            if following is None:
                state[key] = 2
                stack.pop()
            elif state.get(following) == 1:
                path = [k for k, _ in stack]
                found.append(path[path.index(following):])
            elif following not in state:
                state[following] = 1
                stack.append((following, iter(up[following])))
    return found
