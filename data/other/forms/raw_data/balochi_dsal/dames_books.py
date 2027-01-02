"""The two vocabularies of Dames in full: DSAL's typed entries, the explanations of its brace groups and the entries that it lacks, in the order of print."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import dames
from entry import Entry, Phrase

HERE = Path(__file__).resolve().parent
SIGN = {"GH": "ɣ", "KH": "x", "TH": "θ", "DH": "ð", "N": "ṅ"}


def signs(text: str) -> str:
    """The letters that the tables from the scans write GH KH TH DH N."""
    text = re.sub(r"</?i>", "", text)
    return re.sub(r"GH|KH|TH|DH|(?<=[^\W\d_])N(?![A-Z])", lambda m: SIGN[m.group(0)], text)


def lines(name: str):
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            yield line


def same(word: str) -> str:
    for old, new in ("'", ""), ("á", "ā"), ("í", "ī"), ("ú", "ū"), ("ɣ", "gh"), ("x", "kh"), ("θ", "th"), ("ð", "dh"), ("ṅ", "n"):
        word = word.lower().replace(old, new)
    return word.strip(" ,.")


def bare(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def parts_of(text: str):
    """The explanation and the phrases of a line of the tables, as `dames.fill` takes them."""
    first, *phrases = signs(text).split(" // ")
    return [("text", first)] + [("phrase", p.rstrip(".") + "." if p else p) for p in phrases]


def repairs():
    """(book, page.number) -> what to do with the html of that entry: a new text, or pairs of a wrong and a right piece."""
    out = {}
    for line in lines("dames_repairs.txt"):
        place, text = line.split(" | ", 1)
        if " => " in text:
            out.setdefault(tuple(place.split()), []).append(text.split(" => ", 1))
        else:
            out[tuple(place.split())] = text
    return out


def repaired(html: str, repair, place) -> str:
    if isinstance(repair, str):
        return repair
    for wrong, right in repair:
        assert html.count(wrong) == 1, f"{place}: {wrong!r} stands there {html.count(wrong)} times"
        html = html.replace(wrong, right)
    return html


def books(typed):
    """typed: {"1881": [(page, number, html)], "1922": …} -> every entry of both books."""
    pages = {}
    for line in lines("printed_pages.txt"):
        page, place, _ = line.split(" ", 2)
        pages[tuple(map(int, place.split(".")))] = page
    mended = repairs()
    out = []
    for book, entries in typed.items():
        listed = []
        printed = None
        for page, number, html in entries:
            if "Please click next" in html:
                continue
            place = (int(page), number)
            printed = pages.get(place, printed) if book == "1881" else str(int(page))
            key = (book, f"{place[0]}.{place[1]}")
            html = repaired(html, mended.pop(key), key) if key in mended else html
            if html == "-":
                continue
            entry = dames.read(book, printed, number, html)
            entry.place = f"{place[0]}.{place[1]}"
            listed.append((place, 0, entry))
        listed = braces(book, listed)
        order = 0
        for line in lines("lost_entries.txt"):
            if line[:4] != book:
                continue
            left, text = line.split(" :: ", 1)
            (_, page, place), head = left.split(" | ", 1)[0].split(), left.split(" | ", 1)[1]
            order += 1
            entry = Entry(dames.NAME[book], page, 0, f"{signs(head)}, {signs(text)}", form=signs(head))
            entry.scan = True
            listed.append((tuple(map(int, place.split("."))), order, dames.fill(entry, parts_of(text))))
        listed.sort(key=lambda x: (x[0], x[1]))
        out += [entry for _, _, entry in listed]
    assert not mended, f"repairs of entries that are not there: {list(mended)[:5]}"
    return out


def braces(book, listed):
    """Give the words of the brace groups their common explanation and add those that DSAL lacks."""
    empty = {}
    for place, order, entry in listed:
        if not entry.gloss and not entry.see:
            empty.setdefault(same(entry.form), []).append((place, entry))
    groups = {}
    for line in lines("brace_groups.txt"):
        if line[:4] != book:
            continue
        left, text = line.split(" :: ", 1)
        page, words = left.split(" | ", 1)
        words = re.split(r" ([~|]) ", words)
        names = [signs(w.lstrip("+")) for w in words[::2]]
        kind = words[1] if len(words) > 1 else "|"
        found = []
        for name, word in zip(names, words[::2]):
            if word.startswith("+"):
                found.append(None)
                continue
            have = empty.get(same(name), []) or next((v for k, v in empty.items() if v and bare(k) == bare(same(name))), [])
            assert have, f"{line}: {name} is not there"
            near = min(have, key=lambda x: abs(int(x[1].page) - int(page.split()[1])))
            have.remove(near)
            found.append(near)
        known = [x[0] for x in found if x]
        at = known[0] if known else None
        for i, (name, one) in enumerate(zip(names, found)):
            if one is None:
                entry = Entry(dames.NAME[book], page.split()[1], 0, "", form=name)
                entry.scan = True
                before = [x[0] for x in found[:i] if x]
                listed.append((before[-1] if before else (at[0], at[1] - 1) if at else placed(book, page.split()[1], name), 500 + i, entry))
            else:
                entry = one[1]
                if entry.form.lower() != name.lower():      # DSAL leaves out an accent or the italics of a letter
                    entry.form = name
            dames.fill(entry, parts_of(text))
            entry.group = [signs(n) for n in names]
            entry.forms_of_one = kind == "~"
            if not entry.text or one is not None:
                entry.text = (entry.text + " { " if entry.text else f"{name}, {{ ") + signs(text)
    left = [(e.page, e.form) for rest in empty.values() for _, e in rest]
    if left:
        print(book, "without a meaning:", left)
    return listed


def placed(book, page, name):
    for line in lines("lost_groups.txt"):
        b, p, place, word = line.split(" ", 3)
        if b == book and p == page and same(signs(word)) == same(name):
            return tuple(map(int, place.split(".")))
    raise LookupError(f"{book} {page} {name}: no place in lost_groups.txt")
