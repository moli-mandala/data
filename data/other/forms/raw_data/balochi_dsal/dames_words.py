"""One word out of the two books: pair the entries of 1881 with those of 1922 and join what they say."""
from __future__ import annotations

import collections
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import dames_books
import dames_origin
from entry import Entry, Phrase

HERE = Path(__file__).resolve().parent
SMALL = set("a an the of to or and in for as is with by on from s v adj adv p etc &c".split())
LONG = {"á": "ā", "í": "ī", "ú": "ū", "é": "e", "ó": "o", "ē": "e"}


@dataclass
class Word:
    form: str
    old: Entry | None = None            # the entry of 1881
    new: Entry | None = None            # the entry of 1922
    olds: list[Entry] = field(default_factory=list)   # a second entry of 1881 for the same word
    gloss: str = ""
    notes: list[str] = field(default_factory=list)
    relation: tuple[str, str] | None = None            # (causative | past participle | …, the other word)
    origin: list[tuple[str, str, str, bool]] = field(default_factory=list)   # (language, word, meaning, only compared)
    phrases: list[tuple[str, str, str]] = field(default_factory=list)   # (form, meaning, remark)
    form81: str = ""                    # the form of 1881 where it differs by more than a mark
    form22: str = ""                    # the form of 1922 where the scans show it to be a misprint

    @property
    def main(self) -> Entry:
        return self.new or self.old

    def place(self) -> str:
        e = self.main
        return f"{e.book[5:9]} {e.place or e.page + ':' + e.form}"


def clean(form: str) -> str:
    """Small letters, macrons for length; the single signs for the marked letters stay."""
    form = unicodedata.normalize("NFC", form).replace("’", "'").replace("\u1e96", "h").replace("t\u0324", "ṭ").strip(" ,.;")
    return "".join(LONG.get(c, c) for c in form.lower())


UNIT = re.compile(r"chh|[gktdbpcjsz]h|ṭh|ḍh|ṛh|.")
MARK = {"ɣ": ("gh", 1), "x": ("kh", 1), "θ": ("th", 1), "ð": ("dh", 1), "ṅ": ("n", 1), "ṇ": ("n", 1), "ṉ": ("n", 1), "ṭ": ("t", 2), "ḍ": ("d", 2), "ṛ": ("r", 2),
        "ṭh": ("th", 2), "ḍh": ("dh", 2), "ṛh": ("rh", 2), "ā": ("a", 1), "ī": ("i", 1), "ū": ("u", 1)}
BACK = {(b, k): s for s, (b, k) in MARK.items() if s not in "ṇṉ"}


def units(form: str):
    return [MARK.get(u, (u, 0)) for u in UNIT.findall(form)]


def union(old: str, new: str) -> str | None:
    """The form with the marks of both prints, or None where the letters themselves differ."""
    a, b = units(old.replace("-", "").replace(" ", "").replace("'", "")), units(new.replace("-", "").replace(" ", "").replace("'", ""))
    if [x for x, _ in a] != [x for x, _ in b]:
        return None
    marks = [max(x[1], y[1]) for x, y in zip(a, b)]
    out, i = [], 0
    for u in UNIT.findall(new):
        if u in "- '":
            out.append(u)
            continue
        base = MARK.get(u, (u, 0))[0]
        out.append(BACK.get((base, marks[i]), u))
        i += 1
    return "".join(out)


def bare(form: str) -> str:
    return re.sub(r"[- ']", "", "".join(b for b, _ in units(clean(form))))


def words(entry: Entry) -> set[str]:
    text = " ".join([entry.gloss, *entry.remarks, entry.see])
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in SMALL}


def score(a: Entry, b: Entry) -> float:
    x, y = words(a), words(b)
    return len(x & y) / max(1, min(len(x), len(y))) if x or y else .5


def name(entry: Entry) -> set[str]:
    return {entry.place, f"{entry.page}:{entry.form}"} - {""}


def pair(entries):
    """[(entry of 1881 or None, entry of 1922 or None)] in the order of the newer book, and the forms that the table of pairs gives."""
    old = [e for e in entries if e.book == "dames1881balochi"]
    new = [e for e in entries if e.book == "dames1922balochi"]
    given = {}
    for line in dames_books.lines("dames_pairs.txt"):
        a, b, form = [x.strip() for x in line.split("|")]
        given[a] = (b, form)
    at = {n: j for j, e in enumerate(new) for n in name(e)}
    pairs, used, forms, again = {}, set(), {}, []
    for i, e in enumerate(old):
        for n in name(e) & set(given):
            b, form = given.pop(n)
            if b == "-":
                pairs[i] = None
                continue
            j = at[b]
            if j in used:
                again.append((i, j))
            pairs[i] = j
            used.add(j)
            if form:
                forms[j] = form
    assert not given, f"pairs of entries that are not there: {list(given)[:5]}"
    index = collections.defaultdict(list)
    for j, e in enumerate(new):
        index[bare(e.form)].append(j)
    for strict in (True, False):
        for i, e in enumerate(old):
            if i in pairs:
                continue
            have = [j for j in index.get(bare(e.form), []) if j not in used]
            if not have:
                continue
            j = max(have, key=lambda j: (score(e, new[j]) >= .5, like(e.form, new[j].form), score(e, new[j]), -abs(j / len(new) - i / len(old))))
            if strict and score(e, new[j]) < .5:
                continue
            pairs[i] = j
            used.add(j)
    return old, new, pairs, forms


def like(a: str, b: str) -> int:
    a, b = clean(a).replace("ɣ", "gh"), clean(b).replace("ɣ", "gh")
    return (a == b) * 2 + (a[:1] == b[:1])


def finished_forms() -> dict[str, str]:
    """Forms read from the scans where the marks of both prints together would be wrong."""
    return {bare(f): f for f in dames_books.lines("dames_forms.txt")}


def join(entries) -> list[Word]:
    old, new, pairs, forms = pair(entries)
    fixed = finished_forms()
    back = collections.defaultdict(list)
    for i, j in pairs.items():
        if j is not None:
            back[j].append(i)
    out = []
    alone = collections.defaultdict(list)          # words of 1881 alone go behind the word that precedes them there
    last = -1
    for i, e in enumerate(old):
        j = pairs.get(i)
        if j is None:
            alone[last].append(e)
        else:
            last = j
    def single(e):
        form = clean(e.form)
        if bare(form) in fixed:
            form = fixed[bare(form)]
        return form
    for e in alone[-1]:
        out.append(Word(single(e), old=e))
    for j, e in enumerate(new):
        w = Word(single(e), new=e)
        if back[j]:
            w.old, w.olds = old[back[j][0]], [old[i] for i in back[j][1:]]
            a, b = clean(w.old.form), clean(e.form)
            both = union(a, b)
            w.form = forms.get(j) or fixed.get(bare(b)) or both or b
            if both is None:
                w.form81 = "" if bare(a) == bare(w.form) else a
                w.form22 = "" if bare(b) == bare(w.form) else b
        elif forms.get(j):
            w.form = forms[j]
        out.append(w)
        for o in alone[j]:
            out.append(Word(single(o), old=o))
    return out


PLAIN = {"denghū", "ghāretr", "ghoṛvand", "ghaṭ", "ghaṭṭagh", "ghaṭūr", "ghuṛiāī", "ghaṛī", "ghal", "ghoṛo", "sanghar", "ḍigh"}      # گهہ in print, not غ


def fricative(form: str) -> str:
    """gh is ɣ in every word of the newer book, which never marks it, except the Indian words above."""
    words = []
    for word in re.split(r"([ -])", form):
        if word in PLAIN or any(word.startswith(p) for p in PLAIN if p not in {"ghal"}):
            word = re.sub(r"agh$", "aɣ", word)
        elif word == "vigharagh":
            word = "vigharaɣ"
        else:
            word = word.replace("gh", "ɣ")
        words.append(word)
    return "".join(words)


def parse(text: str):
    """(meaning, remarks, relation, origin or None, phrases) of a line of dames_meanings.txt."""
    only = " //= " in text
    first, *rest = re.split(r" //=? ", text)
    notes = re.findall(r"\{([^}]*)\}", first)
    relation = re.search(r"<([^:>]+): ([^>]+)>", first)
    origin = re.search(r"\[([^\]]*)\]", first)
    gloss = re.split(r"\s*[{<\[]", first)[0].strip()
    phrases = []
    for p in rest:
        if p == "-":                                    # none of the phrases in DSAL's text is one
            continue
        form, meaning = p.split(" = ", 1)
        phrases.append((form.strip(), meaning.strip(), ""))
    return gloss, notes, relation.groups() if relation else None, origin.group(1) if origin else None, phrases, only


def meanings() -> dict[str, str]:
    return dict(line.split(" :: ", 1) for line in dames_books.lines("dames_meanings.txt"))


def phrase_table() -> dict[tuple[str, str], str]:
    out = {}
    for line in dames_books.lines("dames_phrases.txt"):
        word, phrase, new = line.split(" | ", 2)
        out[(word, phrase)] = new
    return out


def sentence(text: str) -> str:
    return text.strip(" ;,")


SIDE = [
    (re.compile(r"\s*\((?:[Ll]it\.?,?) ([^)]*)\)"), lambda m: f'literally "{m.group(1).strip()}"'),
    (re.compile(r"\s*\([Pp]oet\.?\)"), lambda m: "poetic"),
    (re.compile(r"\s*\((Used by children|Rare|rare|common|uncommon)\.?\)"), lambda m: m.group(1).lower()),
    (re.compile(r"\s*\((?:[Ff]or|probably for) ([^)?]*?)\s*\)"), lambda m: f'for "{m.group(1)}"'),
]


def tidy(word: Word, gloss: str) -> str:
    for pattern, note in SIDE:
        while m := pattern.search(gloss):
            word.notes.append(note(m))
            gloss = (gloss[:m.start()] + gloss[m.end():]).strip()
    gloss = re.sub(r"\(intr\.?\)|, intr$|\. ?\(Intransitive\.?\)", lambda m: " (intransitive)" if m.group(0)[0] != "(" else "(intransitive)", gloss)
    gloss = re.sub(r"\(tr\.?\)", "(transitive)", gloss)
    gloss = re.sub(r"\(Met\.?\)|\(met\.\)", "(metaphorically)", gloss)
    gloss = re.sub(r"\s+(?=[?!])", "", gloss)
    return re.sub(r"\s+", " ", gloss).strip(" ,;.")


def finish(words: list[Word]) -> list[Word]:
    """Give every word its meaning, remarks, relation, origin and phrases."""
    given, phrase, used = meanings(), phrase_table(), set()
    for w in words:
        w.form = fricative(w.form)
        e = w.main
        key = next((k for k in (f"{e.book[5:9]} {e.place}", f"{e.book[5:9]} {e.page}:{e.form}") if k in given), None)
        text = {"1922": " ".join(t.strip() for _, t in w.new.origin) if w.new else "", "1881": " ".join(t.strip() for o in [w.old, *w.olds] if o for _, t in o.origin)}
        more, only = [], False
        if key:
            w.gloss, w.notes, w.relation, origin, more, only = parse(given.pop(key))
            if origin is not None:
                text = {"1922": origin, "1881": ""}
        else:
            w.gloss = tidy(w, e.gloss)
            w.notes += [r for r in e.remarks if not r.startswith("PHRASE? ")]      # five, all of them in dames_phrases.txt or dames_meanings.txt
        w.origin = dames_origin.joined(text["1922"], text["1881"], lambda a, b: union(clean(a), clean(b)))
        seen = set()
        older = [p for o in [w.old, *w.olds] if o and w.new for p in o.phrases]
        for p in [*more, *([] if only else [(p.form, p.gloss, "; ".join(p.remarks)) for p in [*e.phrases, *older]])]:
            form = fricative(clean(p[0]))
            if bare(form) in seen or not form:
                continue
            seen.add(bare(form))
            side = Word("")
            meaning = tidy(side, p[1])
            if (w.form, form) not in phrase:
                w.phrases.append((form, meaning, "; ".join(filter(None, [p[2], *side.notes]))))
                continue
            used.add((w.form, form))
            if phrase[(w.form, form)] == "example":
                w.notes.append(f'example: {form} "{meaning}"')
                continue
            for new in phrase[(w.form, form)].split(" // ") if phrase[(w.form, form)] != "-" else []:
                new, _, remark = new.partition(" {")
                w.phrases.append((*new.split(" = ", 1), remark.strip("}") or p[2] if "{" in phrase[(w.form, form)] else ""))
    assert not phrase.keys() - used, f"phrases that are not there: {sorted(phrase.keys() - used)[:8]}"
    assert not given, f"meanings of entries that are not there: {list(given)[:8]}"
    return words
