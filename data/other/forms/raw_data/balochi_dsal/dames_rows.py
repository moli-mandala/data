"""Rows of Dames's two vocabularies: the words, their second spellings, his compounds and phrases, and the links between them."""
from __future__ import annotations

import collections
import re

import dames_books
import dames_words
from dames_words import Word, bare, clean, fricative
from rows import Row, main_form, name_all

OLD, NEW = "dames1881balochi", "dames1922balochi"
AI = "claude-opus-5-6"
CLASS = {"noun": "noun", "verb": "verb", "adjective": "adj", "adverb": "adv", "intransitive": "intr", "transitive": "tr", "preposition": "prep",
         "conjunction": "conj", "pronoun": "pron", "fem": "f", "interjection": "interj"}
RELATION = {"causative": "caus", "past participle": "pp", "future": "fut", "imperative": "impv", "diminutive": "diminutive", "genitive": "gen",
            "passive": "pass", "plural": "pl", "poetic form": "poetic"}
ENDINGS = ("āṅ", "eṅ", "ān", "īāṅ", "iyā", "ā", "ī", "e", "ṅ", "aɣ", "ānī")
JOINED = {"phāðāɣ", "erangā", "ergā", "dogīn", "amnām", "nāzbo", "mahairā", "jarshoð", "nāxozāxt", "wasarzāxt", "chugzāxt", "dūmandīl"}      # compounds printed as one word
MISPRINTS = {"chap-dust", "khune", "mustī", "bunaɣ"}            # forms of the Sketch that are slips of its print


def pages(word: Word, phrase: str = "") -> str:
    """The pages of a word, or of a phrase that stands under it; some phrases are in one of the two books only."""
    both = [e for e in [word.new, word.old, *word.olds] if e]
    having = [e for e in both if phrase and any(bare(fricative(clean(p.form))) == bare(phrase) for p in e.phrases)] or both
    out = []
    if word.new in having:
        out.append(f"{NEW}[p. {word.new.page}]")
    for page in dict.fromkeys(e.page for e in having if e is not word.new):
        out.append(f"{OLD}[p. {page}]")
    return ";".join(out)


def origin_text(word: Word) -> str:
    """Dames's comparisons, the names of the languages written out; a bare name means the same word in that language."""
    out = []
    for language, form, meaning, compared in word.origin:
        form = re.sub(r"ṅ(?=[aeiouāīū])", "ṇ", clean(form))      # both prints take one dotted n for the other
        text = " ".join(filter(None, [language, form, f'"{meaning}"' if meaning else ""]))
        out.append(("compare " if compared else "") + text)
    return "; ".join(out)


FORM_OF = re.compile(r"((?:past participle|imperative|future)(?: of)?|(?:agent noun|causative|genitive|diminutive|comparative|plural|passive|poetic form|short form|contraction) of|"
                     r"contracted from|compare|see) (?![\"‹])(.+)$")


def marked(notes: list[str]) -> list[str]:
    """The remarks with his Balochi words between ‹ ›, which the writing of the table puts into Jambu's letters."""
    settled = dict(table("dames_notes.txt"))
    out = []
    for text in notes:
        if text == "imperative" and any(t.startswith("imperative of") for t in notes):
            continue
        if text in settled:
            text = settled[text]
        elif found := FORM_OF.fullmatch(text):
            forms, rest = re.match(r"([^(]*?)((?:, \d(?:st|nd|rd) person)?)[:;., ]*$", found[2]).groups()
            text = found[1] + " " + re.sub(r"[^,; ]+(?: [^,; ]+)*", lambda m: m[0] if m[0] == "or" else " or ".join(f"‹{x}›" for x in m[0].split(" or ")), forms) + rest
        if text not in out:
            out.append(text)
    return out


def table(name: str) -> list[list[str]]:
    return [[x.strip() for x in line.split("|")] for line in dames_books.lines(name)]


def build(words: list[Word]) -> list[Row]:
    rows: list[Row] = []
    of: dict[int, Row] = {}                                       # id of a word → its row
    at: dict[str, Word] = {}
    for w in words:
        name = w.place().split(" ", 1)[1]
        at.setdefault(name if w.new else f"{OLD[5:9]} {name}", w)
    added = dict(table("dames_additions.txt"))
    origins = dict(table("dames_origins.txt"))
    second: list[tuple[Row, Word]] = []
    for w in words:
        row = Row("dames", w.form, w.gloss, notes=list(w.notes), source=pages(w), etymology=origins.pop(f"{w.place()} {w.form}", None), place=w.place())
        if row.etymology is None:
            row.etymology = origin_text(w)
        of[id(w)] = row
        rows.append(row)
        for name in w.main.classes:
            row.tag(CLASS[name])
        if "poetic" in row.notes:
            row.tag("poetic")
        stems = dict.fromkeys(fricative(clean(s)) for e in [w.new, w.old, *w.olds] if e for s in e.stems)
        seen = {}
        for s in stems:
            seen.setdefault(bare(s), s)
        if seen:
            row.note("past participle " + ", ".join(seen.values()))
        for kind, form in w.main.inflected:
            row.note(f"{kind} {'; '.join(fricative(clean(f)) for f in form.split(';'))}")
        if w.new and (more := added.pop(w.place().split(" ", 1)[1], None)):
            row.note(f'Dames 1881: "{more}"')
    assert not added, added
    by_form = collections.defaultdict(list)
    for w in words:
        by_form[w.form].append(w)
    loose = collections.defaultdict(list)
    for w in words:
        loose[bare(w.form)].append(w)

    # second spellings: "X or Y", and the form of the Sketch where the Text Book has another
    for w in words:
        row = of[id(w)]
        also = [(fricative(clean(f)), pages(w)) for f in w.main.also]
        if w.form81 and w.form81 not in MISPRINTS:
            also.append((fricative(w.form81), f"{OLD}[p. {w.old.page}]"))
        for form, source in also:
            if form == row.form or any(form == x.form for x in by_form.get(form, [])):
                continue
            extra = Row("dames", form, row.gloss, source=source, tags=[t for t in row.tags], variant=row, link_source=source.split("[")[0])
            extra.place = row.place
            rows.insert(rows.index(row) + 1, extra)

    # the words of a group that are forms of one word
    groups = collections.OrderedDict()
    for w in words:
        if w.main.group and w.main.forms_of_one:
            groups.setdefault((w.main.book, w.main.page, tuple(w.main.group)), []).append(w)
    for members in groups.values():
        for w in members[1:]:
            of[id(w)].variant = of[id(members[0])]
            of[id(w)].link_source = of[id(w)].source.split("[")[0]

    special, general = {}, {}
    for line in dames_books.lines("dames_members.txt"):
        if "|" in line:
            a, b = (x.strip() for x in line.split("|"))
            special[a] = [] if b == "-" else [find(at, p) for p in b.split()]
        else:
            a, b = line.split("=")
            general[a] = None if b == "-" else find(at, b)

    def candidates(part: str) -> list[Word]:
        """The words of the book that a member of a compound can be: its own spelling first, then without marks, then without an ending."""
        forms = [part] + [part[:-len(end)] for end in ENDINGS if part.endswith(end) and len(part) > len(end) + 1]
        for form in forms:
            for index, name in ((by_form, form), (loose, bare(form))):
                if index.get(name):
                    return index[name]
        return []

    def members(form: str, under: list[Word]) -> list[Word] | None:
        if form in special:
            return special[form]
        out = []
        for part in re.split(r"[- ]", re.sub(r"[!?]", "", form)):
            found = [w for w in under if bare(w.form) == bare(part)]
            if not found and part in general:
                found = [general[part]] if general[part] else []
            found = found or candidates(part)
            if len(found) != 1:
                return None
            out.append(found[0])
        return out

    def join(row: Row, words: list[Word], printed: list[Word]) -> None:
        """Link a compound with its members; `printed` are those under which the book itself has it."""
        row.parents = [of[id(w)] for w in {id(w): w for w in words}.values() if of[id(w)] is not row]
        if row.parents:
            alone = {id(w) for w in words} <= {id(w) for w in printed}
            row.link_source = row.source.split("[")[0] + ("" if alone else f";{AI}")

    # phrases: one row for each, also where it stands under two words or is a headword too
    flat = lambda f: re.sub(r"[- ']", "", f)
    compounds = [w for w in words if re.search(r"[- ]", w.form) or w.form in JOINED]
    found: dict[int, tuple[Row, list[Word]]] = {}                 # id of a row → the words under which the book has it
    made: list[tuple[str, Row]] = []
    for w in words:
        after = of[id(w)]
        for form, gloss, remark in w.phrases:
            row = next((of[id(c)] for c in compounds if flat(c.form) == flat(form) or (bare(c.form) == bare(form) and re.search(r"[- ]", form) and re.search(r"[- ]", c.form))), None)
            row = row or next((r for f, r in made if bare(f) == bare(form)), None)
            if row is None:
                row = Row("dames", form, gloss, source=pages(w, form), tags=["multiword-expression"] if " " in form else ["compound"] if "-" in form else [], place=w.place(),
                          etymology=origins.pop(f"{w.place()} {form}", ""))
                rows.insert(rows.index(after) + 1, row)
                after = row
                made.append((form, row))
            elif not row.gloss:
                row.gloss = gloss
            for part in filter(None, remark.split("; ")):
                row.note(part)
            found.setdefault(id(row), (row, []))[1].append(w)
    assert not origins, origins
    for row, under in found.values():
        words_of = members(row.form, under)
        join(row, words_of or under, under)
    for w in compounds:
        row = of[id(w)]
        row.tag("compound" if " " not in w.form else "multiword-expression")
        if id(row) not in found and (words_of := members(w.form, [])) and len({id(x) for x in words_of}) > 1:
            join(row, words_of, [])

    # what Dames says of a word's form: causative of, participle of …
    for w in words:
        if not w.relation or w.relation[0] == "see":
            continue
        kind, name = w.relation
        row, form = of[id(w)], fricative(clean(name))
        row.note(f"{kind} of {form}")
        row.tag(RELATION.get(kind, ""))
        if form == "ārtha":                                        # the participle of āraɣ
            form = "āraɣ"
        if kind != "plural":                                       # ‹mā›, the plural of ‹maṅ›, is another word
            base = (by_form.get(form) or loose[bare(form)])[0]
            row.parents, row.link_source, row.variant = [of[id(base)]], row.source.split("[")[0], None

    # words formed from another word of his, where he does not say so
    def named(text: str) -> Row:
        """‹form›, ‹form@place› where two words are spelled alike, or a word of another book, which `course_rows.join` puts in later."""
        if other := re.match(r"(barker|mumtaz|collett):", text):
            return elsewhere.setdefault(text, Row(other[1], text[other.end():], tags=["elsewhere"]))
        form, _, place = text.partition("@")
        found = [find(at, place)] if place else by_form[form]
        assert len({id(of[id(w)].variant or of[id(w)]) for w in found}) == 1 and found[0].form == form, (text, [(w.form, w.place()) for w in found])
        return of[id(found[0])]
    elsewhere: dict[str, Row] = {}
    for line in dames_books.lines("dames_derived.txt"):
        name, bases = line.split(" < ")
        word = named(name.strip())
        assert word.variant is None and not word.parents, line
        word.parents = [main_form(named(x)) for x in bases.split()]
        word.link_source = f"{word.source.split('[')[0]};{AI}"

    # where he sends the reader to another word
    for place, kind, target in ([*x, ""][:3] for x in table("dames_references.txt")):
        row = of[id(find(at, place))]
        if target.startswith("phrase:"):
            to = next(r for r in rows if bare(r.form) == bare(target[7:]))
        elif target:
            to = of[id(find(at, target))]
        if kind == "variant":
            row.variant, row.parents, row.link_source = to, [], row.source.split("[")[0]
        elif kind == "same":
            row.variant, row.parents, row.link_source = to, [], f"{row.source.split('[')[0]};{AI}"
        elif kind == "derived":
            row.parents, row.link_source = [to], row.source.split("[")[0]
        elif kind == "see":
            row.note(f"see {to.form}")
        elif kind == "drop":
            rows.remove(row)
            for other in rows:
                other.parents = [p for p in other.parents if p is not row]
                other.link_source = other.link_source if other.parents or other.variant else ""
    for row in rows:
        if row.variant is not None:
            row.variant, row.parents = main_form(row), []
            row.gloss = row.gloss or row.variant.gloss
        elif not row.gloss:
            to = [r for r in rows if f"see {r.form}" in row.notes and r.gloss]
            row.gloss = to[0].gloss if to else ""
        row.form = row.form.rstrip("!?")
        if row.gloss.startswith("to ") and re.search(r"[aāeīo]ɣ$", row.form):
            row.tag("verb")
        row.notes = marked(row.notes)
    name_all(rows, "dames")
    return rows


def find(at: dict[str, Word], place: str) -> Word:
    return at[place.replace("1881:", "1881 ") if place.startswith("1881:") else place]
