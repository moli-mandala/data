"""Rows of the three vocabularies made for learners: Barker and Mengal 1969, Mumtaz Ahmad 1985 and Collett 1986.

A word of the book inside a note or a meaning stands between ‹ › until the table is written, where `letters.house` puts it
into Jambu's letters.
"""
from __future__ import annotations

import collections
import itertools
import re
import unicodedata

from entry import Entry
from rows import Row, main_form, name_all
from tables import rows_of

KEYS = {"barker": "barker1969baluchi", "mumtaz": "mumtaz1985baluchi", "collett": "collett1986baluchi"}
AI = "claude-opus-5-6"
TAG = {"n": "noun", "adj": "adj", "adv": "adv", "verb": "verb", "predicative": "adj", "conj": "conj", "interj": "interj", "prep": "prep",
       "postp": "postp", "interr": "interr", "dem": "demonstrative", "part": "part", "pron": "pron"}
NUMBER = re.compile(r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen|"
                    r"(?:twen|thir|for|fif|six|seven|eigh|nine)ty(?:-\w+)?|(?:a |one |two |three |four )?(?:hundred|thousand)(?: thousand| million)?|"
                    r"(?:ten|one|a) million|billion|first|second|third)(?:, (?:lac|lakh|crore|other|next).*)?")
RAKHSHANI, MAKRANI, EASTERN, KECHI, PANJGURI = (f"dialect:Bal:{code}:{name}%20Balochi" for code, name in (
    ("RAK", "Rakhshani"), ("MAK", "Makrani"), ("EHB", "Eastern%20Hill"), ("KEC", "Kechi"), ("PAN", "Panjguri")))
USUAL = {"barker": RAKHSHANI, "mumtaz": RAKHSHANI, "collett": KECHI}
REWORDED = dict(rows_of("barker_notes.txt"))

# Forms of Mumtaz Ahmad's that the western dialects, on which the book says it is based, do not have: -ɣ, -ōx, θ and ð, stops with breath, and these.
EASTERN_SHAPE = re.compile(r"(?:ə̃?G|ox)(?= |$)|[θð]|(?<!ʻəjayb)(?<=[ptTckbdDjgR])h")
EASTERN_WORDS = set("aGa DyGar dərgežG loG loGi nəGən səroGan phəwž rəžəG af pəžəm dəf dəraž dwžmən dožəh rožna rəwžnai zorax zəyonax šərix šəf mwž nəzix "
                    "nəzzixi nixi važah hax hwžžar hwžyari layx mwḥtaž".split())


def plain(form: str) -> str:
    """The form without its brackets, as the key of an index."""
    return unicodedata.normalize("NFC", re.sub(r"[\[\]!?]", "", form))


def without(form: str) -> str:
    """The form without the letters in brackets."""
    return unicodedata.normalize("NFC", re.sub(r"\[[^\]]*\]|[!?]", "", form))


def words(text: str) -> set[str]:
    stop = {"to", "the", "a", "an", "of", "in", "on", "be", "is", "or", "and", "one", "someone", "something", "with", "for", "at", "by", "from", "make", "become",
            "do", "give", "person", "who", "sp", "type", "cause", "used", "as", "that", "this", "which", "get", "take", "go", "his", "her", "not", "out", "up"}
    return {re.sub(r"(?:ing|ed|es|s)$", "", w) for w in re.findall(r"[a-z]+", text.lower()) if w not in stop and len(w) > 1}


def quoted(text: str) -> str:
    """A remark of Barker with his phonemic brackets turned into ‹ ›."""
    text = re.sub(r"/([^/]*)/", lambda m: "‹" + m[1].strip(" .-") + "›" if m[1].strip(" .-") else "", text)
    return re.sub(r"\s+", " ", text).strip()


def barker_remark(row: Row, text: str) -> None:
    """What a remark in square brackets says: of the dialect, the style, the origin, another word, or something else."""
    text = re.sub(r";? ?(?:cf\. |Cf\. |[Ss]ee )?(?:in )?Sec\. [\d.]+(?: \(\d+\))?", "", text).strip()
    text = re.sub(r"construc- tion", "construction", re.sub(r"(\w)- (\w)", r"\1-\2", text))
    labels = [
        (r"(?:Mostly |Usually |Mainly )?(?:Eastern|Southern and Eastern|Eastern and Southern) Baluchi", EASTERN),
        (r"Makrani", MAKRANI), (r"Literary(?: in Rakhshani Baluchi| in other dialects)?", ""), (r"Mostly literary in Rakhshani", ""), (r"Somewhat literary", ""),
        (r"literary", ""), (r"Poetic", "poetic"), (r"Colloquial", ""), (r"Term of praise", "")]
    rest = []
    for part in re.split(r"(?<=[^.])(?<!E\. g)(?<!I\. e)(?<!Lit)(?<!q\. v)(?<!etc)\.\s+(?=[A-Z=/])", text):
        part = part.strip(" .")
        if m := re.fullmatch(r"(Literary), (Eastern Baluchi|from Hindi)", part):
            barker_remark(row, m[1])
            barker_remark(row, m[2])
            continue
        for pattern, tag in labels:
            if re.fullmatch(pattern, part):
                if tag.startswith("dialect:"):
                    row.tags = [t for t in row.tags if not t.startswith("dialect:")]
                row.tag(tag)
                if part not in ("Eastern Baluchi", "Makrani", "Poetic"):
                    row.note(part[0].lower() + part[1:].replace("Baluchi", "Balochi") if not part.startswith("Eastern") else part.replace("Baluchi", "Balochi"))
                break
        else:
            if m := re.fullmatch(r"= (/.*/)(, except .*)?", part):
                row.note("same as " + quoted(m[1]) + quoted(m[2] or ""))
            elif re.fullmatch(r"(from|From) (Hindi|English|Arabic.*)", part):
                row.etymology = quoted(part[0].lower() + part[1:])
            elif re.match(r"(Originally /xatyr/ in Arabic|Arabic /šəyx/|Originally the Arabic plural|Persian /myhman/)", part):
                row.etymology = quoted(part[0].lower() + part[1:] if part.startswith("Orig") else part)
            elif m := re.fullmatch(r"(?:See|See also|Cf\.|Also) ((?:/[^/]*/(?:,? or |, )?)+)", part):
                row.note(("also " if part.startswith("Also") else "see also " if "also" in part else "see ") + quoted(m[1]))
            elif m := re.match(r"Lit\. ?(.*)$", part):
                body = m[1].strip(' "').rstrip(".")
                row.note(f'literally "{body}"' if body.count('"') != 1 else f'literally "{body}')
            else:
                rest.append(part)
    if rest:
        row.note(quoted(". ".join(rest)))


class Book:
    def __init__(self, name: str, entries: list[Entry]):
        self.name, self.key = name, KEYS[name]
        self.entries = entries
        self.rows: list[Row] = []
        self.index: dict[str, list[Row]] = collections.defaultdict(list)
        self.printed: dict[int, list[Row]] = collections.defaultdict(list)      # id of a phrase → the headwords it stands under
        self.choices: list[tuple] = []
        self.missing: list[tuple] = []
        self.elsewhere: dict[str, Row] = {}

    def add(self, form: str, gloss: str = "", **more) -> Row:
        row = Row(self.name, form.rstrip("!? "), gloss, **more)
        self.rows.append(row)
        self.index[plain(form)].append(row)
        if without(form) != plain(form):
            self.index[without(form)].append(row)
        return row

    def source(self, entry: Entry) -> str:
        return f"{self.key}[p. {entry.page.lstrip('0')}]"

    def build(self) -> list[Row]:
        later = []
        for e in self.entries:
            place = f"{int(e.page)}.{e.number}"
            if e.see:
                later.append((e, place))
                continue
            row = self.add(e.form, e.gloss, native=e.native, source=self.source(e), place=place)
            row.tag(*(TAG[c] for c in e.classes))
            if "predicative" in e.classes:
                row.note("predicate adjective")
            if NUMBER.fullmatch(e.gloss):
                row.tags = ["num"] + [t for t in row.tags if t != "adj"]
            row.tag(USUAL[self.name])
            if e.stems:
                row.note("past stem " + ", ".join(f"‹{s}›" for s in e.stems))
            getattr(self, "remarks_" + self.name)(row, e.remarks)
            for form, native in itertools.zip_longest(e.also, e.also_native, fillvalue=""):
                if plain(form) != plain(row.form):
                    self.add(form, row.gloss, native=native, source=row.source, tags=list(row.tags), variant=row, link_source=self.key, place=place, etymology=row.etymology)
            if e.also and row.notes and row.notes[-1].startswith("printed "):       # of two forms the last one has the letter that the book writes otherwise
                self.rows[-1].note(row.notes.pop())
            self.phrases(e, row, place)
        for e, place in later:
            self.reference(e, place)
        self.compounds()
        self.formed()
        if self.name == "mumtaz":
            for row in self.rows:
                if EASTERN_SHAPE.search(unicodedata.normalize("NFC", row.form)) or EASTERN_WORDS & set(row.form.split()):
                    row.tags = [EASTERN if t == RAKHSHANI else t for t in row.tags]
                    row.note("an eastern form by its sounds; the book does not name the dialect")
        self.rows.sort(key=lambda r: [int(x) for x in r.place.split(".")])
        name_all(self.rows, self.name)
        return self.rows

    def remarks_barker(self, row: Row, remarks: list[str]) -> None:
        for text in remarks:
            barker_remark(row, text)
        row.notes = [note for text in row.notes for note in REWORDED.get(text, text).split(" ‖ ")]
        row.gloss = re.sub(r"(\w)- (\w)", r"\1-\2", quoted(row.gloss))
        row.gloss = re.sub(rf"^‹(?:{re.escape(without(row.form))}g?|{re.escape(plain(row.form))})›, ", "", row.gloss)        # ‹karez› "/karez/, irrigation tunnel system"

    def remarks_mumtaz(self, row: Row, remarks: list[str]) -> None:
        for text in remarks:
            row.note(re.sub(r"^written (.*) in the book$", r'printed "\1"', text))

    def remarks_collett(self, row: Row, remarks: list[str]) -> None:
        for text in remarks:
            row.note(text)
        for pattern, tags, note in ((r"\(transitive\)", ["tr"], ""), (r"\(intransitive\)", ["intr"], ""), (r"\(transitive and intransitive\)", ["tr", "intr"], ""),
                                    (r"\(Panjgur dialect\)|\(Panjguri\)", [PANJGURI], ""), (r"\((derogatory|slang|impolite term|polite term)\)", [], r"\1")):
            if m := re.search(r"\s*(?:" + pattern + ")", row.gloss):
                if tags[:1] == [PANJGURI]:
                    row.tags.remove(KECHI)
                row.tag(*tags)
                row.note(m.expand(note) if note else "")
                row.gloss = re.sub(r"\s*(?:" + pattern + ")", "", row.gloss)

    def phrases(self, e: Entry, head: Row, place: str) -> None:
        for p in e.phrases:
            form, after = re.subn(r"^-əy ", "", p.form)
            row = next((r for r in self.index[plain(form)] if " " in form and not any(
                h is not head and plain(h.form) == plain(head.form) for h in self.printed[id(r)])), None)       # ‹bar kənəg› 'to load' and 'to share'
            if row is None:
                row = self.add(form, p.gloss, source=self.source(e), place=place)
                row.tag(*(TAG[c] for c in p.classes))
                if p.gloss.startswith("to ") and re.search(r"(əg|ag|aG|əG)$", plain(form)):
                    row.tag("verb")
                row.tag(USUAL[self.name])
                for d in [t for t in head.tags if t.startswith("dialect:")]:
                    row.tags = [t for t in row.tags if not t.startswith("dialect:")] + [d]
            elif p.gloss and p.gloss not in row.gloss:
                row.gloss = f"{row.gloss}; {p.gloss}"
            if after:
                row.note("after a noun in the genitive (‹-əy›)")
            getattr(self, "remarks_" + self.name)(row, p.remarks)
            self.printed[id(row)].append(head)
            for other in p.also:
                other = re.sub(r"^-əy ", "", other)
                self.printed[id(self.add(other, row.gloss, source=row.source, tags=list(row.tags), variant=row, link_source=self.key, place=place))].append(head)
            if e.only_in_phrase:
                head.note(f"only in ‹{form}›")
                head.gloss = head.gloss or row.gloss

    def reference(self, e: Entry, place: str) -> None:
        """‹X. See Y›: X is another form of Y; where Y's own entry names it, the page is added there."""
        found = self.index.get(plain(e.see)) or self.index.get(without(e.see)) or []
        found = [r for r in found if not r.parents] or found
        assert found, (self.name, place, e.form, e.see)
        target = main_form(found[0])
        for form in [e.form, *e.also]:
            known = next((r for r in self.index[plain(form)] if r.variant is not None and main_form(r) is target), None)
            if known is None:
                self.add(form, target.gloss, source=self.source(e), tags=list(target.tags), variant=target, link_source=self.key, place=place, etymology=target.etymology)
            elif self.source(e) not in known.source:
                known.source += ";" + self.source(e)

    def parts(self, row: Row) -> list[str | Row]:
        """The parts of a phrase or compound; a headword of several words under which the book has the phrase is one part."""
        out: list[str | Row] = [plain(row.form)]
        for head in self.printed.get(id(row), []):
            name, divided = plain(head.form), []
            if not re.search(r"[ -]", name) or name == plain(row.form):
                continue
            for x in out:
                if isinstance(x, str) and (here := re.search(rf"(?<![^ -]){re.escape(name)}(?![^ -])", x)):
                    divided += [x[:here.start()], head, x[here.end():]]
                else:
                    divided.append(x)
            out = divided
        out = [y for x in out for y in (re.split(r"[ -]+", x) if isinstance(x, str) else [x]) if y != ""]
        return [x for x in out if x not in ("w", "o")] if len(out) > 2 else out

    def members(self, row: Row) -> list[Row]:
        """The headwords that the parts are; parts that none of the books has as a word are noted in `missing`."""
        under = self.printed.get(id(row), [])
        out = []
        for part in self.parts(row):
            if isinstance(part, Row):
                out.append(main_form(part))
                continue
            found = [r for r in under if part in (plain(r.form), without(r.form))]
            if not found and part in self.settled:
                if self.settled[part] == "-":
                    self.missing.append((row, part))
                else:
                    out.append(self.at(self.settled[part]))
                continue
            found = found or [r for r in self.index.get(part, []) if r is not row and not re.search(r"[ -]", r.form)]
            if not found:
                found = [r for r in under if any(part in (plain(r.form) + end, without(r.form) + end) for end in ("a", "e", "ã", "ā", "yã"))]
            for end in ("a", "e", "ã", "əy", "ā", "ay", "yã", "ya"):
                if not found and part.endswith(end) and len(part) > len(end) + 1:
                    found = [r for r in self.index.get(part[:-len(end)], []) if not re.search(r"[ -]", r.form)]
            found = list({id(main_form(r)): main_form(r) for r in found}.values())
            if not found:
                self.missing.append((row, part))
                continue
            if len(found) > 1:
                best = [r for r in found if words(r.gloss) & words(row.gloss)]
                self.choices.append((row, part, found, best))
                found = best or found
            out.append(found[0])
        return out

    def compounds(self) -> None:
        special = {b: c.split() for a, b, c in rows_of("course_members.txt") if a == self.name}
        self.settled = {b: c for a, b, c in rows_of("course_parts.txt") if a == self.name}
        for row in self.rows:
            under = self.printed.get(id(row), [])
            several = re.search(r"[ -]", row.form)
            if several:
                row.tag("multiword-expression" if " " in row.form else "compound")
            if row.variant is not None or not (several or under):
                continue
            if row.form in special:
                found = [self.at(x) for x in special.pop(row.form) if x != "-"]
            else:
                found = self.members(row) if several else list(under)
                if several and not under and "verb" in row.tags and len(found) == 1 and "verb" in found[0].tags:
                    found = []                                    # of ‹andāza kanag› only ‹kanag› is known
            found = found or [main_form(r) for r in under]
            row.parents = [r for r in {id(r): r for r in found}.values() if r is not row]
            if row.parents:
                row.link_source = self.key + ("" if {id(r) for r in row.parents} <= {id(main_form(r)) for r in under} else f";{AI}")
        assert not special, (self.name, special)

    def formed(self) -> None:
        """Words with an ending, a prefix or a second word written together, and words that are another form of a word."""
        for book, word, base in rows_of("course_formed.txt"):
            if book != self.name:
                continue
            row = self.at(word)
            assert row.variant is None and not row.parents, (self.name, word, row.place, [p.form for p in row.parents])
            if base.startswith("="):
                row.variant = self.at(base[1:])
                row.link_source = self.key if any("form of ‹" in note for note in row.notes) else f"{self.key};{AI}"
                continue
            row.parents = [self.at(name) for name in base.split()]
            row.link_source = f"{self.key};{AI}"
        for row in self.rows:                                     # a form of a word that turned out to be another form itself
            if row.variant is not None:
                row.variant = main_form(row)
            if len(row.parents) == 1 and re.search(r"[eə]nəg$|a?enag$", plain(row.form)) and "verb" in row.tags and "verb" in row.parents[0].tags:
                row.tag("caus")

    def at(self, name: str) -> Row:
        """‹form›, ‹form@page.number› (a space as _), or a word of another book as ‹book:form@page.number›, which `join` puts in later."""
        if book := re.match(r"(barker|mumtaz|collett|dames):", name):
            return self.elsewhere.setdefault(name, Row(book[1], name[book.end():], tags=["elsewhere"]))
        form, _, place = name.replace("_", " ").partition("@")
        found = [r for r in self.index[plain(form)] if not place or r.place == place]
        assert found, (self.name, name)
        found = [r for r in found if r.form == form] or found     # ‹kar› 'work' is not ‹ka[h]r› 'violence'
        words_meant = {id(main_form(r)): main_form(r) for r in found}
        assert len(words_meant) == 1, (self.name, name, [(r.form, r.place, r.gloss[:30]) for r in words_meant.values()])
        return main_form(found[0])


def join(books: dict[str, list[Row]]) -> None:
    """Put the words of the other books in the place of their names."""
    at = collections.defaultdict(list)
    for book, rows in books.items():
        for r in rows:
            at[book, plain(r.form), r.place.split(" ")[-1]].append(r)
            if r.variant is None:
                at[book, plain(r.form), ""].append(r)
    for rows in books.values():
        for row in rows:
            for i, parent in enumerate(row.parents):
                if parent.tags == ["elsewhere"]:
                    form, _, place = parent.form.partition("@")
                    found = at[parent.book, plain(form), place]
                    assert found and (place or len(found) == 1), (row.book, row.form, parent.book, parent.form, [r.place for r in found])
                    row.parents[i] = main_form(found[0])
