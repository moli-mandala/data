"""Build the installed rows, the entry texts and the audit records from the resolved articles."""

from __future__ import annotations

import re

import parse
from devanagari import devanagari
from link import Link, Linker
from match import shares
from model import (
    FORM_FIELDS, FORM_WORDS, KEY, LABEL_TAGS, LITERAL, USAGE, Article, Book, etymology, inflected, literal, marks, note,
    usage,
)

LABEL_NOTES = {
    "military": "military term", "grammar": "grammatical term", "mathematics": "mathematical term",
    "medicine": "medical term", "legal": "legal term", "police": "police term", "Indian Army": "Indian Army term",
    "tea gardens": "used in the tea gardens", "rapid speech": "in rapid speech", "incorrect": "incorrect form",
    "abusive": "used in abusive language",
}
PERSONS = {"1st": "1", "2nd": "2", "3rd": "3"}
DESCRIBED = [                                                      # words that Turner classes in the definition itself
    (r"(?:an? )?(?:[a-z]+ )?suffix\b", "suffix"), (r"(?:an? )?(?:\w+ )?prefix\b", "prefix"), (r"\w+ affix\b", "affix"),
    (r"exclamation\b|interjection\b", "interj"), (r"(?:an? )?(?:[a-z]+ )?particle\b", "part"),
]


def label_tags(labels: list[str]) -> list[str]:
    return [LABEL_TAGS[name] for name in labels if name in LABEL_TAGS]


def label_notes(labels: list[str]) -> list[str]:
    return [LABEL_NOTES.get(name, name) for name in labels if name not in LABEL_TAGS]


def form_tags(what: str) -> list[str]:
    """``3rd sg. past`` → 3sg pret; ``past part.`` → pp."""
    words = re.findall(r"[\w-]+", what)
    if "part" in words:
        return ["pp"] if "past" in words else ["participle", "pres"]
    tags = [PERSONS[a] + b for a, b in re.findall(r"(1st|2nd|3rd)\W+(?:and \w+\W+)?(?:.*?)(sg|pl)\b", what)]
    return tags + [parse.FORM_TAGS[w] for w in words if w in parse.FORM_TAGS and not (tags and w in ("sg", "pl"))]


def form_note(what: str, target: Article) -> str:
    """``obl.`` of goṭo → oblique of <i>goṭo</i>."""
    words = re.sub(r"[\w]+\.?", lambda m: FORM_WORDS.get(m.group(0).rstrip("."), m.group(0)), what)
    return f"{' '.join(words.split()).strip(' ,')} of <i>{target.head}</i>"


class Rows:
    def __init__(self, book: Book, linker: Linker):
        self.book, self.linker = book, linker
        self.forms: list[dict] = []
        self.texts: list[dict] = []
        self.taken: dict[tuple[str, str], dict] = {}              # (main key, spelling) → row
        self._glosses: dict[Article, str] = {}

    # ------------------------------------------------------------------ meanings and remarks

    def gloss(self, article: Article, seen: tuple = ()) -> str:
        """The article's own meaning, or that of the word it refers to."""
        if article not in self._glosses:
            if article in seen:
                return ""
            self._glosses[article] = self._gloss(article, (*seen, article))
        return self._glosses[article]

    def _gloss(self, article: Article, seen: tuple) -> str:
        fixed = self.book.decision(article, "gloss")
        if fixed is not None:
            return fixed
        own = "; ".join(article.record["senses"])
        if article.kind == "phrase":
            phrases = article.record["phrases"]
            word = "with" if re.search(r"\bwith\b", article.record["what"]) else "in"
            if own:
                return own if own.startswith("(in ") or not phrases else f"({word} {', '.join(phrases)}) {own}"
            out = []
            for phrase in phrases:
                found = self.book.heads.find(phrase, but=article)[1] or (
                    article.targets if article.record["targets"] and len(phrases) == 1 else [])
                if any(number for form, number in article.record["targets"] if form == phrase):     # in {tān-tun}¹
                    found = [a for a in found if a in article.targets]
                meanings = [g for a in found for g in [self.gloss(a, seen)] if g]
                if meanings:
                    out.append(f"({word} {phrase}) {'; '.join(dict.fromkeys(meanings))}")
            return "; ".join(out)
        if own or article.kind == "entry":
            return own
        return "; ".join(dict.fromkeys(g for a in article.targets for g in [self.gloss(a, seen)] if g))

    def notes(self, article: Article) -> list[str]:
        record, out = article.record, []
        fixed = self.book.decision(article, "notes")
        if fixed is not None:
            return [fixed] if fixed else []
        named = [f"<i>{form}</i>" + "".join(parse.SUPERSCRIPT[int(n) - 1] for n in number) for form, number in record["targets"]]
        if article.kind == "equals":
            sign = "=" if record["what"].startswith("=") else parse.spell_out(record["what"]).strip()
            out.append(f"{sign} {' or '.join(named)}")
        elif article.kind == "phrase" and not self.gloss(article):
            out.append("in " + ", ".join(f"<i>{phrase}</i>" for phrase in record["phrases"]))
        elif article.kind == "see" and article.alone and not self.gloss(article):
            out.append(f"see {' or '.join(named)}")
        out += [note(text) for text in record["inflection"]]
        out += [f"= {note(text)}" for text in record["synonyms"]]
        out += [note(text) for text in record["notes"]]
        return [text for text in dict.fromkeys(out + label_notes(record["labels"])) if text]

    # ------------------------------------------------------------------ rows

    def add(self, article: Article, key: str, form: str, **values) -> dict:
        row = dict.fromkeys(FORM_FIELDS, "") | {"Language_ID": "N", "Form": form, "Source": article.source, "Entry_Key": key}
        tags = values.pop("Tags")
        row |= values
        row["Tags"] = " ".join(dict.fromkeys(tags))
        self.forms.append(row)
        article.keys.append(key)
        return row

    def build(self) -> None:
        book = self.book
        for article in book.articles:                              # links of the articles with a meaning
            if article.kind in ("entry", "equals", "phrase"):
                article.link = self.linker.link(article, self.gloss(article))
        for article in book.articles:                              # cross-references that belong elsewhere
            if article.kind in ("see", "form"):
                self._stand_alone(article)
        for article in book.articles:
            if article.kind in ("see", "form") and not article.alone:
                self._reference(article)
            else:
                self._main(article)
        for article in book.articles:                              # spellings and forms without an article of their own
            self._alternates(article)
        for article in book.articles:
            self._inflected(article)
        self._break_circles()

    def _stand_alone(self, article: Article) -> None:
        """gayo 'went' is the past of jānu 'to go', but it continues another word. tār, "v. tāṛ", is the Nepali form of
        a word that has come in once more, as tāṛ, from Hindi."""
        mains = [main for main, _ in self.book.mains(article)]
        link = self.linker.link(article, self.gloss(article))
        article.link = link
        root = self.linker.root
        by_hand = link.rule == "decided by hand"
        parents = {root(m.link.parent) for m in mains if m.link and m.link.parent}
        elsewhere = link.parent and root(link.parent) not in parents and (parents or by_hand)
        kinds = {m.link.kind for m in mains if m.link}
        doublet = by_hand and link.kind and len(kinds - {link.kind, ""}) == len(kinds)
        article.alone |= bool(elsewhere or doublet)
        if article.alone and mains != [article]:
            here, there = link.parent, ", ".join(sorted(parents)) or "no link"
            if doublet and not elsewhere:
                here, there = ("inherited", "a loan") if link.kind == "reflex" else ("a loan", "inherited")
            article.remarks.append(f"kept apart from {', '.join(m.head for m in mains)}: {here} here, {there} there")

    def _main(self, article: Article) -> None:
        record, link = article.record, article.link or Link()
        tags = [*record["tags"], *label_tags(record["labels"]), *link.tags]
        notes = self.notes(article)
        if article.kind == "form":
            tags += form_tags(record["what"])
            notes = [form_note(record["what"], target) for target in article.targets] + notes
        elif not record["tags"]:
            tags = [t for a in article.targets for t in a.record["tags"]] + tags
        if record["queried"]:
            tags.append("uncertain")
        if not record["tags"]:
            meaning = re.sub(r"^\([^()]*\) ", "", self.gloss(article))
            tags += [tag for pattern, tag in DESCRIBED if re.match(pattern, meaning)]
        parent = "" if link.sidecar else link.parent
        borrowed = f"id:{parent}" if parent and link.kind == "borrowed" else ""
        row = self.add(
            article, article.key, article.head, Parameter_ID="" if borrowed else parent, Borrowed_From_Key=borrowed,
            Gloss=self.gloss(article), Native=article.written or devanagari(article.head, article.native), Notes="; ".join(notes),
            Etymology=etymology(article), Tags=tags)
        if not link.parent:
            row["Derivation_Parent_Keys"] = "|".join(link.parents)
            if article.kind == "equals" and not link.formed:       # the other article prints this spelling too
                for target in article.targets:
                    if self.book.lists(target, article.head) and not row["Variant_Of_Key"]:
                        row["Variant_Of_Key"] = self.book.mains(target)[0][0].key
                        row["Tags"] = " ".join(dict.fromkeys([*tags, "alternate"]))
        article.status = article.status or ("own row" if article.alone else article.kind)
        self.taken[article.key, marks(article.head)] = row
        self._texts(article, article.key)

    def _reference(self, article: Article) -> None:
        record = article.record
        under = self.book.decision(article, "under")               # thii 'was' belongs with thiyo, not with hunu 'to be'
        for i, (main, forms) in enumerate(self.book.mains(article), 1):
            key = article.key if i == 1 else f"{article.key}:homonym:{i}"
            tags = [*(record["tags"] or main.record["tags"]), *label_tags(record["labels"]), *article.link.tags]
            notes = [form_note(what, target) for what, target in forms]
            for what, _ in forms:
                tags += form_tags(what)
            if record["queried"]:
                tags.append("uncertain")
            row = self.add(
                article, key, article.head, Gloss="; ".join(record["senses"]) or self.gloss(main),
                Native=article.written or devanagari(article.head, article.native), Notes="; ".join(dict.fromkeys(notes + self.notes(article))),
                Etymology=etymology(article), Variant_Of_Key=self.book.places(under)[0].key if under else main.key,
                Tags=tags if forms else [*tags, "alternate"])
            self.taken.setdefault((main.key, marks(article.head)), row)
        article.status = "variant" if article.kind == "see" else "grammatical form"
        self._texts(article, article.key)

    def _alternates(self, article: Article) -> None:
        mains = [m for m, _ in self.book.mains(article)] if article.kind in ("see", "form") and not article.alone else [article]
        count = 0
        for form, variant in self.book.alternates(article):
            labels = label_tags(variant["labels"]) + (["uncertain"] if variant["queried"] else [])
            for main in mains:
                row = self.taken.get((main.key, marks(form)))
                if row is not None:                                # it has its own "v. X" article: keep its labels
                    row["Tags"] = " ".join(dict.fromkeys([*row["Tags"].split(), *labels]))
                    continue
                same = [a for a in self.book.heads.find(form, but=article)[1] if marks(a.head) == marks(form)
                        and a.status != "addendum"] if variant["article"] else self._own_article(form, article, main)
                if same:
                    article.remarks.append(f"{form} has its own article ({', '.join(a.key for a in same)})")
                    continue
                count += 1
                notes = label_notes(variant["labels"])
                tags = [*main.record["tags"], *labels]
                self.taken[main.key, marks(form)] = self.add(
                    article, f"{article.key}:variant:{count}", form, Gloss=self.gloss(main), Notes="; ".join(notes),
                    Variant_Of_Key=main.key, Source=variant.get("source", article.source),
                    Tags=tags if "emph" in labels else [*tags, "alternate"])

    def _own_article(self, form: str, article: Article, main: Article, what: str = "") -> list[Article]:
        """The articles that already hold this other spelling of ``main``, or its inflected form ``what``."""
        same = [a for a in self.book.heads.find(form, but=article)[1] if marks(a.head) == marks(form) and a.status != "addendum"]
        if {"f", "emph"} & set(what.split()):                      # f. {ranini}: "wife of a rānā"
            return same
        return [a for a in same if main in (*a.targets, *(m for m, _ in self.book.mains(a)))
                or shares(self.gloss(a), self.gloss(main)) or (what and "pron" in a.record["tags"] and "pron" in main.record["tags"])]

    def _inflected(self, article: Article) -> None:
        """``thun, s. (obl. {thuna} or {thun})``: a row for thuna."""
        if article.kind in ("see", "form") and not article.alone:
            return
        elsewhere = dict(item.split("=") for item in (self.book.decision(article, "forms") or "").split("|") if item)
        found: dict[str, list[tuple[str, str]]] = {}
        for text in article.record["inflection"]:
            for what, style, form in inflected(text):
                found.setdefault(form, []).append((what, style))
        count = 0
        for form, uses in found.items():
            main = self.book.places(elsewhere[form])[0] if form in elsewhere else article
            if marks(form) == marks(article.head) or (main.key, marks(form)) in self.taken:
                continue
            own = self._own_article(form, article, main, uses[0][0])
            if own:
                article.remarks.append(f"{form} has its own article ({', '.join(a.key for a in own)})")
                continue
            count += 1
            whats = list(dict.fromkeys(what for what, _ in uses))
            tags = [*article.record["tags"], *(tag for what in whats for tag in form_tags(what)), *label_tags([style for _, style in uses])]
            self.taken[main.key, marks(form)] = self.add(
                article, f"{article.key}:inflection:{count}", form, Gloss=self.gloss(article),
                Notes=form_note(" and ".join(whats), article), Variant_Of_Key=main.key, Tags=tags)

    def _texts(self, article: Article, key: str) -> None:
        def add(position: int, kind: str, shape: str, content: str) -> None:
            self.texts.append({"Form_ID": "", "Entry_Key": key, "Position": position, "Kind": kind, "Format": shape,
                               "Content": content, "Source": article.source})

        for text in article.record["literal"]:
            add(LITERAL, "literal-gloss", "text", literal(text))
        fixed = self.book.decision(article, "usage")
        lines, pointers = usage(article.record["usage"], "-" in (article.head[0], article.head[-1]))
        if fixed is not None:
            lines, pointers = [line for line in fixed.split("|") if line], []
        if pointers:
            lines.append("see also " + ", ".join(f"*{phrase}*" for phrase in pointers))
        if lines:
            add(USAGE, "usage", "markdown", lines[0] if len(lines) == 1 else "\n".join(f"- {line}" for line in lines))

    def _break_circles(self) -> None:
        """Resolve the words that an article is formed from, leaving out a derivation that leads back to itself."""
        up = {row["Entry_Key"]: [row["Variant_Of_Key"]] if row["Variant_Of_Key"] else [] for row in self.forms}
        rows = {row["Entry_Key"]: row for row in self.forms}

        def reaches(start: str, goal: str) -> bool:
            todo, seen = [start], set()
            while todo:
                key = todo.pop()
                if key == goal:
                    return True
                if key not in seen:
                    seen.add(key)
                    todo += up.get(key, [])
            return False

        for article in self.book.articles:
            if article.link and article.link.formed and article.keys and not rows[article.keys[0]]["Variant_Of_Key"]:
                key, parents = article.keys[0], [a.key for a in article.link.formed]
                if any(reaches(parent, key) for parent in parents):
                    article.remarks.append("derivation left out: the other word is derived from this one")
                    continue
                up[key] += parents
                rows[key]["Derivation_Parent_Keys"] = "|".join(parents)
