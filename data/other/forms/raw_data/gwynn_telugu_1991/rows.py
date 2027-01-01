"""Build the installed rows and the usage texts from the articles."""

from __future__ import annotations

import html
import re
from collections import defaultdict

import labels
import render
import spelling
from book import CLAUDE, KEY, Book, Node, Word, alike, clean, plain_form, relations
from parse import B0, B1, BOLD, I0, I1, unshow

FORM_FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
    "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags", "Link_Source",
]
TEXT_FIELDS = ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]
USAGE = 20                                                          # position of usage texts on an entry page
SAME_WORD = 0.76                                                    # "same as": below this the other word is a synonym
REMARKED = [                                                         # tags that follow from a remark
    (r"\becho word", "echo"), (r"term of abuse", "pejorative"), (r"\bSanskrit (?:adjectival )?prefix", "prefix"),
    (r"part of an? (?:adjectival|adjective) compound", "adj"), (r"part of a noun compound", "noun"), (r"\bminor sentence", "interj"),
]
STATED = re.compile(r"\b(Sanskrit) (?:prefix|phrase|adj|interj)|^(English)$|^from (Urdu|Hindi)\b|^from (?=bioscope)")
TAG_OF = {name: tag for tag, name in labels.REGISTER.values() if tag}
TAG_OF["substandard"] = ""
ROUGHLY = {"classical", "literary", "slang", "obsolescent"}          # labels that a tag gives only roughly: a note keeps the word
GENERAL = re.compile(r"echo word|with |in |used |minor|generally|often|always|only")      # remarks that tell no meaning
# Of a suffix, a particle or an interjection the remark says what it is for; it reads on from the word class.
FUNCTION = {"suffix": "suffix", "prefix": "prefix", "clitic": "clitic", "part": "particle", "interj": "interjection"}
LEADS_ON = re.compile(r"(?:\bof|expressing|denoting|suggesting|hence|i\.e\.,?|:|^\([^()]*\))$")            # before a list (i), (ii) …
READS_ON = re.compile(r"(?:of|for|to|used|added|with|forming|signifying|denoting|conveying|attached)\b")
WHOLE = re.compile(r"[^~\-\[\]/+ ]+(?: [^~\-\[\]/+ ]+)*")           # a word printed in full


def unnumbered(text: str) -> str:
    """The gloss of another word inside a numbered meaning: "(1) to break; (2) to cut" → "to break; to cut"."""
    return re.sub(r"(^|; |\) )\((?:[IVX]+|\d+|[ivx]+)\) (?:\((?:\d+|[ivx]+)\) )*", r"\1", text)


class Rows:
    def __init__(self, book: Book, linker=None, loans: dict | None = None, compounds: dict | None = None):
        self.book, self.linker, self.loans, self.compounds = book, linker, loans or {}, compounds or {}
        self.forms: list[dict] = []
        self.texts: list[dict] = []
        self.taken: dict[tuple[str, str], dict] = {}               # (main key, plain form) → row
        self._glosses: dict[Word, str] = {}
        self.targets: dict[Word, list[Word]] = {}

    # ------------------------------------------------------------------ what an article is

    def kind(self, word: Word) -> tuple[str, list[Word]]:
        """``variant``, ``inflection`` or ``entry``, and the articles that a variant or inflected form belongs to."""
        fixed = self.book.decision(word, "kind")
        if other := self.book.decision(word, "variant_of"):
            return "variant", [self.book.by_place[tuple(map(int, other.split(".")))]]
        for node, relation in relations(word):
            if node is not word.root and node is not (word.root.children or [None])[0]:
                continue
            found = self.resolve(word, relation)
            if relation.kind == "inflection" and found:
                others = node is not word.root and any(self.defined(child) for child in word.root.children[1:])
                return fixed or ("entry" if others else "inflection"), found
            if relation.kind in ("same", "variant") and found and node is word.root:
                near = [one for target in found for one in target.family]
                close = max(alike(form, other) for form, _ in word.forms for one in near for other, _ in one.forms)
                close = max(close, *(alike(form, other) for form, _ in word.forms for other, _ in relation.words))
                same = relation.kind == "variant" or close >= SAME_WORD
                return fixed or ("variant" if same else "entry"), found
        return "entry", []

    @staticmethod
    def defined(node: Node) -> bool:
        """Whether a part of an article has a meaning of its own beside the inflected form in part I."""
        return any(below.meaning.definition or below.meaning.statement.lead for below in node.walk())

    def resolve(self, word: Word, relation) -> list[Word]:
        """The articles that Gwynn points to; editorial.csv decides between homonyms and follows other spellings."""
        fixed = {form: tuple(map(int, place.split("."))) for form, _, place in
                 (item.partition("=") for item in (self.book.decision(word.family[0], "target") or "").split("|") if item)}
        found = []
        for form, homonym in relation.words:
            if "~" in form:
                form = clean(form.replace("~", word.main))
            if place := fixed.get(form):
                targets = [self.best(form, self.book.by_place[place].family)]
            else:                                                   # "same as {peelu}¹,²" names two words
                spelled = spelling.expansions(form) if "[" in form else [form]      # "{cii[koTTu]}" names two as well
                targets = [target for one in spelled for number in homonym.split(",") for target in self.book.find(one, number, word)[:1]]
            found += [target for target in targets if target not in found]
        return found

    def main_of(self, word: Word, seen: tuple = ()) -> Word:
        """Follow variants of variants to the word that has an entry."""
        kind, found = self.kinds[word]
        if kind == "entry" or word in seen:
            return word
        return self.main_of(self.best(word.main, found), (*seen, word))

    @staticmethod
    def best(form: str, words: list[Word]) -> Word:
        return max(words, key=lambda word: max(alike(form, other) for other, _ in word.forms))

    # ------------------------------------------------------------------ meanings

    def gloss(self, word: Word, sense: str = "", seen: tuple = ()) -> str:
        fixed = self.book.decision(word, "gloss")
        if fixed is not None:
            numbered = re.search(rf"\({number[1]}\) (.*?)(?=; \((?:\d+|[IVX]+)\) |$)", fixed) if (number := re.fullmatch(r"sense (\d+)", sense)) else None
            return (numbered[1] if numbered else fixed).replace("~", spelling.house(word.main))
        if word.first:
            return self.gloss(word.first, sense, seen)
        if sense and (texts := [text for node in self.cited(word, sense) if (text := self.text(word, node, set(), seen))]):
            return "; ".join(texts)
        if word not in self._glosses:
            shared = self.shared(word)
            self._glosses[word] = self.text(word, word.root, shared, seen) or self.last_resort(word, seen)
        return self._glosses[word]

    @staticmethod
    def cited(word: Word, sense: str) -> list[Node]:
        """The meanings that "sense I 3", "senses 1 to 7" or "sense 6 (i)" names."""
        part = "".join(re.findall(r"\b[IV]+\b", sense)[:1])
        numbers, item = re.findall(r"\d+", sense), "".join(re.findall(r"\(([ivx]+)\)", sense)[:1])
        if " to " in sense and len(numbers) == 2:
            numbers = [str(number) for number in range(int(numbers[0]), int(numbers[1]) + 1)]
        nodes = {node.label: node for node in word.nodes()}
        parts = [part] if part or any(number in nodes for number in numbers) else ["", "I", "II", "III"]     # "sense 1" of a word with parts
        labels_of = [" ".join(filter(None, (part, number, item))) for part in parts for number in numbers or [""]]
        return [nodes[label] for label in labels_of if label in nodes]

    def shared(self, word: Word) -> set[str]:
        """The registers that every meaning has: they become tags."""
        def below(node: Node, over: frozenset) -> list[frozenset]:
            own = over | frozenset(node.meaning.statement.register)
            meaning = node.meaning
            here = [own] if meaning.definition or meaning.statement.lead or meaning.statement.relations or not node.children else []
            return here + [found for child in node.children for found in below(child, own)]

        return set(frozenset.intersection(*below(word.root, frozenset()))) - {"literally"}

    def own_text(self, word: Word, node: Node, seen: tuple, copy: bool = True) -> str:
        """The definition; without one, and if ``copy``, the gloss of the word that Gwynn points to."""
        meaning = node.meaning
        text = render.plain(meaning.definition)
        if meaning.statement.lead:
            text = f"{meaning.statement.lead.rstrip(',') if text.startswith('(') else meaning.statement.lead} {text}".strip()
        text = text.replace("~", spelling.house(word.main))
        if text or word in seen or not copy:
            return text
        others = [r for r in meaning.references if r.kind in ("same as", "see", "=")]
        for relation in [*meaning.statement.relations, *([] if meaning.usage else others)]:
            if node.label and relation.kind not in ("same", "same as", "variant"):
                continue
            found = self.resolve(word, relation)
            texts = [self.gloss(target, relation.sense, (*seen, word)) for target in found]
            if relation.kind == "see" and not node.label:
                texts = [f"(in {spelling.house(target.main)}) {text}" if text and self.within(word, target) else text for target, text in zip(found, texts)]
            if any(texts):
                text = "; ".join(dict.fromkeys(filter(None, texts)))
                return unnumbered(text) if node.label else text
        return ""

    @staticmethod
    def bare(remark: str) -> str:
        """A remark without the "e.g." that announces the examples."""
        return re.sub(r"[,;]? e\.g\.?$", "", render.plain(remark))

    @staticmethod
    def within(word: Word, target: Word) -> bool:
        """Whether the word is a part of the phrase that it points to: {peNTaa} _see_ {waNTaa peNTaa}."""
        whole, part = plain_form(target.main), plain_form(word.main)
        return len(whole) > len(part) + 2 and whole.endswith(part)

    def text(self, word: Word, node: Node, shared: set[str], seen: tuple = ()) -> str:
        """The gloss of a meaning with the meanings below it."""
        below = [f"({child.own}) {text}" for child in node.children if (text := self.text(word, child, shared, seen))]
        own = self.own_text(word, node, seen, copy=not below)
        if len(below) == 1 and not own:                             # the only meaning that has a text needs no number
            below = [below[0].split(") ", 1)[1]]
        text = f"{own} {'; '.join(below)}".strip() if not own or LEADS_ON.search(own) else "; ".join([own, *below])
        statement = node.meaning.statement
        before = [name for name in statement.register if name not in shared] + statement.fields
        return f"({', '.join(before)}) {text}" if text and before else text

    def last_resort(self, word: Word, seen: tuple = ()) -> str:
        """Without a definition: what Gwynn remarks, the meaning of the word it is a form of, or how he translates an example."""
        remarks = [r for node in word.nodes() for r in node.meaning.statement.remarks]
        function = next((name for tag, name in FUNCTION.items() if tag in word.tags()), "")
        telling = [r for r in remarks if function or not GENERAL.match(r)]
        if telling:
            text = self.bare("; ".join(telling))
            return f"{function} {text}" if function and READS_ON.match(text) else text
        for _, relation in relations(word):
            for target in self.resolve(word, relation):
                if word not in seen and target not in seen and (text := self.gloss(target, relation.sense, (*seen, word))):
                    return text
        for node in word.nodes():
            for line in node.meaning.usage:
                english = re.sub(rf"^(?:{I1}[^{I0}]*{I0}|{BOLD}|[\s.,;:!?=()]|or\b)+", "", line)
                if english := render.plain(english):
                    return english
        return render.plain("; ".join(remarks))

    # ------------------------------------------------------------------ remarks

    def notes(self, word: Word, kind: str = "entry") -> list[str]:
        labels_of = sorted(self.shared(word) & ROUGHLY)
        fixed = self.book.decision(word, "notes")
        if fixed is not None:
            return [*(name for name in labels_of if name not in fixed), *([fixed] if fixed else [])]
        if word.first:
            return [*labels_of, f"= {render.named([(word.first.main, word.first.homonym)])}"]
        out = []
        gloss = self.gloss(word)
        for node in word.nodes():
            meaning, statement = node.meaning, node.meaning.statement
            own = []
            for relation in statement.relations:
                if kind == "variant" and relation.kind == "same" and node is word.root and not relation.sense:
                    continue                                        # the variant hangs on that word
                named = render.named([(form.replace("~", "~"), homonym) for form, homonym in relation.words])
                sense = f" ({relation.sense})" if relation.sense else ""
                words = {"same": "=", "see": "see", "cf": "cf."}.get(relation.kind, relation.text)
                own.append(f"{words} {named}{sense}")
            own += [text for remark in statement.remarks if (text := render.html(remark)) and self.bare(remark) not in gloss]
            own += [render.html(ending) + (f": {render.html(meant)}" if meant else "") for ending, meant in meaning.cases]
            own += [render.html(remark) for remark in meaning.remarks]
            for reference in meaning.references:
                named = render.named(reference.words)
                sense = f" ({reference.sense})" if reference.sense else ""
                words = {"same as": "=", "pl": "plural", "gen. pl": "generally plural", "fem": "feminine", "cf": "cf."}.get(reference.kind, reference.kind)
                own.append(f"{words} {named}{sense}")
            out += [f"({node.label}) {text}" if node.label else text for text in own if text]
        return list(dict.fromkeys([*(name for name in labels_of if not any(name in text for text in out)), *out]))

    # ------------------------------------------------------------------ rows

    def tags(self, word: Word, seen: tuple = ()) -> list[str]:
        fixed = self.book.decision(word, "tags")
        if fixed is not None:
            return fixed.split()
        if word.first:
            tags = [tag for tag in self.tags(word.first, seen) if tag != "multiword-expression"]
            return [*tags, "multiword-expression"] if " " in word.main else tags
        tags = list(word.tags())
        if not tags and word not in seen:                          # "same as": the other article names the word class
            for _, relation in relations(word):
                for target in self.resolve(word, relation):
                    part = next((node for node in self.cited(target, "".join(re.findall(r"\b[IV]+\b", relation.sense)[:1]))), None)
                    tags += part.meaning.statement.tags if part and part is not target.root else self.tags(target, (*seen, word))
                break
        tags += [tag for name in sorted(self.shared(word)) if (tag := TAG_OF.get(name))]
        if " " in word.main and "multiword-expression" not in tags:
            tags.append("multiword-expression")
        remarks = " ".join(remark for node in word.nodes() for remark in node.meaning.statement.remarks)
        for pattern, tag in REMARKED:
            if re.search(pattern, remarks) and not (tag in ("adj", "noun", "interj") and word.tags()):
                tags.append(tag)
        said = [remark for node in word.nodes() for remark in (*node.meaning.statement.remarks, *(f"from {o}" for o in node.meaning.origins))]
        for origin in filter(None, map(STATED.search, map(render.plain, said))):    # where Gwynn says that a word is borrowed
            tags += ["loanword", f"loan:{origin[1] or origin[2] or origin[3] or 'English'}"]
        return list(dict.fromkeys(tags))

    def add(self, word: Word, key: str, form: str, native: str, **values) -> dict:
        row = dict.fromkeys(FORM_FIELDS, "") | {"Language_ID": "Telugu", "Form": form, "Native": native, "Source": word.source, "Entry_Key": key}
        tags = values.pop("Tags")
        row |= values
        row["Tags"] = " ".join(dict.fromkeys(tags))
        self.forms.append(row)
        word.keys.append(key)
        return row

    def build(self) -> None:
        self.kinds = {word: self.kind(word) for word in self.book.words}
        for word in self.book.words:
            if self.kinds[word][0] != "entry" and self.main_of(word) is word:    # two articles that point to each other
                self.kinds[word] = ("entry", [])
        for word in self.book.words:
            (self._entry if self.kinds[word][0] == "entry" else self._reference)(word)
        for word in self.book.by_place.values():
            self._inside(word)
        if self.linker:
            self._links()
            for name, listed in (("loans.csv or donors.csv", self.loans), ("compounds.csv", self.compounds)):
                if left := {place: found for place, found in listed.items() if found}:
                    raise SystemExit(f"{name} names words that are not entries: {left}")
        self._once()

    def _once(self) -> None:
        """Gwynn lists many a form beside its main word and again in its own place: one row is enough.

        That is the row of its own article, or for one of the ``others`` of a heading the row that it has from there.
        """
        first = {(row["Form"], row["Entry_Key"]): row["Entry_Key"] for row in self.forms if not row["Variant_Of_Key"]}
        for row in sorted((row for row in self.forms if row["Variant_Of_Key"]), key=lambda row: row["Entry_Key"].count(":")):
            first.setdefault((row["Form"], row["Variant_Of_Key"]), row["Entry_Key"])
        self.merged = {row["Entry_Key"]: first[row["Form"], row["Variant_Of_Key"]] for row in self.forms if row["Variant_Of_Key"]}
        self.merged = {key: kept for key, kept in self.merged.items() if key != kept}
        self.forms = [row for row in self.forms if row["Entry_Key"] not in self.merged]
        for text in self.texts:
            text["Entry_Key"] = self.merged.get(text["Entry_Key"], text["Entry_Key"])
        for word in self.book.words:
            word.keys = list(dict.fromkeys(self.merged.get(key, key) for key in word.keys))

    def _links(self) -> None:
        """Hang an entry on the entries of DEDR and DBIA that have the word; further links go to the sidecar (outputs.py)."""
        rows = {row["Entry_Key"]: row for row in self.forms}
        self.spelled = defaultdict(set)                             # every spelling of a word, those from other articles included
        for row in self.forms:
            self.spelled[row["Variant_Of_Key"] or row["Entry_Key"]].add(spelling.house(row["Form"]))
        for word in self.book.words:
            if word.status != "entry":
                continue
            row, fixed = rows[word.key], self.book.decision(word, "parent")
            forms = [spelling.house(rows[key]["Form"]) for key in word.keys if ":inflection:" not in key]
            word.link = self.linker.link(forms, row["Gloss"]) if fixed is None else self.linker.decided(fixed, forms, row["Gloss"])
            if lender := self.book.decision(word, "lender"):        # the entry has the word, but Telugu did not inherit it
                word.link.lender = self.linker.lender(lender)
            elif len(word.link.parents) == 1:                       # the build gives rows with more than one parent their ID
                row["Parameter_ID"] = word.link.parents[0]
            if loan := self._loan(word, row):
                word.loan, row["Parameter_ID"] = loan, ""
                if loan.plain:                                      # everything else goes to the sidecar
                    row["Borrowed_From_Key"] = f"id:{loan.sources[0]}"
            if word.link.parents or loan:
                if self.book.decision(word, "from"):
                    raise SystemExit(f"editorial.csv: {row['Form']} on {word.place} has an origin of its own")
                row["Derivation_Parent_Keys"] = ""
                cited = loan.cited[0] if row["Borrowed_From_Key"] else self.linker.cited(word.link.parents[0]) if row["Parameter_ID"] else ""
                row["Link_Source"] = cited and f"{cited};{CLAUDE}"
            if parts := self._parts(word):
                if word.link.parents or loan or row["Derivation_Parent_Keys"]:
                    raise SystemExit(f"compounds.csv: {row['Form']} on {word.place} has an origin of its own")
                word.parts = parts
                row["Derivation_Parent_Keys"], row["Link_Source"] = "|".join(dict.fromkeys(part.key for part in parts)), CLAUDE

    def _parts(self, word: Word) -> list[Word]:
        """The words that compounds.csv names for an entry: {cintapaNDu} 'tamarind' is made of {cinta} and {paNDu}."""
        named, found = self.compounds.get(word.place, {}), []
        form = next((form for form in named if form in self.spelled[word.key]), None)
        for spelled, place in named.pop(form) if form else []:
            part = next((one for one in self.book.by_place[place].family if spelled in self.spelled[one.key]), word)
            if part is word:
                raise SystemExit(f"compounds.csv: {form} on {word.place} is not made of {spelled} on {place}")
            found.append(part)
        return found

    def _loan(self, word: Word, row: dict):
        """The foreign word that loans.csv or donors.csv names for an entry, by one of its spellings.

        An entry with a Dravidian origin can have it for another of its meanings only: vāsam 'house' and 'rafter'.
        """
        named = self.loans.get(word.place, [])
        loan = next((loan for loan in named if loan.form in self.spelled[word.key]), None)
        if loan and word.link.parents and not all(loan.senses):
            raise SystemExit(f"{loan.form} on {word.place} is a loan and {row['Form']} {word.link.parents}")
        if loan:
            named.remove(loan)
        return loan

    def _entry(self, word: Word) -> None:
        tags, notes, gloss = self.tags(word), self.notes(word), self.gloss(word)
        for count, (form, native) in enumerate(word.forms):
            main = not count
            row = self.add(
                word, word.key if main else f"{word.key}:variant:{count}", form, native, Gloss=gloss, Notes="; ".join(notes) if main else "",
                Etymology=self.etymology(word) if main and not word.first else "", Variant_Of_Key="" if main else word.key,
                Tags=tags if main else [*tags, "alternate"])
            self.taken.setdefault((word.key, plain_form(form)), row)
        word.status = "entry"
        row = self.forms[-len(word.forms)]
        row["Derivation_Parent_Keys"] = "|".join(dict.fromkeys(target.key for target in self.parents(word)))
        row["Link_Source"] = CLAUDE if self.book.decision(word, "from") else ""            # empty where Gwynn names the word himself
        if not word.first:                                          # the others of a heading have no examples
            self._usage(word)

    def parents(self, word: Word) -> list[Word]:
        """The word that this one is made of.

        That is the loan that editorial.csv names ("from", as in {kaSTam=118.24} for {kaSTapaDu}), the verb behind a
        causative or a verbal noun, or the word whose inflected form got meanings of its own.
        """
        if made := self.book.decision(word, "from"):
            form, _, place = made.partition("=")
            return [self.main_of(self.best(form, self.book.by_place[tuple(map(int, place.split(".")))].family))]
        if word.first:
            return []
        kinds = ("derivation", "inflection") if self.kinds[word][1] else ("derivation",)
        return [self.main_of(target) for _, relation in relations(word) if relation.kind in kinds for target in self.resolve(word, relation)]

    def _reference(self, word: Word) -> None:
        kind, targets = self.kinds[word]
        notes, gloss, tags = self.notes(word, kind), self.gloss(word), self.tags(word)
        extra = [tag for _, relation in relations(word) if relation.kind == "inflection" for tag in relation.tags]
        if not word.tags():
            tags = self.tags(self.best(word.main, targets)) + tags
        homonyms = any("," in number for _, relation in relations(word) for _, number in relation.words if relation.kind != "see")
        near = [one for target in targets for one in target.family]
        beside = [self.best(form, near) for form, _ in word.forms]
        if len(targets) == len(word.forms) > 1:                     # "{A}, {B} same as {C}, {D}"
            beside = [other if plain_form(form) in {plain_form(spelled) for spelled, _ in other.forms} else target
                      for (form, _), other, target in zip(word.forms, beside, targets)]
        rows = [(form, native, target) for (form, native), other in zip(word.forms, beside) for target in (targets if homonyms else [other])]
        for count, (form, native, target) in enumerate(rows):
            meaning, named = gloss, tags
            if homonyms or (kind == "variant" and len(targets) > 1):    # each row has a word of its own beside it
                meaning = self.gloss(target) or gloss
                named = tags if word.tags() else [*self.tags(target), *(tag for r in sorted(self.shared(word)) if (tag := TAG_OF.get(r)))]
            main = self.main_of(target)
            row = self.add(
                word, word.key if not count else f"{word.key}:variant:{count}", form, native, Gloss=meaning, Notes="; ".join(notes) if not count else "",
                Etymology=self.etymology(word) if not count else "", Variant_Of_Key=main.key,
                Link_Source=CLAUDE if self.book.decision(word, "variant_of") else "",
                Tags=[*named, *extra] if kind == "inflection" else [*named, "alternate"])
            self.taken.setdefault((main.key, plain_form(form)), row)
        word.status = kind
        if not word.first:
            self._usage(word)

    def _inside(self, word: Word) -> None:
        """Rows for other forms that an article prints in full: ``(also {jamulu})``, ``pl. {kannulu}``."""
        main = self.main_of(word)
        count = {"variant": len(word.forms) - 1, "inflection": 0}
        apart = {form for other in word.others for form, _ in other.forms}
        said = defaultdict(list)                                    # an "also" can belong to one of several meanings
        for node in word.nodes():
            for reference in node.meaning.references:
                if reference.kind == "also" or reference.kind.endswith("pl"):
                    for form, _ in reference.words:
                        said[reference.kind != "also", clean(form)].append(node)
        for (plural, form), nodes in said.items():
            if not WHOLE.fullmatch(form) or form in apart or (main.key, plain_form(form)) in self.taken:
                continue
            if not plural and (self.book.find(form, but=word) or alike(form, word.main) < 0.6):
                continue
            if plural and any(target.key == main.key for target in self.book.find(form)):
                continue
            kind = "inflection" if plural else "variant"
            count[kind] += 1
            tags = [*self.tags(word), *(["pl"] if plural else ["alternate"])]
            self.taken[main.key, plain_form(form)] = self.add(
                word, f"{word.key}:{kind}:{count[kind]}", form, "", Gloss=self.gloss(word) if plural else self.gloss_of(word, nodes),
                Notes=f"plural of <i>{spelling.house(word.main)}</i>" if plural else "", Variant_Of_Key=main.key, Tags=tags)

    def gloss_of(self, word: Word, nodes: list[Node]) -> str:
        """The gloss of a form that an article gives for some of its meanings only."""
        texts = [self.text(word, node, self.shared(word)) for node in nodes]
        if word.root in nodes or not all(texts):
            return self.gloss(word)
        return texts[0] if len(texts) == 1 else "; ".join(f"({number}) {text}" for number, text in enumerate(texts, 1))

    def etymology(self, word: Word) -> str:
        fixed = self.book.decision(word, "etymology")
        if fixed is not None:
            return fixed
        texts = [render.html(origin.replace("<", " < ").replace(">", " > ")) for node in word.nodes() for origin in node.meaning.origins]
        return "".join(f"<p>from {text}</p>" for text in texts if text)

    def _usage(self, word: Word) -> None:
        fixed = self.book.decision(word, "usage")
        lines = []
        for node in word.nodes():
            for line in node.meaning.usage:
                lines.append((f"({node.label}) " if node.label else "") + render.markdown(line))
        lines = [re.sub(r"(?<!\betc)(?<!\.[A-Zm])\.$", "", line).rstrip(" ,") for line in lines]
        if fixed is not None:                                       # in Gwynn's letters between { and }, or ready for use
            lines = [render.markdown(unshow(line)) if "{" in line else line for line in fixed.split("|") if line]
        if lines:
            self.texts.append({"Form_ID": "", "Entry_Key": word.key, "Position": USAGE, "Kind": "usage", "Format": "markdown",
                               "Content": lines[0] if len(lines) == 1 else "\n".join(f"- {line}" for line in lines), "Source": word.source})
