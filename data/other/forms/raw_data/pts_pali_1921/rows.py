"""Build the installed rows and the entry texts from the articles.

One row per article; other spellings in the heading become ``:variant:<n>``, and tenses, participles, cases and derived
verbs that stand inside an article and have none of their own become ``:inflection:<n>``.
"""

from __future__ import annotations

import html
import re

import markup
from body import Body
from heading import Form, short_beside, word_classes
from labels import WORDS, Label, read_label, whole, written_out
from link import Link, Linker
from match import shares
from model import Article, Book, Relation

FORM_FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology", "Entry_Key",
    "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags",
]
TEXT_FIELDS = ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]
USAGE = 20                                               # place of the compounds and phrases among the texts of an entry
OPENING = re.compile(rf"([{markup.LETTER}]+)[˚-]+\s?: ?[˚-]+(\S.*)")            # "mahā˚: -alasa": the first of a group of compounds
SENSE_TAGS = {"noun", "m", "n", "f", "adj", "adv", "num", "pron", "part", "prep", "interj", "indecl", "tr", "intr", "pp", "interr", "demonstrative"}
CLASSES = {"noun", "adj", "adv", "num", "pron", "part", "prep", "interj", "indecl", "conj", "pp", "prefix", "suffix", "verb"}
GENDERS = {"m", "f", "n"}
FINITE = {"aor", "fut", "pret", "pres", "impv", "opt", "inf", "ger", "conditional", "perfect", "pass", "caus", "denom", "desiderative", "intensive",
          "person", "first-person", "second-person", "third-person"}      # what only a verb can be; "person" stands for "3sg"
CASES = {"nom": "nominative", "voc": "vocative", "acc": "accusative", "gen": "genitive", "dat": "dative", "instr": "instrumental", "abl": "ablative",
         "loc": "locative", "inf": "infinitive"}
FORMED = {                                               # "Caus. of nandati" at the start of a bracket → tags
    "pp": "pp", "ppr": "participle pres", "grd": "participle fut pass", "ger": "ger", "caus": "caus", "pass": "pass", "denom": "denom",
    "desid": "desiderative", "intens": "intensive", "dimin": "diminutive", "abstr": "", "aor": "aor", "inf": "inf", "onomat": "onomatopoeia", "onom": "onomatopoeia",
}


NEGATION = {"a": (1, 2), "an": (30, 29)}                        # the articles on the two forms of the negative prefix
VOICES = {"caus", "pass", "denom", "desid", "intens"}
FORMED_FROM = re.compile(rf"""(?:(?:cp\.\s)?(?:late\s|later\s|Epic\s|Class\.\s|Classical\s)?(?:Vedic|Ved\.|Sk\.
    |BSk\.)\s[^\s,;=]+,\s)?     # "Sk. dugdha, pp. of {{duh}}"
    (orig\.\s|a\s|an?other\s|spurious\s|old\s)*([A-Za-z]+)\.?\s?(?:(?:II?\.|⟨ii\.⟩|[Mm]ed\.|[Pp]ass(?:\.|ive)
    |Caus\.)\s?(?:&\s)?)*                # "Caus. II. of …"
    (?:(?:of|fr\.|from|to|for)\s
    |\{{|root|expression|[{markup.LETTER}]+(?:ti\b|˚?\s?\+))""", re.X)                                         # "ppr. {{a}} + {{…}}"


NAMED = re.compile(r"(?:\([^()]*\) )?(?:an? |the )?(?:official )?name (?:of|for) (?:[\w'’-]+ ){0,7}?(?:king|queen|town|city|"
                   r"country|river|mountain|village|people|tribe|clan|thera|Yakkha|nāga|hells?|purgatory|"
                   r"Niraya|sect|school|month|ocean|lake|planet|constellation|nakkhatta|Asura|Indra|Sakka|Māra|hall|"
                   r"commentaries|commentary|Bodhisatta|elephant|horses?|Titans)\b", re.I)


def written(form: Form | str, starred: bool = False, tags: list[str] = ()) -> str:
    """The Form column: "-gāmin" for ˚gāmin, "aṭṭhi-" for aṭṭhi˚, "abhi-" for the prefix, but "anu" for what is a preposition too."""
    text = form if isinstance(form, str) else form.text
    text = re.sub("^[˚-]+", "-", re.sub("[˚-]+$", "-", text.strip())).lower()
    if "prefix" in tags and "prep" not in tags and "-" not in text:
        text += "-"
    if "suffix" in tags and not text.startswith("-"):
        text = "-" + text
    return ("*" if starred or not isinstance(form, str) and form.starred else "") + text


def meaning(body: Body, head: str) -> str:
    """The senses of an article; if every one of them belongs to a phrase, "(in the phrase) its meaning"."""
    plain = [text for sense in body.senses for context, text in sense.texts if not context]
    if not plain:
        pairs = [pair for sense in body.senses for pair in sense.texts] or [(words, text) for words, _, text in body.phrases[:2]]
        plain = [f"(in {context}) {text}" for context, text in pairs]
    return spelled(re.sub(r',"(?=;|$)', '"', "; ".join(dict.fromkeys(plain))), head)


SPELLED = ((r"t\.\s?t\.\s?g\.", "grammatical term"), (r"t\.\s?t(?:\.|$)", "technical term"), (r"Npl(?:\.|\b)", "name of a place"), (r"Np(?:\.|$)", "proper name"),
           (r"N\.(?= (?:for|of) )", "name"), (r"in gen(?:\.|$)", "in general"), (r"i(?:,? | ?\. )e\.", "i.e."))


def spelled(text: str, head: str) -> str:
    """Write out the words that "(in dur˚)" and "(with -kula)" shorten."""
    text = re.sub(r"(?<=\()((?:in|with|as|of)\s)([^()]*[˚-][^()]*)(?=\))", lambda m: m.group(1) + written_out(m.group(2), head), text)
    for short, meant in SPELLED:
        text = re.sub(rf"(?<![\w.]){short}", meant, text)
    text = re.sub(r",(?=[A-Za-z(])", ", ", re.sub(r"^i\.\s?e\.\s", "", text))
    return re.sub(r"\betc$", "etc.", re.sub(r"\betc(?=[,;)])", "etc.", text))


BESIDE = re.compile(r"(?:^|(?<=fr\. )|(?<=from )|(?<=to )|(?<=of )|(?<=see )|(?<==)|(?<== )|(?<=cp\. ))(prec\.|preceding|last|"
                    r"next|foll\.)(?=$|\s?[,;+&?.]|\s\+)")


def etymology(article: Article, book: Book) -> str:
    """The brackets of the heading as paragraphs, the words that the book prints in bold or italic type in italics;
    "fr. prec." names the article that it means."""
    out = []
    for bracket in article.brackets:
        bracket = BESIDE.sub(lambda m: "{" + book.neighbour(article, 1 if m.group(1) in ("next", "foll.") else -1).shown + "}", bracket)
        text = html.escape(bracket, quote=False)
        text = re.sub(r"\{([^{}]*)\}|‹([^‹›]*)›", lambda m: f"<i>{m.group(1) or m.group(2)}</i>", text)
        text = re.sub(r"⟨([^⟨⟩]*)⟩", r"\1", re.sub(r"\^([^^]*)\^", r"<sup>\1</sup>", text))
        text = re.sub(r"<i>\s*</i>|[{}‹›«»^_]", "", text)
        out.append(f"<p>{re.sub(r'\s+', ' ', text).strip()}</p>")
    return "".join(out)


def form_note(label: Label, head: str) -> str:
    """"third person plural aorist of <i>vatti</i>"."""
    name = label.name.removesuffix(" used as adverb")
    return f"{name} {'with' if 'compound' in name else 'of'} <i>{head}</i>" + (", used as adverb" if name != label.name else "")


class Rows:
    def __init__(self, book: Book, linker: Linker):
        self.book, self.linker = book, linker
        self.forms: list[dict] = []
        self.texts: list[dict] = []
        self.taken: dict[tuple[str, str], dict] = {}     # (key of the article, spelling) → row
        self.elsewhere: dict[tuple[str, str], str] = {}  # (key of the article, form) → the key of the form's own article
        self.sidecar: dict[str, Link] = {}               # key of a row → a link that only the etymology sidecar can hold
        self.apart: dict[tuple[str, str], Link] = {}     # (key of the article, form) → the entry of a form that CDIAL lists apart
        self._glosses: dict[Article, str] = {}

    # ------------------------------------------------------------------ meanings, remarks, tags

    def gloss(self, article: Article, seen: tuple = ()) -> str:
        """The article's own meaning, else that of the word it stands for."""
        if article in seen:
            return ""
        if article not in self._glosses:
            fixed = self.book.decision(article, "gloss")
            if fixed is None and article.relation.kind == "own, no meaning":
                fixed = ""
            own = spelled(fixed, article.head) if fixed is not None else meaning(article.body, article.head)
            relation = article.relation
            plain = any(not context for sense in article.body.senses for context, _ in sense.texts)
            if not plain and fixed is None and relation.targets and not read_label(relation.label).shifted:
                own = self.gloss(relation.targets[0], (*seen, article)) or own        # "Angutthaka = anguttha", then only a phrase
            if not own and relation.kind == "variant" and relation.targets:
                own = self.gloss(relation.targets[0], (*seen, article))
            if not own and relation.kind == "inflected" and relation.targets:
                own = next((spelled(form.meaning, article.head) for form in relation.targets[0].body.forms if form.meaning and article.head in form.words), "")
            own_plain = re.sub(r"\s*\((?:\?|sic|!)\)", "", own).strip()
            self._glosses[article] = re.sub(r"^\(([^()]*)\)$", r"\1", own_plain)             # "Asmi (I am) see atthi."
            if "(?)" in own:
                article.remarks.append("meaning marked with (?)")
        return self._glosses[article]

    def notes(self, article: Article) -> list[str]:
        relation, out = article.relation, []
        if relation.kind == "inflected" and relation.targets:
            label = read_label(relation.label)
            out.append(form_note(label, relation.targets[0].head) if label.name else f"form of <i>{relation.targets[0].head}</i>")
        elif relation.kind == "equal" or relation.kind == "variant" and article.link and article.link.parent:
            out.append(f"= <i>{relation.targets[0].shown}</i>")
        for place, note in (("-˚", "at the end of compounds"), ("˚-", "as the first part of compounds")):
            senses = [sense for sense in article.body.senses if sense.texts]
            if (article.heading.place == place or senses and all(place in sense.grammar for sense in senses)) and "˚" not in article.head:
                out.append(note)
        for remark in dict.fromkeys(one for sense in article.body.senses for one in sense.grammar):
            cases = [CASES[word] for word in re.findall(r"[a-z]+", remark.lower()) if word in CASES]
            if cases and re.fullmatch(r"(?:(?:c|w|with|to|in|for|or|and|as|foll|by|on|of|person|object|thing|&|=|/|,|-˚|" + "|".join(CASES) + r")[\s.,]*)+", remark.lower()):
                note = "with " + " or ".join(dict.fromkeys(cases))
                if note not in out:
                    out.append(note)
        return out

    def tags(self, article: Article, label: str = "") -> list[str]:
        """The printed word classes, those that a sense adds, and what the bracket calls the word. ``label`` is that of a
        second word in an article that only points to its verb."""
        out = list(article.heading.tags)
        if self.book.decision(article, "tags"):
            return out
        for sense in article.body.senses:
            if not out or "-˚" not in sense.grammar:                      # "5. (adj. -˚) having the character of" under a noun
                out += [tag for tag in sense.tags if tag in SENSE_TAGS]
            for remark in sense.grammar:
                out += [tag for name, tag in (("trs", "tr"), ("intr", "intr")) if re.search(rf"(?<!in)\b{name}s?\b", remark)]
        for bracket in article.heading.origin[:1]:
            if found := FORMED_FROM.match(bracket):
                kind, nominal = found.group(2).lower(), (CLASSES - {"verb", "pp"}) & set(out)
                if not nominal or found.group(1) != "orig. " and kind not in VOICES:       # sajjā (f.) [orig. grd. of {sad}] is a noun now
                    out += FORMED.get(kind, "").split()
        relation = article.relation
        if relation.kind == "inflected":
            out += read_label(label or relation.label).tags
        if relation.kind in ("variant", "inflected") and relation.targets and not article.heading.tags:
            out += [tag for tag in relation.targets[0].heading.tags if not (tag in GENDERS and GENDERS & set(out) or tag == "f" and relation.kind == "variant" and short_beside(article.head, relation.targets[0].head))]
        if self._verb(article, out):
            out = ["verb", *(tag for tag in out if tag not in ("pp", "verb"))]        # "pp. ajjita" in the text of ajjati
        elif FINITE & {re.sub(r"\d[sp][gl]", "person", tag) for tag in out} and not (CLASSES | {"pp", "participle"}) & set(out):
            out = ["verb", *out]
        elif "pp" not in out:
            out = [tag for tag in out if tag not in ("tr", "intr")]
        if NAMED.match(self.gloss(article)):
            out.append("proper-noun")
        if "uncertain" not in out and "meaning marked with (?)" in article.remarks:
            out.append("uncertain")
        return self.tidy(out)

    def _verb(self, article: Article, tags: list[str]) -> bool:
        gloss = re.sub(r"^\([^()]*\) ", "", self.gloss(article)) or "to " * bool({"caus", "pass", "denom", "desiderative", "intensive"} & set(tags))
        return bool(re.search(r"(?:[aāeouū]t[ie]|[aāeo]nti|tth?i)$", article.head) and re.match(r"\"?(?:(?:lit|fig)\. |not )?to ", gloss) and not CLASSES & (set(tags) - {"pp", "verb"}))

    @staticmethod
    def tidy(tags: list[str]) -> list[str]:
        return list(dict.fromkeys(tag for tag in tags if tag))

    # ------------------------------------------------------------------ rows

    def add(self, article: Article, key: str, form: str, tags: list[str], **values) -> dict:
        row = dict.fromkeys(FORM_FIELDS, "") | {"Language_ID": "Pa", "Form": form, "Source": article.source, "Entry_Key": key}
        row |= values
        row["Gloss"] = re.sub(r"(^|[;,] )(fig|lit)\. (?=\S)", r"\1(\2.) ", row["Gloss"])
        row["Tags"] = " ".join(self.tidy(tags))
        self.forms.append(row)
        article.keys.append(key)
        self.taken.setdefault((article.key, form), row)
        return row

    def build(self) -> None:
        articles = [article for article in self.book.articles if not article.relation.kind.startswith("left out")]
        self.linker.glosses = {article: self.gloss(article) for article in articles}
        for article in articles:
            article.link = self.linker.link(article, self.gloss(article))
        for article in articles:
            if article.relation.kind == "own" and not article.relation.by_hand and not (article.link and (article.link.parent or article.link.formed)):
                article.relation = self.book.equated(article)
        for article in articles:
            self._main(article)
        for article in articles:
            self._spellings(article)
        for article in articles:
            self._inflected(article)
            self._usage(article)
        self._break_circles()

    def _main(self, article: Article) -> None:
        relation, link = article.relation, article.link or Link()
        tags, notes = self.tags(article), self.notes(article)
        target = relation.targets[0].key if relation.targets else ""
        row = self.add(article, article.key, written(article.heading.forms[0], article.heading.starred, tags), tags,
                       Gloss=self.gloss(article), Notes="; ".join(notes), Etymology=etymology(article, self.book))
        if link.parent:
            self._place(row, link)
        elif self.linker.hangs(article):
            row["Variant_Of_Key"] = target
            if relation.kind == "variant":
                row["Tags"] = " ".join(self.tidy([*row["Tags"].split(), "alternate"]))
        elif relation.kind in ("inflected", "derived"):
            row["Derivation_Parent_Keys"] = target

    def _place(self, row: dict, link: Link) -> None:
        """Hang a row on a CDIAL entry; a link that only the etymology sidecar can hold is kept for it."""
        if link.sidecar:
            self.sidecar[row["Entry_Key"]] = link
        elif link.kind == "borrowed":
            row["Borrowed_From_Key"] = f"id:{link.parent}"
        else:
            row["Parameter_ID"] = link.parent
        row["Tags"] = " ".join(self.tidy([*row["Tags"].split(), *link.tags]))

    def _apart(self, article: Article, word: str, meanings: tuple[str, ...]) -> Link | None:
        """The CDIAL entry of a form that is not its headword's, by rule or by hand ("link vaḍḍheti")."""
        decided = self.book.decision(article, f"link {word}") or ""
        link = None if decided == "none" or decided.startswith("formed ") else self.linker.apart(word, meanings, self.linker.place(article), decided)
        if link:
            self.apart[article.key, word] = link
        return link

    def _spellings(self, article: Article) -> None:
        """The other spellings of the heading, unless one has an article that points here."""
        count = 0
        for form in article.heading.forms[1:]:
            text = written(form, tags=[tag for tag in article.heading.tags if tag in ("prefix", "suffix")])
            if decided := self.book.decision(article, f"relation {form.text}"):
                count += self._second(article, form, self.book.read_relation(decided), f"{article.key}:variant:{count + 1}")
                continue
            if (text.endswith("-") or text.startswith("-") and not article.head.startswith("˚")) and not {"prefix", "suffix"} & set(article.heading.tags):
                article.remarks.append(f"{form.text}: only a form in compounds")
                continue
            if own := [one for one in self.book.find(form.text, article) if one.head == form.text and self._belongs(one, article)]:
                article.remarks.append(f"{form.text} has its own article ({own[0].key})")
                self.elsewhere[article.key, form.text] = own[0].key
                continue
            if (article.key, text) in self.taken:
                continue
            count += 1
            tags = self.tags(article, article.labels.get(form.text, ""))
            if GENDERS & set(form.tags):
                tags = [tag for tag in tags if tag not in GENDERS]
            elif short_beside(form.text, article.head):
                tags = [tag for tag in tags if tag != "f"]
            key, gloss = f"{article.key}:variant:{count}", self.gloss(article)
            if own := self.book.decision(article, f"gloss {form.text}"):              # paṇṇavīsati beside paṇṇarasa: another number
                gloss = own
            if form.text in article.labels and article.relation.kind == "inflected":      # "Āsi & Āsiŋ 3rd & 1st sg. aor. of atthi"
                label, target = read_label(article.labels[form.text]), article.relation.targets[0]
                row = self.add(article, key, text, tags, Gloss=own or ("" if label.shifted else gloss or self.gloss(target)), Notes=form_note(label, target.head))
                row["Derivation_Parent_Keys" if label.derived else "Variant_Of_Key"] = target.key
            elif apart := self._apart(article, form.text, (gloss,)):
                row = self.add(article, key, text, [*tags, *form.tags], Gloss=gloss, Notes="" if own else f"= <i>{article.shown}</i>")
                self._place(row, apart)
            else:
                by_hand = self.book.decision(article, f"tags {form.text}")               # raho beside rahas is only an adverb
                self.add(article, key, text, [*tags, *form.tags, "alternate"] if by_hand is None else by_hand.split(), Gloss=gloss, Variant_Of_Key=article.key)

    def _second(self, article: Article, form: Form, relation: Relation, key: str) -> bool:
        """The second word of a heading that belongs to another word than the first: "Vuddha & Vuddhi: see vuḍḍha & vuḍḍhi"."""
        if not relation.targets:
            article.remarks.append(f"{form.text}: {relation.kind}")
            return False
        target, label = relation.targets[0], read_label(relation.label)
        tags = self._form_tags(target, label, form.text) if label.name else [*self.tags(target), "alternate"]
        if (by_hand := self.book.decision(article, f"tags {form.text}")) is not None:
            tags = by_hand.split()
        gloss = self.book.decision(article, f"gloss {form.text}")
        row = self.add(article, key, written(form), tags, Gloss=("" if label.shifted else self.gloss(target)) if gloss is None else gloss,
                       Notes=form_note(label, target.head) if label.name else "")
        row["Derivation_Parent_Keys" if label.derived else "Variant_Of_Key"] = target.key
        return True

    def _belongs(self, other: Article, article: Article) -> bool:
        """Whether another article is about a form of this one's headword."""
        if article in other.relation.targets or other in article.relation.targets:
            return True
        heads = {form.text for form in article.heading.forms}
        bracket = " ".join(other.heading.origin[:1])
        return bool(heads & set(re.findall(rf"[{markup.LETTER}-]+", bracket.split(";")[0]))) or shares(self.gloss(other), self.gloss(article))

    def _inflected(self, article: Article) -> None:
        """"aor. {vedi}; 3rd pl. {vedisuŋ}": a row for each word that has no article of its own."""
        pointing = article.relation.kind in ("variant", "inflected") and not article.relation.in_bracket
        before, voice, count, stem = [], None, 0, re.sub("[aāeo]ti$", "", article.head)
        found: dict[str, tuple[dict, list[str]]] = {}
        for form in article.body.forms:
            if pointing and not form.meaning:                          # the forms of "paricārika = paricāraka" are the other word's
                continue
            label = read_label(form.label, before, form.lead == "")
            before = label.parts
            if not label.name:
                article.remarks.append(f"label not used: {form.label} {', '.join(form.words)}")
                continue
            kinds = {WORDS[part][2] for part in label.parts}
            endings = bool(re.search(r"\b(?:f|fem|compar|superl|abstr)\b", form.label))
            for word, number in (pair for printed in form.words for pair in whole(article.head, printed, endings)):
                parent, name = article.key, label
                spoken = "voice" in kinds and not kinds & {"tense", "verb form", "person"}
                if voice and kinds & {"tense", "verb form", "person"} and "voice" not in kinds and word.startswith(voice[0]) and (form.lead != "—" or not word.startswith(stem)):
                    name = read_label(f"{voice[2]} {form.label}", before)                 # "Caus. {saŋvejeti}; aor. {saŋvejesi}"
                    parent = voice[1]
                if word == article.head or (article.key, word) in self.taken and word not in found:
                    if spoken:                                         # vijjhati: "Pass. {vijjhati}, ppr. {vijjhamāna}"
                        voice = (stem, article.key, form.label, "")
                    continue
                same = [one for one in self.book.find(word + (f"^{number}^" if number else ""), article) if word in [other.text for other in one.heading.forms]]
                own = [one for one in same if number or form.passing or re.search(r"q\. ?v|see|sep", form.label)
                       or self._belongs(one, article) and not ("tense" in kinds and "noun" in one.heading.tags)]        # aor. {nibbatti} is not the noun
                if own:
                    article.remarks.append(f"{word} ({label.name}) has its own article ({own[0].key})")
                    self.elsewhere[article.key, word] = own[0].key
                    if spoken:
                        voice = (re.sub("[aāeo]ti$", "", word), own[0].key, form.label, self.gloss(own[0]))
                    continue
                note = form_note(name, form.of or article.head)
                if word in found:                                      # the same word as another form
                    row, names = found[word]
                    if note not in names:
                        names.append(note)
                        row["Notes"] = "; ".join(names)
                        row["Tags"] = " ".join(self.tidy([*row["Tags"].split(), *name.tags]))
                    continue
                count += 1
                key = f"{article.key}:inflection:{count}"
                inherited, tags = self.gloss(article), self._form_tags(article, name, word)
                if form.of:                                            # "manasikarohi" is of manasikaroti, one of the forms under mano
                    base = found[form.of][0] if form.of in found else None
                    others = [] if base else self.book.find(form.of, article)
                    inherited = base["Gloss"] if base else self.gloss(others[0]) if others else ""
                    if self.book.decision(article, f"tags {word}") is None:
                        tags = [*(["verb"] if FINITE & set(name.tags) and not {"pp", "participle"} & set(name.tags) else []), *name.tags]
                    parent = base["Entry_Key"] if base else others[0].key if others else parent
                if name.shifted:                                       # a causative or passive has no meaning but its own, and its aorist has that
                    inherited = "" if name is label else voice[3]
                gloss = form.meaning if form.meaning and (name is label or not name.shifted) else inherited
                fixed = self.book.decision(article, f"gloss {word}")
                gloss = spelled(gloss, article.head) if fixed is None else fixed
                row = self.add(article, key, written(word), tags, Gloss=gloss, Notes=note)
                if apart := self._apart(article, word, (row["Gloss"], self.gloss(article))):
                    self._place(row, apart)
                elif (parts := self.book.decision(article, f"link {word}") or "").startswith("formed "):
                    row["Derivation_Parent_Keys"] = "|".join(self.book.by_place[tuple(map(int, part.split(".")))].key for part in parts.split()[1:])
                elif "neg" in name.parts and (prefix := re.match("an(?=[aāâiīîuūûeoôê])|a", word)):       # "neg. {anaṇa}"
                    row["Derivation_Parent_Keys"] = f"{self.book.by_place[NEGATION[prefix.group()]].key}|{parent}"
                else:
                    row["Derivation_Parent_Keys" if name.derived else "Variant_Of_Key"] = parent
                found[word] = (row, [note])
                if spoken:
                    voice = (re.sub("[aāeo]ti$", "", word), key, form.label, row["Gloss"])

    def _form_tags(self, article: Article, label: Label, word: str) -> list[str]:
        if (by_hand := self.book.decision(article, f"tags {word}")) is not None:
            return by_hand.split()
        tags = [tag for tag in self.tags(article) if tag not in ("uncertain", "proper-noun", "onomatopoeia")]
        if GENDERS & set(label.tags):
            tags = [tag for tag in tags if tag not in GENDERS]
        if {"compar", "superl"} & set(label.parts):                      # malatara "a greater stain"
            tags = ["adv" if "adv" in tags else "adj"]
        elif "abstr" in label.parts:
            tags = ["noun", "f" if word.endswith("ā") else "n"]
        elif label.derived and "word" in {WORDS[part][2] for part in label.parts}:
            tags = []
        if {"pp", "participle"} & set(label.tags):                       # a participle has no other class, as in its own article
            tags = [tag for tag in tags if tag != "verb"]
        return [*tags, *label.tags]

    # ------------------------------------------------------------------ compounds and phrases

    def _usage(self, article: Article) -> None:
        lines, opening, before = [], "", ""
        for words, label, text in article.body.phrases:
            if words in article.body.explained and any((article.key, word) in self.taken for word, _ in whole(article.head, words, True)):
                continue                                                 # "f. ˚ikā a young girl" is a row
            if opened := OPENING.fullmatch(words):                       # "mahā˚: -alasa", "-aṭavī", … until "mahi˚: -iddhika"
                opening, words = opened.group(1).replace("å", "ā"), f"-{opened.group(2)}"
            if re.fullmatch("[˚-]+(?:tā|tta)", words) and before[:1] == "-" and " " not in before:      # "-vihita" absent-minded; "˚tā" absentmindedness
                words = before + words.strip("˚-")
            elif opening and words[0] in "˚-":
                words = f"{opening}-{words.lstrip('˚-')}"
            before = words
            classes = [one for one in re.findall(r"\(([^()]*)\)|\b((?:adj|adv|nt|f|m|n)\.)", label)]
            shown = [next(filter(None, one)) for one in classes if word_classes(next(filter(None, one), "")) is not None]
            shown = list(dict.fromkeys(re.sub(r"\s*,?\s*(?:-˚|˚-)", "", one).strip() for one in shown))
            words = re.sub(r"\^(\d)\^", lambda m: m.group(1).translate(str.maketrans("123456789", "¹²³⁴⁵⁶⁷⁸⁹")), words)
            words = written_out(words, article.head) if " " in words and "˚" in words else re.sub("^[˚-]+", "-", re.sub("[˚-]+$", "-", words))
            words = re.sub(r"\s*&\s*", " & ", words).replace("( &", "(&").replace("˚", "-")
            if (fixed := self.book.decision(article, f"phrase {words}")) is not None:
                shown, text = [], fixed
            else:
                words, text = self._whole(article, words, spelled(text, article.head))
            words = words[1:] if re.fullmatch("-[^ -]+-", words) else words      # "-tiṇ˚" and "-an˚" among the compounds of agāra
            line = text if text.startswith("*") else f"*{words}* " + "".join(f"({one}) " for one in shown if one) + text
            if text and line not in lines:
                lines.append(line)
        lines += [line for line in (self.book.decision(article, "add") or "").split(" | ") if line and line not in lines]      # what no rule finds
        if lines:
            self.texts.append(dict(zip(TEXT_FIELDS, ("", article.key, USAGE, "usage", "markdown", lines[0] if len(lines) == 1 else "\n".join(f"- {one}" for one in lines), article.source))))

    def _whole(self, article: Article, words: str, text: str) -> tuple[str, str]:
        """Write out what a phrase shortens: "the fetter of t." beside taṇhā, "cittaŋ p." beside pariyādāya. What else than
        the headword an abbreviation stands for is in editorial.csv ("usage m" = mountain)."""
        head = article.head.strip("˚-*")
        own = re.match("[^h]h?|h", head).group()
        short = {own: head}
        for page, entry, name in self.book.decisions:
            if (page, entry) == article.place and name.startswith("usage "):
                short[name.removeprefix("usage ")] = self.book.decision(article, name)
        for name, meant in sorted(short.items(), key=lambda pair: -len(pair[0])):
            if words[0] != "-" != words[-1] and (stands := re.match(rf"{re.escape(name)}\.\s+", text)):
                words, text = f"{words} {meant}", text[stands.end():]
            start = r"(?<![\w.(&'’-])" if name[0].isalnum() else ""
            stop = r"(?:\.(?!\s?(?:[a-z]\.|\d))|;(?=\s)|(?=$))" if name.isalpha() and len(name) < 4 else r"\.?(?!\w)" if name[-1].isalnum() else ""
            text = re.sub(start + re.escape(name) + stop, meant, text).strip()
        words = re.sub(rf"(?<![\w.]){re.escape(own)}\.(?=-?[a-zāīū]| [a-zāīū]|$)", head, words)
        words = re.sub(rf"(?<=\w[ -]){own}-?$|^{own}-(?=-\w)", head, words)                # "āmaka-s" beside susāna, its full stop is not in bold type
        text = re.sub(r"\bw\.(?= [a-zāīū])", "with", re.sub(r"\bw\. ref\.\s?to\b", "with reference to", text))
        return words, re.sub(r"[,:;]?\s(?:lit|cp|viz|esp|e\. ?g|i\. ?e|only in der|see sep)\.?$|[,:;]\ssee(?:\sseparately)?$", "", text)

    # ------------------------------------------------------------------ derivations

    def _parent(self, article: Article, form: str | None) -> str:
        """The key of an article, or that of one of its forms."""
        if form and (article.key, form) not in self.taken:
            raise ValueError(f"{article.source}: no row for the form {form}, from which a word is derived by hand")
        return self.taken[article.key, form]["Entry_Key"] if form else article.key

    def _break_circles(self) -> None:
        """Enter the words that an article is formed from, leaving out one that leads back to the article itself."""
        rows = {row["Entry_Key"]: row for row in self.forms}
        up = {key: [one for one in (row["Variant_Of_Key"], *row["Derivation_Parent_Keys"].split("|")) if one] for key, row in rows.items()}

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
            if not (article.link and article.link.formed and article.keys):
                continue
            row, parents = rows[article.keys[0]], [self._parent(one, article.link.through.get(one.key)) for one in article.link.formed]
            if row["Variant_Of_Key"] or article.link.parent or row["Derivation_Parent_Keys"]:
                continue
            if any(parent not in rows for parent in parents):
                article.remarks.append("derivation left out: a part has no row")
            elif any(reaches(parent, row["Entry_Key"]) for parent in parents):
                article.remarks.append("derivation left out: the other word is derived from this one")
            else:
                up[row["Entry_Key"]] += parents
                row["Derivation_Parent_Keys"] = "|".join(parents)
