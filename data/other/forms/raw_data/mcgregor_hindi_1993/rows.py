"""Rows for Jambu from McGregor's articles: headwords, phrases and compounds, with loans, word formation and links to Turner."""
from __future__ import annotations

import collections
import difflib
import functools
import re
import unicodedata as U
from dataclasses import dataclass, field

import origin as origins
import phrase
import refer
import ring
import roman
import twins
from cdial import Turner, skeleton
from chosen import Chosen
from labels import Labels
from latin import origin
from lexicon import Lexicon, nfc
from meaning import Meanings, split_top

SOURCE, PREFIX = "mcgregor", "mcgregor"
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
# the varieties of cldf/dialects.csv; ‹N.› and ‹Panj.› both stand for Haryana and Panjab (p. xii)
AREAS = {"eastern": "Eastern", "western": "Western", "northern": "Northern", "panjab": "Northern", "southern": "Southern", "rajasthan": "Rajasthan", "bihar": "Bihar", "dakhini": "Dakhini"}
DONOR = {"Turkic": "Turkish", "Old Hindi": "", "Braj": "", "Awadhi": "", "Khari Boli": "", "Hindi": ""}
FOREIGN = {"Sanskrit", "Persian", "Arabic", "Turkic", "English", "Portuguese", "French", "Greek", "Latin", "German", "Italian", "Chinese", "Indonesian", "Panjabi",
           "Bengali", "Gujarati", "Marathi", "Rajasthani", "Tamil", "Telugu", "Kannada", "Urdu"}
OF_INDIA = {"Dravidian", "Austroasiatic", "Iranian"}


TWIN = "→"
DOUBTED = "McGregor doubts it"                       # ‹??›
POINTERS = {"359:15", "715:20", "859:28"}             # combining forms whose article only names two other headwords, without a meaning
SAME = re.compile(r"((?:^|[;:] )(?:\(\d+\) )?(?:\([^()]*\) )?)= (?=\S)(?![^()]*\))")                    # a meaning that is only a reference to a word that DSAL's text lacks
NAMED = re.compile(r" \((?:= |see )([^()¹²³⁴⁵⁶⁷⁸⁹,]+)\)")          # a word in brackets
STOPPED = re.compile(r"(?<=[a-z)])(?<!etc)\. \((?==|see )")               # ‹the bolt of a door. (= चिटकनी)›


@dataclass
class Row:
    key: str
    language: str
    form: str
    gloss: str = ""
    native: str = ""
    phonemic: str = ""
    notes: list[str] = field(default_factory=list)
    place: str = ""
    etymology: str = ""
    parameter: str = ""
    variant_of: str = ""
    borrowed_from: str = ""
    parents: tuple[str, ...] = ()
    tags: list[str] = field(default_factory=list)

    def values(self) -> list[str]:
        cited = ";".join(f"{SOURCE}[{place}]" for place in self.place.split("; "))     # each place with the key: ‹;› parts sources
        return [self.language, self.parameter, self.form, self.gloss, self.native, self.phonemic, "; ".join(map(said, self.notes)), cited, "",
                self.etymology, self.key, self.variant_of, self.borrowed_from, "|".join(self.parents), " ".join(dict.fromkeys(self.tags))]


@dataclass
class Bracket:
    """What the etymology of a word says in Jambu's terms."""
    donors: list[str] = field(default_factory=list)
    inherited: origins.Etymon | None = None           # the Old Indo-Aryan word that it comes from
    near: origins.Etymon | None = None                # the one to compare
    adapted: origins.Etymon | None = None             # the Sanskrit word that it is adapted from
    bases: list[origins.Etymon] = field(default_factory=list)      # Hindi words that it is formed from
    doubt: bool = False
    imitative: bool = False


def judge(text: str) -> Bracket:
    r, out = origins.read(text), Bracket()
    first = [e for e in r.etyma if e.clause == 0]
    out.imitative = bool({"onom."} & set(r.remarks))
    plain = [d for d in r.donors if not d.startswith("←")]
    arrows = [d[1:] for d in r.donors if d.startswith("←")]
    lead = first[0] if first else None
    out.doubt = text.lstrip().startswith("?") or bool(lead and lead.doubt)
    if plain and "Sanskrit" in plain and not (lead and not lead.language and lead.how in ("", "ad.")):
        out.donors = ["Sanskrit"]
        return out
    start = re.match(r"\??\s*([A-Z][\w.-]*\.) ?:", text.strip())                             # ‹A.: P. <i>masīḥā</i>›, ‹S.: ← Drav.›: the language that it came from first
    if start and origins.LANGUAGE.get(start[1]) in FOREIGN:
        own = origins.LANGUAGE[start[1]]
        out.donors = [own] if own == "Sanskrit" else list(dict.fromkeys([own, *(e.language for e in first if e.language in FOREIGN)]))
        return out
    if not lead:
        out.donors = [d for d in plain + arrows if d in FOREIGN | OF_INDIA]
        return out
    if not lead.language:
        joined = any(e.how == "+" and not e.form.startswith("-") for e in r.etyma)       # a compound of two words, not one with a suffix
        if any(a in FOREIGN - {"Greek", "Chinese", "Persian"} for a in arrows) and not lead.doubt:
            out.donors = arrows
        elif lead.how == "ad.":
            out.donors, out.adapted = ["Sanskrit"], None if joined else lead
        elif lead.how in ("", "f.") and not joined:
            out.inherited = lead
        elif lead.how in ("cf.", "conn."):
            out.near = lead
        return out
    if lead.language in ("Hindi", "Old Hindi", "Braj", "Awadhi", "Khari Boli", "Urdu"):
        if lead.how in ("", "cf.", "f."):
            out.bases = [lead]
            if len(first) > 1 and first[1].how == "+" and first[1].language == lead.language:
                out.bases.append(first[1])
        return out
    if lead.language in FOREIGN | OF_INDIA and lead.how in ("", "cf.", "f.", "←", "="):
        out.donors = list(dict.fromkeys(e.language for e in first if e.language in FOREIGN and e.how in ("", "+", "cf.", "f.", "←")))
    return out


VERB = re.compile(r"ना$")
FINITE = re.compile(r"(?:है|हैं|हूँ|हो|था|थी|थे|थीं|गा|गे|गी|गया|गई|गए|दो|लो|कीजिए|दीजिए|जाए|रहा|रही|रहे|चाहिए|हुआ|हुई|हुए|करो|आया|आई|आए|किया|दिया|लिया|मिला|चलो|नहीं|कि)$")
KEEP_SPACE = re.compile(r"\s")


SUBJECT = set("""वह वे यह ये मैं मैंने हम हमने तुम तुमने आप आपने उसने उन्होंने उनसे उससे उसे उसको उसके उसका उसकी उनके उनका उनकी मुझे मुझसे मुझको मेरा मेरे मेरी
हमें हमारा हमारे हमारी तू तूने इसे इसने इसका इसके इसकी उन्हें इन्हें उनमें इनमें""".split())
SAYS = re.compile(r"(?:he|she|it|we|they|you|I|don't|his|her|their|my|our)\b(?! who)")

ASKS = re.compile(r"please |let's |that was |that's impossible|do open|come on then|go straight on|if he |one o'clock|he read the book|he thought")


def is_sentence(printed: str, form: str, gloss: str) -> bool:
    if form.split()[0] in SUBJECT and form.count(" ") > 1 and SAYS.match(gloss) or " कि " in form or ASKS.match(gloss) and " " in form:        # ‹उसके चोट लगी›, he got hurt
        return True
    if re.search(r"[?!।\d]|\.\.", printed):
        return True
    words = form.split()
    if len(words) > 5 and re.search("[क-ह]त[ाेी]$|(?:ता|ते|ती)$", words[-1]) and not gloss.startswith("to "):        # ‹उसका कोई आदर नहीं करता›
        return True
    return len(words) > 1 and bool(FINITE.search(words[-1])) and not re.match(r"to |adv\.|a |an ", gloss) and not VERB.search(words[-1])


class Builder:
    def __init__(self, articles, lexicon: Lexicon, turner: Turner, own: dict[str, dict[str, str]] | None = None, chosen: Chosen | None = None):
        self.articles, self.lexicon, self.turner, self.chosen = articles, lexicon, turner, chosen or Chosen()
        self.written, self.owner = {}, {}
        self.own = {k: {a: b for a, b in v.items() if b[0] != TWIN} for k, v in (own or {}).items()}
        self.named = {(k, a): b[1:] for k, v in (own or {}).items() for a, b in v.items() if b[0] == TWIN}       # compounds that an article of the book gives with other meanings
        self.by_form: dict[str, list[Row]] = collections.defaultdict(list)
        for a in articles:
            whole, about = [], self.about(a)          # the words printed in full so far, with their numbers
            for i, w in enumerate(a.subs):
                inside = w.section != "example"
                forms, ruled, remark = phrase.write_out(about, w.printed, w.section if inside else "use", whole if inside else [])
                self.written[a.page, a.entry, i] = (forms, ruled, remark)
                self.owner[a.page, a.entry, i] = ring.base(whole) if remark in ring.ON_WORD else (-1, "")
                if inside and forms and "˚" not in w.printed and re.search("[ऀ-ॿ]", forms[0]):
                    whole.append((i, forms[0]))
        self.meanings = Meanings(articles, lexicon, self.written)
        self.rows: list[Row] = []
        self.by_key: dict[str, Row] = {}
        self.first: dict[tuple, list[Row]] = {}       # the rows of each word: (page, entry, number of the phrase or -1)
        self.status: dict[tuple, str] = {}
        self.usage: list[tuple[str, str, str]] = []   # (key of the headword, text, place)
        self.links: list[tuple] = []

    def about(self, a) -> phrase.Head:
        labels = [x.strip() for x in a.head.labels + [y for s in a.head.senses for y in s.labels]]
        first = labels[:3]
        return phrase.Head(a.deva, verb=a.deva.endswith("ना") and any(x.startswith(("v.i", "v.t", "v. i", "v. t")) for x in labels), noun=any(x in ("m.", "f.") for x in first) and "adj." not in first[:1],
                           postposition=any(x.startswith(("ppn", "prep")) for x in first), own=self.own.get(f"{int(a.page)}:{a.entry}", {}), kind=self.classes)

    @functools.cache
    def classes(self, word: str) -> frozenset[str]:
        """The word classes that McGregor gives for a Hindi word, or for the word that it is a form of."""
        found = [*self.lexicon.find(word), *(x for e in ("े", "ी") if word.endswith(e) for x in self.lexicon.find(word[:-1] + "ा"))]
        return frozenset("v" if x.startswith("v.") else x.split(".")[0] for a in found for x in a.head.labels[:3] + [y for s in a.head.senses[:1] for y in s.labels[:2]])

    # ----------------------------------------------------------------------- one word
    def add(self, row: Row) -> Row:
        assert row.key not in self.by_key, row.key
        self.rows.append(row)
        self.by_key[row.key] = row
        return row

    @staticmethod
    def key(a, i: int = -1) -> str:
        return f"{PREFIX}:p{int(a.page)}:e{a.entry}" + (f":s{i + 1}" if i >= 0 else "")

    def place(self, a) -> str:
        return f"p. {int(a.page)}, s.v. {a.hom.translate(SUP)}{self.form(a)}"

    @staticmethod
    def form(a) -> str:
        """McGregor's transliteration; a hyphen that the Devanagari does not have is a raised dot."""
        tran = a.tran
        n = a.deva.strip("-").count("-")
        inner = tran.strip("-").count("-")
        if inner > n:
            head, tail = "-" * tran.startswith("-"), "-" * tran.endswith("-")
            body = tran.strip("-")
            tran = head + (body.replace("-", "·") if n == 0 else body) + tail
        return tran

    @staticmethod
    def languages(labels: Labels, others: list[str]) -> list[str]:
        """Old literature and the speech of a region are two things: ‹reg. (W.) Av.› is a word of Hindi and one of Old Awadhi."""
        regional = labels.areas or "dialectal" in labels.tags
        return list(dict.fromkeys(labels.languages + ["H"] * bool(regional))) or others

    def tags(self, w, labels: Labels, language: str) -> list[str]:
        tags = [t for t in labels.tags if t != "dialectal" or language == "H"]
        if len(w.senses) == 1 and w.senses[0].doubt and "uncertain" not in tags:                 # ‹? a kite›
            tags.append("uncertain")
        for s in w.senses:
            inner = Labels(s.labels)
            tags += [t for t in inner.tags if t in ("noun", "m", "f", "adj", "adv", "verb", "tr", "intr", "postp", "conj", "interj", "pron", "suffix", "prefix", "prep", "num")]
        if language == "H":
            tags += [f"dialect:H:mcgregor-h-{x.casefold()}:{x}" for x in dict.fromkeys(AREAS[x] for x in labels.areas)]
        return tags

    @staticmethod
    def bracket_text(w, lexicon) -> str:
        """The etymology as McGregor prints it, his Hindi in his transliteration."""
        own = [f"({n}) {x.origin}" if len(w.senses) > 1 else x.origin for n, x in enumerate(w.senses, 1) if x.origin]        # what single meanings have come from
        if not w.origin and not own:
            return ""
        s = re.sub(r"\s+", " ", "; ".join([w.origin] * bool(w.origin) + own)).strip()
        s = re.sub(r"(?<=[\w.])<sp>\s*\*\s*</sp>", " *", s).replace("<sp>*</sp>", "*")                                 # ‹cf.<sp>*</sp>ākkaḍa-›
        s = re.sub(r"<sp>\s*([\d\s]+?)\s*</sp>", lambda m: "".join(c for c in m[1] if c.isdigit()).translate(SUP), s).replace(" < ", " ← ")
        s = re.sub(r"<deva>(.*?)</deva>", lambda m: f"<i>{lexicon.spell(m[1])}</i>", re.sub(r"(?<=\s)<i>\s+", "<i>", re.sub(r"\s+</i>(?=\s)", "</i>", s)))
        return f"<p>{s}</p>"

    def spell(self, a, i: int, form: str, heads: list[Row]) -> str:
        """The transliteration of an inner word, from the word that it is printed under or, for ‹˚ता›, the one before it."""
        first, tran = a.deva, a.tran
        at, base = self.owner[a.page, a.entry, i]
        if base:
            known = self.first.get((a.page, a.entry, at)) if at >= 0 else None
            first, tran = (known[0].native, known[0].form) if known else (base, self.lexicon.spell(base, first, tran, origin(a.head.origin)))
            words, said = (re.split(r"[\s\-]", x.strip("- ")) for x in (first, tran))
            first, tran = (words[-1], said[-1]) if len(words) == len(said) else (first, tran)
        return self.lexicon.spell(form, first, tran, origin(a.head.origin))

    def pointing(self, a, i: int, gloss: str) -> tuple[str, list[str]]:
        """(the meaning, remarks): a reference whose word McGregor's text does not have is a remark and no meaning."""
        gloss = NAMED.sub(lambda m: "" if skeleton(m[1]) == skeleton(a.tran) and i < 0 else m[0], gloss)        # ‹a hut, &c. (= झुंगी)›, taken over for झुंगी
        gloss = STOPPED.sub(" (", gloss)
        if not re.match(r"= |see ", gloss):
            return SAME.sub(r"\1the same as ", gloss), []
        w, notes = a.head if i < 0 else a.subs[i], []
        for piece in split_top(self.meanings.marked("; ".join(s.text for s in w.senses))):
            r = refer.read(piece)
            if not r:
                return SAME.sub(r"\1the same as ", gloss), []
            named = [t.deva for t in r.targets if t.deva and (i >= 0 or nfc(t.deva) != a.deva)] or [r.under.strip(refer.RAISED)] * bool(r.under and not r.targets)
            if named:
                said = ", ".join(f"{self.lexicon.spell(x.replace('~', a.deva).strip('- '))} ({x.replace('~', a.deva)})" for x in named)
                notes.append(f"{'see under' if r.under and not r.targets else 'the same as' if r.sign == '=' else 'see'} {said}")
        return "", notes

    # ----------------------------------------------------------------------- the whole book
    def build(self) -> list[Row]:
        self.entered: dict[tuple, object] = {}        # phrases whose word has an article ‹see s.v. X›: the article
        for a in self.articles:
            self.head(a)
            r = refer.read(self.meanings.marked(a.head.senses[0].text)) if len(a.head.senses) == 1 else None
            spot = self.meanings.under(a, -1, r.under) if r and r.under and not r.targets else None
            if spot and spot[1] >= 0 and nfc(self.written[spot[0].page, spot[0].entry, spot[1]][0][0]).replace("-", "") == a.deva.replace("-", ""):
                self.entered.setdefault((spot[0].page, spot[0].entry, spot[1]), a)
        for a in self.articles:
            for row in self.first[a.page, a.entry, -1]:
                self.by_form[bare(row.native)].append(row)
        for a in self.articles:
            for i, _ in enumerate(a.subs):
                self.sub(a, i)
        self.relate()
        return self.rows

    def head(self, a) -> None:
        if f"{int(a.page)}:{a.entry}" in POINTERS:
            self.first[a.page, a.entry, -1] = []
            self.status[a.page, a.entry, -1] = "only names two other headwords"
            return
        w, labels = a.head, Labels(a.head.labels)
        gloss, notes = self.pointing(a, -1, self.meanings.of(a, -1))
        notes += [x for x in [self.meanings.remark(a, -1)] if x]
        if labels.urdu:
            notes.append("Urdu rather than Hindi")
        if labels.cited:
            notes.append(f"Cited from {' and '.join(dict.fromkeys(labels.cited))}")
        notes += [self.meanings.english(a, refer.marks(x)) for x in dict.fromkeys(labels.words)]
        made = []
        for n, language in enumerate(self.languages(labels, ["H"])):
            key = self.key(a) + (f":{language.casefold()}" if n else "")
            made.append(self.add(Row(key, language, self.form(a), gloss, a.deva, w.said, list(notes), self.place(a), self.bracket_text(w, self.lexicon),
                                     tags=self.tags(w, labels, language))))
        self.first[a.page, a.entry, -1] = made

    def sub(self, a, i: int) -> None:
        w = a.subs[i]
        spot = (a.page, a.entry, i)
        forms, ruled, _ = self.written[spot]
        gloss, pointed = self.pointing(a, i, self.meanings.of(a, i))
        r = [refer.read(self.meanings.marked(s.text)) for s in w.senses]
        if len(r) == 1 and r[0] and not r[0].targets:                 # ‹see s.v.›, ‹see hw.›: the compound is a headword too
            other = self.meanings.under(a, i, r[0].under) if r[0].under else None
            if not r[0].under or other:
                self.status[spot] = "treated in another article" if other else "joined to the headword"
                if other:
                    self.first[spot] = self.first.get((other[0].page, other[0].entry, other[1]), [])
                return
        if spot in self.entered:                                      # the compound has an article too, which only says ‹see s.v. X›
            self.join(a, i, self.entered[spot])
            return
        printed = phrase.plain(w.printed)
        if not forms or not re.search("[ऀ-ॿ]", forms[0]):
            self.status[spot] = "no Hindi word"
            return
        if is_sentence(printed, forms[0], gloss):
            said = self.spell(a, i, forms[0], self.first[a.page, a.entry, -1])
            self.usage.append((self.first[a.page, a.entry, -1][0].key, f"*{said}* ({forms[0]})" + (f" ‘{gloss}’" if gloss else ""), self.place(a)))
            self.status[spot] = "an example of use"
            return
        labels = Labels(w.labels)
        heads = self.first[a.page, a.entry, -1]
        languages = self.languages(labels, [h.language for h in heads])
        notes = pointed + [x for x in [self.meanings.remark(a, i)] if x] + [f"with {self.lexicon.spell(x.strip())} ({x.strip()})" for x in [", ".join(y for y in re.split(r"\s*\b(?:or|and)\b\s*|\s*[,;./]\s*", ruled) if y)] if x]
        if labels.urdu:
            notes.append("Urdu rather than Hindi")
        if labels.cited:
            notes.append(f"Cited from {' and '.join(dict.fromkeys(labels.cited))}")
        notes += [self.meanings.english(a, refer.marks(x)) for x in dict.fromkeys(labels.words)]
        made = []
        owner = self.owner[spot][0]
        for n, language in enumerate(languages):
            base = next((h for h in self.first.get((a.page, a.entry, owner), heads) or heads if h.language == language), (self.first.get((a.page, a.entry, owner)) or heads)[0])
            main = None
            for k, form in enumerate(forms):
                key = self.key(a, i) + (f":{language.casefold()}" if n else "") + (f"+{k}" if k else "")
                tran = self.spell(a, i, form, heads)
                tags = self.tags(w, labels, language)
                twin = self.twin(a, printed if not k else "", form, language, gloss)
                if twin:
                    if main is None:
                        main = twin
                        self.unite(twin, gloss, notes, tags, self.bracket_text(w, self.lexicon), base, self.place(a))
                        self.status[spot] = "one row with its own article" if ":s" not in twin.key else "one row with the same phrase under its other word"
                    made.append(twin)
                    continue
                if " " in form:
                    tags.append("multiword-expression")
                if (" " in form or "-" in form and gloss.startswith("to ")) and VERB.search(form) and not set(tags) & {"noun", "adj", "adv", "verb", "m", "f"}:          # ‹देखना-सुनना›
                    tags.append("verb")
                row = Row(key, language, tran, gloss, form, w.said, list(notes), self.place(a), self.bracket_text(w, self.lexicon), tags=tags)
                if main is None:
                    row.parents, main = (base.key,), row
                else:
                    row.variant_of = main.key
                    row.tags.append("alternate")
                made.append(self.add(row))
                self.by_form[bare(form)].append(row)
        self.first[spot] = made

    def twin(self, a, printed: str, form: str, language: str, gloss: str) -> Row | None:
        """The row of the same word in another article, if there is one with the same meaning."""
        here, named = self.key(a), self.named.get((f"{int(a.page)}:{a.entry}", printed))
        if named:
            return next(r for r in self.by_form[bare(form)] if r.key == f"{PREFIX}:p{named.replace(':', ':e')}")
        found = [r for r in self.by_form[bare(form)] if r.language == language and not r.variant_of and r.key.split(":s")[0] != here]
        return next((r for r in found if twins.alike(r.gloss, gloss)), None) or (found[0] if len(found) == 1 and not (found[0].gloss and gloss) else None)

    def unite(self, row: Row, gloss: str, notes: list[str], tags: list[str], etymology: str, base: Row, place: str) -> None:
        """One row for both places."""
        row.gloss = twins.more(row.gloss, gloss)
        row.notes += [x for x in notes if x not in row.notes]
        row.tags += [t for t in tags if t not in row.tags]
        row.etymology = row.etymology or etymology
        if ":s" in row.key:
            row.place = f"{row.place}; {place}"
            row.parents = tuple(dict.fromkeys((*row.parents, base.key)))[:2]
        elif not row.etymology and base is not row:
            row.parents = (base.key,)

    def join(self, a, i: int, own) -> None:
        """A compound that has an article of its own, with nothing in it but ‹see s.v.›: one row for both."""
        w, labels = a.subs[i], Labels(a.subs[i].labels)
        heads = self.first[a.page, a.entry, -1]
        rows = self.first[own.page, own.entry, -1]
        for row in rows:
            row.tags += [t for t in self.tags(w, labels, row.language) if t not in row.tags]
            row.etymology = row.etymology or self.bracket_text(w, self.lexicon)
            if not own.head.origin:
                row.parents = (next((h.key for h in heads if h.language == row.language), heads[0].key),)
        self.first[a.page, a.entry, i] = rows
        self.status[a.page, a.entry, i] = "one row with its own article"

    # ----------------------------------------------------------------------- relations of headwords
    def relate(self) -> None:
        leading = {rows[0].key: rows for rows in self.first.values() if rows}

        def named(key: str) -> list[Row]:             # the rows of a word that bases.csv names
            return leading.get(f"{PREFIX}:{key}") or [self.by_key[f"{PREFIX}:{key}"]]

        chosen = self.chosen
        for a in self.articles:
            rows = self.first[a.page, a.entry, -1]
            told = a.head.origin or next((x.origin for x in a.head.senses[:1]), "")          # the origin of the first meaning, if only single meanings have one
            b = judge(told) if told else Bracket()
            if not a.head.origin and len(a.head.senses) > 1:
                b.donors = []
            spot = (int(a.page), a.entry)
            same = named(chosen.variants[spot]) if spot in chosen.variants else self.same_as(a) if not a.head.origin and spot not in chosen.bases else None
            for row in rows:
                if b.imitative:
                    row.tags.append("onomatopoeia")
                if b.donors:
                    row.tags += ["loanword", *(f"loan:{DONOR.get(d, d)}" for d in b.donors if DONOR.get(d, d))]
                if same:
                    row.parents = ()
                    row.variant_of = next((r.key for r in same if r.language == row.language), same[0].key)
                    row.tags.append("alternate")
                elif b.bases or spot in chosen.bases:
                    self.derive(a, row, b.bases, [named(key) for key in chosen.bases[spot]] if spot in chosen.bases else None)
                elif spot in chosen.etyma or b.inherited or b.near or b.adapted or b.donors == ["Sanskrit"]:
                    self.descend(a, row, b)
        self.untangle()

    def derive(self, a, row: Row, bases: list[origins.Etymon], chosen: list[list[Row]] | None) -> None:
        """A word that is formed from other Hindi words."""
        doubted = any(e.doubt > 1 for e in bases)
        found = chosen if chosen is not None else [] if doubted else [self.base(a, e) for e in bases]
        if found and all(found):
            row.parents = tuple(dict.fromkeys(next((r.key for r in rs if r.language == row.language), rs[0].key) for rs in found))
        self.links.append((row.key, "derived", "+".join(e.form for e in bases), "|".join(row.parents), "" if row.parents else DOUBTED if doubted else "no single headword"))

    def descend(self, a, row: Row, b: Bracket) -> None:
        """A word that has an Old Indo-Aryan word behind it, inherited or borrowed: the entry of Turner's for that word."""
        e = b.inherited or b.near or b.adapted
        kind = "reflex" if b.inherited else "adapted" if b.adapted else "compared" if b.near else "Sanskrit"
        named = ("*" if e.star else "") + e.form + e.hom if e else a.deva
        number, reason = self.chosen.etyma.get((int(a.page), a.entry)), ""
        if number is not None:
            reason = "" if number else "the headword only sounds alike"
        else:
            hits = self.turner.find(e.form, e.star, e.hom) if e else self.sanskrit(a)
            listed = [h for h in hits if self.turner.lists(h.number, re.sub("[-·]", "", a.tran))]
            left = hits if len(hits) == 1 else listed if len(listed) == 1 and e else []
            if e and e.doubt > 1:
                left, reason = [], DOUBTED
            elif not hits:
                reason = "no such headword"
            elif not left:
                reason = f"several: {' '.join(h.number for h in hits[:6])}" if listed or not b.near else "Turner lacks the Hindi word there"
            elif e and not listed and (b.near or e.hom and e.hom != left[0].hom):
                left, reason = [], "Turner lacks the Hindi word there"
            number = left[0].number if left else ""
        if number and kind in ("adapted", "Sanskrit"):
            row.borrowed_from = f"id:{number}"
        elif number:
            row.parameter = number
        self.links.append((row.key, kind, named, number, reason))

    def same_as(self, a) -> list[Row] | None:
        """The rows of the word that an entry ‹= X› is another spelling of."""
        if len(a.head.senses) != 1:
            return None
        r = refer.read(self.meanings.marked(a.head.senses[0].text))
        if not r or r.sign == "cf." or r.doubt or a.head.senses[0].doubt or not (r.targets and r.targets[0].kind == "word" or r.under):
            return None
        spot = self.meanings.place(a, -1, r.targets[0], r.under) if r.targets else self.meanings.under(a, -1, r.under)
        if not spot or spot[0] is a:
            return None
        rows = self.first.get((spot[0].page, spot[0].entry, spot[1]))
        if not rows or rows is self.first[a.page, a.entry, -1]:
            return None
        one, two = (re.sub("[^a-z]", "", re.sub("[aeiouymn]", "", U.normalize("NFD", x.casefold()))) for x in (a.tran, rows[0].form))
        if one and two and (one == two or difflib.SequenceMatcher(None, one, two).ratio() >= .6):
            return rows
        return None

    def base(self, a, e: origins.Etymon) -> list[Row] | None:
        if re.search("[ऀ-ॿ]", e.form):
            found = self.lexicon.find(e.form, e.hom)
        else:
            found = self.lexicon.by_roman(e.form, e.hom)
        found = [b for b in found if b is not a]
        return self.first[found[0].page, found[0].entry, -1] if len(found) == 1 else None

    def sanskrit(self, a) -> list:
        """The headwords of Turner's that a Sanskrit loan has as its source; a suffix has none there."""
        if a.tran.startswith("-"):
            return []
        stem = full(a.deva)
        for ending in stems(stem):
            hits = [h for h in self.turner.find(ending, ends=("",)) if not h.star]
            if hits:
                return hits
        return []

    def untangle(self) -> None:
        """No row may be its own ancestor: of two words that name each other, the one with an etymology keeps its link."""
        for row in self.rows:
            path, at = [row], row
            while at.variant_of or at.parents:
                at = self.by_key[at.variant_of or at.parents[0]]
                if at not in path:
                    path.append(at)
                    continue
                ring = path[path.index(at):]
                loser = next((r for r in ring if r.variant_of), ring[0])
                self.links.append((loser.key, "loop", "", loser.variant_of or loser.parents[0], "the two entries name each other"))
                loser.variant_of, loser.parents = "", ()
                loser.tags = [t for t in loser.tags if t != "alternate"]
                break


# abbreviations at the end of a remark, where McGregor's full stop is gone already
SAID = [(re.compile(p), r) for p, r in ((r"\binv$", "invariable"), (r"\borthographic var$", "an orthographic variant"), (r"^var\. ", "variant "), (r"^in the N\., f$", "feminine in the north"),
                                        (r"\bwith neg$", "with a negative"), (r"\bsg\.(?= )", "singular"), (r"^2nd person 3rd person", "second or third person"), (r"\bf\., from", "feminine, from"),
                                        (r"(?<=[^\W\d_]), m\.?(?= or |$)", " (masculine)"), (r"(?<=[^\W\d_]), f\.?(?=, or |$)", " (feminine)"), (r", m\. often", " (masculine) often"))]


def said(remark: str) -> str:
    for pattern, word in SAID:
        remark = pattern.sub(word, remark)
    return remark


def bare(deva: str) -> str:
    return re.sub(r"[\s\-]", "", nfc(deva))


def full(deva: str) -> str:
    """The Devanagari of a Sanskrit word in transliteration, every a written."""
    return U.normalize("NFC", "".join({"ं": "ṃ", "ँ": "ṃ"}.get(x[0], x[0]) for x in roman.letters(nfc(deva).replace("-", "")) if x[1] != "X"))


def stems(word: str) -> list[str]:
    """The Sanskrit stems that can stand behind a Hindi nominative: ‹yogī› from yogin-, ‹ātmā› from ātman-, ‹pitā› from pitr̥-."""
    out = [word]
    if word.endswith("ī"):
        out += [word[:-1] + "in"]
    if word.endswith("ā"):
        out += [word[:-1] + "an", word[:-1] + "r̥"]
    if word.endswith("a"):
        out += [word[:-1], word + "n", word[:-1] + "as"]
    return out
