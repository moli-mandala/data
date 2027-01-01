"""Decide where a word belongs: its place in CDIAL, the word it was borrowed from, the words it is formed from.

1. CDIAL prints this Assamese word with this meaning, or a spelling of it that sounds the same (কাজী, kāzi): its placing is
   taken over. The word is a loan if either book says
   so: when the bracket names a modern Indo-Aryan language, or when Turner's text does (``cdial-loans.csv``; the tables
   that Jambu compiles from CDIAL lose his arrows). When the bracket names Ahom, Persian or Tamil, Turner's placing stays
   and a note gives the dictionary's.
2. The bracket names a Sanskrit word that is a CDIAL headword. The word continues it when its consonants show the
   changes of the spoken language (সং. হস্ত > হাত), and is a loan when it keeps them (সং. বিশ্ৰুত, বিশ্ৰুত).
   ``[সং.]`` without a word says that the headword itself is Sanskrit.
3. The bracket names another modern language: a loan, linked to that language's word if CDIAL prints it.
4. The bracket names other Assamese words: it hangs on their articles.

``editorial.csv`` overrides the link where reading the two books side by side showed that the rules go wrong. Its value
"same 4022" says that the word is the one that CDIAL prints in entry 4022, although the meanings are worded apart.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import origin
from match import Cdial, Match, sanskrit, shares, spelling

DONORS = {"Hindi": "H", "Bengali": "B", "Nepali": "N", "Gujarati": "G", "Marathi": "M", "Oriya": "Or", "Punjabi": "P", "Dogri": "dog"}
OLDER = ("Sanskrit", "Vedic", "Prakrit", "Pali", "Apabhramsa")
OWN = ("Assamese", "Old Assamese", "")


@dataclass
class Link:
    parent: str = ""                                     # a CDIAL entry, or the ID of the lender's word in Jambu
    kind: str = ""                                       # reflex or borrowed
    others: list[tuple[str, str]] = field(default_factory=list)
    formed: list[str] = field(default_factory=list)      # Assamese words named in the bracket
    tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rule: str = ""
    by: str = ""                                         # CDIAL, or "" for this dictionary
    rejected: list[str] = field(default_factory=list)
    doubt: str = ""                                      # the CDIAL headword, when its meaning is another

    @property
    def sidecar(self) -> bool:
        """Whether the forms table cannot express the link: a lender's word, or more than one entry."""
        return bool(self.parent) and (self.parent.startswith("f_") or bool(self.others))


def skeleton(form: str) -> str:
    """The consonants of a word, the letters that Assamese does not tell apart written alike."""
    form = sanskrit(form)
    for a, b in (("ṣ", "s"), ("ś", "s"), ("ch", "s"), ("c", "s"), ("ṇ", "n"), ("ñ", "n"), ("ṅ", "n"), ("ṃ", "n"), ("ḥ", ""), ("v", "b"),
                 ("jh", "j"), ("y", "j"), ("ḍh", "ḍ"), ("ḍ", "D"), ("ṭh", "ṭ")):
        form = form.replace(a, b)
    return re.sub("[aāiīuūeoṛṝḷ\u0303]", "", form)


def sound(form: str) -> str:
    """A spelling without the differences that Assamese does not pronounce and the two books settle apart: i and ī, u and ū,
    r and ṛh, a vowel with or without the nasal; and with Jambu's s, z and x for the c, j and ś that Turner writes now and then."""
    text = unicodedata.normalize("NFD", spelling(form))
    text = re.sub("(?<=[iu])\u0304|\u0303|(?<=r)(?:\u0323)?[hʰ]|(?<=r)\u0323", "", text)
    text = re.sub("cʰ?|sʰ", "s", re.sub("[jz]ʰ?", "z", re.sub("s[\u0301\u0323]", "x", text)))
    return unicodedata.normalize("NFC", text)


V = "aāiīuūeoṛ"
SPOKEN = re.compile(f"[{V}](?:kh|gh|th|dh|ph|bh|[ṭḍ]h|[kgcjtdpbyvṭḍ])(?=[{V}])|"                    # a stop between vowels
                    f"[^{V}ḥṃñṅṇnmh][^{V}hḥ]|[nmṇ][nmyvrl]|h[nmylvr]")                            # or a group of consonants
once = lambda text: re.sub(r"(.)\1+", r"\1", text)


def learned(own: str, older: str, verb: bool = False) -> str:
    """How ``own`` stands to the Sanskrit ``older``: "kept", "changed", or "open" when nothing could have changed.

    হস্ত > হাত has lost its s, বিশ্ৰুত has kept every consonant, and নীল could not show either.
    """
    own, older = own.replace("ṛh", "ḍh").replace("ṛ", "ḍ").replace("ẏ", "y"), sanskrit(older)
    if verb:                                             # cited in the 3rd person: চলতি
        older = re.sub(f"(?<=[^{V}])(?:ati|ate|ayati|ayate)$", "", older)
    plain = sanskrit(own)
    readings = {older, re.sub(f"([^{V}])y", r"\1", older), re.sub("[nstdj]$", "", older)}       # অন্য > অইন, আত্মন্ > আত্মা
    if once(skeleton(plain)) not in {once(skeleton(r)) for r in readings}:
        return "changed"
    double = re.search(f"([kgcjṭḍtdpb])\\1h?(?=[{V}])", older)
    if double and not re.search(r"([kgcjṭḍtdpb])\1h?", plain):              # কজ্জল > কাজল
        return "changed"
    return "kept" if SPOKEN.search(older) else "open"


ROOT_ENDS = ("ati", "yati", "ayati", "ate", "yate", "āti", "ti", "oti")
GUNA = {"i": "e", "ī": "e", "u": "o", "ū": "o", "ṛ": "ar", "a": "ā"}


def presents(root: str) -> list[str]:
    """The 3rd person forms under which CDIAL may file a Sanskrit root: car → carati, kṛ → karoti …"""
    root = sanskrit(root)
    stems = {root}
    vowel = re.search(f"[{V}](?=[^{V}]*$)", root)
    if vowel:
        strong = GUNA.get(vowel.group(0), vowel.group(0))
        if vowel.end() == len(root):
            strong = {"e": "ay", "o": "av"}.get(strong, strong)
        stems.add(root[: vowel.start()] + strong + root[vowel.end():])
    return [stem + end for stem in sorted(stems) for end in ROOT_ENDS]


class Linker:
    def __init__(self, cdial: Cdial, sanskrit_words: origin.Sanskrit, convert, donors, loans: list[dict[str, str]]):
        """``convert`` and ``donors`` turn the transliteration of Assamese and of a lender's word into Jambu's spelling."""
        self.cdial, self.sanskrit, self.convert, self.donors = cdial, sanskrit_words, convert, donors
        self.loans = {(row["entry"], spelling(row["word"])): row for row in loans}
        self.places = {word.ident: word.parent for words in cdial.words.values() for word in words}
        self.lent = defaultdict(list)                    # (language, CDIAL entry) → its words
        self.speech = {}                                 # word → language
        self.alike = defaultdict(list)                   # an Assamese word by its sound
        for (language, _), words in cdial.words.items():
            for word in words:
                if language == cdial.language:           # his ɔ is the a of ক, or the o of ক'লা
                    for reading in {sound(word.form.replace("ɔ", vowel)) for vowel in "ao"}:
                        self.alike[reading].append(word)
                self.speech[word.ident] = next((name for name, code in DONORS.items() if code == language), "")
                self.lent[language, self.root(self.entry(word.parent))].append(word)

    def entry(self, ident: str) -> str:
        """The CDIAL entry of a parent: itself, or for a lender's word the entry under which that stands."""
        seen = set()
        while ident.startswith("f_") and ident not in seen:
            seen.add(ident)
            ident = self.places.get(ident, "")
        return ident

    @staticmethod
    def root(ident: str) -> str:
        return ident.split("-")[0]

    # ------------------------------------------------------------------ CDIAL's own Assamese words

    def spellings(self, form: str, tags: list[str]) -> list[str]:
        """How CDIAL may print the word: verbs in -iba (কৰ্ kar → kariba), the rest as they are."""
        form = self.convert(form)
        classes = [tag for tag in tags if tag in ("verb", "noun", "adj", "adv", "pron", "indecl")]
        if "verb" not in classes:
            return [form]
        stem = re.sub("a$", "", form)
        verbs = [stem + "oiba", stem + "aiba", stem + "iba", form + "ba", stem + "āba"] if form.endswith("a") else [stem + "iba", stem + "ba"]
        return verbs if set(classes) == {"verb"} else [*verbs, form] if classes[0] == "verb" else [form, *verbs]

    def same_word(self, forms: list[str], tags: list[str], meaning: str, named: str) -> tuple[Match, str]:
        """CDIAL's placing of the word, and the spelling under which CDIAL has it."""
        first = None
        options = [(form, spelled) for form in forms for spelled in self.spellings(form, tags)]
        for form, spelled in options:
            match = self.cdial.same_word(spelled, meaning, named)
            if match.parent:
                if form != forms[0]:
                    match.rule += f", as {form}"
                return match, spelled
            first = first or (match if match.rule else None)
        for _, spelled in options:
            words = [w for w in self.alike.get(sound(spelled), []) if w.gloss and shares(meaning, w.gloss)]
            parents = {(w.parent, w.kind) for w in words}
            if len(parents) > 1:
                parents = {(p, k) for p, k in parents if self.root(p) == self.root(named)} or parents
            if len(parents) == 1:
                parent, kind = next(iter(parents))
                word = next(w for w in words if w.parent == parent)
                return Match(parent, kind, f"same word and meaning in CDIAL, spelled {word.form}"), word.form
        return first or Match(), ""

    def printed(self, entries: list[str], forms: list[str], tags: list[str]) -> tuple[Match, str]:
        """The word that CDIAL prints in the first of ``entries``, which editorial.csv says is this one."""
        wanted = {sound(spelled) for form in forms for spelled in self.spellings(form, tags)}
        found = []
        for entry in entries:
            words = [w for words in self.alike.values() for w in words if entry in (w.parent, self.root(self.entry(w.parent)))]
            words.sort(key=lambda w: max(SequenceMatcher(None, sound(w.form), form).ratio() for form in wanted), reverse=True)
            found.append((words[0].parent, words[0].kind, words[0].form) if words else (entry, "reflex", ""))
        if not found[0][2]:
            raise ValueError(f"editorial.csv: CDIAL prints no Assamese word in {entries[0]}")
        parent, kind, form = found[0]
        return Match(parent, kind, "same word in CDIAL, decided by hand", [], [(p, k) for p, k, _ in found[1:]]), form

    # ------------------------------------------------------------------ the Sanskrit word named

    def etymon(self, words: list[str], verb: bool, meaning: str) -> Match:
        forms = []
        for word in words:
            root = word.startswith("√")
            for reading in dict.fromkeys([self.sanskrit.best(word), *self.sanskrit.readings(word)]):
                forms.append((reading.replace(" ", ""), root))              # বন্য আদ্ৰক is not the entry of its first word
        best = Match()
        for reading, root in forms:
            options = [presents(reading), [reading]] if verb or root else [[reading]]
            for option in options:
                match = self.cdial.etymon(option, meaning)
                short = len(sanskrit(reading)) < 3       # √দা fits dan as well as da: the headword's own meaning decides
                fits = shares(meaning, self.cdial.head[match.parent].gloss) if match.parent and short else (
                    match.parent and (not (verb or root) or self.cdial.supports(match.parent, meaning)))
                if fits:
                    return match
                if match.parent:                         # found, but another word
                    match = Match(rule=match.rule, rejected=[self.show(match.parent), *match.rejected])
                best = best if best.rejected else match
        return best

    def show(self, ident: str) -> str:
        head = self.cdial.head.get(ident)
        return f"{ident} {head.form} '{head.gloss}'" if head else ident

    # ------------------------------------------------------------------

    def link(self, forms: list[str], native: str, tags: list[str], meaning: str, brackets: list[str], decided: str = "") -> Link:
        """``forms`` are the headword and its other spellings in transliteration, ``native`` the headword as printed.

        ``decided`` is the decision in editorial.csv: "none", "loan", "own" (formed in Assamese), "same 4022", "reflex 2403" or
        "borrowed 4271".
        """
        link, verb = Link(), "verb" in tags
        text = next((b for b in brackets if not origin.prose(b)), "")
        claims = [] if origin.IMITATIVE.search(text) else [claim for claim in origin.read(text) if claim.sign != "~"]
        if origin.IMITATIVE.search(text):
            link.tags.append("onomatopoeia")
        if origin.ECHO.search(text):
            link.tags.append("echo")
        first = claims[0] if claims else None
        compound = any(claim.sign == "+" for claim in claims)
        older = next((c for c in claims if c.language in ("Sanskrit", "Vedic")), None)
        foreign = first if first and first.language not in (*OLDER, *OWN, "local") else None
        named, how = Match(), ""
        if older and not compound and not self.part_only(older, forms[0]):
            named = self.etymon(older.words or [native], verb, meaning)
            how = learned(forms[0], self.sanskrit.best(older.words[0]), verb) if older.words else "same"
            if how == "open" and self.sanskrit.letters(older.words[0]) == self.sanskrit.letters(native) and not verb:
                how = "same"
        elif older and compound:                         # the parts in a row: মিত্ৰ + অক্ষৰ is মিত্ৰাক্ষৰ, but কাক + ৰূপ is কাউৰ
            parts = [self.sanskrit.best(c.words[0]) for c in claims if c.words and c.sign in ("", "+")]
            how = learned(forms[0], "".join(parts), verb) if all(c.language in ("Sanskrit", "") for c in claims) else ""
        elif older:
            how = "part"
        if decided.startswith("same "):
            same, spelled = self.printed(decided.split()[1:], forms, tags)
            decided = ""
        else:
            same, spelled = self.same_word(forms, tags, meaning, named.parent)
        if same.parent:
            link.parent, link.kind, link.rule, link.rejected, link.others = same.parent, same.kind, same.rule, same.rejected, same.others
            link.by = "CDIAL"
            self.loan(link, spelled, foreign, native)
        elif foreign:
            donor = self.donor(foreign, native, meaning)
            link.parent, link.kind, link.rule, link.rejected = donor.parent, "borrowed", donor.rule, donor.rejected
        elif older and not compound and how != "part":
            link.kind = "borrowed" if how in ("same", "kept") else "reflex"
            link.parent, link.rule, link.rejected = named.parent, f"{named.rule}; {how}", named.rejected
            if named.parent and not self.cdial.supports(named.parent, meaning):
                link.doubt = self.show(named.parent)
        elif how == "part":
            link.rule = "the bracket explains only a part of the word"
        else:
            link.rule, link.rejected = same.rule, same.rejected
        self.decide(link, decided)
        self.label(link, claims, foreign, older, compound, how)
        if not link.parent and first and first.language in OWN:
            link.formed = [word for c in claims if c.language in OWN and c.sign in ("", "+") for word in c.words[:1]]
        return link

    def part_only(self, claim: origin.Claim, form: str) -> bool:
        """Whether a headword of two parts (অজা-ভজা) is given with the origin of one of them."""
        if not re.search("[- ]", form.strip("- ")) or not claim.words or re.search("[- ]", claim.words[0].strip("- ")):
            return False
        return len(skeleton(self.sanskrit.best(claim.words[0]))) < 0.75 * len(skeleton(form))

    def loan(self, link: Link, spelled: str, foreign: origin.Claim | None, native: str) -> None:
        """CDIAL's word is a loan after all: this dictionary says so, or Turner in his text."""
        entry = self.root(self.entry(link.parent))
        turner = self.loans.get((entry, spelling(spelled)))
        if link.kind == "reflex" and foreign and foreign.language not in DONORS:           # ককা, Ahom or a word of the family
            word = f" <i>{origin.modern(foreign.words[0])}</i>" if foreign.words else ""
            link.notes.append(f"the dictionary derives the word from {foreign.language}{word}")
            foreign = None
        if link.kind == "reflex" and (foreign or turner and turner["kind"] == "borrowed"):
            language = foreign.language if foreign else turner["lender"]
            word = foreign.words[0].split(" ")[0] if foreign and foreign.words else native if foreign else ""
            lender = self.lender(language, entry, word or turner and turner["lender_word"] or native, latin=not foreign)
            link.kind, link.parent, link.others = "borrowed", lender or link.parent, []
            link.rule += f"; a loan from {language} according to {'this dictionary' if foreign else 'the text of CDIAL'}"
            link.by = "" if foreign else "CDIAL"
            if foreign:
                link.notes.append(f"CDIAL {entry} lists it as inherited")
            else:
                link.tags += ["loanword", f"loan:{language}"] if language != "Indo-Aryan" else ["loanword"]
        if turner and turner["note"]:
            link.notes.append(turner["note"])

    def lender(self, language: str, entry: str, word: str, latin: bool) -> str:
        """The lender's word under the same CDIAL entry: the one spelled like the word named, or the only one close to it."""
        words = self.lent.get((DONORS.get(language, ""), entry), [])
        want = spelling(self.donors(word if latin and not re.search("[\u0980-\u09ff]", word) else origin.modern(word)))
        exact = {w.ident for w in words if spelling(w.form) == want}
        close = {w.ident for w in words if SequenceMatcher(None, spelling(w.form), want).ratio() >= 0.75}
        found = exact if len(exact) == 1 else close
        return next(iter(found)) if len(found) == 1 else ""

    def decide(self, link: Link, decided: str) -> None:
        """Put the decision of editorial.csv in the place of the rules."""
        if not decided:
            return
        kind, _, parent = decided.partition(" ")
        link.doubt, link.others = "", []
        if kind == "none":
            link.rejected = [self.show(link.parent), *link.rejected] if link.parent else link.rejected
            link.parent = link.by = ""
        elif kind == "loan":
            link.kind = "borrowed"
        elif kind == "own":
            link.parent = link.by = link.kind = ""
        elif kind in ("reflex", "borrowed") and (parent in self.cdial.head or parent.startswith("f_")):
            if link.parent and link.parent != parent:
                link.rejected = [self.show(link.parent), *link.rejected]
            link.kind, link.parent, link.by = kind, parent, "Jambu"
        else:
            raise ValueError(f"editorial.csv: {decided}")
        link.rule = "decided by hand"

    def label(self, link: Link, claims: list[origin.Claim], foreign, older, compound: bool, how: str) -> None:
        """The tags of a loan. A word that CDIAL lists as inherited is not called a loan because of a bare ``[সং.]``."""
        if link.kind == "reflex" and link.parent or not link.kind and link.rule == "decided by hand":
            return
        if foreign:
            names = [c.language for c in claims if c.language and (c is foreign or c.sign == "+")]
            link.tags += ["loanword", *(f"loan:{name.replace(' ', '-')}" for name in names if name not in ("foreign", *OWN))]
        elif link.by == "CDIAL" and link.kind == "borrowed":                 # the bracket gives the older origin: [সং. আদৰ্শক]
            language = self.speech.get(link.parent)
            link.tags += ["loanword", *([f"loan:{language}"] if language else [])] if "loanword" not in link.tags else []
        elif older and not link.tags and (how in ("same", "kept") or (how == "open" if compound else link.kind == "borrowed")):
            link.tags += ["loanword", "loan:Sanskrit"]
        elif not claims and link.rule == "decided by hand" and link.kind == "borrowed" and not link.parent.startswith("f_"):
            link.tags += ["loanword", "loan:Sanskrit"]                     # the dictionary gives no origin
        link.tags = list(dict.fromkeys(link.tags))

    def donor(self, claim: origin.Claim, native: str, meaning: str) -> Match:
        code = DONORS.get(claim.language)
        if not code:
            return Match(rule=f"loan from {claim.language}")
        word = claim.words[0].split(" ")[0] if claim.words else native
        return self.cdial.donor(code, self.donors(origin.modern(word)), f"{meaning}; {claim.gloss}")
