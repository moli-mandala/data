"""Read one article of Molesworth's dictionary: headwords, grammar, origin, senses, references.

DSAL's page text marks four things: headwords (``<hw>``), Devanagari (``<d>``), italics (``<i>``) and
Perso-Arabic (``<pa>``).  ``flat`` turns them into «…», _…_ and ‹…›, and everything below works on that one
string.  An article is a *front* (headwords with their grammar, marks and brackets) and a *body* (the senses);
``Article.read`` walks over the front piece by piece and stops at the first thing that is neither.

Molesworth's marks, from the preface to the second edition:

* ``(S)`` "a Sanskrit word, but of well-established use amongst the educated speakers of Marathi"; bare ``S`` a word that
  "is still Sanskrit, and is used in Marathi only by the learned". Both only declare where the word comes from;
* ``C`` Konkan, ``R`` Rajapur and south of it, ``W`` the Wari district, ``N. D.`` North Desh, ``P`` provincial. They name
  the region where a word is most at home. ``S C`` is the southern Konkan, not Sanskrit;
* after a word in Perso-Arabic script ``P`` is Persian, ``A`` Arabic, ``T`` Turkish and ``H`` Hindustani. ``H`` may
  mean no more than that the word is current in both languages.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# ------------------------------------------------------------------------------------------------ text


TYPING = [(re.compile(slip), better) for slip, better in (          # slips that DSAL's typists made here and there
    ("(?<=[a-z])\u04d4|\u04d5", "æ"), ("\u04d4", "Æ"),              # the Cyrillic letters
    ("[\x80-\x9f]", ""),
    (r"_v([ci])_", r"_v \1_"),
    (r"(?<=\S) (?=[,;:](?: |$))", ""),                              # "Dilatory : also"
    (r"(?<=[a-z])([,;:])(?=[a-z])", r"\1 "),
)]


def flat(markup: str) -> str:
    """The article as one string: «Devanagari», _italics_, ‹Perso-Arabic›."""
    text = re.sub(r"</span>\s*$", "", markup)
    for tag, opening, closing in (("d", "«", "»"), ("i", "_", "_"), ("pa", "‹", "›")):
        text = re.sub(rf"\s*<{tag}>\s*</{tag}>", "", text)
        text = re.sub(rf"<{tag}>(\s*)(.*?)(\s*)</{tag}>", rf"\1{opening}\2{closing}\3", text, flags=re.S)
    text = re.sub(r"<small>(.*?)</small>", lambda m: m.group(1).lower(), text, flags=re.S)
    text = re.sub(r"<br\s*/?>|&nbsp;", " ", text).replace("<?>", "\ufffd")
    text = re.sub(r"</?(?:span|at|table|tr|td|th|tbody|d|i|pa)[^>]*>", " ", text)
    text = re.sub(r"_([a-z][a-z .&]*?) (\([^_()]*\)\.?)_", r"_\1_ \2", text.replace("&amp;", "&"))
    text = re.sub(r"_([mfnac]|ad|v [ic]) ([A-Z][a-z]+)_", r"_\1_ \2", text)          # "_m Poon_ tree"
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
    for slip, better in TYPING:
        text = slip.sub(better, text)
    return text


def plain(text: str) -> str:
    """``flat`` text without its brackets for scripts and italics."""
    return re.sub(r"\s+", " ", re.sub(r"[«»‹›_]", "", text)).strip()


def bracket(text: str, start: int) -> int:
    """The position after the parenthesis that closes the one at ``start``; 0 when it is never closed."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return 0


# --------------------------------------------------------------------------------------------- grammar

GRAMMAR = {
    "m": "noun m", "f": "noun f", "n": "noun n", "c": "noun mf", "s": "noun", "a": "adj", "adj": "adj", "ad": "adv",
    "adv": "adv", "p": "participle", "v": "verb", "verb": "verb", "ind": "indecl", "prep": "postp", "conj": "conj",
    "interj": "interj", "int": "interj", "pron": "pron", "pl": "pl", "sing": "sg", "masc": "m", "fem": "f",
    "neut": "n", "neuter": "n", "noun": "noun", "poss": "poss", "inter": "interr", "impers": "verb impersonal",
    "imp": "verb impersonal", "pr": "pres", "dim": "diminutive", "decl": "", "unc": "", "loc": "", "case": "", "of": "",
}
VERBS = {"i": "verb intr", "c": "verb tr", "t": "verb tr"}


def grammar(label: str) -> list[str] | None:
    """The tags of a printed label (``v i`` → verb, intr), or None when it is not a grammar label."""
    words = re.findall(r"[A-Za-z]+", label)
    if not words or re.search(r"[^A-Za-z&.,\s]", label):
        return None
    if label.strip() in ("a d", "pron demon"):
        return ["adv"] if label.strip() == "a d" else ["pron"]
    if words == ["vi"] or words == ["vc"]:
        words = ["v", words[0][1]]
    if words == ["nm"]:
        words = ["n", "m"]
    tags: list[str] = []
    for i, word in enumerate(words):
        if word in ("Sing", "Neuter"):
            word = word.lower()
        if words[0] in ("v", "vi") and i and word in VERBS:
            new = VERBS[word]
        elif words[0] == "pron" and word == "int":
            new = "interr"
        elif words == ["i"]:
            new = "interj"
        elif word in GRAMMAR:
            new = GRAMMAR[word]
        else:
            return None
        tags += new.split()
    if "unc" in words:
        tags.append("rare")
    if {"m", "f"} <= set(tags) and "n" not in tags:
        tags = [t for t in tags if t not in ("m", "f")] + ["mf"]
    elif {"m", "n"} <= set(tags) and "f" not in tags:
        tags = [t for t in tags if t not in ("m", "n")] + ["mn"]
    elif {"f", "n"} <= set(tags) and "m" not in tags:
        tags = [t for t in tags if t not in ("f", "n")] + ["fn"]
    return list(dict.fromkeys(tags))


# ------------------------------------------------------------------------------------------- headwords

SIGNS = "ािीुूृॄॢेैोौॅॉंःँ़"
CONSONANT = r"[\u0915-\u0939\u0958-\u095f]\u093c?"
AKSHARA = re.compile(
    rf"(?:{CONSONANT}(?:\u094d\u200c?{CONSONANT})*\u094d?|[\u0904-\u0914\u0960\u0961\u0972\u093d])"
    r"[\u093e-\u094c\u0962\u0963]?[\u0900-\u0903]*"
)


def aksharas(word: str) -> list[str]:
    return AKSHARA.findall(word)


def native(word: str) -> str:
    """A headword as printed: a colon typed for the visarga, stray marks at the ends and joiners removed."""
    word = unicodedata.normalize("NFC", word).replace("\u200c", "").replace("\u200d", "")
    word = re.sub(r"(?<=[\u0900-\u097f]):", "ः", word)
    return re.sub(r"\s+", " ", word).strip(" .,;'—–()[]")


def _onset(word: str) -> str:
    """The first consonant without its aspiration, or the first vowel without its length."""
    pairs = str.maketrans("खघछझठढथधफभआईऊऐऔशषणळ", "कगचजटडतदपबअइउएओससनल")
    return word[:1].translate(pairs)


def alike(one: str, other: str) -> bool:
    """Whether two words can be spellings of one word, or members of one family (हमाल, हमाली)."""
    if not one or not other:
        return False
    if one[0] in "अआइईउऊऋएऐओऔ" and other[0] in "अआइईउऊऋएऐओऔ":
        start = True
    else:
        start = _onset(one) == _onset(other)
    if not start:
        return False
    a, b = re.sub(rf"[{SIGNS}्]", "", one), re.sub(rf"[{SIGNS}्]", "", other)
    fold = str.maketrans("खघछझठढथधफभआईऊऐऔशषणळऱ", "कगचजटडतदपबअइउएओससनलर")
    a, b = a.translate(fold), b.translate(fold)
    same = 0
    for x, y in zip(a, b):
        if x != y:
            break
        same += 1
    if same >= 2 or same == min(len(a), len(b)):
        return True
    return _ratio(a, b) >= 0.6


def _ratio(a: str, b: str) -> float:
    from difflib import SequenceMatcher

    return SequenceMatcher(None, a, b, autojunk=False).ratio()


CLOSE = {frozenset(p) for p in ("कग", "चज", "चस", "टड", "तद", "टत", "डद", "डर", "डल", "रल", "लन", "पब", "बम", "पम", "हब", "जद", "अए", "इए", "उओ")}
FOLD = str.maketrans("खघछझठढथधफभशषणळऱवऋआईऊऐऔ", "कगचजटडतदपबससनलरबरअइउएओ")
WEAK = set("हबन")                                          # h, v and the nasal come and go: बाह्मण, बामण


def _bones(word: str) -> str:
    """The consonants of a word without aspiration, sibilant and nasal differences; y and vowels are left out."""
    word = word.replace("\u093c", "").replace("\u0943", "र").translate(FOLD)
    word = re.sub(r"([\u0915-\u0939])\u094d\1", r"\1", word)                      # a doubled consonant counts once
    return re.sub(r"[\u0900-\u0903\u093e-\u094d\s]|(?<=.)[\u0904-\u0914य]", "", word)


def _distance(a: str, b: str) -> float:
    """Edit distance in which consonants of one series, and consonants that come and go, cost little."""
    def swap(x: str, y: str) -> float:
        return 0.0 if x == y else 0.35 if frozenset((x, y)) in CLOSE else 1.0

    def drop(x: str) -> float:
        return 0.45 if x in WEAK else 1.0

    row = [0.0]
    for y in b:
        row.append(row[-1] + drop(y))
    for x in a:
        new = [row[0] + drop(x)]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + drop(x), new[j - 1] + drop(y), row[j - 1] + swap(x, y)))
        row = new
    return row[-1]


def same_shape(one: str, other: str, allowed: float = 0.5) -> bool:
    """Whether two words are spellings of one word: at most one consonant differs, and only slightly."""
    if one.count(" ") != other.count(" "):
        one, other = one.replace(" ", ""), other.replace(" ", "")
    ends = [bool(re.search(r"व[िी]?णें$", w)) for w in (one, other)]
    if ends[0] != ends[1] and one.endswith("णें") and other.endswith("णें"):
        return False                                       # उडणें, उडविणें: a verb and its causative
    if " " in one:
        pairs = list(zip(one.split(" "), other.split(" ")))
        return all(same_shape(x, y, allowed) for x, y in pairs)
    vowel = "अआइईउऊएऐओऔऋ"
    if (one[0] in vowel) != (other[0] in vowel):
        return False
    a, b = _bones(one), _bones(other)
    if a == b:
        return True
    ends = [{w[-1:], w.rstrip("हब")[-1:] or w[-1:]} for w in (a, b)]     # a different last consonant is a different ending
    if not ends[0] & ends[1] and not any(frozenset((x, y)) in CLOSE for x in ends[0] for y in ends[1]):
        return False
    return min(len(a), len(b)) >= 2 and _distance(a, b) <= allowed


def with_ending(word: str, ending: str) -> str:
    """``कसाट or ड`` → ``कसाड``: the word with its end replaced by the printed syllable(s)."""
    ending = ending.lstrip("-")
    tail = aksharas(ending)
    parts = aksharas(word)
    if not tail or not parts:
        return ""
    first = re.sub(rf"[{SIGNS}्]", "", tail[0])[:1]
    for i in range(len(parts) - 1, 0, -1):
        if re.sub(rf"[{SIGNS}्]", "", parts[i])[:1] == first:
            return "".join(parts[:i]) + ending
    cut = max(1, len(parts) - len(tail))
    return "".join(parts[:cut]) + ending


@dataclass
class Head:
    native: str
    label: str = ""                                   # how the source introduces it: "", "or", "popular" …
    tags: list[str] = field(default_factory=list)
    marks: list[str] = field(default_factory=list)    # S, (S), C, R, W, P, N. D.
    printed: str = ""                                 # what is printed when it was completed from an ending


# ------------------------------------------------------------------------------------------- the front

REGION = r"(?:C|R|W|P|N\. ?D\.)"
MARK = re.compile(r"(\(S\)|S|H|C|R|W|P|N\. ?D\.)(?![\w.])")
MORE_REGIONS = re.compile(rf"(?:,|&|and|or|esp\.|\s)+({REGION}|[Ll]ocal\b\.?)(?!\w)")
VOWEL = re.compile(r"(?:(?:or|&|,)\s*)?«[ईइए]ं?(?:[\s,]*[ईइए]ं?)*»")
CONSTRUCTION = re.compile(r"(?:with\s+)?(?:in\. ?con\.|neg\. ?con\.|g\. ?of ?[os]\.)(?:\s*(?:&|and|or)\s*(?:in\. ?con\.|neg\. ?con\.|(?:g\. ?)?of ?[os]\.))*")
SCRIPT = r"(?:-?«[^»]*»)"
JOIN = r"(?:\s*(?:,|or|&|and)\s*)"
ANY = rf"(?:{SCRIPT}|‹[^›]*›)"                             # the Perso-Arabic script too
ENDINGS = re.compile(r"^(S\s+)?(?:-\s?«[^»]*»|«-[^»]*»|«[^»-]*(?:-[^»-]*)+»|(?:«[^»]{1,4}» _[mfn]_ ){2,}«[^»]{1,4}») _[mfn ]+_[\s.,]*")
LINK = re.compile(
    r"(?:(?:&|and|or|also|sometimes|occasionally|rarely|commonly|usually|properly|preferably|better|rather|more|as|"
    r"correctly|simply|written|corruptly|incorrectly|wrongly|vulgarly|vulgar|vulgo|vulg\.|popularly|poetically|"
    r"poetice|at vulgo|singly|intensively|by popular (?:misapprehension|corruption|misapplication)|by vulgar mistake|pop\b\.?|dim\.|esp\.|in poetry|in comp\.|in some places|by redup\.|by abridgment|abridged(?: into)?)"
    r"(?=[\s«,_(\-]|$)[\s,]*)+"
)
LABELS = (                                            # the first pattern that is found decides
    ("reduplicated", r"by redup"), ("diminutive", r"dim\."), ("corrupt", r"corruptly|incorrectly|wrongly|vulg"),
    ("popular", r"pop"), ("poetic", r"poet"), ("preferred", r"properly|preferably|better|correctly"),
    ("regional", r"in some places"), ("contracted", r"abridg"), ("or", r"."),
)
COMPOUNDS = re.compile(
    r"(?:,|&c\.|\s)*(?:&|and)\s+(?:all\s+)?(?:its|their|the|numerous|other|similar|\s)*(?:compounds|derivatives|others|"
    r"formations)\b(?:\s*(?:&|and)\s*(?:compounds|derivatives))?[\s.,]*"
)


def link_label(words: str) -> str:
    return next(label for label, rx in LABELS if re.search(rx, words))


@dataclass
class Article:
    page: int
    number: int
    heads: list[Head]
    brackets: list[str] = field(default_factory=list)
    constructions: list[str] = field(default_factory=list)      # g. of s., in. con.: the case of the person concerned
    body: str = ""
    front: str = ""
    flags: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"p{self.page}:e{self.number}"


LIST = re.compile(                                     # an article that only sends a list of words elsewhere
    r"[\s.,]*(?:&c\.\s*)?(?:_[a-z &]+_\s*)?(?:See (?:also )?under\b|See «[^»]*(?:,|» (?:&|and)|» ?&c)|Better written|More commonly|All\b|(?:For|Under|Of) (?:these|this|words|the)|Correctly and more commonly|(?:Commonly|Preferably|Better|Properly) «[^»]*,|"
    r"See (?:these|all)|These\b|A (?:vitious|common|popular) (?:way|form))"
)
GENITIVE = re.compile(r"(?:्या|[ािीुूे])?ं?(?:चा|ची|चें|चे|च्या)$")


def kin(first: str, word: str) -> bool:
    """Whether a word in a list is another form of the first one: a spelling of it, or the same beginning."""
    if same_shape(first, word):
        return True
    one, two = aksharas(first), aksharas(word)
    if len(one) < 2 or len(two) < 2:
        return False
    if word.startswith(re.sub(rf"[{SIGNS}]+$", "", first)):    # सोय, सोयकर
        return True
    plain_vowels = str.maketrans("ीूईऊऐऔैौ", "िुइउएओेो", "ंँ")
    if one[0].translate(plain_vowels) != two[0].translate(plain_vowels):
        return False
    return _bones(first)[:2] == _bones(word)[:2]


def split_heads(words: list[str], body: str = "") -> list[str]:
    """Join the pieces of a phrase that DSAL separated with commas (``हणमंताचें, शेपूट``), keep real alternates.

    A new alternate starts where a word is another form of the first one; any other word continues the phrase before it.
    """
    pieces = [w for w in map(native, words) if w]
    listed = bool(LIST.match(body))
    if len(pieces) > (2 if listed else 3) and len(set(pieces)) == len(pieces):
        steps = [_order(a) > _order(b) for a, b in zip(pieces, pieces[1:])]
        if sum(steps) <= (1 if listed and len(pieces) > 4 else 0):
            return pieces                                  # an alphabetical list of words, each a headword
    named = re.match(rf"[\s.,]*(?:&c\.\s*)?(?:_[a-z &]+_\s*)?(?:See|Better|Properly|Commonly|Preferably|More commonly)\s+({SCRIPT}(?:{JOIN}{SCRIPT})*)", body)
    if named and " & " in named.group(1) and len(re.findall(r"«|,", named.group(1))) == len(pieces) > 1:
        return pieces                                      # "See «चुई» & «चुइटी»": as many words there as here
    verb = bool(re.match(r"\s*(?:\([^()]*\)\s*)?(?:To\b|_v\b)", body))
    out: list[list[str]] = []
    for word in pieces:
        if not out:
            out.append([word])
            continue
        first, last, pair = out[0][0], out[-1][-1], len(pieces) == 2
        if pair and (word == last or GENITIVE.sub("", last) == word and last != word):
            out[-1].append(word)                           # «अहाय अहाय», «काळाचा काळ»
        elif pair and verb and word.endswith("णें") and not last.endswith("णें"):
            out[-1].append(word)                           # «मुंड मुंडाविणें»
        elif kin(first, word):
            out.append([word])
        elif len(out[-1]) == 1 and len(aksharas(word)) < len(aksharas(first)) and _ending(first, word):
            out.append([_ending(first, word)])             # «खांदकुहा» or «दकुवा»
        else:
            out[-1].append(word)
    return [" ".join(p) for p in out]


def _ending(first: str, piece: str) -> str:
    """The word that a printed ending stands for, when it takes up a consonant of the first word and fits it."""
    start = re.sub(rf"[{SIGNS}्]", "", aksharas(piece)[0])[:1] if aksharas(piece) else ""
    if not start or all(re.sub(rf"[{SIGNS}्]", "", s)[:1] != start for s in aksharas(first)[1:]):
        return ""
    whole = with_ending(first, piece)
    return whole if whole != first and same_shape(first, whole) else ""


def _order(word: str) -> str:
    """Molesworth's alphabetical order, near enough to recognise a list: the anusvara does not count, ळ is the last letter."""
    return re.sub(r"[\u0901\u0902]", "", word).replace("ळ", "\u0939\uffff")


def read(page: int, number: int, words: list[str], text: str) -> Article:
    """``words`` are the headwords as DSAL lists them, ``text`` the rest of the article from ``flat``."""
    art = Article(page, number, [Head(w) for w in split_heads(words, text)])
    i, group = 0, list(art.heads)                      # group: the heads that the next label belongs to
    if text.startswith(":") and art.heads:             # विश्वत: typed as headword + colon
        art.heads[-1].native = native(art.heads[-1].native + ":")
        i = 1
    size = len(text)
    while i < size:
        rest = text[i:]
        m = COMPOUNDS.match(rest)
        if m:
            art.flags.append("and compounds")
            i += m.end()
            continue
        m = re.match(r"[\s,.;]+|&c\.", rest)
        if m:
            i += m.end()
            continue
        m = CONSTRUCTION.match(rest)
        if m:
            art.constructions.append(m.group(0))
            i += m.end()
            continue
        if re.match(r"(?:&|and)\s*(?:\((?!S\))|(?:with )?(?:in\.|g\.|neg\.))", rest):      # "(«लांब») & («नाक») Long-nosed"
            i += re.match(r"&|and", rest).end()
            continue
        m = re.match(r"(?:(?:&|or|and|also|also as)\s+)?(?:s )?_([^_]*)_\.?|a(?= )", rest)
        if m:                                          # grammar, "_a_ & _ad_"
            label = m.group(1) if m.group(1) is not None else "a"
            tags = [] if re.match(r"attrib", label) else grammar(label)
            if tags is None:
                break
            if m.group(1) is None and group[0].tags:
                break
            for head in group:
                head.tags += [t for t in tags if t not in head.tags]
            i += m.end()
            if "participle" in tags or "pl" in tags:
                of = re.match(rf"\s*(?:of|from)(?: the defective verb)?\s*\(?({SCRIPT}(?:{JOIN}{SCRIPT})*(?: S\b)?)\)?,?", text[i:])
                if of:
                    art.brackets.append(f"{'Participle' if 'participle' in tags else 'Plural'} of {of.group(1)}")
                    i += of.end()
            continue
        m = VOWEL.match(rest)
        if m and any(set(h.tags) & {"f", "mf", "fn"} for h in group):
            i += m.end()                               # the vowel before case endings: "_f_ «ई» or «ए»"
            continue
        if re.match(r"S C\b", rest):                   # "«सरवा» _m_ S C": the southern Konkan, no Sanskrit word
            i += 2
            continue
        m = MARK.match(rest)
        if m:
            i += m.end()
            marks = [m.group(1).replace("N.D.", "N. D.")]
            while m.group(1) not in ("S", "(S)", "H"):
                more = MORE_REGIONS.match(text[i:])
                if not more:
                    break
                marks.append(more.group(1).replace("N.D.", "N. D.").strip(".").capitalize())
                i += more.end()
            for head in group:
                head.marks += [x for x in marks if x not in head.marks]
            usage = re.match(r"\s*(?:and|&) (Vulgar|Obscene|esp\. in poetry|at Ratnagiri)\b[.—\s]*", text[i:])
            if usage:                                      # "_m_ P and Vulgar. («उलथणें») An answer"
                art.brackets.append(usage.group(1).capitalize() + ".")
                i += usage.end()
            continue
        m = re.match(rf"((?:By redup\. from|From) {ANY}(?: [SPAHT]\b)?(?: (?:&|through) {ANY}(?: [SPAHT]\b)?)*(?: by redup\.)?)(?: _[a-z ]+_)?"
                     rf"(?: q\. ?v\.)?(?:[.,]?\s*$|[.,]?\s+(?=(?:and|but|esp\.|by|Sig\.) |[A-Z(]|\d))", rest)
        if m:                                          # "_v i_ From «खचणें» and used in all its senses"
            art.brackets.append(m.group(1))
            i += m.end()
            continue
        if rest[0] == "(":
            end = bracket(text, i)
            if not end:                                # "(«बळ» by redup. Willy nilly": close it after the origin
                art.flags.append("bracket never closed")
                m = re.match(r"\((?:\s|«[^»]*»|‹[^›]*›|\(|\)|[SPAHT]\b|through|or|Or|Commonly|Usually|Better|by redup\.|"
                             r"Verbal of|Imit\.,?|from|&|,)*", rest)
                inside = m.group(0).strip("( ").rstrip()
                if re.search(r"[«‹]", inside):
                    art.brackets.append(inside)
                    i += m.end()
                else:
                    i += 1
                break
            inside = text[i + 1:end - 1].strip()
            after = text[end:].lstrip()
            if (re.match(r"(?!(?:fig|lit|gen|esp|also|hence)\b)[a-z]", after) and not LINK.match(after) and not re.search(r"[«‹]", inside)
                    and not re.match(r"S\b", inside)):
                break                                  # "(Proper or fit) to be done" is the definition itself
            inside = ENDINGS.sub(r"\1", inside).strip()       # "(S -«ता-त्री-तृ» _m f n_)": no origin
            if inside == "S":
                for head in group:
                    head.marks += [x for x in ["(S)"] if x not in head.marks]
            elif inside:
                art.brackets.append(inside)
            i = end
            continue
        m = re.match(rf"(for|abridged from|of the sense of|(?:Dim|Intens|Freq|Verbal|Caus|Qualif)\w*\.?(?: noun| form)? of|(?:Corr|Contr|Abr)\w*\.? (?:from|of))"
                     rf"\s+\(?({SCRIPT}(?:{JOIN}{SCRIPT})*(?: S\b)?)\)?[.,;]?(?=\s*(?:[(]|[A-Z]))(?!\s*See\b)", rest)
        if m:                                          # "_f_ Dim. of («माच») A little frame"
            art.brackets.append(("For" if m.group(1) in ("for", "of the sense of") else m.group(1).capitalize()) + " " + m.group(2))
            i += m.end()
            continue
        m = re.match(r"([^()]{1,70}?)\s*\)\s*(?=[A-Z(]|$)", rest)
        if m and re.search(r"[«‹]", m.group(1)):       # "_f_ «ढुसणें») A poke": the bracket was not opened
            art.brackets.append(m.group(1))
            art.flags.append("bracket never opened")
            i += m.end()
            continue
        if rest[0] == ")":
            i += 1
            continue
        m = LINK.match(rest)
        words_found, at = (m.group(0), i + m.end()) if m else ("", i)
        opening = LINK.match(rest[0].lower() + rest[1:]) if re.match(r"Also|Or\b|Sometimes|In poetry", rest) else None
        if opening and _run_on(text, i + opening.end(), art.heads[0].native if art.heads else ""):
            words_found, at = opening.group(0), i + opening.end()       # "_m_ Also written «आडपद्रा» _m_ A film"
        word = re.match(SCRIPT, text[at:])
        if word and (words_found or _run_on(text, at, art.heads[0].native if art.heads else "")):
            label = link_label(words_found) if words_found.strip(" ,") else "with"
            new = _new_heads(word.group(0), group, art, label)
            if not new:
                break
            art.heads += new
            group = new
            i = at + word.end()
            while True:                                # "«घैशा» or «घैस» _a_": all of them carry the label
                m = re.match(rf"({JOIN})({SCRIPT})", text[i:])
                if not m or not _run_on(text, i + m.start(2), art.heads[0].native):
                    break
                more = _new_heads(m.group(2), group, art, "or")
                art.heads += more
                group = group + more
                i += m.end()
            continue
        break
    art.front, art.body = text[:i].strip(), text[i:].strip()
    return art


def _run_on(text: str, at: int, first: str) -> bool:
    """Devanagari right after the front is another headword only if grammar or a mark follows it in the end."""
    m = re.match(rf"{SCRIPT}(?:{JOIN}{SCRIPT})*[\s,]*(?:_([^_]*)_|(\(S\)|S|C|R|W|P)(?=\s)|(\())", text[at:])
    if not m:
        return False
    if m.group(3):
        return alike(first, native(re.match(SCRIPT, text[at:]).group(0).strip("-«»").split(",")[0]))
    return bool(m.group(2) or grammar(m.group(1)) is not None)


def _new_heads(token: str, group: list[Head], art: Article, label: str) -> list[Head]:
    """The headwords of one «…» in the front; endings (``or «ळ»``, ``-«गोलक»``) are completed from the last head."""
    out: list[Head] = []
    joined = token.startswith("-")
    pieces = [native(p) for p in re.split(r"\s*,\s*", token.strip("-«»")) if native(p)]
    for piece in pieces:
        last = (out or group or art.heads)[-1].native
        first = art.heads[0].native
        short = piece.lstrip("-")
        size, whole = len(aksharas(short)), len(aksharas(last))
        if joined or piece.startswith("-") or size == 1 and whole > 2 or (
            size <= 2 and size < whole and not alike(first, short) and label in ("or", "popular")
        ):
            *lead, end = last.split(" ")
            # «उरकता मार्ग» or -«रस्ता»: as long as the last word of a phrase, so it stands for the whole of it
            full = " ".join([*lead, short if lead and size >= max(2, len(aksharas(end))) else with_ending(end, short)])
            out.append(Head(full, label, printed=piece))
        else:
            out.append(Head(piece, label))
    return out


# -------------------------------------------------------------------------------------------- the body


NUMBER = re.compile(
    r"(?<![\w.,/⁄])(\d{1,2})\.?(?= ?(?:[A-Z_«(\"‹\[]|fig\.|figuratively|esp\.|also\b|or «|or in |as _|as «|with «|pop\.|sometimes |ironice|"
    r"used |in\. ?con|in _|in some |g\. ?of|commonly|gen\.|& «|pl\b|[a-z]+ «|\d⁄))"
)
BEFORE_NUMBER = re.compile(r"(?:[.)»›!?;:,\]\"_—”'] ?|\bHence |\b[a-z]{3,} )$")
NO_NUMBER = re.compile(r"(?:\b(?:[Ss]ee|of|at|or|and|to|for|by|the|than|with|in|from|about|nearly|every|only|these|those|containing|equal|is) |[(&] ?)$")
SCRIPTURE = re.compile(r"\s*(?:Sam|Kings?|Cor|Tim|Thess|Chron|Pet|John|Esdras|Macc)\b")


def numbers(body: str) -> list[tuple[int, int]]:
    """Where the numbers of the senses stand. The first sense has none; ``2``, ``3`` … count only when they follow in order."""
    first = re.match(r"(\d{1,2}) (?=\S)", body)              # what is left after "See «X»." may start with "2"
    cuts, want = [], int(first.group(1)) + 1 if first else 2
    for m in NUMBER.finditer(body):
        before = body[max(0, m.start() - 24):m.start()]
        if int(m.group(1)) != want or not BEFORE_NUMBER.search(before) or NO_NUMBER.search(before) or SCRIPTURE.match(body[m.end():]):
            continue
        cuts.append((m.start(), m.end()))
        want += 1
    return cuts


def senses(body: str) -> list[str]:
    """The senses, without their numbers."""
    out, start = [], 0
    for a, b in numbers(body):
        out.append(re.sub(r"\s*\bHence$", "", body[start:a].strip()))
        start = b
    out.append(body[start:].strip())
    return [s for s in out if s]


# ---------------------------------------------------------------------------------- words broken at a line end


class Breaks:
    """DSAL kept the hyphen and a space where the book breaks a word at the end of a line (``kettle- drum``).

    The dictionary itself shows whether the word has a hyphen: the commoner spelling wins, and a word that occurs only
    broken keeps its hyphen, because two whole English words stand on either side of it.
    """

    ENGLISH = re.compile(r"([^\W\d_]+)- (?=([^\W\d_]+))")
    NAGARI = re.compile(r"(?<=[\u0900-\u097f])- (?=[\u0900-\u097f])")

    def __init__(self, texts):
        self.words, self.nagari = {}, set()
        for text in texts:
            latin = re.sub(r"«[^»]*»|‹[^›]*›", " ", text)
            for word in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", latin):
                word = word.lower()
                self.words[word] = self.words.get(word, 0) + 1
            self.nagari.update(re.findall(r"[\u0900-\u097f]+", text))

    def _english(self, m: re.Match) -> str:
        one, two = m.groups()
        if two.lower() in ("and", "or", "nor") or re.search(r"[\u0900-\u097f]", one + two):
            return m.group(0)
        if two.lower() in ("a", "the", "to", "of", "in"):
            return f"{one}—"
        closed, open_ = self.words.get((one + two).lower(), 0), self.words.get(f"{one}-{two}".lower(), 0)
        return one if closed > open_ else f"{one}-"

    def _nagari(self, m: re.Match) -> str:
        text = m.group(1)

        def closed(gap: re.Match) -> str:
            one = re.search(r"[\u0900-\u097f]+$", text[:gap.start()]).group(0)
            two = re.match(r"[\u0900-\u097f]+", text[gap.end():]).group(0)
            return "" if one + two in self.nagari or "-" not in text.replace(gap.group(0), "", 1) else "-"

        return f"«{self.NAGARI.sub(closed, text)}»"

    def mend(self, text: str) -> str:
        text = re.sub(r"(?:-»|»-) «", "- ", text)                                # the break lies between two marked pieces
        text = re.sub(r"(?:-»|»-) (?=[^\W\d_]{4})", "»-", text)                  # "«कांसार»- people", "the village- «जोशी»"
        text = re.sub(r"(?<=[a-z])- (?=«)", "-", text)
        return re.sub(r"«([^»]*)»", self._nagari, self.ENGLISH.sub(self._english, text))
