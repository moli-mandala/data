"""What Molesworth's marks and brackets say about a word: region, register, origin, other spellings.

The bracket after the headword mixes four things. ``read_bracket`` tells them apart:

* an origin: ``(«संध्या» S through ‹سانجھه› H)``, ``(‹کمر› P)``, ``(«काम» & «चुकणें»)``, ``(Imit.)``;
* another spelling: ``(Commonly «कुळीक»)``, ``(Or «चितंग»)``;
* a register: ``(Poetry.)``, ``(Vulgar.)``, ``(Low.)``;
* anything else, for example how a letter is said or what a compound means word for word.

An ``H`` origin is not taken as a loan. The preface says that it "may be understood as simply intimating that the
words are current in both these languages".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from parse import JOIN, SCRIPT, native, plain

LANGUAGES = {"P": "Persian", "A": "Arabic", "T": "Turkish", "H": "Hindustani"}
DIALECTS = {
    "C": "dialect:M:molesworth-konkan:Konkan", "R": "dialect:M:molesworth-rajapur:Rajapur",
    "W": "dialect:M:molesworth-wari:Wari", "N. D.": "dialect:M:molesworth-north-desh:North%20Desh", "P": "dialectal",
}
FORM_WORDS = re.compile(
    r"^(?:(?:Commonly|Usually|Properly|Better|Preferably|Correctly|Popularly|Generally|Rather|More|Or|or|Also|also|and|&|properly|"
    r"commonly|usually|preferably|better|correctly|written|the|popular|form|perhaps|Sometimes|sometimes|frequently|spelt|"
    r"correct|correctly|more|is|vulgarly|Vulgarly|popularly|for|For|Vulgar|vulgar|Corrupt|Incorrect|Incorrectly|Misused|Mistaken|"
    r"Abridged|Contracted|Contraction|Corruption|corruption|Corr\.|corr\.|Popular|Common|common|Loose|A|a|of|from|used|as)[\s,]*)+$"
)
REGISTERS = (
    (r"^(?:In |Used in |Chiefly in |Used chiefly in |Used only in |Confined to )?[Pp]oetry\b|^Poetical|^Poetic\b|^Word in poetry", "poetic"),
    (r"^(?:A )?(?:Low|Vulgar and low|Obscene|low and|Low and|Low word|A low word|A very low|An obscene|A foul)\b|\bobscene\b", "vulgar"),
    (r"^(?:A )?Vulgar(?!ly| for| corr| form| word for)\b|^Rustic|^Colloquial", "colloquial"),
    (r"^Obsolete|^Obs\.|^Antiquated|\bobsolete\b", "archaic"),
)


@dataclass
class Origin:
    text: str = ""                                          # for the Etymology column
    tags: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)        # Marathi words it is formed from
    said: dict[str, str] = field(default_factory=dict)      # what the bracket says that they mean: "«वर» Up"
    relation: str = ""                                      # "of", "compound", "reduplicated" …
    spellings: list[str] = field(default_factory=list)      # other spellings of the headword
    other: bool = False                                     # "Or", "Commonly": as good as the headword, not its source
    sanskrit: list[str] = field(default_factory=list)       # «X» S: a Sanskrit word named as the origin
    foreign: bool = False                                   # P, A or H: decides how च is said
    learned: bool = False                                   # the headword itself is Sanskrit
    remark: str = ""                                        # belongs with the definition


# «मांजर» A cat: here "A" is no code for Arabic
CODE = r"(?:[PHT]\b|A\b(?! (?!(?:or|and|through|from|pl|by|with|but|in|as|also)\b)[a-z]))"


def spelled_out(bracket: str) -> str:
    """The bracket with its one-letter codes written out."""
    text = re.sub(r"(?<=[»›])\s*\(?S\b\)?\.?(?! ?[a-z])", " (Sanskrit)", bracket)
    text = re.sub(rf"(?<=[»›])\s*({CODE})(?: ?(or|&|,) ?([PAHT])\b)?\??",
                  lambda m: f" ({LANGUAGES[m.group(1)]}{' or ' + LANGUAGES[m.group(3)] if m.group(3) else ''})", text)
    text = re.sub(r"^S\b[.,:]?\s*(?=\S)", "Sanskrit: ", text)
    text = re.sub(r"^S\b\.?$", "Sanskrit", text)
    for short, full in (
        (r"\bImit\.", "Imitative"), (r"\bimit\.", "imitative"), (r"\bIntens\.", "Intensive"), (r"\bintens\.", "intensive"),
        (r"\bDim\.", "Diminutive"), (r"\bdim\.", "diminutive"), (r"\bCorr\.", "Corrupted"), (r"\bcorr\.", "corrupted"),
        (r"\bQualif\.", "Qualifying"), (r"\bby redup\.", "by reduplication"), (r"\bPort\b\.?(?!u)", "Portuguese"),
        (r"\s*\bq\. ?v\.(?: supra| infra)?", ""),
    ):
        text = re.sub(short, full, text)
    return plain(text).strip(" ;,")


def _scripts(text: str) -> list[tuple[str, str, str]]:
    """The words cited in a bracket: (script, word, code). A word without a code takes the next one after it."""
    found = re.findall(rf"(«|‹)([^»›]*)[»›]\s*(\(?S\)?\b|{CODE}(?: ?(?:or|&|,) ?[PAHT]\b)?)?", text)
    out, code = [], ""
    for kind, word, own in reversed(found):
        own = own.strip("()")
        code = own or (code if kind == "‹" else "")
        out.append((kind, word, code))
    return out[::-1]


# "or" speaks of another origin when a second word or a sound follows it, and not in "«विंधणें» To pierce or strike through"
DOUBT = re.compile(
    r"perhaps|probably|\?|Quasi|as if|\beither\b|\bor\b[ ,]*(?:an? |rather[, ]*|by |see )*(?:imit|fanciful|metathesis|derivation)|"
    r"\bor\b[ ,]*(?:(?:from|of|with|in|by|for|an?|the adverb|the|properly|rather|better|commonly|vulgarly|(?:corr|dim)(?:\.|\w+)|as|its|it is)[ ,]+)*[«‹]|"
    r"\bor (?:from )?(?:the )?Canarese", re.I)


SAID_AFTERWARDS = re.compile(r"\.(?= ?[A-Z_])|\bi\. ?e\.|\bopp\.|, used\b|\bforming\b|(?<=») (?:here )?is\b| of the (?=«)")


def _made_from(text: str) -> dict[str, str]:
    """The words that a bracket puts together, each with the English that follows it, but without those that only explain
    a word: "«आगर» & «माळिका» from «माळा»", "«चोज». Only in …"."""
    for aside in (r"Sig\. ?[IVX]+\b\.?", r"«[^»]*» (?:for|here is by redup\. of) (?=«)", r"(?<=») (?:in|(?:lengthened )?from) «[^»]*»"):
        text = re.sub(aside, "", text)
    after = text.find("»") + 1
    end = SAID_AFTERWARDS.search(text, after)
    listed = text[:end.start()] if end else text
    out: dict[str, str] = {}
    for m in re.finditer(r"«([^»]*)»([^«]*)", listed):
        for part in m.group(1).split(","):
            if native(part):
                out.setdefault(native(part), re.sub(r"^[ ,.;&]+|(?:q\. ?v\b\.?)|[ ,.;&]*(?:\b(?:and|with))? *$", "", m.group(2)))
    return out


def read_bracket(text: str) -> Origin:
    text = text.strip()
    out = Origin()
    for pattern, tag in REGISTERS:
        if re.search(pattern, text):
            out.tags.append(tag)
    register = re.match(
        r"^(?:(?:In |Used in |Used chiefly in )?[Pp]oetry|Poetical|Vulgar(?!ly| for| corr| form)|Low|Obsolete|Obs|Inelegant|Cant)\b[.,;]*\s*(?:word\b\.?\s*)?", text)
    rest = text[register.end():].strip() if register else text
    if register and not rest:
        out.remark = text
        return out
    words = _scripts(rest)
    if re.search(r"_?(?:\bTsh?\b|\bDzh?\b|\bJh\b|_(?:[Cc]h|[Jj]|ts|dz)[áaúu]?_|is _[a-zá]+_)", rest) and not words:
        out.remark = text
        return out
    if re.match(r"S\b(?!\. ?[A-Z])", rest):
        out.learned = True
        out.text = spelled_out(rest)
        return out
    if not words:
        if re.search(r"\bPort\b|Portuguese", rest):
            out.tags += ["loanword", "loan:Portuguese"]
        elif re.search(r"^(?:From )?(?:an? |the )?English\b", rest):
            out.tags += ["loanword", "loan:English"]
        elif re.search(r"\bCanarese\b", rest):
            out.tags += ["loanword", "loan:Kannada"]
        if re.match(r"[Ii]mit", rest):
            out.tags.append("onomatopoeia")
        if out.tags and {"loanword", "onomatopoeia"} & set(out.tags):
            out.text = spelled_out(rest)
        else:
            out.remark = text
        return out

    # another spelling: "Commonly «कुळीक»", perhaps followed by the origin: "Better «अफू» from ‹افیون› P"
    m = re.match(rf"([^«‹]*?)\s*({SCRIPT}(?:{JOIN}{SCRIPT})*)[\s.,;]*(?:q\. ?v\.?)?\s*", rest)
    if m and m.group(1) and FORM_WORDS.match(m.group(1).strip() + " ") and not re.match(r"\s*S\b", rest[m.end():]):
        out.spellings = [native(p) for t in re.findall(r"«([^»]*)»", m.group(2)) for p in t.split(",") if native(p)]
        out.other = not re.search(r"\b(?:for|from|of|corr\w*|misused|mistaken|abridged|contract\w*|form)\b", m.group(1), re.I)
        after = rest[m.end():]
        if out.other and not after.strip(" .,;"):
            out.remark = text                               # says nothing about the origin
            return out
        out.text = spelled_out(text)
        if after.strip(" .,;"):
            more = read_bracket(re.sub(r"^(?:from|&|and|or)\s+", "", after))
            out.tags += [t for t in more.tags if t not in out.tags]
            out.foreign, out.sanskrit = more.foreign, more.sanskrit
        return out

    out.text = spelled_out(rest)
    codes = [c for kind, _, code in words for c in re.findall(r"[SPAHT]", code)]
    nagari = [word for kind, word, code in words if kind == "«"]
    perso = [c for kind, _, code in words if kind == "‹" for c in re.findall(r"[PAHT]", code) or [""]]      # "A or P"
    out.foreign = bool({"P", "A", "H", "T"} & set(codes))
    if perso and not nagari and "H" not in perso and "" not in perso and not re.search(r"\?|perhaps", rest, re.I):
        out.tags += ["loanword", *dict.fromkeys(f"loan:{LANGUAGES[c]}" for c in perso)]
    elif perso and not nagari and re.search(r"› H from ‹[^›]*› ([PAT])\b", rest):
        code = re.search(r"› H from ‹[^›]*› ([PAT])\b", rest).group(1)
        out.tags += ["loanword", f"loan:{LANGUAGES[code]}"]
    if re.match(r"[Ii]mit", rest):
        out.tags.append("onomatopoeia")
    out.sanskrit = [native(w) for kind, word, code in words if kind == "«" and code == "S" for w in word.split(",")]
    if perso or "S" in codes or DOUBT.search(rest):
        if re.search(r"by redup", rest):
            out.tags.append("reduplicated")
        return out

    # formed from Marathi words
    lead = re.match(r"([^«]*)", rest).group(1).strip()
    if re.match(r"(?:Dim\.|Diminutive)", lead):
        out.tags.append("diminutive")
    if re.match(r"(?:Intens\.|Intensive|Freq)", lead):
        out.tags.append("intensive")
    if re.match(r"(?:Causal|Caus\.)", lead):
        out.tags.append("caus")
    if re.search(r"by redup|\bredup", rest):
        out.tags.append("reduplicated")
    known = re.match(
        r"(?:Verbal(?: noun)? of|Dim\. of|Diminutive of|Intens\. of|Intensive of|Freq\. of|Causal of|Caus\. of|Active of|Passive of|"
        r"Participle of|Plural of|[Ff]rom|Contemptuous form of|Qualif\. form of|Der\. from|Derived from|Formed from|[Oo]f|"
        r"Contemptuous formation from|A formation from|Fem\. of|Comp\. of|Compounded of|)$", lead)
    if not known:
        return out
    out.said = _made_from(rest)
    out.parents = list(out.said)
    out.relation = "compound" if len(out.parents) > 1 else "of"
    return out
