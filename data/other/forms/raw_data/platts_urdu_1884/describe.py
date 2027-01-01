"""Turn Platts's labels and meanings into tags, short meanings and readable article text."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from parse import CLASS, FORM, ITEM, REMARK, closing, depths, plain

# ------------------------------------------------------------------------------- word classes

NOUN = [
    (r"(?:coll\.\s?)?(?:s\.?\s?)?m\.?\s?(?:&|and|or)?\s?(?:s\.?\s?)?f\b|(?:coll\.\s?)?s\.?\s?f\.?\s?(?:&|and|or)?\s?(?:s\.\s?)?m\b"
     r"|(?:s\.\s)?com\.\s?gend?\.", "noun mf"),
    (r"(?:s\.?\s?|subst\.\s?|coll\.\s?n\.\s?)m\b|s\.\(m\.\?\)", "noun m"),
    (r"(?:s\.?\s?|subst\.\s?)f\b", "noun f"),
    (r"(?<!\w)s\.?\s?n\b", "noun n"),
    (r"coll\.\s?(?:n|subst)\.", "noun collective"),
    (r"prop\.\s?n\b|(?<!v\.)n\. prop", "noun proper-noun"),
    (r"n\. of (?:ag|agent)\b", "noun"),
    (r"n\. of (?:unity|instr|place|time)", "noun"),
]
PARTS = [
    (r"(?:past\.?\s?|perf\.?\s?|imperf\.?\s?|pres\.?\s?)?conj\.\s?part\b", "conjunctive-participle"),
    (r"(?:emphat|interrog|neg|vocat)\.?\s?part\b|interrog\. particle|(?:insep\. )?particle", "part"),
    (r"part\.?\s?adj\b", "participle adj"),
    (r"part\.(?= (?:& )?postpn)", "part"),
    (r"(?:(?:act|pass|perf|imperf|pres|past|fut|indef|imp)\.?\s?)*part\b\.?(?:\s?(?:act|pass)\b)?", "participle"),
    (r"v\.?\s?(?:t|a)\b\.?\s?(?:&|and|or)\s?(?:v\.\s?)?(?:n|int)\b|v\.?\s?(?:n|int)\b\.?\s?(?:&|and|or)\s?(?:v\.\s?)?t\b",
     "verb tr intr"),
    (r"v\.?\s?[ta]\b|(?<!\w)t\.$", "verb tr"),
    (r"v\.?\s?(?:n|intr?)\b", "verb intr"),
    (r"\bverb\b", "verb"),
    (r"\binf\b", "inf"),
    (r"\bgerund\b", "ger"),
    (r"\bimper(?:at)?\b", "impv"),
    (r"\bv\.\s?pass\b", "verb"),
    (r"\badj\b", "adj"),
    (r"\badv(?:erb|l)?\b", "adv"),
    (r"\bpron(?:om)?\b", "pron"),
    (r"\b(?:num(?:eral|b)?|card)\b", "num"),
    (r"\bord\b", "ord"),
    (r"\bconjn?\b", "conj"),
    (r"\bint(?:er)?j\b", "interj"),
    (r"\bprep(?:osn)?\b", "prep"),
    (r"\bpost-?p(?:os)?n?\b|\bpostposn\b|\bpostpos\b", "postp"),
    (r"\b(?:prefix|pref)\b", "prefix"),
    (r"\bsuff(?:ix)?\b", "suffix"),
    (r"\baff(?:ix)?\b", "affix"),
    (r"\bdef\. art\b", "definite determiner"),
]
QUALITY = [
    (r"\brefl(?:ex)?\b", "refl"), (r"\brecip\b", "reciprocal"), (r"\binterrog\b", "interr"), (r"\bindef\b", "indef"),
    (r"\bdem(?:on(?:s(?:tr?)?)?)?\b", "demonstrative"), (r"\bcorrel\b", "correlative"), (r"\brel\b", "relative"),
    (r"\bpers\b", "personal"), (r"\bposs\b", "poss"), (r"\bemphat\b", "emph"), (r"\bneg\b", "neg"),
    (r"\bvocat\b", "voc"), (r"\bobl\b", "obl"), (r"\bpl(?:ur)?\b", "pl"), (r"\bsing\b", "sg"), (r"\bdual\b", "du"),
    (r"\bdim\b", "diminutive"),
]


def class_tags(label: str, gender: bool = True) -> list[str]:
    """Tags for a printed word class: "adj. & s.m." → adj noun m."""
    return list(read_class(label, gender))


@lru_cache(maxsize=None)
def read_class(label: str, gender: bool) -> tuple[str, ...]:
    rest = " " + label.strip().lower() + " "
    tags: list[str] = []
    first: dict[str, int] = {}
    for table in (NOUN, PARTS):
        for pattern, value in table:
            for hit in list(re.finditer(pattern, rest)):
                first.setdefault(value, hit.start())
                rest = rest[:hit.start()] + " " * (hit.end() - hit.start()) + rest[hit.end():]
    for value in sorted(first, key=first.get):
        tags.extend(value.split())
    for pattern, value in QUALITY:
        if re.search(pattern, label.lower()):
            tags.append(value)
    for pattern, value in ((r"(?:^|&|,)\s*m\.|\bmasc\b", "m"), (r"(?:^|&|,|\s)f\.|\bfem\b", "f")):
        if gender and not {"m", "f", "mf"} & set(tags) and re.search(pattern, label.lower()):
            tags.append(value)
    if label.strip() in {"m.", "f.", "n.", "m. pl.", "s.", "s. pl.", "s.t."}:
        tags.insert(0, "noun")
    if re.fullmatch(r"adj\.? m\.(?: &)? f\.", label.strip()):
        return ("adj",)
    if {"m", "f"} <= set(tags):
        tags = [t for t in tags if t not in {"m", "f"}]
        tags.insert(tags.index("noun") + 1 if "noun" in tags else 0, "mf")
    return tuple(dict.fromkeys(tags))


WORD_CLASS = {"noun", "verb", "adj", "adv", "pron", "num", "conj", "interj", "prep", "postp", "part", "participle", "tr", "intr", "m", "f", "mf"}


def class_words(labels: list[str]) -> list[str]:
    return list(dict.fromkeys(t for label in labels for t in class_tags(label) if t in WORD_CLASS))


def with_later_classes(tags: list[str], later: list[str]) -> list[str]:
    """Tags of an article that gives meanings under several word classes: "adj. Clement; — s.m. A kind of food"."""
    tags = tags + later
    if {"m", "f"} <= set(tags):
        first = min(tags.index("m"), tags.index("f"))
        tags = ["mf" if i == first else t for i, t in enumerate(tags) if i == first or t not in {"m", "f"}]
    elif "mf" in tags:
        tags = [t for t in tags if t not in {"m", "f"}]
    return list(dict.fromkeys(tags))


# "vulg." is what people commonly say, not a coarse word (Platts's preface)
REMARKS = [
    (r"\bvulg\b|\bcolloq\b|\bpop\b|\billit\b|\bcommonly\b", "colloquial"),
    (r"\bdialec\b|\brustic\b|\blocal\b|\bprov\b|\bBraj\b|\bDakh|\bDakkh|\bw\.? ?H\b", "dialectal"),
    (r"\b[Oo]ld H\b|\bobs\b", "archaic"),
    (r"\bpoet\b", "poetic"),
]


def remark_tags(remark: str) -> list[str]:
    return [tag for pattern, tag in REMARKS if re.search(pattern, remark)]


# ------------------------------------------------------------------------------ short meanings

REFERENCE = re.compile(
    r"\(\s*(?:=|&c\.?\s*=|q\.\s?v|qq\.|i\.\s?q|rt\.|gov(?:erning|\.)|dialec\.\s(?:forms?\sare\s)?\{|Also\b|[Tt]he (?:form|popular|common|plural|usual)\b|[Ss]yn|[Ss]ee|[Cc]f|[Cc]omp|v\.\s?s\.v|v\.\s?\{|opp|and cf|or cf|for which|corr\. of|contrac|fr\.|from which|"
    r"in which sense|in this sense|for other comp|(?:more )?com\.\s(?:form |called |written )?\{|usually \{i:[a-z]|used (?:only )?(?:in|as [a-z ]+ of) comp|(?:perf|past|pres|imperf|act|pass|fut|conj)\.\s?(?:(?:conj|act|pass|perf)\.\s?)?part|part\. of|v\.\s?n\. (?:of|fr)|inf\. n|"
    r"-\{i:[^{}]*\}\)|(?:also|vulg\.|pop\.|prop\.|or)\s\{i:|(?:(?:it is )?(?:also|commonly|usually|generally|sometimes) )*(?:called|[Ww]ritten|spelt|termed|pronounced)\b|(?:doub\. )?caus\. of|rel\. (?:n|adj)|n\. of|abst\.|intens\. (?:of|fr)|f\. ?-|fem\.|pl\.|dim\.|S\.|A\.|P\.|H\.|Prk|prob\.|\{)"
)
OPERATOR = re.compile(
    r"^(?:=|\(?[Ff]or (?:all|this|these|other|comp\w*\.?|words?|forms?|verbs?|phrases)(?!\w).*\b(?:s\.\s?v|under the form|[Ss]ee \{)|[Ss]ee\b|v\.\s?s\.\s?v|i\.\s?q|q\.\s?v|qq?\.|cf\.|[Cc]orr\.|[Ii]ncorr?\.|incorrect(?:ly)?\)?\s(?:=|\{|for\b|form)|contr(?:act?)?\.|contract(?:ion|ed)?\s(?:of|for|from|form)\b|[Dd]ial(?:ect?)?\.|[Aa] dial(?:ect?)?\b|(?:prob\. )?a mis(?:take|transcription) for|the (?:Braj|Hind|old|pop|emphat|obl|contrac|dialec)"
    r"|[Oo]f and\b|(?:of|acc\. of|obl\. of),? and =|&c\.?\s*=|cf\s|(?:doub\. )?(?:[Cc]aus\.|[Ii]ntens(?:\.|ives?))\s*(?:of|form of)?\s*(?:,|and\b|&|=|\{)"
    r"|(?:pl(?:ur)?|fem|dim|f|m)\.\s*of\s(?:\{|next|the next)|of \{i:[^{}]*\}\s*=|of (?:the )?next\b|of (?:[A-Z]\w*\.\s)?\{[ip]:"
    r"|(?:per met\.\s)?(?:(?:[Aa]n?|[Tt]he|[Oo]ld|colloq\.|rustic|[Pp]oet(?:ical|\.)|incorrect|[Ii]ncorr?\.|[Aa]r(?:ab)?\.|dial(?:ect?)?\.|corr\.|contrac\.|regular|emphat\w*\.?|[Pp]rob\.|Hind[īi]|Urd[ūu]|H\.|Braj|pop\.|vulg\.|or|and|in|\(or|\))[\s)]+)*"
    r"(?:[Cc]orr\.|[Cc]orruptions?|[Cc]ontrac\.|forms?|vars?\.|variant|variety)\s(?:\([^()]*\)\s)?(?:of|for|fr\.)\s(?:\([^()]*\)\s)?(?:\{|the next\b|next\b)"
    r"|(?:the )?(?:regular |old )?(?:past|perf|pres|imperf)\.\s(?:conj\.\s)?part\.\sof\s(?:\{|next)|of (?:\{p:[^{}]*\}\s)?\{i:[^{}]*\}(?:, (?:or )?\{i:[^{}]*\})*(?:,? qq?\.\s?(?:q\.\s?)?v\.?)?$|[Pp]rop\.\s*(?:\{|=)|[Ss]yn\.|\{i:id(?:em)?|[Ii]dem\b|(?:local,? |rustic |used (?:only )?in comp\. )?for\s*(?:[A-Z]\.\s)?\{|vulg\.\s*\{|or\s*\{[^}]*\}$"
    r"|(?:[Cc]ommonly|[Pp]roperly)\s\{[^{}]*\}(?:,?\s?q\.\s?v\.?)?$|(?:[Cc]ontinuative|[Ff]requentative)\s(?:of|and)\b|(?:\{i:per met\.\}|perhaps)\sfor\s\{)"
)
LATIN = re.compile(r"\{i:([^{}]*)\}")
# what follows a meaning and is no part of it: "heap, pile, cf. X", "remedy, &c. = X, q.v.", "the spleen; v. X"
APPENDIX = re.compile(
    r"[\s,;.(]*(?:&c\.?\s*)?(?:\b(?:[Cc]f\.?|i\.\s?q\.|v\.|(?:and |but )?[Ss]ee(?: also)?|(?:Written )?also|syn\.|pop\.|prop\.|vulg\.|corr\.|Lat\.)\s*(?:(?:the|its) (?:form|com\. form)\s*)?(?=\{[ipd]:)"
    r"|[Ss]ee (?:the )?next\b|(?:\band\s)?=\s*(?=\{[ipd]:|[A-Z]\.\s?\{|1˚|(?:the\s)?(?:next|preceding|above)\b)|qq?\.\s?(?:q\.\s?)?v\b)"
)
VIZ = re.compile(r",?\s*\bviz\.,?\s*1˚.*$")


LONG_ASIDE = 34
BRIEF = "⦅⦆"                    # the brackets of an aside that was cut short: the first thing to go when a meaning is too long


def brief_aside(inside: str) -> str:
    """The first words of a long aside, up to a semicolon or dash; nothing if they do not explain the meaning."""
    brief = re.split(r"[\s,]*(?:;|—)", inside)[0].rstrip(" :,")
    brief = brief if ABBREVIATED.search(brief) else re.sub(r"(?<=[a-z]{4})\.$", "", brief)
    return "" if re.match(r"\((?:N\.\s?B|viz\b|in [A-Z]\.?(?:$| also\b)|[A-Z][a-z]+\.$|the etymology)", brief) else brief


def _parens(text: str) -> str:
    """Drop bracketed references, government marks and long asides."""
    out, i = [], 0
    while i < len(text):
        if text[i] in "([":
            end = closing(text, i)
            if end is None and REFERENCE.match(text[i:]):       # never closed: up to the next meaning
                stop = re.compile(r";|—|$").search(text, i)
                i = stop.start()
                continue
            if end is None:
                i += 1
                continue
            inside = re.sub(r"[\s;,—]*(?:&c\.?\s*;?\s*)?(?:i\.\s?q\.|[Cc]f\.|syn\.|=)\s*\{.*(?=[)\]]$)", "", text[i:end])
            inside = re.sub(r"\s*(?:;|—)[;\s—]*(?:also (?:written )?|dialec\. )\{.*(?=[)\]]$)", "", inside)
            words = plain(inside)
            brief = brief_aside(inside) if len(words) > LONG_ASIDE else ""
            if len(brief) > 4 and brief != inside:            # "The queen (at chess; — prop. the vazīr or minister)"
                inside, words = brief + ")", plain(brief + ")")
            if not re.search(r"[\w?]", words) or re.fullmatch(r"\((?:also|and|or)?[^\w?]*\)", words) or text[i] == "[" or REFERENCE.match(inside) or len(words) > LONG_ASIDE or re.search(r"\{i:-|q\. ?v|=|\+|\{[pd]:|\b(?:syn|see|See|cf)\b", inside):
                if out and out[-1].endswith(" "):
                    out[-1] = out[-1].rstrip()
            else:
                out.append(f"{BRIEF[0]}{inside[1:-1]}{BRIEF[1]}" if len(brief) > 4 and inside == brief + ")" else inside)
            i = end
            continue
        if text[i] in ")]":
            i += 1
            continue
        out.append(text[i])
        i += 1
    text = re.sub(r"\s+([,;:.])", r"\1", re.sub(r"\s+", " ", "".join(out)))
    return re.sub(r",{2,}", ",", re.sub(r"[;:,]+(?=\))", "", text))


NAMES = re.compile(r"\{[ipdgh]:[^{}]*\}|\b(?:and|or|also|qq?|v|s|see|&c|H|S|P|A|[fm]|adj|adv|pl)\b\.?")


COMPOUND = re.compile(
    rf"(?:(?:and )?H\.\s)?(?:\(also\)\s)?(?:\{{[pd]:[^{{}}]*\}}\s)*\{{i:[^{{}}]*\}}(?:,? (?:or )?-?\{{i:[^{{}}]*\}})*(?:\s?\([^()]*\))?,\s*(?:{CLASS.pattern})[\s,]+(?=[A-Z‘'(])"
)


# "2nd pers. pl., You", "3rd pers. sing. of the fut. indic. of honā (f. hogī), (He or it) will be"
PERSON = re.compile(
    r"^(?:(?:1st|2nd|3rd)\.?\s)?pers\.\s(?:sing|pl|plur)\.(?:\s\(sing\. [^()]*\))?(?:\s(?:of\s(?:the\s)?)?(?:perf|pres|pret|aor|fut)\.(?:\sindic\.)?(?:\sof \{[^{}]*\})?(?:\s\([^()]*\))?)?"
    r"(?:,|\s\(dialec\.\))\s(?=\(?[A-Z])"
)


def without_label(part: str) -> str:
    """A sense without the word class printed before it: "& superl., Most", "and v.t. = X", "v.n. To go"."""
    for _ in range(3):
        before = part
        part = re.sub(r"^\((?:[^()]*)\)(?=,?\s+(?:s\.|adj|adv|v\.|pron|part|conj)[^{}]*\{|,?\s=)|^\(also\)\s", "", part)
        part = re.sub(rf"^(\([^()]*\)),?\s+(?:{CLASS.pattern})[\s,]+(?=[A-Z])", r"\1 ", part)
        part = re.sub(r"^(?:(?:of|[ivx]+ of) (?:rt\. )?\{[pd]:[^;]*?|in comp\w*\.?\s(?:occasionally\s)?(?:\{p:[^{}]*\}\s)?\{i:[^{}]*\}),?\s+(?=(?:part\. )?(?:adj|s\.\s?[mf]|v\.\s?[nt])\.)", "", part)
        part = re.sub(r"^(?:&c\.,?\s+(?=[Ss]ee\b|s\.\s?v)|[-?!]\s*(?=\S)|(?:1st|2nd|3rd),?\s+|(?:prov|dialec|poet|colloq|rustic|vulg|pop|superlat|prohib|coll|pl)\.,?\s+(?=(?:s|v|adj|adv)\.)|s\. & adj\.\s+|\(?(?:and|or)\)?\s+(?=[a-z]+\.|\()|\((?:part|adj|adv|subst|and)\.?\s?\),?\s*)", "", part)
        part = re.sub(r"^&\.?\s?(?:\(in [^()]*\)\s*)?(?:[a-z]+\.?,?\s?){1,4},?\s*(?=[A-Z])", "", part)
        label = CLASS.match(part)
        if label and label.end() and (label.end() == len(part) or part[label.end()] in " ,(") and "." in label.group():
            part = re.sub(r"^\(\?\)\s*", "", part[label.end():].strip(" ,"))
        part = re.sub(r"^v\.\s(?=[A-Z])", "", part)
        part = re.sub(r"^com\. gender,?\s|^\((?:orig|dialec|colloq|prov|local|rustic|poet)\.?\),\s(?=[A-Z])", "", part)
        part = PERSON.sub("", part)
        part = re.sub(r"^(?:correl\. \([^()]*\),|of (?:\{p:[^{}]*\}\s)?\{i:[^{}]*\}(?:,? q\.\s?v\.)?,?)\s+([A-Z])(?=[a-z])",
                      lambda m: m.group(1).lower(), part)
        part = re.sub(r"^(?:doub\. )?(?:caus|intens)\. of \{i:[^{}]*\}(?:,? q\.v\.)?,?\s*(?:v\.\s?[tn]\.)\s*", "", part)
        if part == before:
            return part
    return part


# "= X (-ko), To adopt, rear": a reference that a meaning follows
OWN_MEANING = re.compile(
    rf"^(?:=|contrac\.)\s\{{i:[^{{}}]*\}}(?:\s\((?:-|with)[^()]*\))?,\s(?:(?:{CLASS.pattern})[\s,]+)?"
    r"(?=(?:To|A|An|The)\s[a-z])"
)


def pair_quotes(gloss: str) -> str:
    """Drop a quotation mark that has lost its partner; "the boys' game" keeps its own."""
    gloss = re.sub(r"(?<![\w.,;])'(?=(?:Alī|alī|Amr|amr|Irāq|Abbās)\b)", "ʻ", gloss)
    gloss = re.sub(r"(?<!\w)ʻ(?=[a-z][\w ,()-]*[.,]?')", "'", gloss)                  # ʻking-injurer,'
    gloss = gloss.replace('ʼ"', "'\"")
    if gloss.count('"') % 2:
        gloss = gloss.replace('"', "")
    if re.search(r"(?<!\w)'", gloss):
        gloss = re.sub(r"(?<=\w)ʼ(?=[\s;,.()]|$)", "'", gloss)                          # 'the root of the Aranḍʼ
    marks, opened = list(gloss), None
    for i, ch in enumerate(gloss):
        if ch != "'":
            continue
        before, after = gloss[i - 1:i] or " ", gloss[i + 1:i + 2] or " "
        if before.isalnum() and (after.isalnum() or after == "-"):                      # king's, bees'-wax
            continue
        if before in ' (["—-' and after not in " ,;.()":
            if opened is not None:
                marks[opened] = ""
            opened = i
            continue
        plural = before == "s" and re.match(r"\s[a-z]", gloss[i + 1:])
        if opened is not None and not (plural and re.match(r"[^']*[^\s(]'", gloss[i + 1:])):
            opened = None
        elif not plural:
            marks[i] = ""
    if opened is not None:
        marks[opened] = ""
    return re.sub(r",(?=\s*(?:[;)]|$))", "", "".join(marks))


# a stop that belongs to the last word: "57 B.C.", "&c."
ABBREVIATED = re.compile(r"\b(?:[A-Z]\.\s?[A-Z]|&c|Jan|Feb|Aug|Sept|Oct|Nov|Dec|yds?|lbs?|oz|ft|in|No|St|cent|Linn|Roxb|Willd|comp|compn|pl|plur|sing)\.$")


@dataclass
class Sense:
    words: str                  # "" for a meaning that is only a reference: "= {i:pangu}, q.v."
    word_class: str = ""        # as printed before it or before an earlier one; "" for the class of the whole article


LATER_CLASS = re.compile(rf"(?:(?:and|also|or|&)\s+)?(?:\([^()]*\),?\s+)?(?P<label>{CLASS.pattern})(?=[\s,(]|$)")


def senses(marked: str) -> list[str]:
    """The meanings of an article, one by one, without references, labels or numbers."""
    return [whole(sense.words) for sense in read_senses(marked) if sense.words]


def whole(words: str) -> str:
    return words.replace(BRIEF[0], "(").replace(BRIEF[1], ")")


def without_asides(words: str) -> str:
    words, asides = re.subn(rf"\s*{BRIEF[0]}[^{BRIEF}]*{BRIEF[1]}", "", words)
    return re.sub(r"(?<=[a-z]{3})\.$", "", words) if asides and not ABBREVIATED.search(words) else words


def repeated(senses: list[str]) -> set[int]:
    """The senses that say nothing beyond the ones before them, or that the next one begins with:
    the last of "grey; brown; grey, brown", the first of "darkness; darkness, obscurity" (but not
    of "the liver; the liver, lungs, and heart collectively")."""
    said, kept = set(), []
    for i, words in enumerate(senses):
        synonyms = {re.sub(r"^(?:an?|the)\s", "", s.strip()) for s in re.split(r",\s(?![^()]*\))", words.casefold()) if s.strip()}
        if not synonyms <= said:
            kept.append(i)
        said |= synonyms
    for i, following in reversed(list(zip(kept, kept[1:]))):
        if senses[following].casefold().startswith(senses[i].casefold() + ",") and " and " not in senses[following]:
            kept.remove(i)
    return set(range(len(senses))) - set(kept)


def read_senses(marked: str) -> list[Sense]:
    """The meanings in their order, and a sense without words where a reference takes the place of one."""
    text = _parens(re.sub(r"\b([Ww]hether|[Ee]ither|[Oo]r) ?(?:—|\.\.\.) ?or\b", r"\1 … or", marked))
    text = re.sub(r"\s?\.\.\.\s?", " … ", text)
    text = re.sub(r";(['’])(?=\s[a-z])", r"\1;", text)               # "'Going quickly;' a horse"
    level = depths(text)
    parts, start = [], 0
    for i, ch in enumerate(text):
        if ch in ";—" and level[i] == 0 or ch == ":" and level[i] == 0 and text[i + 1:i + 2] == " ":
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    out, pointing, word_class = [], False, ""
    for part in parts:
        part = part.strip(" ,.:")
        part = re.sub(r"^\d˚\.?\s*,?\s*", "", part)
        label = LATER_CLASS.match(part)
        if label and "." in label["label"]:
            word_class = label["label"]
        part = without_label(part)
        part = re.sub(r"^(?:met\.|fig\.|\{i:(?:met|fig|Met|Fig)\.?\}|also,?|hence,?|esp\.|and|or),?\s+(?=\S)", "", part)
        part = re.sub(r"^\([^()]*\)\s(?==)|^\([Hh]ence\),?\s+(?=\S)", "", part)        # "also (prov.) = {i:baćnā}"
        part = re.sub(r"(?<!inf\. )(?<!v\. )\bn\. of (?=\{i:[A-Z]|[A-Z])", "name of ", part)
        part = re.sub(r"(?<=[a-z]{3})\. \(([A-Z])([^()]*?)\.?\)$", lambda m: f" ({m.group(1).lower()}{m.group(2)})", part)
        part = OWN_MEANING.sub("", part)
        part = re.sub(r"^is (?=the )", "", part)
        if re.fullmatch(r"(?:and )?(?:prep|prefix|suffix|affix|suff|aff|adj|adv|conj|postpn?|sing|pl|plur)", part):
            continue                                                              # "priv. particle; prep.; and prefix; — Without"
        if not part or OPERATOR.match(part) or re.fullmatch(r"\([^()]*\)", part):
            pointing = pointing or bool(part)
            if part and not part.startswith("("):
                out.append(Sense("", word_class))
            continue
        inner = COMPOUND.match(part)                    # "both: (in comp., e.g.) ubhaya-tas, adv. From both sides"
        if inner and any(sense.words for sense in out):
            break
        part = part[inner.end():] if inner else part
        if ITEM.search(part) and not re.search(r"\w", NAMES.sub("", part)) and re.search(r"q\.\s?v|[^\x00-\xff]", part):
            continue                                                              # "bhanḍeriyā, qq.v."
        if pointing and re.fullmatch(r"\{i:[a-z][^{}]*\}", part):
            continue                                                              # "= besh; and bhes; qq.v."
        pointing = False
        part = VIZ.sub("", part)
        end = next((m.start() for m in APPENDIX.finditer(part) if depths(whole(part) + " ")[m.end()] == 0), None)
        if end is not None and re.search(r"[A-Za-z]{2}", plain(part[:end])):
            part = part[:end]
        part = re.sub(r",?\s*(?:&c\.?|q\.\s?v\.?)\s*$", "", part).strip(" ,.:")
        words = plain(re.sub(r"\{[pdgh]:[^{}]*\}\s*(?=\{i:)", "", part))                # "the letter अ a"
        words = re.sub(r"(?<=[^\W\d_])\.$", "", words) if not ABBREVIATED.search(words) else words
        if re.search(r"\w", words):
            out.append(Sense(words + "." if re.search(r"\b[A-Z]\.\s?[A-Z]$", words) else words, word_class))
    return out


LITERAL = re.compile(r"^(?:lit|Lit)\b\.?,?\s*")
# names that the dictionary writes only at the beginning of a meaning
PROPER = set("""
    aaron abelmoschus alī amr armenia arundhati baladeva beelzebub bulgaria bān cacalia charles christmas
    clysma coculus colocasia coptic copts curcumæ cæsar dhanvantari dracontium epsom gehenna glauber gog
    har humai ispahan jamaica jonah judaical jude judea judæan juniperus jussiena masulipatam moringa nama
    nazarenes nazareth nimrod og ormuz pentecost plato portugal rahu rajab rosa roumelia sanskritized tartarus
    ujain æolus""".split())


class Case:
    """Which words keep their capital: those the dictionary also writes with one inside a sentence."""

    def __init__(self, texts):
        self.lower, self.upper = Counter(), Counter()
        for text in texts:
            for word in re.findall(r"(?:(?<=[a-z] )|(?<=[a-z], ))([A-Za-zÀ-ɏḀ-ỿʻʼ]+)", text):       # not "(pl. of kun), Doers"
                (self.upper if word[:1].isupper() else self.lower)[word.casefold()] += 1

    def __call__(self, meaning: str) -> str:
        aside = re.match(r"\(([A-Z]\w*)(?=[^()]*\)\s[a-z])", meaning)                         # "(A woman) who has …", not "(Persian) a kind of …"
        if aside and aside.group(1) != "I" and self.upper[key := aside.group(1).casefold()] <= self.lower[key]:
            meaning = meaning[:2].lower() + meaning[2:]
        match = re.match(r"((?:\([^()]*\),?\s|orig\.\s)?[‘'\"(]*)([^\W\d_]+)", meaning)
        if not match or not match.group(2)[:1].isupper():
            return meaning
        word = match.group(2)
        key = word.casefold()
        if key in PROPER or re.search("[^a-zæœëéèêâ]", key) and not self.lower[key]:      # Lār and Kapūr
            return meaning
        if re.match(r"(?:Mount|Sir|Lord)\s[A-Z]|(?!Non-)[A-Z][a-z]+-[A-Z]", meaning[match.start(2):]):            # Governor-General
            return meaning
        if word == "I" or len(word) == 1 and meaning[match.end():match.end() + 1] == "." or self.upper[key] > self.lower[key] or len(word) > 1 and word.isupper() or re.match(r"\.\s?[A-Z]\b", meaning[match.end():]):
            return meaning
        at = match.start(2)
        return meaning[:at] + meaning[at].lower() + meaning[at + 1:]


# words that a meaning cannot stop at: "deficient in, or void of", "which is invested by"
UNFINISHED = re.compile(
    r"(?:^|\s)(?:and|or|either|of|in|to|for|with|by|from|on|at|the|an?|upon|into|as|than|which|who|whose|that|is|are|viz\.?|e\.g\.?|i\.e\.?|&)$",
    re.I,
)


LIST = re.compile(                                      # a row of things, not of synonyms
    r"\bviz\.|(?<=[\w,] )(?:(?:consisting|composed) of|containing|comprising|including|such as)\b|,\sand\s[^,]*$"
)


def finished(words: str) -> bool:
    return not UNFINISHED.search(words.rstrip(" ;,"))


def last_of_row(gloss: str, commas: list[int], cut: int, limit: int) -> int:
    """The end of a row whose last member follows the comma ``cut``: "… Arjun, Nakul, and Sahdeo", "wish, or attempt to injure"."""
    end = next((c for c in commas if c > cut), len(gloss))
    return end if re.match(r",\s(?:and|or|&c\.)\s", gloss[cut:]) and end <= limit * 1.5 and finished(gloss[:end]) else cut


def shortened(gloss: str, limit: int) -> str:
    """The beginning of one long meaning: a row of synonyms may end after any of them, a longer explanation
    keeps half as much again and ends with a sentence or at a comma."""
    level = depths(gloss)
    commas = [m.start() for m in re.finditer(r",\s", gloss) if level[m.start()] == 0]
    items = [gloss[a:b] for a, b in zip([0, *commas], [*commas, len(gloss)])]
    synonyms = len(items) > 4 and all(len(x.strip(" ,").split()) <= 4 for x in items[:-1])
    if synonyms and not LIST.search(gloss):
        fitting = [c for c in commas if c <= limit]
        cut = next((c for c in reversed(fitting) if finished(gloss[:c])), max(fitting, default=commas[-1]))
        return gloss[:last_of_row(gloss, commas, cut, limit)]
    sentence = next((m.start() for m in re.finditer(r"(?<=[a-z]{4})\.\s(?=[A-Z])", gloss) if level[m.start()] == 0 and m.start() > 24), None)
    if sentence:                                        # "the first letter of the alphabet. Its pronunciation …"
        return shortened(gloss[:sentence], limit)
    fitting = [c for c in commas if 24 < c <= limit * 1.25 and finished(gloss[:c])]
    if len(gloss) <= limit * 1.5 or not fitting:
        return gloss
    end = last_of_row(gloss, commas, fitting[-1], limit)
    return gloss[:end] if end > fitting[-1] else re.sub(r",?\sviz\.,?\s.*$", "", gloss[:end])


# "'lord of the earth,' a king", "'the imparting life' (to an idol), the ceremony of …"; not "'heads' or 'tails' in a game"
QUOTED = r"'(?:[^']|(?<=\w)'(?=[\w-])|(?<=s)'(?=\s[a-z]))+"
ASIDE = r"(?:\s\([^()]*\))?[,\s]*(?:(?:or|and)\s(?='))?"
WORD_FOR_WORD = re.compile(rf"{QUOTED}(?:[,.!?]'|'(?=,|$|\s\([^()]*\)(?:,|$)|\s(?:or|and)\s')){ASIDE}")
AFTER_LIT = re.compile(rf"{QUOTED}'(?=\W|$){ASIDE}")          # "lit. 'to cause to ring' to beat severely"
WHICH = re.compile(r"(?:(?:in|of|to|on|at|by|with|from)\s)?(?:which|who|whose|whom|when|where)\b")
THAT_IS = re.compile(r"^(?:&c\.,?\s+)?(?:(?:i\.\s?e\.,?|or|\(?hence\)?,?)\s+)?(?=.*[^\W\d_]{2})")


def word_for_word(words: str) -> tuple[str, str]:
    """A translation of the word part by part, in quotation marks or after "lit.", and the meaning that follows it, or "":
    ("'lord of the earth,'", "a king") for "'lord of the earth,' a king"."""
    said = LITERAL.sub("", words)
    text, end = pair_quotes(said), 0
    while quoted := (WORD_FOR_WORD if said == words else AFTER_LIT).match(text, end):
        end = quoted.end()
    if not end and said == words or WHICH.match(text, end):
        return "", words
    if not end:
        return text, ""
    literal, rest = text[:end], THAT_IS.sub("", text[end:])
    if re.search(r" (?:or|and) $", literal):                    # "'heads' or 'tails' in a game"
        return "", words
    if said != words and not re.search(r"[,.!?]'|',", literal) and re.search(r"(?<!\w)'\w", rest):       # "lit. 'there is no escape' from it, or 'no avoiding' it"
        return text, ""
    if literal.count("(") > literal.count(")"):                 # "'The judge of the necessities (of mankind,' i.e. God)"
        literal, rest = re.sub(r"[,.]?'[,\s]*$", ")'", literal), rest.replace(")", "", 1)
    return literal, rest if re.search(r"\w", rest) else ""


def unquoted(words: str) -> str:
    """``words`` without the quotation marks, if there is nothing beside them: "'dog-trot'", "'destroying spleen,' or 'enemy to spleen'"."""
    literal, meaning = word_for_word(words)
    if not literal or meaning or not literal.startswith("'"):
        return LITERAL.sub("", words)
    parts = [m.group() for m in AFTER_LIT.finditer(literal)]
    if "".join(parts) != literal:
        return literal
    out = "".join(re.sub(r"'(?=[,\s]*(?:\([^()]*\))?[,\s]*(?:(?:or|and)\s)?$)", "", part[1:]) for part in parts).strip(" ,")
    return re.sub(r"(?<=[A-Za-z]{3})\.$", "", out)


def tidy_literal(words: str) -> str:
    """"'sacrifice, oblation', 'the place of sacrifice'" for "'Sacrifice, oblation,' 'the place of sacrifice,'"."""
    words = re.sub(r"(?<=\w)\s+'(?=[,\s]|$)|(?<!&c)[,.]'", "'", pair_quotes(re.sub(r"(?<=\w) - (?=\w)", "-", words))).strip(" ,")
    return re.sub(r"',? (or|and),? '", r"' \1 '", re.sub(r"(?<=\w)' '(?=\w)", "', '", words))


def literal_meaning(marked: str, case: Case) -> str:
    """What the word means part by part, where the dictionary says so before the real meaning: "'lord of the earth'"."""
    parted = [word_for_word(sense.words) for sense in read_senses(marked) if sense.words]
    first = next((i for i, (_, meaning) in enumerate(parted) if meaning), None)
    if first is None:
        return ""
    return ", ".join(case(tidy_literal(whole(said))) for said, _ in parted[:first + 1] if said)


def short_meaning(marked: str, case: Case, limit: int = 80, wanted=None) -> tuple[str, list[str]]:
    """The first meanings that fit in ``limit`` characters, never less than one, and the word classes printed before them;
    ``wanted`` says of a word class whether its meanings count."""
    found = [Sense(case(sense.words), sense.word_class) for sense in read_senses(marked)
             if sense.words and (wanted is None or wanted(sense.word_class))]
    proper: list[Sense] = []
    for sense in found:
        meaning = word_for_word(sense.words)[1]
        if not meaning and proper and not LITERAL.match(sense.words):                # "affectionate and kind friend; 'dear Sir'"
            meaning = unquoted(sense.words)
        if meaning:
            proper.append(Sense(case(meaning), sense.word_class))
    found = proper or [Sense(case(unquoted(sense.words)), sense.word_class) for sense in found]
    words = [without_asides(sense.words) for sense in found]
    again = repeated(words)
    out, classes = [], []                                # the senses first, then as many of their asides as there is room for
    for i, sense in enumerate(found):
        if i not in again:
            if out and len("; ".join([words[j] for j in out] + [words[i]])) > limit:
                break
            out.append(i)
        classes += [sense.word_class] if sense.word_class and sense.word_class not in classes else []
    for i in out:
        full = whole(found[i].words)
        if len("; ".join(words[j] for j in out)) + len(full) - len(words[i]) <= limit:
            words[i] = full
    gloss = "; ".join(words[i] for i in out)
    if len(out) == 1 and len(gloss) > limit:
        gloss = shortened(gloss, limit)
    gloss = pair_quotes(re.sub(r"\(\s+", "(", gloss))
    return re.sub(r"(?<!&c)[.,](['\"]\)?)(?=;|$)", r"\1", gloss), classes              # "a 'maund.'"


def short_gloss(marked: str, case: Case, limit: int = 80) -> str:
    return short_meaning(marked, case, limit)[0]


# --------------------------------------------------------------------------------- full article

# letters that DSAL types for the Urdu ones that its first font lacked
URDU = str.maketrans({"ٿ": "ٹ", "ڐ": "ڈ", "ڙ": "ڑ", "ﮩ": "ہ", "ﻧ": "ن"})


def markdown(marked: str) -> str:
    """Article text for the entry page: transliterated words in italics, other scripts as they are."""
    text = re.sub(r"[⟦⟧]", "", marked).translate(URDU)
    text = re.sub(r"([\\*_`<>#\[\]])", r"\\\1", text)
    for _ in range(3):
        text = re.sub(r"\{i:([^{}]*)\}", lambda m: f"*{m.group(1).strip()}*" if m.group(1).strip() else "", text)
        text = re.sub(r"\{[pdgh]:([^{}]*)\}", r"\1", text)
    text = re.sub(r"\*\*", "* *", text)
    return re.sub(r"\(\s+(?==)", "(", re.sub(r"\s+", " ", text)).strip()
