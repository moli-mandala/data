"""Turn Platts's labels and meanings into tags, short meanings and readable article text."""
from __future__ import annotations

import re
from collections import Counter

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
        return ["adj"]
    if {"m", "f"} <= set(tags):
        tags = [t for t in tags if t not in {"m", "f"}]
        tags.insert(tags.index("noun") + 1 if "noun" in tags else 0, "mf")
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
    r"\(\s*(?:=|&c\.?\s*=|q\.\s?v|qq\.|i\.\s?q|rt\.|gov(?:erning|\.)|dialec\.\s(?:forms?\sare\s)?\{|Also\b|The (?:popular|common|plural|usual)\b|[Ss]yn|[Ss]ee|[Cc]f|[Cc]omp|v\.\s?s\.v|v\.\s?\{|opp|and cf|or cf|for which|corr\. of|contrac|fr\.|from which|"
    r"in which sense|in this sense|for other comp|(?:perf|past|pres|imperf|act|pass|fut|conj)\.\s?(?:(?:conj|act|pass|perf)\.\s?)?part|part\. of|v\.\s?n\. (?:of|fr)|inf\. n|"
    r"-\{i:[^{}]*\}\)|(?:also|vulg\.|pop\.|prop\.|or)\s\{i:|(?:(?:it is )?(?:also|commonly|usually|generally|sometimes) )*(?:called|[Ww]ritten|spelt|termed|pronounced)\b|(?:doub\. )?caus\. of|rel\. (?:n|adj)|n\. of|abst\.|intens\. (?:of|fr)|f\. ?-|fem\.|pl\.|dim\.|S\.|A\.|P\.|H\.|Prk|prob\.|\{)"
)
OPERATOR = re.compile(
    r"^(?:=|\(?[Ff]or (?:all|this|these|other|comp\w*\.?|words?|forms?|verbs?|phrases)(?!\w).*\b(?:s\.\s?v|under the form|[Ss]ee \{)|[Ss]ee\b|v\.\s?s\.\s?v|i\.\s?q|q\.\s?v|qq?\.|cf\.|[Cc]orr\.|[Ii]ncorr?\.|incorrect(?:ly)?\)?\s(?:=|\{|for\b|form)|contr(?:act?)?\.|contract(?:ion|ed)?\s(?:of|for|from|form)\b|[Dd]ial(?:ect?)?\.|[Aa] dial(?:ect?)?\b|(?:prob\. )?a mis(?:take|transcription) for|the (?:Braj|Hind|old|pop|emphat|obl|contrac|dialec)"
    r"|[Oo]f and\b|(?:of|acc\. of|obl\. of),? and =|&c\.?\s*=|cf\s|(?:doub\. )?(?:[Cc]aus\.|[Ii]ntens(?:\.|ives?))\s*(?:of|form of)?\s*(?:,|and\b|&|=|\{)"
    r"|(?:pl(?:ur)?|fem|dim|f|m)\.\s*of\s(?:\{|next|the next)|of \{i:[^{}]*\}\s*=|of (?:the )?next\b|of (?:[A-Z]\w*\.\s)?\{[ip]:"
    r"|(?:per met\.\s)?(?:(?:[Aa]n?|[Tt]he|[Oo]ld|colloq\.|rustic|[Pp]oet(?:ical|\.)|incorrect|[Ii]ncorr?\.|[Aa]r(?:ab)?\.|dial(?:ect?)?\.|corr\.|contrac\.|regular|emphat\w*\.?|[Pp]rob\.|Hind[īi]|Urd[ūu]|H\.|Braj|pop\.|vulg\.|or|and|in|\(or|\))[\s)]+)*"
    r"(?:[Cc]orr\.|[Cc]orruptions?|[Cc]ontrac\.|forms?|vars?\.|variant|variety)\s(?:\([^()]*\)\s)?(?:of|for|fr\.)\s(?:\([^()]*\)\s)?(?:\{|the next\b|next\b)"
    r"|(?:the )?(?:regular |old )?(?:past|perf|pres|imperf)\.\s(?:conj\.\s)?part\.\sof\s(?:\{|next)|of (?:\{p:[^{}]*\}\s)?\{i:[^{}]*\}(?:, (?:or )?\{i:[^{}]*\})*(?:,? qq?\.\s?(?:q\.\s?)?v\.?)?$|[Pp]rop\.\s*(?:\{|=)|[Ss]yn\.|\{i:id(?:em)?|[Ii]dem\b|(?:local,? |rustic |used (?:only )?in comp\. )?for\s*(?:[A-Z]\.\s)?\{|vulg\.\s*\{|or\s*\{[^}]*\}$)"
)
LATIN = re.compile(r"\{i:([^{}]*)\}")
# what follows a meaning and is no part of it: "heap, pile, cf. X", "remedy, &c. = X, q.v.", "the spleen; v. X"
APPENDIX = re.compile(
    r"[\s,;.(]*(?:&c\.?\s*)?(?:\b(?:[Cc]f\.?|i\.\s?q\.|v\.|(?:and |but )?[Ss]ee(?: also)?|(?:Written )?also|syn\.|pop\.|prop\.|vulg\.|corr\.|Lat\.)\s*(?:(?:the|its) (?:form|com\. form)\s*)?(?=\{[ipd]:)"
    r"|=\s*(?=\{[ipd]:|[A-Z]\.\s?\{|1˚|(?:the\s)?(?:next|preceding|above)\b)|qq?\.\s?(?:q\.\s?)?v\b)"
)
VIZ = re.compile(r",?\s*\bviz\.,?\s*1˚.*$")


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
            if not re.search(r"[\w?]", words) or re.fullmatch(r"\((?:also|and|or)?[^\w?]*\)", words) or text[i] == "[" or REFERENCE.match(inside) or len(words) > 34 or re.search(r"\{i:-|q\. ?v|=|\+|\{[pd]:|\b(?:syn|see|See|cf)\b", inside):
                if out and out[-1].endswith(" "):
                    out[-1] = out[-1].rstrip()
            else:
                out.append(inside)
            i = end
            continue
        if text[i] in ")]":
            i += 1
            continue
        out.append(text[i])
        i += 1
    return re.sub(r"[;:,]+(?=\))", "", re.sub(r"\s+([,;:.])", r"\1", re.sub(r"\s+", " ", "".join(out))))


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
ABBREVIATED = re.compile(r"\b(?:[A-Z]\.\s?[A-Z]|&c|yds?|lbs?|oz|ft|in|No|St|cent|Linn|Roxb|Willd|comp|compn|pl|plur|sing)\.$")


def senses(marked: str) -> list[str]:
    """The meanings of an article, one by one, without references, labels or numbers."""
    text = _parens(re.sub(r"\b([Ww]hether|[Ee]ither|or) ?(?:—|\.\.\.) ?or\b", r"\1 … or", marked))
    text = re.sub(r";(['’])(?=\s[a-z])", r"\1;", text)               # "'Going quickly;' a horse"
    level = depths(text)
    parts, start = [], 0
    for i, ch in enumerate(text):
        if ch in ";—" and level[i] == 0 or ch == ":" and level[i] == 0 and text[i + 1:i + 2] == " ":
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    out, pointing = [], False
    for part in parts:
        part = part.strip(" ,.:")
        part = re.sub(r"^\d˚\.?\s*,?\s*", "", part)
        part = without_label(part)
        part = re.sub(r"^(?:met\.|fig\.|\{i:(?:met|fig|Met|Fig)\.?\}|also,?|hence,?|esp\.|and|or),?\s+(?=\S)", "", part)
        part = re.sub(r"^\([^()]*\)\s(?==)", "", part)                              # "also (prov.) = {i:baćnā}"
        part = re.sub(r"(?<!inf\. )(?<!v\. )\bn\. of (?=\{i:[A-Z]|[A-Z])", "name of ", part)
        part = re.sub(r"(?<=[a-z]{3})\. \(([A-Z])([^()]*?)\.?\)$", lambda m: f" ({m.group(1).lower()}{m.group(2)})", part)
        part = OWN_MEANING.sub("", part)
        part = re.sub(r"^is (?=the )", "", part)
        if re.fullmatch(r"(?:and )?(?:prep|prefix|suffix|affix|suff|aff|adj|adv|conj|postpn?|sing|pl|plur)", part):
            continue                                                              # "priv. particle; prep.; and prefix; — Without"
        if not part or OPERATOR.match(part) or re.fullmatch(r"\([^()]*\)", part):
            pointing = pointing or bool(part)
            continue
        inner = COMPOUND.match(part)                    # "both: (in comp., e.g.) ubhaya-tas, adv. From both sides"
        if inner and out:
            break
        part = part[inner.end():] if inner else part
        if ITEM.search(part) and not re.search(r"\w", NAMES.sub("", part)) and re.search(r"q\.\s?v|[^\x00-\xff]", part):
            continue                                                              # "bhanḍeriyā, qq.v."
        if pointing and re.fullmatch(r"\{i:[a-z][^{}]*\}", part):
            continue                                                              # "= besh; and bhes; qq.v."
        pointing = False
        part = VIZ.sub("", part)
        end = next((m.start() for m in APPENDIX.finditer(part) if depths(part + " ")[m.end()] == 0), None)
        if end is not None and re.search(r"[A-Za-z]{2}", plain(part[:end])):
            part = part[:end]
        part = re.sub(r",?\s*(?:&c\.?|q\.\s?v\.?)\s*$", "", part).strip(" ,.:")
        words = plain(re.sub(r"\{[pdgh]:[^{}]*\}\s*(?=\{i:)", "", part))                # "the letter अ a"
        words = re.sub(r"(?<=[^\W\d_])\.$", "", words) if not ABBREVIATED.search(words) else words
        if re.search(r"\w", words):
            out.append(words + "." if re.search(r"\b[A-Z]\.\s?[A-Z]$", words) else words)
    return out


LITERAL = re.compile(r"^(?:lit|Lit)\b\.?,?\s*")


class Case:
    """Which words keep their capital: those the dictionary also writes with one inside a sentence."""

    def __init__(self, texts):
        self.lower, self.upper = Counter(), Counter()
        for text in texts:
            for word in re.findall(r"(?<=[a-z,] )([A-Za-zÀ-ɏḀ-ỿʻʼ]+)", text):
                (self.upper if word[:1].isupper() else self.lower)[word.casefold()] += 1

    def __call__(self, meaning: str) -> str:
        match = re.match(r"((?:\([^()]*\),?\s|orig\.\s)?[‘'\"(]*)([^\W\d_]+)", meaning)
        if not match or not match.group(2)[:1].isupper():
            return meaning
        word = match.group(2)
        key = word.casefold()
        if word == "I" or len(word) == 1 and meaning[match.end():match.end() + 1] == "." or self.upper[key] > self.lower[key] or len(word) > 1 and word.isupper() or re.match(r"\.\s?[A-Z]\b", meaning[match.end():]):
            return meaning
        at = match.start(2)
        return meaning[:at] + meaning[at].lower() + meaning[at + 1:]


def short_gloss(marked: str, case: Case, limit: int = 80) -> str:
    """The first meanings that fit in ``limit`` characters; never less than one meaning."""
    found = senses(marked)
    literal = [s for s in found if LITERAL.match(s)]
    found = [s for s in found if not LITERAL.match(s)] or [LITERAL.sub("", s) for s in literal]
    out: list[str] = []
    seen = set()
    for sense in found:
        sense = case(sense)
        if sense.casefold() in seen:
            continue
        if out and len("; ".join(out)) + 2 + len(sense) > limit:
            break
        out.append(sense)
        seen.add(sense.casefold())
    gloss = "; ".join(out)
    if len(out) == 1 and len(gloss) > limit:             # a row of synonyms may end after any of them
        level = depths(gloss)
        commas = [m.start() for m in re.finditer(r",\s", gloss) if level[m.start()] == 0]
        items = [gloss[a:b] for a, b in zip([0, *commas], [*commas, len(gloss)])]
        if len(items) > 4 and all(len(x.strip(" ,").split()) <= 4 for x in items[:-1]):
            return gloss[:max((c for c in commas if c <= limit), default=commas[-1])]
    if len(gloss) > limit * 1.5:
        level = depths(gloss)
        cuts = [m.start() for m in re.finditer(r",\s", gloss) if level[m.start()] == 0 and 24 < m.start() <= limit * 1.25]
        if cuts:
            gloss = gloss[:cuts[-1]]
    return re.sub(r",'$", "'", pair_quotes(re.sub(r"\(\s+", "(", gloss)))


# --------------------------------------------------------------------------------- full article

def markdown(marked: str) -> str:
    """Article text for the entry page: transliterated words in italics, other scripts as they are."""
    text = re.sub(r"[⟦⟧]", "", marked)
    text = re.sub(r"([\\*_`<>#\[\]])", r"\\\1", text)
    for _ in range(3):
        text = re.sub(r"\{i:([^{}]*)\}", lambda m: f"*{m.group(1).strip()}*" if m.group(1).strip() else "", text)
        text = re.sub(r"\{[pdgh]:([^{}]*)\}", r"\1", text)
    text = re.sub(r"\*\*", "* *", text)
    return re.sub(r"\s+", " ", text).strip()
