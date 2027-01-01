"""What the brackets after a word say: where it comes from, how it is used, and what kind of word it is.

"[S. अन्न]", "(caus. of X)" and "(for X)" give an origin.  "(f. -ī)", "(-ko)", "(in Geom.)" and "(lit. '…')"
do not; they become notes or tags.  "(˚ta+ak˚)" after ``hastākshar`` shows how two words meet in a compound and
is written out: ``hasta+akshar``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from describe import URDU, remark_tags
from parse import plain

NOT_ORIGIN = re.compile(
    r"\(\s*(?:f\. ?-|m\. ?-|m\. ?\?|f\. ?\?|\?|pl\. ?-|(?:or |and )?(?:dialec|Braj|Brij|prov|Prov|rustic|local|colloq|poet|vulg|Dakh|Dakkh|[Oo]ld H|obs)\b"
    r"|in Gram|in gram|in comp|used\b|prefixed to\b|[Ss]ee\b|cf\. next|[Ff]or this\b|[Ff]or compounds|usually|generally|commonly|rare|not used|also\b|with\b|followed)"
)
QUALITY = re.compile(r"\((?:(?:or|and|but|also|prob|chiefly|in)\b\.?|dialec|Braj|Brij|prov|Prov|rustic|local|colloq|poet|vulg|Dakh\w*|Dakkh\w*|"
                     r"[Oo]ld H|obs|corr|[&,.;\s]|[Oo]ld)+\.?\)")
SEEN = re.compile(r",?\s*(?:\(q\.?\s?(?:q\.?\s?)?v\.?(?:\s?s\.\s?v\.[^()]*)?\)|q\.?\s?(?:q\.?\s?)?v\.?(?:\s?s\.\s?v\.)?)(?=$|[\s,;:+=)—])")

# ------------------------------------------------------------------------------------- remarks

SUBJECTS = {"Alg": "algebra", "Anat": "anatomy", "Arch": "architecture", "Arith": "arithmetic", "Astrol": "astrology", "Astron": "astronomy",
            "Bot": "botany", "Chem": "chemistry", "Chess": "chess", "Geog": "geography", "Geom": "geometry", "Gram": "grammar", "Law": "law",
            "Logic": "logic", "Math": "mathematics", "Mech": "mechanics", "Med": "medicine", "Mus": "music", "Myth": "mythology", "Philos": "philosophy",
            "Phys": "physics", "Pros": "prosody", "Rhet": "rhetoric", "Science": "science", "Surg": "surgery", "Trig": "trigonometry",
            "Wrestling": "wrestling", "Revenue": "revenue"}
SUBJECT = re.compile(rf"(?:in )?(?P<Hindi>Hindī )?({'|'.join(sorted(SUBJECTS, key=len, reverse=True))})(?:[a-z]*)\.?", re.I)
ENDING = r"(?:[aāiīuūeo]\S{0,3}|[vwm]atī|[vwm]ān|[vwm]antī|inī)"
MARKS = re.compile(r"(?:-(?:ko|ke|kī|kā|se|par|pe|meṅ|ne|ě|i|andar)\b[ ,&]*(?:or |and )?)+(?:andar)?")
QUOTED = re.compile(r"(?:[Ll]it\.?,?\s*)?(?:['‘’]|ʻ(?=[^+;]*['’ś]$))(.+?)(?:['’]|(?<=ś)|$)(?:,? &c\.)?|[Ll]it\.?,?\s([^'‘]+)")
ALSO = re.compile(r"((?:and|or|also)\b,?(?: (?:also|emphat\.|more com\.,?|the more com\.,?))*|(?:more )?com\.,?)(?: (?:H|P|by contr(?:act)?)\.?,?)*"
                  r"( [\u0600-\u06ff\u0900-\u097f]+)? ([^\s,;+=]+)(?:(?:,? (?:or|and)|,) [^\s,;+=]+| [^\s,;+=]*[-ā-ī][^\s,;+=]*)*(?:, (?:s\.f\.|&c\.))?")
SAME_AS = re.compile(r"(?:=|i\.\s?q\.)\s*(?!\s|.*\b(?:S|P|A|T|H|fr|part|rt)\.|.*(?:Prk|Zend|Pehl))([^+;]*?)(?:, (?:but|e\.g).*)?")
FORMS = re.compile(r"(f|fem|m|pl|plur|Pers\. pl|t|i|fr)[.,] ?(?=-|\S+$|\S+ and \S+$|\S+[-ā-ī]\S* \S+$)(?!of\b|fr\.|in\b|\?|p$|rarely)(.+?)(?:, &c\.)?")
PLAIN = [(re.compile(pattern), text) for pattern, text in (
    (r"(?:[Ee]uphemistic|barbarous|(?:intens\. or )?continuative|permissive|completive|potential|common, though ungrammatical|better \S+|correl\. \S+|among .*|in the (?:language|dialect) of women"
     r"|in (?:[A-Z]\. )+and .*|in (?:\S+ )?govts\.?|in (?:Persian|Hindī|Arabic|Urdū|India)|expressive of .*|gov(?:erning|\.) .*|pron\. .*|(?:a )?respectful .*|a term of abuse"
     r"|(?:but )?[mf]\. in (?:S\b|Sanskrit).*|nom\.)", "{}"),
    (r"(?:ironic(?:al)?|iron)\.?", "ironical"), (r"superl\.?", "superlative"), (r"compar\.?", "comparative"),
    (r"prop\.,? (\S+?),?(?: &c\.)?", "properly {1}"),
    (r"(?:W\. and S\. India)", "in {}"), (r"([mf])\. ?(?:\?|p)", "perhaps {1}."), (r"([mf])\. rarely", "rarely {1}."), (r"dim\. (\S+), s\.f\.", "diminutive {1}, f."),
)]
TAGS = [(re.compile(pattern), tag) for pattern, tag in (
    (r"(?:[Ii]ntens(?:ive)?|frequentative)\b", "intensive"), (r"[Ee]mphat", "emph"), (r"(?:doub(?:le)?\. )?[Cc]aus\.", "caus"),
    (r"dim(?:in)?\.", "diminutive"), (r"(?:[Mm]et|[Ff]ig)\.?$", "figurative"))]
ALONE = re.compile(r"(?:[Ii]ntens(?:ive)?|frequentative|ironic|pl(?=\.$)|[Ee]mphat(?:ic)?|[Cc]aus|dim(?:in)?|[Mm]et|[Ff]ig|colloq|and|&|or|forms?|[.,;\s])+")
# "act. part. of the same verb": the verb stands in another article, or in none
SAME = re.compile(r"(?:^|,\s*)(?:(?:v\. adj|n\. of instr|act\.? part|pass\. part)\.\s(?:of|fr\.)\s)?the same (?:verb|conj\.|A\. source)(?:, )?")

# ------------------------------------------------------------------------------------- origins

HEDGE = r"(?:(?:prob|perhaps|evidently|orig|poss|most prob|said to be|or|&|and|cf)\b\.?\s|=\s*)*"
LANGUAGE = (r"(?:the |old |Old |mod\. )?(?:(?:S|P|A|Ar|T|H|E|G|Gr|Z|Port|Pehl|Pers|Heb|Syr|Ved|Panj|Mar|Lat|Beng|Dakh|Ap)\.|Prk\.?|Zend|Vedic|Hindī|Braj)")
RELATION = (r"(?:(?:in)?corr|contr|abbrev|doub|caus|dim|frequent|fem|masc|neut|obl|gen|loc|superl|comp|pl|inf|abst|rel|poss|act|pass|perf|imperf|past|pres|conj|part"
            r"|intens|emphat|form|redupl|v\.|n\.|adj|subst|s\.|acc|instr|imperat|der|irreg|poet|a |an |another|the |by |old |coll|of |fr\.|from |for |base |rt\.|i\.\s?e\.)")
ORIGINS = [re.compile(pattern, flags) for pattern, flags in (
    (rf"{HEDGE}{LANGUAGE}\s*[^\s,;]", 0),                                         # S. ākāśa-vānī
    (rf"{HEDGE}{RELATION}(?:[^\s'‘]*\s){{0,6}}?(?:of|fr\.?|from|for),?\s\S", re.I),   # prob. contrac. fr. qarār-dāda
    (rf"{HEDGE}(?:of|fr\.|from|for|base|rt\.|i\.\s?e\.|orig\.|the preceding)\s?\S", 0),
    (r"[^\s,;]+(?:,| &|)\s(?:prob\.\s|and\s)?(?:=|for|fr\.|rt\. of|euphon|loc\.|neut\.|obl\.|Pers\. pl|Ar\. acc|imperf|perf|pass|act|conj|S\.)", 0),
    (r"[^\s+]+\s?\+", 0),                                                       # udara+āmay
)]


def gives_origin(text: str) -> bool:
    return any(pattern.match(text) for pattern in ORIGINS)


LANGUAGES = {"S": "Sanskrit", "P": "Persian", "A": "Arabic", "T": "Turkish", "E": "English", "PORT.": "Portuguese"}
NAMES = {"p": "Persian", "pers": "Persian", "persian": "Persian", "a": "Arabic", "ar": "Arabic", "arab": "Arabic", "arabic": "Arabic",
         "t": "Turkish", "turk": "Turkish", "turkish": "Turkish", "e": "English", "eng": "English", "english": "English",
         "port": "Portuguese", "portug": "Portuguese", "portuguese": "Portuguese", "gr": "Greek", "greek": "Greek",
         "fr": "French", "malay": "Malay", "chinese": "Chinese"}
NAME = r"(?:(P(?:ers)?|A(?:r(?:ab)?)?|T(?:urk)?|E(?:ng)?|P(?:ort(?:ug)?|ORT)|Gr|Fr)\.|'?(Persian|Arabic|Turkish|English|Portuguese|Greek|Malay|Chinese)'?)"
FOREIGN = re.compile(
    r"\s*(?:=\s)?(?:(?:prob\.|evidently)\s)?(?:a )?"
    r"(?:(?:for|fr\.|from|contrac\. (?:of|fr\.)|dim\. formed from|[Cc]orr(?:\.|up\w*\.?)?(?: &c\.)?(?: forms?,?(?: prob\.)?)? (?:of|for|fr\.|from))\s)?"
    rf"(?:the )?{NAME}(?! also)(?=[\s,;)]|$)"
)
MEANING = re.compile(r",? ?'(?!English')[^']*'|,? qq?\.v\.")      # ", 'a horn'" and ", q.v." between the parts of a sum
INDIC_PART = re.compile(r"[\u0900-\u097f]|\b(?:S|H|Prk)\.|\bsuff?\.|\baff\.|\+waiyā")


def lenders(bracket: str, alone: bool = True) -> list[str]:
    """The foreign languages from which an origin bracket takes a word; none if an Indian part is joined to the foreign one.

    "[P. yak+sar]" → Persian, "(A. qarn, 'a horn'+P. nāy)" → Arabic and Persian, "[P. bāg̠+H. iyā]" → none.  What
    stands after a comma or semicolon explains the foreign word.  Not ``alone``: a word that Platts marks as foreign
    itself, where only the language counts that the bracket names first, whatever is joined to it.
    """
    source = MEANING.sub("", plain(bracket)[1:-1])
    first = FOREIGN.match(source)
    if not first:
        return []
    found = [NAMES[(first[1] or first[2]).lower()]]
    source = re.split(r"[;,]", source[first.start(first.lastindex):])[0]
    if not alone:
        return found
    if "+" in source and INDIC_PART.search(source):
        return []
    for other in re.finditer(rf"\+\s?{NAME}", source):
        found.append(NAMES[(other[1] or other[2]).lower()])
    return list(dict.fromkeys(found))


def loan_tags(letters: str, found: list[str]) -> list[str]:
    """``loanword loan:<Language>`` from the letters before a word, and from its origin bracket.

    A word of two letters is a loan if both are foreign ("A P").  "P H" belongs to Hindi too and is a loan only if
    its bracket names a foreign source.
    """
    marks = [x for x in letters.split() if x != "?"]
    languages = [LANGUAGES[m] for m in marks if m in LANGUAGES]
    sources = lenders(found[0], alone=not languages or len(languages) < len(marks)) if found else []
    if len(languages) < len(marks) and not sources:
        return []
    languages += [name for name in sources if name not in languages]
    return ["loanword", *(f"loan:{name}" for name in languages)] if languages else []


# --------------------------------------------------------------------------- joints of compounds

VOWELS = "aāiīuūeo"
LIKE = {**{c: "[nṅṇṉṃm]" for c in "nṅṇṉ"}, **{c: "(?:ś|sh|s)" for c in "śs"}, "ṭ": "[tṭ]", "t": "[tṭ]", "ḍ": "[dḍṛ]", "ṛ": "[dḍṛ]", "d": "[dḍ]",
        "v": "[vw]", "w": "[vw]", "j": "(?:j|g)", "k": "(?:k|kh)"}
JOINT = re.compile(r"^(?:i\.e\. )?(S\. )?(˚|-)?([^\s+=;,˚]+?)(˚)?\s*[+=]\s*(˚|-)?([^\s+=;,˚]+?)(˚)?(?=$|[;,]| or )")


def _like(letters: str) -> str:
    return "".join(LIKE.get(c, re.escape(c)) for c in letters.replace("sh", "ś"))


def joint(form: str, note: str, head: str = "") -> str:
    """``hastākshar``, "˚ta+ak˚" → ``hasta+akshar``; "" if the note does not fit the form."""
    match = JOINT.match(note)
    if not match:
        return ""
    language, cut, left, stray, _cut, right, _more = match.groups()
    whole = not cut and not stray and bool(language or form[:2] == left[:2])
    consonants, vowel = re.search(rf"([^{VOWELS}]*)([{VOWELS}]*(?:r̤i)?)$", left).groups()
    consonants = consonants[-3:] if consonants[-1:] == "h" else consonants[-2:]
    onset, start = re.match(rf"((?:ai|au|[{VOWELS}])?)(.*?)[{VOWELS}]?$", right).groups()
    if not consonants or not onset:
        return ""
    before = f"(?<=[^{VOWELS}])" if whole else _like(consonants)
    pattern = re.compile(rf"{before}(-?(?:r̤i|ai|au|ar|[yvw][{VOWELS}]?|[{VOWELS}])-?)(?={_like(start)})")
    size = len(head.rstrip(VOWELS))
    found = list(pattern.finditer(form))
    if not found:
        return ""
    best = min(found, key=lambda m: abs(m.start(1) - size) if m.start(1) >= size - 1 else 50 - m.start(1))
    if best.start(1) < 2:                                       # "˚ras+ar˚" does not belong to śiro-rog, but to the next spelling
        return ""
    first = (language or "") + left if whole else form[:best.start(1)] + vowel
    rest = form[best.end(1):]
    second = right if re.fullmatch(rf"{_like(start)}[{VOWELS}]?", rest) and len(right) > 2 and not _more else onset + rest
    return f"{first}+{second}"


# ------------------------------------------------------------------------------- all of a bracket

@dataclass
class Said:
    etymology: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    others: dict[str, str] = field(default_factory=dict)               # the joint of a second spelling


def inside(bracket: str) -> str:
    """The text of a bracket without its signs and "q.v."."""
    text = plain(bracket).strip()
    text = text[1:-1] if text[-1:] in ")]" else text[1:]
    return SEEN.sub("", re.sub(r"^[\s=]*$", "", text)).strip(" ,;")


def evenly(text: str) -> str:
    """Blanks as the book has them: "S.अर्ध" → "S. अर्ध", "a+ b" → "a+b", "rt. फल्;+nā" → "rt. फल्; +nā", "( = X" → "(= X"."""
    text = re.sub(r"\b(S|P|A|H|T|Prk|Ap|Zend|Pehl)\.(?=[\u0900-\u097f\u0600-\u06ff]|[a-zāīū]{2})", r"\1. ", text.translate(URDU))
    text = re.sub(r"(?<=[^\s,;])\s*\+\s*(?=\S)", "+", text)
    text = re.sub(r"(?<=[,;])(?:\s*\+\s*)", " +", text)
    text = re.sub(r"([\w)])\(\s*=\s", r"\1 (= ", text)
    return re.sub(r"\(\s+=", "(=", re.sub(r"(?<=,)(?=from\b)", " ", text))


OPEN = re.compile(r"\((?:nā|इ|ति|तृ|(?:rt\.|=|fr\.|fem\. of|as in) ?[^()+=;,]*?)(?=\+| or |,? = |,(?! pass\.))")           # what a parenthesis holds


def paired(text: str) -> str:
    """Parentheses in pairs where the book or DSAL lost one: "(rt. लभ्+आलः" → "(rt. लभ्)+आलः", "(Vedic त्वनं" → "(Vedic त्वनं)"."""
    if text.count("[") != text.count("]"):
        text = re.sub(r"\[(?=caus)", "(", text)
        text = re.sub(r"[\[\]]", "", text).strip()
    text = re.sub(r"(?<=[\u0900-\u097f]) ?(?<!\()इ\)", "(इ)", text) if text.count(")") > text.count("(") else text
    text = re.sub(r"(?<=य)ति\)", "(ति)", text) if text.count(")") > text.count("(") else text
    text = re.sub(r"(?<=\s)(?=इ\)|(?:caus\. aug\w*\.?|Vedic [\u0900-\u097f]+)\))", "(", text, count=1) if text.count(")") > text.count("(") else text
    open_at: list[int] = []
    for at, sign in enumerate(text):
        if sign == "(":
            open_at.append(at)
        elif sign == ")" and open_at:
            open_at.pop()
    for at in reversed(open_at):
        inner = OPEN.match(text, at)
        end = inner.end() if inner else len(text)
        text = f"{text[:end]}){text[end:]}"
    while text.count(")") > text.count("("):
        text = text[::-1].replace(")", "", 1)[::-1]
    return text


def in_roman(note: str) -> str:
    """A note without the Urdu or Devanagari spelling that stands before the roman one: "also हट haṭ" → "also haṭ"."""
    return re.sub(r"(?:[\u0600-\u06ff]+\s)+(?=[^\W\d_])|(?:(?<=^= )|(?<=also )|(?<=also H\. ))[\u0900-\u097f]{2,}\s(?=[^\W\d_])", "", note)


def other_forms(label: str, value: str, forms: list[str]) -> str:
    """ "f. ā", "f.-ikā" → "f. -ā", "f. -ikā"; whole words stay as they are."""
    value = re.split(r", and \S+ \(", value.strip(" ."))[0]
    value = re.sub(r"-\s+(?=\w)", "-", value).replace("˚", "-")
    value = re.sub(r"(?<=[\w,])\s?-(?=[aāiīuūe]\w?\w?\w?(?:\W|$))", " -", value) if value.startswith("-") else value
    if re.fullmatch(ENDING, value) or re.fullmatch(r"\w+", value) and all(value[:1] != form[:1] for form in forms):
        value = "-" + value
    return f"{label}. {value}"


def remark(text: str, forms: list[str], italics: list[str]) -> tuple[list[str], list[str], bool]:
    """(notes, tags, whether ``text`` is such a remark): what a bracket says that is no origin."""
    match = FORMS.fullmatch(text)
    if match and not re.match(LANGUAGE, match.group(2)):
        label = {"fem": "f", "t": "f", "i": "f", "fr": "f", "plur": "pl", "Pers. pl": "pl"}.get(match.group(1), match.group(1))
        if match.group(1) not in ("t", "i", "fr") or match.group(2).startswith("-"):
            return [other_forms(label, match.group(2), forms)], [], True
    match = re.fullmatch(r"(\S+(?: \S+)?), f\.", text)
    if match and not re.match(LANGUAGE, text):
        return [f"f. {match.group(1)}"], [], True
    match = SUBJECT.fullmatch(text)
    if match:
        return [f"in {'Hindī ' if match.group('Hindi') else ''}{SUBJECTS[match.group(2).capitalize()]}"], [], True
    if MARKS.fullmatch(text):
        return ["with " + re.sub(r"\s+", " ", text).strip(" ,")], [], True
    match = QUOTED.fullmatch(text)
    if match:
        return [f"lit. '{match.group(1).strip(' ,')}'"], [], True
    match = ALSO.fullmatch(text)
    if match and match.group(3) in italics and not match.group(3).startswith("-"):
        return [("more commonly " if "com" in match.group(1) else "also ") + re.sub(r", &c\.$", "", text[match.end(1):].strip().replace(", s.f.", ", f."))], [], True
    match = SAME_AS.fullmatch(text)
    if match:
        return [f"= {match.group(1)}"], [], True
    for pattern, shape in PLAIN:
        match = pattern.fullmatch(text) or pattern.fullmatch(text[:1].lower() + text[1:])
        if match:
            return [shape.format(match.group(0), *match.groups())], [], True
    if ALONE.fullmatch(text):
        tags = [tag for pattern, tag in TAGS if re.search(pattern.pattern.rstrip("$"), text)] + remark_tags(text) + ["pl"] * (text == "pl.")
        if tags:
            return ["ironical"] * ("ironic" in text), tags, True
    return [], [], False


BREAK = re.compile(r";\s*(?:—\s*)?|,\s—\s|,\s(?=i\.\s?e\.|Prk|S\.|fr\.|from|[\u0900-\u097f])|\s(?==\s(?:Prk|S\.))|(?<=['’])\s(?=from|fr\.|i\.\s?e\.)")


def read(found: list[str], forms: list[str], head: str = "", compound: bool = False) -> Said:
    """Sort the brackets after a word; ``head`` is the headword that a compound stands under."""
    said, joined = Said(), set()
    for bracket in found:
        printed = plain(bracket).strip()
        if QUALITY.fullmatch(printed):
            said.tags += remark_tags(printed)
            continue
        text = inside(bracket)
        if compound:
            text = re.sub(r"^˚(?=\w\S* (?:euphon|= )|\w\S*\w \S)", "-", SAME.sub("", text)).strip(" ,;")
        if not text or text == "P. fr":
            continue
        cut = JOINT.match(text) if compound else None               # the book leaves out some of the signs: "dhanāśā (na+āśā)"
        if compound and (re.search(r"˚\w*\s*[+=]\s*\w|\w\s*[+=]\s*\w+˚", text) or cut and not cut[1] and len(cut[3].strip(":")) <= 3
                         and all(f[:2] != cut[3][:2] for f in forms)):
            for form in forms:
                if form in joined:                                  # a second bracket belongs to the second spelling
                    continue
                written = next((w for part in text.split(";") if (w := joint(form, part.strip(), head))), "")
                if written:
                    joined.add(form)
                if written and form == forms[0]:
                    said.etymology.append(written)
                    break
                if written:
                    said.others[form] = written
            else:
                if not said.others:
                    said.dropped.append(text)
            continue
        italics = [w.strip(" ,;.") for w in re.findall(r"\{i:([^{}]*)\}", bracket)]
        while text:
            notes, tags, known = remark(text, forms, italics)
            rest = ""
            if not known:                                              # a remark first, then the origin
                for cut in BREAK.finditer(text):
                    notes, tags, known = remark(text[:cut.start()].strip(), forms, italics)
                    if known:
                        rest = re.sub(r"^i\.\s?e\.\s", "", text[cut.end():]).strip(" ,;[")
                        break
            if not known or NOT_ORIGIN.match(printed) and not any(n.startswith(("f. ", "m. ", "pl. ", "in ")) for n in notes):
                break
            said.notes += notes
            said.tags += tags
            text = rest
        if not text or NOT_ORIGIN.match(printed):
            continue
        if re.fullmatch(r"(?:orig|S)\.?|\?.*", text) or compound and not gives_origin(text):
            said.dropped.append(text)
            continue
        if compound:
            said.tags += [tag for pattern, tag in TAGS if pattern.match(text)]
            text = re.split(r", — |; see above|, but |,? for other senses", text)[0]
        said.etymology.append(text)
    said.notes = list(dict.fromkeys(said.notes))
    said.tags = list(dict.fromkeys(said.tags))
    return said
