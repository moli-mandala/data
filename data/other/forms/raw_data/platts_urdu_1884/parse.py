"""Read one article of Platts's dictionary into its parts.

Layout of an article::

    LETTER  headword(s) in Arabic script, Devanagari and roman  [= equivalent headwords]
    [origin] or (origin), word class (f. -ī), meanings; — more meanings: — compound, word class
    meaning: — phrase (-kā), meaning.

``mark`` turns DSAL's HTML into one line of text in which ``{i:…}`` is italic (transliterated
words, Latin names), ``{d:…}`` Devanagari, ``{p:…}`` Arabic script, ``{g:…}`` Greek, ``{h:…}``
Hebrew and ``⟪…⟫`` an equivalent headword.  Nothing here changes a word of the text.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

TAG = {"i": "i", "d": "d", "pa": "p", "at": "g", "he": "h", "is": "d"}
ITEM = re.compile(r"\{([idpgh]):([^{}]*)\}")


POSTPOSITION = "kā|kī|ke|ko|se|par|meṅ|pe|ne|ě|i"


def mark(html: str) -> str:
    text = unicodedata.normalize("NFC", html)
    text = re.sub(r'<pb n="\d+"\s*/>', " ", text)
    text = re.sub(r'<span class = "equivalentHW">(.*?)</span>', r"⟪\1⟫", text, flags=re.S)
    text = re.sub(r"</?(?:entry|p2|span)(?:\s[^>]*)?>", " ", text)
    text = re.sub(r"<hw>(.*?)</hw>", r"⟦\1⟧", text, flags=re.S)
    # innermost first: an italic run can hold a run of another script
    for _ in range(3):
        text = re.sub(
            r"<(i|d|pa|at|he|is)>([^<>]*)</\1>",
            lambda m: "{%s:%s}" % (TAG[m.group(1)], re.sub(r"\s+", " ", m.group(2)).strip()),
            text,
        )
    # italics that run over the dash between two compounds, or that have a dash for a hyphen
    text = re.sub(r"\{i:([^{}]*?)(\)?[:.]) — ([^{}]*)\}", r"{i:\1}\2 — {i:\3}", text)
    text = re.sub(r"\{i:([^{}]*?) — ([^{}]*)\}", r"{i:\1-\2}", text)
    text = re.sub(r"\{i:([^{};]*);\s+([^{};]*)\}", r"{i:\1}; {i:\2}", text)      # "{i:pargaṭ; prakaṭ}"
    text = re.sub(r"\{i:([^{}()]*)([;:,)]+)\}", r"{i:\1}\2", text)            # "{i:Rājpūts;}", "{i:shadīd)}"
    text = re.sub(r":- ?(?=\{i:)", ": — ", text)
    # "{i:aṭh}- (or {i:āṭh}-) {i:khambā}" and "{i:bojh}-{i:ḵẖāṣ}": the hyphen stands outside the italics
    text = re.sub(r"\{i:([^{}]*)\} ?- ?\(((?:or |vulg\. )?)-?\{i:([^{}]*)\} ?-?\) ?-?,? ?\{i:([^{}]*)\}",
                  r"{i:\1-\4} (\2{i:\3-\4})", text)
    text = re.sub(r"\{i:([^{}]*)\} \(or \{i:([^{}]*)\}-\) \{i:([^{}]*)\}", r"{i:\1-\3} (or {i:\2-\3})", text)
    for _ in range(2):
        text = re.sub(rf"\{{i:([^{{}}]*)\}}(?:-| - |- | -(?!\{{i:(?:{POSTPOSITION})\}})(?=\{{i:\w{{4}})) ?\{{i:([^{{}}]*)\}}", r"{i:\1-\2}", text)
    text = re.sub(r"\{(\w):\}", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,;:.⟧⟫)\]])", r"\1", text)
    return text.strip()


def plain(marked: str) -> str:
    """The marked text without its markup."""
    previous = None
    while previous != marked:
        previous, marked = marked, ITEM.sub(r"\2", marked)
    return re.sub(r"\s+", " ", re.sub(r"[⟪⟫⟦⟧]", "", marked)).strip()


CLOSE = {"(": ")", "[": "]", "⟪": "⟫", "⟦": "⟧"}


def closing(text: str, start: int) -> int | None:
    """Index just after the bracket that closes ``text[start]``; None if it is never closed."""
    stack = []
    for i in range(start, len(text)):
        ch = text[i]
        if ch in CLOSE:
            stack.append(CLOSE[ch])
        elif stack and ch == stack[-1]:
            stack.pop()
            if not stack:
                return i + 1
        elif ch in ")]" and stack and ch in stack:
            # a missing inner bracket: close through to the one that does match
            while stack.pop() != ch:
                pass
            if not stack:
                return i + 1
    stack = []
    for i in range(start, len(text)):           # closed by the wrong kind: "(v.n. fr. X]"
        if text[i] in "([":
            stack.append(i)
        elif text[i] in ")]" and stack:
            stack.pop()
            if not stack:
                return i + 1
    return None


# ------------------------------------------------------------------------------- word classes

ATOM = (
    r"(?:"
    r"(?:coll\.\s?)?s\.\s?m\.\s?(?:&|and|or)\s?f\.|(?<!\w)m\.\s?f\."
    r"|(?:coll\.\s?)?s\.?\s?[mfn]\.\s?[mf]\b\.?|(?:coll\.\s?)?s\.?\s?[mfn]\b\.?|sm\.|sf\."
    r"|(?:s\.\s)?com\.\s?gend?\.|(?:coll\.\s)?subst\.\s?[mfn]\."
    r"|coll\. n\.|s\.t\.|s\.(?=\s?(?:pl|plur|dual)\b)|s\.(?=,|\s[A-Z{])|s\.\(m\.\?\)"
    r"|v\.\s?adj\.|v\.\s?(?:intr|pass)\.|[Aa]dj\.?|[Aa]dv\.?|adverb|advl\."
    r"|(?<!\w)[nt]\.(?=\s+To\b)|v\s[tn]\."
    r"|v\.\s?(?:[tna]|int|imp)\b\.?(?:\s?(?:&|and|or)\s?(?:v\.)?\s?(?:[tn]|int)\b\.?)?"
    r"|(?:past\.?|perf\.?|imperf\.?|pres\.?)?\s?conj\.\s?part\.?"
    r"|conjn?\.?|(?:[Ii]nter|[Ii]nt)j\.?"
    r"|prep\.?|preposn\.|postposn\.?|postpos\.?|post-pos\.?|postpn\.?|postp\.?"
    r"|interrog\.\s(?:and|&)\srel\.\spronoun|(?:neg|priv)\.(?:\s(?:or|and|&)\s(?:neg|priv)\.)?\s(?:particle|part\b\.?|adv\b\.?)|act\.\s(?:&|and)\spass\.\spart\b\.?|ablat\.\spostpn\."
    r"|(?:pers|poss|rel|correl|corel|interrog|indef|dem|demons|demonst|demonstr|disjunc|emphat|refl|reflex|recip|def|neg|num|pronom|pron|ord|card|imperat|aor|coll|prox|remote)"
    r"\.?\s(?:&\s)?(?:pron|adj|adv|num|particle|part|n|numb|v|art)\b\.?(?:\s?adj\b\.?)?"
    r"|pron\.?(?:\s(?:adj|adv|emphat|dem|obl|pers|poss|rel|interrog|indef|refl)\b\.?)?"
    r"|num\.|numeral|ord\.|card\."
    r"|(?:act|pass|perf|imperf|pres|past|fut|indef|imp|part|vocat|neg|emphat|prox)\.?\s?"
    r"(?:pass\.?\s?|act\.?\s?|perf\.?\s?)?part\b\.?(?:\s?(?:adj|act|pass)\b\.?)?"
    r"|part\.?\s?(?:adj|act|pass|n)\b\.?|part\.?|particle"
    r"|inf\.\s?(?:n\.)?|gerund|n\. of (?:ag|agent|unity|instr|place|time)\.?"
    r"|prop\.\s?n\b\.?|n\. prop\.?"
    r"|(?:adj|adv|dim|poss|pers|nom|abstr|subst)\.\s?(?:aff|suff)(?:ix)?\b\.?"
    r"|suffix|suff\.?|affix|aff\.?|(?:insep\.\s)?(?:prefix|pref\.)|insep\.\s(?:prep|part|particle|conj)\b\.?"
    r"|imperat\.|imper\.|verb|rt\.(?=,)"
    r"|[mfn]\.(?=\s?[,&(⟪]|\s(?:pl|dual)\b|\s?adj\b|\s\{i:Lit|$)"
    r")(?![a-z])"
)
EXTRA = (
    r"(?:\s?(?:plur|pl|sing|dual|superlat|prohib|dim|fem|masc|compar|superl|super|emphat|collect|coll|obl|prop|irreg|invar|indecl)\b\.?"
    r"(?:\s?(?:&|and|or)\s?(?:superl|super|sing|pl|plur)\b\.?)?(?!\s?(?:of|for|fr\.|form|forms)\b)|\s[mf]\.(?!\s?[a-z]{3}))"
)
CLASS = re.compile(
    rf"{ATOM}{EXTRA}*(?:\s?(?:,|&|and|or)?\s?(?:&\s?)?{ATOM}{EXTRA}*|\s?&c\.?|\s?(?:&|or)\s[mf]\.|\?)*"
)
NUMBER = re.compile(r"\d˚\s?,?\s?")


@dataclass
class Head:
    """One printed spelling: roman form, its scripts, and the remark printed before it."""

    roman: str
    deva: list[str] = field(default_factory=list)
    arab: list[str] = field(default_factory=list)
    remark: str = ""     # "vulg.", "(dialec.)", "and H." … as printed
    label: str = ""      # letter of an equivalent headword or of "and H."


@dataclass
class Equivalent:
    label: str
    heads: list[Head]
    rest: str            # what follows the spellings inside the equivalent


@dataclass
class Sub:
    """A compound or phrase printed inside the article."""

    forms: list[str]
    remarks: list[str]
    marks: list[str]     # brackets after the form: government, origin, gender
    word_class: str
    classes: list[str]   # of each form that has a word class of its own: "{i:X}, s.m., or {i:Y}, s.f."
    text: str
    raw: str
    sep: str


@dataclass
class Front:
    """What stands between the spellings and the first meaning."""

    brackets: list[str] = field(default_factory=list)   # [origin], (origin or remark)
    word_class: str = ""
    heads: list[Head] = field(default_factory=list)     # spellings DSAL left outside the headword


@dataclass
class Article:
    """One DSAL entry.

    Platts joins several headwords with a brace before one text.  DSAL repeats the text for each
    of them and lists the others as equivalents.  ``own`` belongs to this headword alone, and
    ``shared`` stands after the brace.
    """

    page: int
    number: int
    label: str
    heads: list[Head]
    equivalents: list[Equivalent]
    own: Front
    shared: Front
    text: str            # meanings up to the first compound
    subs: list[Sub]
    marked: str
    unclosed: bool = False

    @property
    def word_class(self) -> str:
        return self.own.word_class or self.shared.word_class

    @property
    def key(self) -> str:
        return f"platts1884:p{self.page:04d}:e{self.number:03d}"


def read_heads(text: str) -> list[Head]:
    """The spellings of a headword, each roman form with the scripts printed for it."""
    heads: list[Head] = []
    deva: list[str] = []
    arab: list[str] = []
    remark = ""
    fresh = True
    position = 0
    for item in ITEM.finditer(text):
        between = text[position:item.start()]
        position = item.end()
        words = between.strip(" ,;.").strip()
        if re.search(r"\((?:[fm]\. ?-|followed by)$", words):
            continue            # "(f. -ī)", "(followed by iẓāfat …)": not a spelling
        words = re.sub(r"^\),? ?|^or a vowel\)$", "", words).strip()
        if words not in {"", "or", "and", "-", ")", "),"}:
            remark = re.sub(r"\s+", " ", words)
        kind, value = item.group(1), item.group(2).strip()
        if kind == "p":
            if deva and heads and not fresh:
                heads[-1].deva.extend(deva)
                deva = []
            arab.append(value)
            fresh = True
        elif kind == "d":
            deva.append(value)
            fresh = True
        elif kind == "i":
            for roman in re.split(r",\s", value):
                heads.append(Head(roman.strip(" .,;:"), deva, arab, remark))
                deva, arab = [], []
            fresh = False
    if deva or arab:
        if heads:
            heads[-1].deva.extend(deva)
            heads[-1].arab.extend(arab)
        else:
            heads.append(Head("", deva, arab, remark))
    for i, head in enumerate(heads):       # "{d:उपाव}, {d:उपाऊ} {i:upāʼo}, {i:upāʼū}": first the scripts, then the roman forms
        run = [head]
        for other in heads[i + 1:]:
            if other.deva or other.arab or other.remark != head.remark:
                break
            run.append(other)
        if len(run) == len(head.deva) > 1:
            for one, script in zip(run, list(head.deva)):
                one.deva = [script]
    return heads


def read_equivalent(text: str) -> Equivalent:
    """``= H {p:…} {d:…} {i:…}, s.m.`` → its letter, spellings and the rest."""
    match = re.match(r"\s*=?\s*((?:[A-Z]{1,2}\b\.?|\?)(?:\s?(?:&|or)?\s?(?:[A-Z]{1,2}\b\.?))*)?\s*(?=\{|\()", text)
    label = (match.group(1) or "").strip() if match else ""
    body = text[match.end():] if match else text
    # the spellings end where a label, a bracket or prose begins
    end = 0
    link = re.compile(
        r"\s*(?:(?:,|;)?\s*(?:or|and|vulg\.|\(?(?:dialec|vulg|corr|rustic|poet|local|prov|Braj|old H)\.?\)?|and H\.|H\.)?\s*)"
        r"\{[pdi]:[^{}]*\}"
    )
    while True:
        step = link.match(body, end)
        if not step:
            break
        end = step.end()
    heads = read_heads(body[:end])
    for head in heads:
        head.label = label
    return Equivalent(label, heads, body[end:].strip(" ,"))


START_WORD = re.compile(r"\{i:(?:i\.\s?e|e\.\s?g|viz|lit|Lit|met|Met|esp|scil|sc|idem|fig|colloq|q\.\s?v)\.?\}")
FORM = re.compile(r"\{i:([^{}]*)\}")
ENDING = re.compile(r"(-?)\{i:([^{}]*)\}")
LATIN = re.compile(r"\{i:(?:[A-Z][a-z]+(?: [a-z]+)?|Lit[^{}]*)[.,]?\}")      # a plant or animal, not a compound
LINK = re.compile(
    r"\s*(?P<link>(?:,|;)?\s*(?:or|and|&|(?:(?:or|and) )?vulg\.(?: also| or corr\.)?|contrac\.|corr\.|incorr?\.|pop\.|"
    r"(?:or\s)?\((?:vulg|dialec|corr|rustic|poet|local|prov|old H|colloq|intens|by contrac|corr\. or dialec)\.?\)"
    r"|and also|also|commonly|generally|prop\.|(?:or|and) [HPAT]\.)?)\s*"
    r"(?P<paren>\((?:or|and|vulg\.|also|commonly|corr\.|pop\.|prop\.|or vulg\.|generally|incorr?\.)?\s*)?(?P<tail>(?<=[\w,;.)]\s)-)?(?=\{i:)"
)


# a spelling printed after the headword proper: "corr. {i:tājar}", "(dialec.) {d:…} {i:…}"
MORE = re.compile(
    r"(?P<remark>(?:(?:or|and|also)\s)?(?:(?:corr|vulg|incorr?|incor|pop|commonly|prop|prov|poet|dialec|Dakh|H|P|A|S)\.\s?)*(?:also\s)?)"
    r"(?P<items>(?:(?:,\s?)?(?:(?:or|and)\s)?\{[pd]:[^{}]*\}\s?)*\{i:[^{}]*\}"
    r"|(?:\{[pd]:[^{}]*\},?\s?)+)(?=\s*(?:[,;.(\[⟪]|$|or\b|and\b))"
)
LEAD = re.compile(
    r"[;:—]\s*—?\s*(?:\(|\[|⟪|\d˚|(?:in ?corr?|corr|prop|prov|also|and H|H|contrac|dialec|[Ss]ee|[Ff]or|v\.s\.v|adj|adv|s\.|v\.|part|Used)\b)"
)
REMARK = re.compile(r"\((?:or\s)?(?:dialec|vulg|corr|old H|Old H|prov|Braj|local|poet|rustic|colloq|dialec\. or local)\.?\)$")


FOREIGN = {"vulva", "concubitus", "orig"}


def spelled(text: str, start: int, more: re.Match) -> bool:
    """Whether the italics after a headword are another spelling of it.

    They are not when they are Latin or English ("Pudenda fœminœ"), or a word that the article
    refers to ("s.m. {i:sāmak}, and {i:sāṅwā}, qq.v.").
    """
    for word in FORM.findall(more.group("items")):
        if word in FOREIGN or word[:1].isupper():
            return False
    run = re.compile(
        r"(?:(?:\{[pdi]:[^{}]*\})|[\s,;]|\b(?:or|and|prop\.|corr\.|dialec\.|prov\.|Braj)(?!\w)|[()])*"
    ).match(text, start)
    return not re.match(r"q\.? ?(?:q\. ?)?v\b", text[run.end():])


# a bracket that the meaning begins with: "(A woman) who has lost …", "(One's) fortune to take an adverse turn"
SUBJECT = re.compile(
    r"\((?!(?:Old|Orig|Zend|Dakkh\w*|Dakh|Braj)\b)[A-Z][a-z]*(?:'s)?(?:,? [a-z]+| [A-Z][a-z]+)*,?\)\s"
    r"(?!(?:s|v|adj|adv|part|pron|num|lit|orig|prov|corr|contrac|comb|com|prep|postpn|interj|intj|conj|intens|caus|pl|cf)\.|see\b)(?=[a-z])"
)


def read_front(text: str, start: int = 0, whole: bool = True) -> tuple[Front, Front, list[Equivalent], int, bool]:
    """Brackets, equivalents and the word class before the first meaning."""
    fronts = [Front()]
    equivalents: list[Equivalent] = []
    classes: list[str] = []
    unclosed = False
    i = start
    while i < len(text):
        ch = text[i]
        if ch in " ,.;:—":
            if ch in ";:—" and not LEAD.match(text, i):
                break
            i += 1
            continue
        if not whole and re.match(rf"q\.\s?v\.,?\s(?={CLASS.pattern}\s[A-Z])", text[i:]):
            i = text.index("v.", i) + 2
            continue
        if classes and re.match(rf"&\s(?={CLASS.pattern}[\s,(])", text[i:]):
            i += 2                          # "adj. (f. -{i:ī}), & s.m."
            continue
        if text.startswith("&c.", i) and not classes:
            i += 3              # "and other spellings"
            continue
        if whole and ch == "⟪":
            end = text.find("⟫", i)
            if end < 0:
                break
            if not equivalents:
                fronts[-1].word_class = " ".join(classes)
                fronts.append(Front())
                classes = []
            equivalents.append(read_equivalent(text[i + 1:end]))
            i = end + 1
            continue
        if SUBJECT.match(text, i):
            break
        if ch in "([":
            end = closing(text, i)
            if end is None:
                # a bracket that is never closed ends before the word class
                stop = re.compile(rf"[,;.]?\s*(?={CLASS.pattern}[\s,])").search(text, i + 2)
                while stop and depths(text)[stop.start()] > depths(text)[i]:
                    stop = re.compile(rf"[,;.]?\s*(?={CLASS.pattern}[\s,])").search(text, stop.end() + 1)
                if not stop:
                    break
                end = stop.start()
                unclosed = True
            else:
                again = re.compile(r"[^\[\]:—⟪]{0,160}\](?=[,;.]?\s)").match(re.sub(r"\{\w:", "{_ ", text), end)
                if again and not CLASS.match(text, re.compile(r"[\s,.;]*").match(text, end).end()):
                    end = again.end()
                    unclosed = True
            fronts[-1].brackets.append(text[i:end])
            i = end
            continue
        if whole:
            more = MORE.match(text, i)
            if more and more.end() > i and not START_WORD.match(text, i) and spelled(text, i, more):
                heads = read_heads(more.group("items"))
                previous = fronts[-1].brackets[-1] if fronts[-1].brackets else ""
                remark = more.group("remark").strip()
                if not remark and REMARK.match(previous):
                    remark = previous
                for head in heads:
                    head.remark = remark
                fronts[-1].heads.extend(heads)
                i = more.end()
                continue
        number = NUMBER.match(text, i)
        if number:
            label = CLASS.match(text, number.end())
            if label and label.end() > number.end() and not classes:
                classes.append(label.group().strip(" ,"))
            break
        label = CLASS.match(text, i)
        if label and label.end() > i and not (
            text[label.end() - 1].isalpha() and text[label.end():label.end() + 1].isalpha()
        ):
            classes.append(label.group().strip(" ,"))
            i = label.end()
            continue
        break
    fronts[-1].word_class = " ".join(classes)
    if len(fronts) == 1:
        fronts.append(Front())
    return fronts[0], fronts[1], equivalents, i, unclosed


def depths(text: str) -> list[int]:
    """Bracket depth at each character; a bracket that is never closed counts as absent."""
    out = [0] * (len(text) + 1)
    pairs = []
    stack = []
    for i, ch in enumerate(text):
        if ch in "([":
            stack.append((i, CLOSE[ch]))
        elif ch in ")]" and stack:
            for back in range(len(stack) - 1, -1, -1):
                if stack[back][1] == ch:
                    pairs.append((stack[back][0], i))
                    del stack[back:]
                    break
    for begin, end in pairs:
        out[begin] += 1
        out[end + 1] -= 1
    total = 0
    for i in range(len(out)):
        total += out[i]
        out[i] = total
    return out


# what a phrase is construed with, in brackets after or inside it: "{i:pānī ćuʼānā} ({i:meṅ})", "{i:ćoṭī} ({i:kisī-kī}) {i:hāth-meṅ ānā}"
GOVERNED = re.compile(r"(?:(?:.*[\s\-])?(?:kā|kī|ke|ko|se|par|meṅ|pe|ne|tak|t̤araf)|(?:kisī|ek|apn[āīe])(?:[\s\-].*)?)$")


def sub_head(text: str, start: int):
    """Forms, remarks and brackets of a compound that starts at ``{i:`` → (forms, …, end)."""
    first = FORM.match(text, start)
    forms, remarks, marks = [first.group(1).strip()], [""], []
    i = first.end()
    since = 0                # forms that a following word belongs to: "{i:ṭhuḍḍhī} (or {i:ṭhuḍḍī}) {i:pakaṛnā}"
    marked = False
    while True:
        link = LINK.match(text, i)
        if link and (START_WORD.match(text, link.end()) or LATIN.match(text, link.end())):
            break
        if link:
            item = FORM.match(text, link.end())
            words = link.group("link").strip(" ,;")
            inside = link.group("paren") or ""
            tail = link.group("tail") or ""             # "{i:ātish-zan}, and -{i:zana}": the end of another form
            # two italics with nothing but a blank between them are one form set apart
            if not words and not inside and "," not in link.group("link") and ";" not in link.group("link"):
                if marked or tail:
                    break
                for n in range(since, len(forms)):
                    forms[n] = f"{forms[n]} {item.group(1).strip()}"
                i = item.end()
                continue
            after = item.end()
            if inside:
                end = closing(text, text.index("(", i))
                if end is None:
                    break
                more = [m.group(1) + m.group(2).strip() for m in ENDING.finditer(text, link.end("tail") - 1 if tail else link.end(), end)]
                rest = ENDING.sub("", text[link.end():end - 1])
                if re.sub(r"\b(?:or|and|vulg)\b|[\s,.&]", "", rest):
                    marks.append(text[text.index("(", i):end])      # a remark, not a list of spellings
                    i = end
                    marked = True
                    continue
                if not inside.strip("( ") and all(GOVERNED.match(form) for form in more):
                    marks.append(text[text.index("(", i):end])
                    i = end
                    continue
                words = inside.strip("( ") or words
                since = len(forms) - 1
                forms.extend(more)
                remarks.extend([words] * len(more))
                i = end
                continue
            since = len(forms)
            forms.append(tail + item.group(1).strip())
            remarks.append(words)
            i = after
            continue
        gap = re.match(r"\s*,?\s*(?:or\s(?=\(-))?(?=\()", text[i:])
        if gap:
            begin = i + gap.end()
            end = closing(text, begin)
            if end is None:
                break
            marks.append(text[begin:end])
            i = end
            continue
        break
    return forms, remarks, marks, i


DASH = re.compile(r"—\s*(?=\{i:)")
# the dash is lost in about 130 places: "… flowers: {i:pushp-vatī}, s.f. A menstruous woman"
LOST_DASH = re.compile(r"(?:(?<=[:;])|(?<=[a-z]{4}\.)|(?<=&c\.)|(?<=q\.v\.))(?<!vulg\.)(?<!trac\.)(?<!comp\.)(?<!part\.)"
                       r"(?<!corr\.)(?<!prop\.)(?<!prob\.)\s+(?:=\s)?(?=\{i:)")


def split_subs(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Meanings before the first compound, and each compound's text with the mark before it."""
    level = depths(text)
    cuts = []
    for dash in sorted([*DASH.finditer(text), *LOST_DASH.finditer(text)], key=lambda m: m.end()):
        if level[dash.start()] or cuts and dash.start() < cuts[-1][1]:
            continue
        before = text[:dash.start()].rstrip()
        mark_before = before[-1:] if before else ""
        if START_WORD.match(text, dash.end()) or LATIN.match(text, dash.end()):
            continue
        forms, _remarks, _marks, end = sub_head(text, dash.end())
        tail = text[end:]
        if "—" not in dash.group():
            if cuts and not re.search(r"[A-Za-z]{2}|=|q\.\s?v", ITEM.sub("", text[cuts[-1][1]:dash.start()])):
                continue                # "{i:X}; {i:Y}, s.m.": two forms of one compound
            label = re.compile(rf"\s*,?\s*(?:{CLASS.pattern})(?=\s+(?:[A-Z(‘']|lit\.|\{{i:[A-Zl]|= ))").match(tail)
            if label and label.group().strip(" ,"):
                cuts.append((dash.start(), dash.end(), mark_before))
            continue
        strong = re.match(
            rf"\s*,?\s*(?:{CLASS.pattern})(?=[\s,(\[]|$)|\s*,?\s*=\s|\s*,\s*(?:See|see|q\.\s?v|v\.s\.v|prov\b|Idem|contrac|corr\b)"
            r"|\s*,\s*(?:[A-Z'‘\"]|\{i:(?:Lit|lit|Met|met)\.?\}|\d˚)",
            tail,
        )
        if mark_before == ":" or strong:
            cuts.append((dash.start(), dash.end(), mark_before))
    if not cuts:
        return text, []
    main = text[:cuts[0][0]]
    subs = []
    for n, (begin, body, mark_before) in enumerate(cuts):
        stop = cuts[n + 1][0] if n + 1 < len(cuts) else len(text)
        subs.append((mark_before, text[body:stop].strip()))
    return main, subs


AGAIN = re.compile(r"[\s,;]*(?:(?:or|and|&|=)\s+)?-?(?=\{i:)")


def read_sub(sep: str, raw: str) -> Sub:
    forms, remarks, marks, end = sub_head(raw, 0)
    if any(", " in form for form in forms):         # "{i:āhista, āhiste}"
        pairs = [(part.strip(), remark) for form, remark in zip(forms, remarks) for part in form.split(", ")]
        forms, remarks = [p[0] for p in pairs if p[0]], [p[1] for p in pairs if p[0]]
    front, _shared, _equivalents, i, _unclosed = read_front(raw, end, whole=False)
    marks += front.brackets
    classes = [""] * len(forms)
    word_class = front.word_class
    while True:                                     # "{i:X}, s.m., or {i:Y}, s.f. …", "{i:X}, s.m. = {i:Y}, s.f. …"
        again = AGAIN.match(raw, i)
        if not again or not word_class and "=" not in again.group() or START_WORD.match(raw, again.end()) or LATIN.match(raw, again.end()):
            break
        more, words, signs, end = sub_head(raw, again.end())
        if again.group().endswith("-"):
            more[0] = "-" + more[0]
        other, _shared, _equivalents, stop, _unclosed = read_front(raw, end, whole=False)
        if not other.word_class or "=" in again.group() and not re.match(r"\s*(?:[A-Z'‘(]|=|\{i:[A-Z])", raw[stop:]):
            break
        forms += more
        remarks += words
        classes += [other.word_class if word_class else ""] * len(more)
        word_class = word_class or other.word_class  # "{i:X} = {i:Y}, s.m. …"
        marks += signs + other.brackets
        i = stop
    word_class, text = left_class(tidy(raw[i:]), word_class, marks)
    return Sub(forms, remarks, marks, word_class, classes, text, raw, sep)


# a short class that stands straight before the meanings: "m. Abraham", "pl. (of {i:jamād}), Stones", "v n A star to set"
LEFT = re.compile(r"[;,]?\s*(?P<label>m\. plur\.|pl\.|[mfn]\.|s\.i\.|v\s[nt]\b)\s*(?P<bracket>\((?:of|for)\s[^()]*\))?,?\s+(?=['‘]?[A-Z])")
LABEL = {"m. plur.": "s.m. pl.", "pl.": "s. pl.", "m.": "s.m.", "f.": "s.f.", "s.i.": "s.f.", "v n": "v.n.", "v t": "v.t."}


def left_class(text: str, word_class: str, brackets: list[str]) -> tuple[str, str]:
    """(word class, meanings), if the class was left in front of the meanings."""
    match = LEFT.match(text)
    if not match or word_class and match["label"][0] in "vs":
        return word_class, text
    if match["bracket"]:
        brackets.append(match["bracket"])
    label = f"{word_class} {match['label']}" if word_class else LABEL.get(match["label"], match["label"])      # "s.m., pl. (of …)"
    return label, text[match.end():]


def tidy(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().strip(" ,").rstrip(":").strip()


def read_article(page: int, number: int, html: str) -> Article:
    marked = mark(html)
    match = re.match(r"(.*?)⟦(.*?)⟧(.*)$", marked, re.S)
    label, head_text, rest = match.group(1).strip(), match.group(2), match.group(3)
    own, shared, equivalents, i, unclosed = read_front(rest)
    main, subs = split_subs(rest[i:])
    word_class, main = left_class(tidy(main), own.word_class or shared.word_class, own.brackets)
    if word_class != (own.word_class or shared.word_class):
        own.word_class = word_class
    return Article(
        page, number, label, read_heads(head_text), equivalents, own, shared,
        main, [read_sub(sep, raw) for sep, raw in subs], marked, unclosed,
    )
