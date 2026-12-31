"""Cut an article into its headword, compounds and phrases, and read the head of each of them."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from definitions import RELATION, is_reference, related_word
from grammar import LABEL
from nagari import apart, part_bar
from source import Run, matching, roman

# ---------------------------------------------------------------- cutting articles into lemmas

BOLD = re.compile(r"‹([^›]*)›")
SCRIPT = r"(?:-{0,2}\s*\{[^}]*\})"
PERSIAN = r"(?:\(?\s*(?:\?\s*)?(?:=|cf\.|for)?\s*⟨[^⟩]*⟩\s*\)?)"
GROUP = re.compile(rf"\s*(?:\((?:for|q\.v|see)[^()]*\)\s*)?(?:(?:{SCRIPT}|{PERSIAN})\s*(?:or\s+(?=\{{))?)*"
                   rf"(?:\((?:for|q\.v|see|(?:also |sometimes |often )?(?:written|spelt))[^()]*\)\s*)?(?:(?:{SCRIPT}|{PERSIAN})\s*)*")
# ``{अयोद्या} or {अयोध्या}``, ``(also written {घ…})``: a second Nāgarī spelling of the same word
ALSO_SCRIPT = re.compile(
    r"[,;]?\s*\(?\s*(?P<words>(?:(?:or|also|and|as|written|spelt|by|sometimes|occasionally|usually|often|[Pp][aā][nṇ][dḍ]its|\([^()‹{]*\))[ ,]*)+)"
    r"-{0,2}\s*\{(?P<script>[^}]*)\}(?: by Pa[ṇn][ḍd]its)?\s*\)?")
ENDED = re.compile(r"(?:[.?!:;]_?|[.?!]?[)\]]|[.?!]['’\"”]|\bll?\. \d+(?: ff?\.)?)$")
NOT_AN_END = re.compile(
    r"(?:^|[\s(\[,;])(?:[Cc]f|[Ii]\.q|e\.g|[Ee]\.g|i\.e|dat|gen|abl|ag|nom|acc|voc|instr|loc|obl|sg|pl|"
    r"[mfn]|c\.g|fem|masc|pres|part|p\.p|impve|fut|perf|opt|emph|viz|esp|genl|usu|Skt|Prs|Ar|H|lit|opp|foll|syn|u\.w)\.$")
ALTERNATIVE = re.compile(r"(?:\bor|\b(?:or|also|and|occasionally|sometimes|usually|often) \([^()]*\)|\band|\bor else|\(or|written|spelt|\bviz\.?|[,(=/+]|called|pronounced|sometimes|also)$")
INTRODUCED = re.compile(r"(?:\b[Ii]n(?: the following,?| the phrases?| phrases like| such phrases as| the compounds?)?:?|\b[Hh]ence,?|\b[Ss]o(?: also)?,?|"
                        r"\b[Ww]hence,?|\b[Ss]imilarly,?|\b[Tt]hus,?|\b[Aa]lso(?: in)?,?|:)$")


# ``hence, ‹nönⁱ-yār› {…} m.``: the comma does not join the word to another one
LEADS_TO = re.compile(r"(?:\b(?:[Hh]ence|[Ww]hence|[Ss]imilarly|[Tt]hus)|\bin the following),$")
REFERS = re.compile(r",? ?(?:i\.\s?q\.|see|the same as)(?= ?‹)")
# ``‹hul 2› in ‹hul haji›``: the word is only known from the phrase that follows
IN_PHRASE = re.compile(rf"-{{0,2}}\s*‹[^›]+›[,.]?{GROUP.pattern}(?:{LABEL.pattern}\s*)*(?:\([^()]*\)\s*)*,? ?in")


@dataclass
class Lemma:
    """A headword, compound or phrase, and the printed text up to the next one."""
    kind: str                       # main, paragraph, joined, phrase, free
    text: str
    start: int = 0                  # bold runs of the article before this lemma


def bold_parts(text: str) -> list[str]:
    """Cut one bold run where a sentence ends in it; ``chüʦᵘ̈ (chë̆ʦᵘ̈) dāl`` stays whole."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[.:;)])\s+(?=[-(]{0,2}\s?[^\W\d_])|(?<=\)\.)(?=[^\W\d_])|(?<=[^\W\d_]\.)(?=-[^\W\d_])", text):
        before = text[start:m.start()]
        if before.endswith(")") and before.count("(") >= before.count(")") and not before.endswith((".)", ". )")):
            continue
        out.append(before)
        start = m.end()
    return out + [text[start:]]


def sentence_splits(items: list[Run]) -> list[Run]:
    """A bold run such as ``tērun. --gaʦhun`` ends one lemma and begins the next."""
    out: list[Run] = []
    for item in items:
        if item.kind != "b":
            out.append(item)
            continue
        for number, part in enumerate(bold_parts(item.text)):
            if number:
                out.append(Run("t", " "))
            lead, body, tail = re.fullmatch(r"(\s*)(.*?)([\s.,;:]*)", part, flags=re.S).groups()
            # an unmatched bracket belongs to the plain text around the word
            while body.endswith(")") and body.count(")") > body.count("("):
                body, tail = body[:-1].rstrip(), ")" + tail
            while body.startswith("(") and body.count("(") > body.count(")"):
                body, lead = body[1:].lstrip(), lead + "("
            inner = re.match(r"[\s.,;:]*$", tail) and re.search(r"[\s.,;:]+$", body)
            if inner:
                body, tail = body[:inner.start()], body[inner.start():] + tail
            pieces = [("t", lead), ("b", body), ("t", tail)]
            tag = item.tag + (f".{number + 1}" if number else "")
            broken = re.fullmatch(r"(.*\S)(\s*\(\s*\??\s*)([^()]*)", body)
            if broken:                                        # ‹bagir (? bögᵘ̈rᵘ̈›)
                pieces[1:2] = [("b", broken[1]), ("t", broken[2]), ("b", broken[3])]
            for kind, text in pieces:
                if text:
                    repeated = kind == "b" and any(r.tag == tag for r in out[-3:])
                    out.append(Run(kind, text, "" if kind != "b" else tag + "'" if repeated else tag))
    merged: list[Run] = []
    for item in out:
        if merged and merged[-1].kind == item.kind == "t":
            merged[-1] = Run("t", merged[-1].text + item.text)
        else:
            merged.append(item)
    return merged


def bracket_depth(text: str, start: int, stop: int) -> int:
    """How many brackets are open at ``stop``; one that the page never closes does not count."""
    open_at: list[int] = []
    position = start
    while position < stop:
        char = text[position]
        if char in "{⟨":
            position = max(position, text.find("}" if char == "{" else "⟩", position))
        elif char in "([":
            open_at.append(position)
        elif char in ")]" and open_at:
            open_at.pop()
        position += 1
    return sum(matching(text, p) > 0 for p in open_at)


SECOND_FORM = re.compile(r"\s*\(or -{0,2}\s*‹[^›]*›\s*\)|\s*,?\s*(?:\(?or(?: \([^()‹]*\))?|also(?: written| spelt)?|,)?\s*-{0,2}\s*‹[^›]*›")
# ``‹hasti-baran›, f. an elephant's stable-door``: a compound of Grierson's own, for which there is no Nāgarī
WITHOUT_SCRIPT = re.compile(rf"(?: \((?:\?|_sic_)\))?,? (?:{LABEL.pattern}\s*)+(?:\([^()‹]*\) )?(?=[a-z'])")
INFINITIVE = re.compile(r"\s*(?:\([^()‹]*\))?\s*,? to [a-z]")


def announced(text: str, end: int) -> str:
    """What follows a bold word that begins an entry: its Sanskrit gloss, or a grammatical label.

    Works cited after the word are passed over: ``‹lŏhlari› {…} (H. vi, 3) or ‹lōlari› {…} (K. 392), adv.``
    """
    first = True
    while True:
        after = GROUP.match(text, end)
        stop = after.end()
        if after.group(0).strip() and text.startswith("(", stop) and is_reference(text[stop + 1:matching(text, stop) - 1]):
            stop = matching(text, stop)
        spot = re.compile(r"\s*,?\s*" if after.group(0).strip() else "").match(text, stop).end()
        gloss = "।" in after.group(0)
        label = bool(LABEL.match(text, after.end()) or LABEL.match(text, spot) or first and REFERS.match(text, after.end()))
        if gloss or label:
            return "both" if gloss and label else "gloss" if gloss else "label"
        if not after.group(0).strip() and WITHOUT_SCRIPT.match(text, end):
            return "label"
        other = SECOND_FORM.match(text, stop)                 # ‹x› {…} or ‹y› {… । …} m.
        if not other or (other.group(0).strip().startswith(("‹", "-")) and not after.group(0).strip()):
            return ""
        end, first = other.end(), False


def cut(text: str) -> list[Lemma]:
    """Find where each lemma of one article begins."""
    starts: list[tuple[int, str]] = []
    begin = 0
    for match in BOLD.finditer(text):
        if not starts:
            starts.append((0, "main"))
            continue
        before = text[begin:match.start()]
        dash = re.search(r"(-{1,2})\s*$", before)
        own = re.match(r"-{1,2}", match.group(1))
        context = before[:dash.start()].rstrip() if dash else before.rstrip()
        strong = announced(text, match.end())
        position = match.start() - (len(before) - dash.start() if dash else 0)
        depth = bracket_depth(text, begin, match.start())
        kind = None
        if context.endswith("¶"):
            kind, position = "paragraph", match.start()
        elif depth and strong not in ("gloss", "both"):
            continue
        elif ALTERNATIVE.search(context) and not context.endswith(":") and not (strong and LEADS_TO.search(context)):
            continue
        else:
            ended = bool(ENDED.search(context)) and not NOT_AN_END.search(context)
            introduced = bool(INTRODUCED.search(re.sub(r"[-\s]+$", "", context)))
            if dash or own:
                long = (own or dash).group(0).strip() == "--"
                native = GROUP.match(text, match.end())
                infinitive = long and native.group(0).strip() and INFINITIVE.match(text, native.end())
                named = native.group(0).strip() and re.compile(r"N\. of\b").match(text, native.end())       # in --‹kadᵃl› {…} N. of a bridge
                if (ended and (strong or infinitive or not context.endswith((";", ")")))) or (introduced and (strong or named)) or strong == "both":
                    kind = "phrase" if long else "joined"
            elif strong and (ended or introduced):
                kind = "free"
            elif IN_PHRASE.fullmatch(context) and not bracket_depth(context, 0, len(context)):
                kind = "free"
        if kind:
            starts.append((position, kind))
            begin = position
    out = []
    for number, (position, kind) in enumerate(starts):
        end = starts[number + 1][0] if number + 1 < len(starts) else len(text)
        piece = text[position:end].strip()
        out.append(Lemma(kind, re.sub(r"\s*¶$", "", piece), text[:position].count("‹")))
    return out


# ------------------------------------------------------------------------ reading one lemma

GENDER = {"m.": "m", "f.": "f", "masc.": "m", "fem.": "f", "n.": "n"}
NUMBER = {"sg.": "sg", "sing.": "sg", "pl.": "pl", "plur.": "pl"}
CASE = {"nom.": "nom", "acc.": "acc", "dat.": "dat", "ag.": "erg", "abl.": "abl", "gen.": "gen",
        "voc.": "voc", "loc.": "loc", "instr.": "instr", "obl.": "obl"}
JOINER = re.compile(
    r"(?:or(?: \([^()]*\))?(?: (?:sometimes|occasionally|incorrectly|vulgarly|more correctly|better|usually|often|even|less correctly)(?: \([^()]*\))?)?"
    r"|and(?: also)?|(?:but )?(?:(?:also|sometimes|often|usually|generally|frequently|or|more correctly|incorrectly|occasionally|commonly)"
    r"(?: \([^()]*\))?,? )+(?:written|spelt|pronounced|spelled)(?: by Pa[ṇn][ḍd]its)?|also(?: written| spelt)?(?: \([^()]*\))?|written|spelt)\s*(?=-{0,2}\s*‹)")


# two spellings set side by side: ‹rahmat› ⟨رحمت⟩ ‹rahᵃmath› {रह्मथ्} m.
BESIDE_IT = re.compile(rf"‹[^›]*›\s*(?:{SCRIPT}|{PERSIAN})?,?\s*(?:q\.\s?v\.\s*)?(?:{LABEL.pattern}|or\s*‹)")


@dataclass
class Form:
    roman: str
    native: str = ""
    number: str = ""                 # printed homonym number
    labels: list[str] = field(default_factory=list)
    mark: str = ""                   # ``-`` or ``--`` printed before it
    run: int = 0                     # which bold run of the lemma it stands in
    tag: str = ""                    # stable part of its key


@dataclass
class Entry:
    """The parts of one lemma."""
    forms: list[Form] = field(default_factory=list)
    inflections: list[Form] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    persian: list[tuple[int, str]] = field(default_factory=list)      # (bold run it follows, word)
    sanskrit: str = ""
    brackets: list[str] = field(default_factory=list)
    scripts: list[str] = field(default_factory=list)          # further Nāgarī spellings
    relation: tuple[str, str] | None = None                   # (sg. dat. of/poet. for …, printed target)
    definition: str = ""
    flags: list[str] = field(default_factory=list)


def printed_forms(value: str, mark: str = "", run: int = 0) -> list[Form]:
    """``hairān, hörān`` and ``sika 1``: one Form per printed word, homonym numbers apart."""
    own = re.match(r"\s*(-{1,2})\s*(?=\S)", value)
    if own:
        mark, value = own.group(1), value[own.end():]
    out = []
    for part in re.split(r"\s*,\s*(?![^()]*\))", value.strip()):
        part = part.strip(" .;:")
        if not part:
            continue
        if out and re.fullmatch(r"\d+", part):                # ‹aṭa 2, 3›
            out[-1].number = f"{out[-1].number}, {part}".strip(", ")
            continue
        part = re.sub(r"(?<=\D)\s\d(?=\s\(?\w)", "", part)      # ‹danḍa 1 (ḍanḍa) barun›
        number = re.fullmatch(r"(.*?\D)\s*((?:\d+)(?:\s*(?:and|or|-)\s*\d+)*)", part)
        form = Form(number.group(1).strip(), number=number.group(2)) if number else Form(part)
        dashed = re.match(r"-{1,2}(?=\S)", form.roman) if out else None
        form.mark, form.run = dashed.group(0) if dashed else mark if not out or mark else "", run
        form.roman = form.roman[dashed.end():] if dashed else form.roman
        form.tag = f"+{len(out)}" if out else ""
        out.append(form)
    return out


def set_native(forms: list[Form], value: str, earlier: list[Form] = ()) -> None:
    """Give a Nāgarī spelling to the form that it spells; ``earlier``: the lemma's other forms."""
    value = re.sub(r"^-+\s*", "-", value.strip(" ,;"))
    if not value or not forms:
        return
    parts = [p.strip() for p in value.split(",") if p.strip(" -")]
    empty = [f for f in forms if not f.native]
    everything = [f for f in earlier if not f.native and not any(f is x for x in empty)] + empty
    for targets in (empty, everything):
        if len(parts) > 1 and len(parts) == len(targets):      # ‹ös› or ‹ösᵘ̈ 2› {आ॑स्, आ॑सू॒}
            for target, part in zip(targets, parts):
                target.native = part
            return
    if everything:                                            # ‹baca 1› or ‹bacĕ 1› {बच}: mostly the last one
        ranked = [(apart(f.roman, value), -number, f) for number, f in enumerate(everything)]
        best = min(ranked, key=lambda x: x[:2])
        (best[2] if best[0] + 1 < ranked[-1][0] or not empty else empty[-1]).native = value


INLINE_CITATION = (r"(?:\((?:see )?(?:Gr\.Gr|Gr\.M|K\.Pr|L\.V|Rām|Śiv|Siv|YZ|El|H|K|W|L)\.?[^()‹{]*\)|(?:Gr\.Gr|Gr\.M|K\.Pr|L\.V|Rām|Śiv|Siv|YZ|H)\.? "
                   r"[\divxlc][\divxlc, -]*(?=[;,.)]|$)|of (?:El|W|L|K|YZ)\.(?: \d[\d, -]*)?(?: and (?:El|W|L)\.)?)")


def inflected(inner: str, loose: bool = False) -> tuple[list[Form], str]:
    """Forms of a bracket such as ``sg. dat. ‹x› {…}, ag. ‹y› {…}; f. ‹z› {…}``, and what is left."""
    pattern = re.compile(
        r"\s*(?:(?P<verb>(?:[123](?:st|nd|rd|\.)?\s*)?p\.\s?p\.|(?:perf|past|conj|freq|pres|fut)\.?\s+part\.|impve\.|fut\.(?: pass\. part\.)?|aor\.|inf\.)"
        r"|(?P<gender>(?:masc|fem|[mfn])\.)|(?P<number>(?:sg|pl|sing|plur)\.)"
        r"|(?P<case>(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\.)"
        r"|(?P<dash>-{0,2})\s*‹(?P<bold>[^›]*)›|-{0,2}\s*\{(?P<native>[^}]*)\}"
        r"|(?P<style>(?:poet|vill|obs|vulg|m\.\s?c)\.)"
        r"|(?P<word>or|and|also|but|usually|written|spelt|sometimes|often|the|is|its|for both|so on|(?:as )?(?:subst|adj|adv)\.|q\.\s?v\.|irreg\.|c\.\s?g\.|"
        r"(?:with )?suff\. of indef\. art\.|etc\.|m\.c\.|in comp\.)(?!\w)"
        r"|(?P<cited>\((?:usually|rarely|rare|often)\)|%s)"
        r"|(?P<mark>[,;.:?=]|\(\?\))|(?P<bare>-{0,2}[^\s(){}‹›,;.]{2,})(?=\s*-{0,2}\s*\{))" % INLINE_CITATION)
    out: list[Form] = []
    labels: list[str] = []
    inherited: list[str] = []
    fresh, noun = True, False
    position = 0
    while position < len(inner):
        match = pattern.match(inner, position)
        if not match and loose:                               # skip to the next label or form
            following = re.compile(r"[\s;(]").search(inner, position + 1)
            if not following:
                break
            position, labels, fresh = following.start(), [], True
            inherited = []
            continue
        if not match:
            break
        kind = match.lastgroup
        value = match.group(kind)
        dash, run = match["dash"] or "", inner[: match.start(kind)].count("‹")
        if kind == "bare":                                    # (f. -küvᵘ̈ {-क॑वू॒}): not set in bold type
            kind, dash, value = "bold", re.match("-*", value)[0], roman(value.lstrip("-"))
        if kind in {"verb", "gender", "number", "case", "style"}:
            if not fresh:
                previous, labels, fresh = labels, [], True
                inherited = previous
            elif not labels:
                inherited = []
            labels.append(re.sub(r"\s+", " ", value))
        elif kind == "bold":
            if fresh and out:
                labels = inherit(inherited, labels)
            fresh = False
            for form in printed_forms(value, dash, run):
                form.labels = labels + ["subst."] * noun
                form.tag += "+t" if match["bare"] else ""
                if re.search(r"[^\W\d_]", form.roman):          # ‹f. as in 1› names no form
                    out.append(form)
        elif kind == "native":
            if out:
                set_native([f for f in out if f.labels == out[-1].labels], value)
        elif re.fullmatch(r"as (?:subst|adj|adv)\.", value):   # adj. (as subst., f. ‹waṭaladiñ›)
            noun = "subst" in value
        position = match.end()
    return out, inner[position:].strip()


def inherit(previous: list[str], labels: list[str]) -> list[str]:
    """``sg. dat. x, ag. y``: the second label keeps the number of the first."""
    if labels and all(re.fullmatch(r"(?:poet|vill|obs|vulg|m\.\s?c)\.", x) for x in labels):
        return previous + labels                              # pres. part. ‹gaʦhān›, poet. ‹gaʦhan›
    if any(re.search(r"p\.\s?p\.|part\.|impve|fut|aor|inf", x) for x in labels):
        return labels
    has = lambda table, items: [x for x in items if x in table]
    kept = []
    if has(CASE, labels) and not has(NUMBER, labels) and not has(GENDER, labels):
        kept = has(GENDER, previous) + has(NUMBER, previous)
    elif has(NUMBER, labels) and not has(GENDER, labels):
        kept = has(GENDER, previous)
    participle = [x for x in previous if re.search(r"p\.\s?p\.|part\.", x)]      # 1 p.p. ‹tyozᵘ›, f. ‹të̆zᵘ̈›
    return (participle if not has(CASE, labels) else []) + kept + labels


def read_lemma(text: str) -> Entry:
    entry = Entry()
    position = 0
    joined = True                    # a bold run may start (another) printed form here
    mark = pending = ""
    current: list[Form] = []
    while position < len(text):
        rest = text[position:]
        if rest[0] in " ,":
            position += 1
            continue
        stray = entry.forms and not entry.labels and re.match(
            rf"etc\.,?|;\s*(?=also (?:written|spelt)\b)|q\.\s?v\.,?(?=\s*{LABEL.pattern})|[):.](?=\s*(?:{LABEL.pattern}|\{{))", rest)
        if stray:
            position += stray.end()
            continue
        second = entry.forms and ALSO_SCRIPT.match(rest)
        if second and re.search(r"\b(?:or|also|written|spelt)\b", second["words"]):
            script, _, sanskrit = part_bar(entry.forms[-1].roman, second["script"])
            if entry.labels:                                  # m. or {उच्छ्वसितचर्मा} adj.: the Paṇḍits' gloss
                script, sanskrit = "", " ".join(filter(None, [script.strip(), sanskrit.strip()]))
            script = script.strip(" -")
            following = text[position + second.end():].lstrip()
            if script and following.startswith("‹"):          # ‹anam› {अनम्} or {अनुम्} ‹anum›
                pending, joined = script, True
            elif script and len(entry.forms) > 1 and entry.forms[-1].native and not entry.forms[-2].native:
                entry.forms[-2].native, entry.forms[-1].native = entry.forms[-1].native, script
            elif script and not entry.forms[-1].native:
                entry.forms[-1].native = script
            elif script:
                entry.scripts.append(script)
            if sanskrit.strip():
                entry.sanskrit = " ".join(filter(None, [entry.sanskrit, sanskrit.strip()]))
            position += second.end()
            continue
        related = entry.forms and RELATION.match(rest)
        if related and rest[0] == "(" and re.match(r",? ?see\b", rest[related.end():]) and ")" not in related["tail"]:
            related = None                                    # (for ‹atiy 1› see ‹ati›): where the other homonym stands
        if related and not entry.relation:
            entry.relation = related_word(related)
            verb = re.match(r"conj\. ?[123]\b", related["what"])          # conj. 1, causal of ‹ʦhĕnun›
            if verb:
                entry.labels.append(verb[0])
            position += related.end()
            if rest.startswith("(") and ")" not in related["tail"]:
                end = matching(text, position - related.end())
                position = max(position, end)
            continue
        if not entry.forms and "‹" in rest and rest[0] != "‹" and not rest.startswith("-"):
            position += rest.index("‹")                       # a stray mark before the first word
            continue
        loan = re.match(r"(?P<doubt>\?\s*)?(?P<how>=|cf\.)\s*⟨(?P<word>[^⟩]*)⟩", rest)
        if loan:
            entry.persian.append((text[:position].count("‹"),
                                  ("? " if loan["doubt"] else "") + ("cf. " if loan["how"] == "cf." else "") + loan["word"].strip()))
            position += loan.end()
            continue
        dash = re.match(r"-{1,2}\s*(?=[‹{⟨])", rest)
        if dash:
            mark = dash.group(0).strip() if rest[dash.end()] == "‹" else ""
            position += dash.end()
            continue
        if rest[0] == "‹":
            comma = bool(re.search(r"[,]\s*(?:-{1,2}\s*)?$", text[:position])) and not entry.labels
            beside = not (entry.labels or entry.relation) and BESIDE_IT.match(rest)
            if beside and entry.sanskrit and "v." not in beside[0]:      # ‹ohᵘryundᵘ› {…। किंचिद्दूरे} ‹yohuryundᵘ›, q.v. adv.
                beside = None
            if entry.forms and not (joined or beside or (comma and re.match(r"‹[^›]*›[,.]?\s*-{0,2}\s*\{", rest))):
                break
            end = rest.index("›")
            if current and re.fullmatch(r"[\d,\s]+", rest[1:end]):      # ‹kāri-pȧtⁱ 1› and ‹2›
                current[-1].number = f"{current[-1].number}, {rest[1:end].strip()}".strip(", ")
                position += end + 1
                joined = False
                continue
            current = printed_forms(rest[1:end], mark, text[:position + 1].count("‹"))
            if pending and current:
                current[0].native, pending = pending, ""
            mark = ""
            entry.forms += current
            joined = False
            position += end + 1
            if re.match(r"[.;:]", text[position:position + 1]):
                position += 1
            continue
        if rest[0] == "{":
            end = rest.index("}")
            named = current or entry.forms
            native, bar, sanskrit = part_bar(named[0].roman if named else "", rest[1:end])
            set_native(named, native.rstrip(" -"), entry.forms)
            if bar:
                entry.sanskrit = " ".join(filter(None, [entry.sanskrit, sanskrit.strip()]))
            elif not entry.forms:
                entry.flags.append("nagari-before-form")
            position += end + 1
            continue
        if rest[0] == "⟨":
            end = rest.index("⟩")
            entry.persian.append((text[:position].count("‹"), rest[1:end].strip()))
            position += end + 1
            continue
        explained = entry.forms and re.match(r"-{0,2}\s*\(\{([^}]*)\}-?\)\s*\{([^}]*)\}", rest)
        if explained:                                         # -({उपलक्षित}-){जीवनः}
            entry.sanskrit = " ".join(filter(None, [entry.sanskrit, *explained.groups()]))
            position += explained.end()
            continue
        if rest[0] in "([":
            end = matching(text, position)
            if end < 0 and rest[0] == "[" and "]" in rest:
                entry.flags.append("unclosed-bracket")
                end = position + rest.index("]") + 1
            if end < 0:
                entry.flags.append("unclosed-bracket")
                loan = re.match(r"\(\s*(?:=|cf\.)?\s*⟨([^⟩]*)⟩", rest)
                words, left = inflected(rest[1:])
                words = [w for w in words if w.labels]
                if not loan and not words:
                    break
                for word in words:
                    word.run += text[:position].count("‹")
                entry.inflections += words
                if loan:
                    entry.persian.append((text[:position].count("‹"), loan[1].strip()))
                position = position + loan.end() if loan else len(text) - len(left)
                continue
            inner = text[position + 1:end - 1].strip()
            if inner == "?" and not entry.labels:
                entry.brackets.append(inner)
                joined = joined or bool(re.search(r",\s*$", text[:position]))
                position = end
                continue
            if re.fullmatch(r"-{0,2}\s*\{[^}]*\}", inner):      # [{ष्ट्}], a spelling of the last letters
                entry.brackets.append(inner)
                position = end
                continue
            if LABEL.match(inner) and re.fullmatch(rf"(?:{LABEL.pattern}[\s,;]*)+", inner):      # (sg. dat.)
                entry.labels += [re.sub(r"\s+", " ", m[0]) for m in LABEL.finditer(inner)]
                position = end
                continue
            if re.fullmatch(r"[^‹{]*?\b(?:as|like) (?:in|ab)\b\.?[^{]*|(?:sg\. dat|pl\. dat|f)\.?\s*\?", inner):
                entry.brackets.append(inner)                  # (f. as in ‹1›)
                position = end
                continue
            use = re.fullmatch(r"(?:often )?(-{0,2})\s*‹([^›]*)›\s*(?:-{0,2}\{([^}]*)\})?,?\s*(m\.\s?c\.|poet\.|vill\.|obs\.|vulg\.)", inner)
            if use and not entry.labels:                      # (‹ʦandram›, m.c.)
                extra = printed_forms(use[2], use[1], text[:position].count("‹") + 1)
                set_native(extra, (use[3] or "").partition("।")[0])
                for form in extra:
                    form.labels.append(use[4])
                entry.forms += extra
                position = end
                continue
            persian = re.fullmatch(r"(\?\s*)?(=|cf\.|for|from|i\.q\.|corruption of)?\s*(?:Prs\.|Ar\.)?\s*⟨([^⟩]*)⟩\s*[.,]?", inner)
            if persian:
                sign = "" if persian.group(2) in (None, "=", "for") and not persian.group(1) else \
                    ("? " if persian.group(1) else "") + ("cf. " if persian.group(2) == "cf." else "")
                entry.persian.append((text[:position].count("‹"), sign + persian.group(3).strip()))
                position = end
                continue
            used = re.match(r"(?:\?\s*)?(?:poet|vill|obs|vulg|obsc|rare)\b\.?", inner)
            if used and not entry.labels and not re.search(r"‹[^›]*›(?!\s*\{)", inner):
                entry.brackets.append(inner)                  # ‹lukh 2› (vill.) or ‹lūkh 1›
                for m in re.finditer(r"(?:spelt|written) ‹([^›]*)›\s*\{([^}]*)\}", inner):
                    extra = printed_forms(m[1], "", text[:position].count("‹") + inner[:m.start(1)].count("‹"))
                    set_native(extra, m[2])
                    entry.forms += extra
                joined = joined or not text[end:].lstrip().startswith("‹")
                position = end
                continue
            words, left = inflected(inner, loose=text[position] == "[")
            for word in words:
                word.run += text[:position].count("‹")
            if text[position] == "[" and "‹" in inner:
                entry.inflections += [w for w in words if w.labels]
                entry.brackets.append(inner)
                position = end
                continue
            labelled = [w for w in words if w.labels]
            variants = JOINER.match(inner)
            if labelled and not variants:
                entry.inflections += labelled
                if left:
                    entry.brackets.append(left)
                position = end
                continue
            if variants or re.match(r"-{0,2}\s*‹[^›]*›\s*-{0,2}\s*\{[^}]*\}$", inner):
                inner = re.split(r",? (?:see\b|cf\.)", inner)[0]        # often spelt ‹kōcĕ 1› {कोच्य}, see art. ‹C›
                found = [m for m in re.finditer(r"(-{0,2})\s*‹([^›]*)›[,.]?\s*(?:-{0,2}\s*\{([^}]*)\})?", inner)]
                for m in found:
                    extra = printed_forms(m.group(2), m.group(1), text[:position].count("‹") + inner[:m.start(2)].count("‹"))
                    if m.group(3):
                        set_native(extra, m.group(3).partition("।")[0].strip(" -"))
                    entry.forms += extra
                position = end
                continue
            if entry.labels or entry.sanskrit or entry.forms:
                if not is_reference(inner) and not re.match(r"for \*?-{0,2}\s*‹|\?|for gend|q\.\s?v|_sic_|i\.\s?e\.|(?:Pa[ṇn][ḍd]its|Hindūs|Musalmāns)\b", inner):
                    break                                # a bracket that belongs to the definition
            entry.brackets.append(inner)
            position = end
            continue
        article = entry.labels and re.match(r"with (?:the )?suff\. of indef\. art\.,?\s*‹[^›]*›\s*(?:\{[^}]*\})?\s*\)?", rest)
        if article:
            position += article.end()
            continue
        used = entry.forms and (entry.relation or not entry.labels) and re.match(
            r"(?:used |also used )?as (?:an? )?((?:adj|adv|subst|postpos|interj|conjnct|prep|pron)\.),?(?! (?:in|of|for)\b)", rest)
        if used:                                              # p.p. of ‹marun›, q.v. used as adj. (f. ‹mŏyĕ›), dead
            entry.labels.append(used[1])
            position += used.end()
            continue
        only = entry.labels and re.match(r"only (?=(?:[mf]|pl|sg)\.(?:,|\s*$|\s+[a-z(]))", rest)
        if only:                                              # adj. only f., pregnant
            position += only.end()
            continue
        joiner = JOINER.match(rest)
        if joiner:
            joined = True
            position += joiner.end()
            continue
        label = LABEL.match(rest)
        if label:
            entry.labels.append(re.sub(r"\s+", " ", label.group(0)))
            if current:
                current[-1].labels.append(entry.labels[-1])
            position += label.end()
            continue
        linked = re.match(r"(?:and(?: also)?|or|&)\s+(?:\([^()‹{]*\)\s+)?(?=(?:\?\s*)?%s)" % LABEL.pattern, rest)
        if linked:
            position += linked.end()
            continue
        break
    entry.definition = text[position:].strip()
    return entry
