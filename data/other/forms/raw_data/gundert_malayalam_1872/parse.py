"""Take Gundert's articles apart: the word, his labels, its origin, the meanings, and what follows them.

The input is the one-line form of ``extract.simplify``: ⟨Malayalam⟩, ⟦romanisation⟧ and ¶ before each indented
paragraph. A paragraph opens with the word it explains. Then come languages, origin and labels in no
fixed order, then the meanings, each followed by quotations with their translations. A meaning ends
where its first quotation begins, so the English after a quotation is never taken for a meaning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from english import adjectives
from labels import AUTHORITY, GRAMMATICAL, LANGUAGE, LANGUAGES, MARK, REGION, REGIONS, USAGE, USE, WORK, WORKS, alternatives
from words import aksharas, joined as rejoined, variant

M = r"⟨[^⟩]*⟩"
CLASS = (r"[Dd]en\.? ?V|[Ff]req\.? ?V|desid\.? ?V|def\.? ?V|auxV|act\. ?V|fin\. ?v|Neg\. ?V|VN|2n?d\.? CV|double CV|CV|cv|C\. ?V|a\. ?v|v\. ?a|n\. ?v|v\. ?n|v\. ?t|v\. ?i|part\. ?pass"
         r"|part\. Pass|pass\. ?part|past ?part|part\. ?fut|part\. ?past|[Aa]dj\. ?part\. ?past|[Aa]dj\. ?part|[Aa]dv\. ?part|part|Part|p\. ?p|Inf|Neg|neg|Cond|Imper|Imp|fut|Fut|2nd fut|pl|plur|Plur|fem"
         r"|f(?!\. i\.)|m|n|Neuter|Neutr|neuter|neutr|[Aa]bstr\.? ?N|abstrN|adv|adj|Voc|Loc|Acc|Dat|Gen|Instr|Superl|Compar|Compr|dimin|[Ff]req|desid|intens|Caus|caus|mod|V\. P|Old forms?|Pos|Opt|Concessive|Concessional")
GROUP = r"(?:[Hh]ence|Cpds?|Compds|Comp|[Kk]inds|Deriv|Der|Derivatives|Phrases|So|Deriv\. & Comp|With Nouns)\b(?! [A-Z]\.)[^⟨(:]{0,30}?:|(?:Cpds?|Compds|Comp|Deriv|Der|Deriv\. & Comp)\.|(?:[Hh]ence|[Kk]inds|also|Also)(?=\s?⟨)"
PREFIX = re.compile(rf"\s*—?\s*(?:(?:{GROUP})|(?:(?:{CLASS})\.?(?=[\s⟨(,])[\s,]*(?:(?:&|and|or) (?:{CLASS})\.)?\s*(?:(?:I{{1,3}}|IV)\.?(?=\s?[⟨(]))?(?:1\.(?=\s?⟨[^⟩ ]*⟩))?[:,]?)"
                    rf"|(?:I{{1,3}}|IV)\.?(?=\s?(?:[⟨(]|{CLASS}|also)))\s*")
CONTINUES = re.compile(rf"\s*[,.]?\s*(?!{GROUP}|(?:{CLASS})\b\.?)(?:\d\.(?! ?⟨[^⟩ ]*⟩ [a-z])|—?[a-z\"\[]|[A-Z][a-z]+ (?:is|are)\b|\((?!⟨|(?:I{{1,3}}|IV)\. ?⟨)[^()]*\)[.;:]|(?:To|Often|With|I(?!\.)|Also|If|The|In)\b|N\. pr\.|\d \d \d)")
WAYS = (r"=|i\. ?q\.|id\.? ?=|see(?: also| under)?|contr\.(?: fr\.| of)?|vu\. for|instead of|more correctly|the same as|same as|short for|corr(?:upt)?\. (?:of|fr\.)|corruption of"
        r"|(?:[A-Za-z]+\. ){1,2}(?:case )?of")
HOMONYM = r"(?:\s?\(?(?:I{2,3}|IV)\b\)?[.,]*|\s?\(?I\b(?=[.,)]|$)\)?[.,]*)"                       # ``= X II.``: the second word X of the dictionary
FIGURES = r"(?:\s?\(?[1-9]\)?(?:\s?(?:[,&]|\.(?=\s?\d\b))\s?[1-9]\b)*\b\.?(?![\d/½¼¾]| ?[a-z]))"               # ``= X 2.``: the second sense of X
SENSES = rf"(?:{HOMONYM}{FIGURES}?|{FIGURES})"
PAGE = r"(?:,?\s?(?:p\. ?)?\d{2,4}\b\.?(?!,?\d| ?[a-z°]))"                                      # ``= X 353.``: the page on which X stands
REFER = re.compile(rf"({WAYS})\s*((?:(?:I{{1,3}}|IV)\. ?)?(?:Tdbh\.?,? ?|S\. ?|T\. ?|C\. ?)?{M}(?:\s?(?:,|&|or|and)\s?{M})*|prec\.|foll\.)({SENSES})?{PAGE}?(?:,? ?q\. v\.)?")
ORIGIN = re.compile(rf"(?:prh\.?|prob\.|perh\.)?\s*(?:fr\.|from|√ ?(?:of)?|Tdbh\.?[,;]?(?: of| fr\.)?|der\. fr\.)\s*({M}(?:\s?(?:,|&|or|and)\s?{M})*|prec\.|foll\.|preceding|√ ?{M})")
SENSE = re.compile(r"(?<![\w(/½¼¾,–—-])(?<!\d )(\d)(?:\.(?=\D|$)|(?=\s=\s?⟨))")
CITED = re.compile(rf"{MARK}(?:{alternatives(WORKS)}) $")                                       # Bhr 1.: the first book of the Bhāratam
ROMAN = re.compile(r"(?:see )?(?:I{1,3}|IV|V)?[.,]?\s*[\d, &.—-]*\.?|sic\.?|\?")
CONNECT = re.compile(r"(?:^|[\s(])(?:of|the|a|an|in|on|to|with|for|by|as|and|or|like|called|than|no|one|two|from|his|her|its|their|other|any|some|between"
                     r"|under|into|at|over|against|before|after|without|named|containing|through|using|being|is|are|&|\d+|1/\d+)$")
ETYMOLOGICAL = re.compile(rf"√|\bfr\.|\bfrom ⟨|\bprh\.|\bprob\.|\bprec\.|\bfoll\.|\bsee\b|\bcomp\.|\bcfr\.|\bopp\.|\bi\. ?q\.|=|(?<![\w.])(?:{'|'.join(LANGUAGES)})\.|\b[54]\.")
HOW = re.compile(r"(=|\bsee also|\bsee|\bopp\.(?: to)?|\bcomp\.|\bcfr\.|\bi\. ?q\.|\bq\. ?v\.|\bcontr\. fr\.|\bcompare|\blike|\bas|\bsuch as)(?:\s*((?:I{1,3}|IV)\.))?$")
PAST = set("ന്നു ന്തു ത്തു ട്ടു ച്ചു ക്കി ങ്ങി ഞ്ഞു ണ്ടു ഞ്ചു മ്പി റ്റു ണ്ണു തു ഞ്ഞി യ്തു യ്തി ഴ്ന്നു ഴ്ത്തി ർന്നു ർത്തു ന്നി ന്തി ത്തി ട്ടി റ്റി പ്പി മ്മി ല്ലി ള്ളി ണ്ടി ണ്ണി ഞ്ചി ച്ചി യി വി രി റി ലി ളി ഴി ടി "
           "ണി കി തി നി മി ശി സി പി ഞി ണു റു നു ടു കു ഴ്ന്തു ർന്തു ർച്ചു ർക്കി ല്കി ൽകി ഴുതു ർത്തി ർന്നി ല്തു ൽത്തു യ്ന്തു യ്ന്നു യ്ത്തു യ്ച്ചു ഴ്ചു ഴ്ച്ചു ൾന്നു ർപ്പി ൽപ്പി ൾത്തി ഴ്ക്കി".split())


FURTHER = re.compile(rf"\s*((?:(?:and|or|also|&|better|rather|often|commonly|usually|properly|correctly|more correctly|[A-Za-z]+\d?\.)[\s,]*)+)((?:{M}\s*—?\s*(?:,|&|or|and)?\s*)+)[\s.?]*(?:q\. ?v\.)?")
UNMARKED = re.compile(r"\s*([^\s⟨⟩⟦⟧(.]+)[\s,]+(?=(?:a?[TMC]|T[eu]|S|Ar|P|H|5|4|Port|Tdbh|E)\b\.?,?\s)")


BESIDE = re.compile(r"\.?\s*⟨([^⟩ .=',]+(?:, [^⟩ .=',]+)*)⟩(?!\s*(?:q\. ?v\.|[1-36-9]))")
KIND = {**dict.fromkeys(("m", "masc", "f", "fem", "n", "neut", "pl", "plur"), "gender"), **dict.fromkeys(REGIONS, "place"), **dict.fromkeys(USAGE, "use")}      # labels that single forms carry
DONORS = {"Ar", "P", "H", "Hind", "Dakh", "Port", "Syr", "Turk", "Heb", "Hebr", "Dutch", "Fr", "Mahr", "Malay", "Beng", "Guz", "Pers"}


@dataclass
class Sense:
    number: str
    text: str                                              # everything printed under this number
    meaning: str = ""
    labels: list[str] = field(default_factory=list)        # what the meaning carries: regions, use, grammar
    sources: list[str] = field(default_factory=list)
    refers: list[tuple[str, str]] = field(default_factory=list)       # ("=", "⟨word⟩")
    remarks: list[str] = field(default_factory=list)       # brackets with an origin or a reference
    also: list[tuple[str, str]] = field(default_factory=list)         # further forms: (label or "also", form)
    literal: str = ""
    rest: str = ""                                         # from the first quotation on
    places: list[tuple[str, str, str]] = field(default_factory=list)       # what a region or a label of use belongs to: (label, kind, text), see ``place``


@dataclass
class Paragraph:
    text: str
    prefix: str = ""
    forms: list[str] = field(default_factory=list)
    first: list[str] = field(default_factory=list)         # labels of the first form alone: ``⟨X⟩ m., ⟨Y⟩ f.``
    more: list[tuple[str, str]] = field(default_factory=list)         # further forms: (label or "—", form)
    phrase: str = ""                                       # quotation that DSAL joined to the opening word
    ending: str = ""
    roman: list[str] = field(default_factory=list)
    donor: str = ""                                        # the word of the donor language in Latin letters: ``H. ⟦pankhā⟧``
    languages: list[str] = field(default_factory=list)
    origin: list[str] = field(default_factory=list)
    literal: str = ""
    labels: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    refers: list[tuple[str, str]] = field(default_factory=list)
    parent_sense: str = ""
    also: list[tuple[str, str]] = field(default_factory=list)         # further forms in brackets
    senses: list[Sense] = field(default_factory=list)


def bracket(text: str, start: int) -> int:
    """Where the bracket that opens at ``start`` ends, or ``start`` when DSAL left it unclosed."""
    depth, closes = 0, {"(": ")", "[": "]"}[text[start]]
    for i in range(start, min(len(text), start + 400)):
        if text[i] == text[start]:
            depth += 1
        elif text[i] == closes:
            depth -= 1
            if not depth:
                return i + 1
    return start


MEDICAL = re.compile(r"a\.? ?med\b\.?(?! ?(?:against|for|in|kind|mineral|measures?|to)\b)")         # the ancient medical treatises, beside "a med. against cough"


def label(text: str, i: int):
    """(kind, value, end) of the abbreviation at ``i``."""
    if i and re.match(r"[\w.̀-ͯ]", text[i - 1]):
        return None
    treatises = MEDICAL.match(text, i)
    if treatises:
        return "source", "a med", treatises.end()
    for kind, pattern in (("grammar", GRAMMATICAL), ("language", LANGUAGE), ("region", REGION), ("use", USE),
                          ("source", AUTHORITY), ("source", WORK)):
        match = pattern.match(text, i)
        if match:
            value = " ".join(match.group(match.lastindex).replace(".", ". ").split())
            return kind, value.lower() if kind == "use" and value.lower() in USAGE else value, match.end()
    return None


def lead(text: str) -> tuple[list[str], str, list[tuple[str, str]], str]:
    """The words that open a paragraph, the ending of the past tense printed after a verb, "= word", and a quotation.

    A word that is printed without its beginning keeps the dash that stands for it: ``കടപ്പാശി, — പായൽ``.
    """
    text, _, equal = text.partition("=")
    text, colon, phrase = text.partition(": ")
    if colon and len(text.split()) > 1:                    # the colon belongs to a quotation
        text, phrase = f"{text}: {phrase}", ""
    words, ending = [], ""
    for part in re.split(r"\s*[,&;]\s*|(?<=\S)\s*(?=[—–])", text.strip()):
        dash = "—" if re.match(r"\s*[—–]", part) else ""
        part = re.sub("(?<!്)ന്$", "ൻ", part.strip(" .:-—–?")).replace("൦", "ം")     # DSAL's typing of the finals
        if part:
            words.append(dash + part)
    if len(words) > 1 and words[-1].strip("—") in PAST and re.search("ക$", words[0]):
        ending = words.pop().strip("—")
    elif len(words) == 1 and " " in words[0]:
        first, last = words[0].rsplit(" ", 1)
        if " " not in first and last in PAST and re.search("ക$", first):
            words, ending = [first], last
    return words, ending, [("=", f"⟨{equal.strip()}⟩")] if equal.strip() else [], phrase


def numbers(text: str) -> str:
    """``II., 1. 2.`` as "II 1,2": which word of that spelling, which of its senses."""
    roman = re.search(r"IV|I{1,3}", text)
    return " ".join(filter(None, (roman and roman.group(0), ",".join(re.findall(r"\d", text)))))


def skip(text: str, i: int, chars: str) -> int:
    while i < len(text) and text[i] in chars:
        i += 1
    return i


def paragraphs(article: str) -> dict[int, str]:
    """The paragraphs of an article by their number; one that only goes on with the last, marked ~ or known by its beginning, joins it."""
    out, last = {}, 0
    for number, text in enumerate(article.split("¶")):
        if number and (text.startswith("~") or CONTINUES.match(text)):
            out[last] = f"{out[last].rstrip()} {text.lstrip('~').strip()}"
        else:
            out[number], last = text.strip(), number
    return out


INSIDE = re.compile(r"(?:^\(?|(?<=[\s,]))(Ar|A|P|H|Port|E|S)\.\s*")                              # ``⟦P. kamān⟧``: the label among the Latin letters


def read(text: str, head: bool = False) -> Paragraph:
    """One paragraph; ``head`` for the opening one of an article."""
    p = _read(text, head)
    for roman in p.roman:
        inside = [{"A": "Ar"}.get(name, name) for name in INSIDE.findall(roman)]
        before = {name for name in LANGUAGE.findall(re.sub(rf"{M}|\([^)]*\)", "", text.partition("⟦")[0]))} & {*DONORS, "E"}
        if inside:
            parts = INSIDE.split(roman)
            p.donor = p.donor or next((part.strip(" ,.;)") for part in (parts[:1] if before else parts[2::2]) if part.strip(" ,.;)")), "")
        elif before:
            p.donor = p.donor or roman.strip(" ,.;")
        p.languages += [name for name in inside if name not in p.languages]
    return p


def _read(text: str, head: bool) -> Paragraph:
    parts = re.split(rf"({M})", text)
    parts[::2] = map(adjectives, parts[::2])
    text = "".join(parts)
    p = Paragraph(text)
    i = 0
    if not head:
        i = skip(text, i, " .,;:?")
        while True:
            match = PREFIX.match(text, i)
            if match and match.end() > i:
                p.prefix = f"{p.prefix} {match.group(0).strip()}".strip()
                i = match.end()
            elif re.match(r"\([^()]*\)\s*[:.,]?\s*(?:[⟨&]|(?:S|T)\. ⟨)", text[i:]):
                j = bracket(text, i)
                inner = text[i + 1:j - 1].strip()
                if re.fullmatch(r"[\d, &.—-]+", inner):
                    p.parent_sense = inner
                elif label(inner, 0) and label(inner, 0)[2] == len(inner):
                    p.labels.append(label(inner, 0)[1])
                else:
                    p.origin.append(inner)
                i = skip(text, j, " :.,&")
            elif re.match(r"(?:S|T|C|aM|Tdbh|Ar|H|vu|po|No|So|loc)\.\s?⟨", text[i:]):
                kind, value, i = label(text, i)
                (p.languages if kind == "language" else p.labels).append(value)
                i = skip(text, i, " ")
            else:
                break
    if text[i:i + 1] != "⟨":
        p.senses = senses(text[i:])
        return p
    j = text.index("⟩", i)
    p.forms, p.ending, p.refers, p.phrase = lead(text[i + 1:j])
    which = re.match(SENSES, text[j + 1:]) if p.refers else None
    if which and not ("1" in which.group(0) and SENSE.search(text, j + 1 + which.end())):              # ``⟨X = Y⟩ 2.``: the second sense of Y
        p.refers = [(p.refers[0][0], f"{p.refers[0][1]} {numbers(which.group(0))}")]
        j += which.end()
    joined = re.match(rf"\s?\(⟨([^⟩ ]{{1,4}})⟩\)\s?⟨([^⟩]*)⟩", text[j + 1:]) if len(p.forms) == 1 else None
    if joined and not head:                                # ⟨വാ⟩ (⟨യ്⟩) ⟨മട⟩ stands for വാമട and വായ്മട
        first = p.forms[0]
        p.forms = [first + joined.group(2), first + joined.group(1) + joined.group(2)]
        j += joined.end()
    unmarked = UNMARKED.match(text, j + 1) if head else None                # ``⟨ഉര⟩ ura T. M. C.`` without DSAL's mark
    if unmarked:
        p.roman.append(unmarked.group(1))
        j = unmarked.end(1) - 1
    p.senses = senses(text[zone(text, j + 1, p, True):])
    if head and not p.refers and not any(sense.meaning or sense.refers for sense in p.senses):
        at = capital(text, j + 1)                          # the meaning stands behind an example: ``⟨അ'ത്തെ തുടങ്ങി⟩ Bhr. Inward sacrifice``
        late = senses(text[at:]) if at else []
        if any(sense.meaning for sense in late):
            p.senses = late
    return p


def capital(text: str, start: int) -> int:
    """Where the first English word with a capital letter stands outside brackets, or 0; examples are translated in small letters."""
    i = start
    while i < len(text):
        if text[i] in "([" and bracket(text, i) > i:
            i = bracket(text, i)
        elif text[i] in "⟨⟦":
            i = text.index("⟩" if text[i] == "⟨" else "⟧", i) + 1
        elif re.match(r"[A-Z]", text[i]) and not re.match(r"[\w.]", text[i - 1]):
            if re.match(r"(?:(?:To|An?|The) )?[A-Z]?[a-z]+\b(?!\.)", text[i:]) and not label(text, i) and not re.match(r"In\b|Kinds?\b", text[i:]):
                return i
            i += re.match(r"\S+", text[i:]).end()
        else:
            i += 1
    return 0


def further(inner: str) -> list[tuple[str, str]]:
    """The forms in a bracket such as ``(also ⟨അടപ്പു⟩)`` or ``(So. ⟨X⟩, ⟨Y⟩ —)``, each with the label before them."""
    match = FURTHER.fullmatch(inner)
    if not match:
        return []
    how = match.group(1).strip()
    kinds = [label(tag, 0) for tag in re.findall(r"[A-Za-z]+\d?\.", how)]
    if any(not kind or kind[0] in ("language", "grammar") for kind in kinds):
        return []
    return [(f"({how}", rejoined(word) + dash.strip()) for words, dash in re.findall(r"⟨([^⟩]*)⟩(\s*—?)", match.group(2))
            for word in re.split(r"\s*[,&=]\s*", words) if word]


def zone(text: str, i: int, p, opening: bool) -> int:
    """Read labels, languages, origins and references from ``i`` on; return where the meaning begins."""
    pending, since, last = "", i, None                     # the label that stands right before a further form, where it ends, the form whose label may follow
    while True:
        i = skip(text, i, " ,;.:")
        rest = text[i:]
        if rest[:1] == "⟦":
            j = text.index("⟧", i) + 1
            p.roman.append(text[i + 1:j - 1]) if opening else p.remarks.append(rest[:j - i])
            i, pending = j, ""
            beside = BESIDE.match(text, i) if opening and p.forms else None
            if beside and p.roman[-1] == "See":
                p.roman.pop()
                p.refers.append(("see", f"⟨{beside.group(1)}⟩"))
                i = beside.end()
            elif beside and beside.group(1)[0] == p.forms[0][0]:              # ``⟨എളന്ത⟩ ⟦eḷanδa,⟧ ⟨എളുന്ത⟩ A plank``
                p.more += [("", word) for word in beside.group(1).split(", ")]
                i = beside.end()
            continue
        if opening:
            five = re.match(r"([54])(?:\.(?=\D|1\.)|(?=\s*\((?:VN|C|T|Te|Tu)\b))", rest) if not p.languages else None
            if five:
                p.languages.append(five.group(1))
                i += five.end()
                continue
            form = re.match(rf"(?:(&|or|also|and|—|or —|& —|and —)\s*)?((?:(?:[A-Za-z]+\d?\.)\s?)*){M}", rest)
            joined = form and form.group(1)
            if form and joined and "—" in joined and p.refers:         # ``= X. — Y meaning``: a word with a meaning of its own
                break
            if form and (joined or pending or re.search(r"⟩\s?,\s*$", text[:i])):
                tags = form.group(2).strip()
                found = [label(t.strip(), 0) for t in re.findall(r"[A-Za-z]+\d?\.", tags)]
                inner = rejoined(rest[form.end(2):form.end()].strip(" ⟨⟩"))
                foreign = [f[1] for f in found if f and f[0] == "language" and f[1] != "Tdbh"]
                if foreign or any(f and f[1] == "Tdbh" for f in found) and not re.search(r"⟩\s?,\s*$", text[:i]):
                    p.origin.append(rest[len(joined or ""):form.end()].strip())      # the word in another language
                    i, pending = i + form.end(), ""
                    continue
                if len(inner.split()) > 1 and (not joined or "—" in joined) and not (p.forms and variant(p.forms[0], re.sub(r"\s", "", inner))):
                    break                                                            # a quotation; what follows is its translation
                if all(found) and len(inner.split()) <= 3 and not re.search(r"[.=']", inner):
                    own = label(text, skip(text, i + form.end(), " ,—"))
                    kind = KIND.get(pending.strip("."))
                    if not pending and own and KIND.get(tags.strip(".")) == KIND.get(own[1]) != None:                      # ``⟨കേമൻ⟩, m. ⟨കേമി⟩, f.``
                        pending, tags, kind = tags, "", KIND[own[1]]
                    after = kind and (own and KIND.get(own[1]) == kind or re.search(r"[,;&—]|and|or", text[since:i] + (joined or "")))
                    if after and last is None:                                       # ``⟨X⟩ m., — ⟨Y⟩ f.``: each label stands behind its word
                        p.first.append(pending.strip("."))
                    if pending.strip(".") in p.labels and pending != "N. pr.":
                        p.labels.remove(pending.strip("."))
                    how = " ".join(filter(None, ["—" if joined and "—" in joined else "", "" if after else pending, tags]))
                    begins = re.match(r"\s*\.?\s*—(?!\s*⟨)", rest[form.end():])      # ⟨തലേ⟩ — for തലേനാൾ beside തലനാൾ
                    count = len(p.more)
                    for word in re.split(r"\s*[,&]\s*", inner.replace("൦", "ം")):
                        if word.strip(" —-"):
                            p.more.append((how + (" —" if word.strip()[0] in "—-" and "—" not in how else ""), word.strip(" —-") + ("—" if begins else "")))
                    i, pending = i + form.end() + (begins.end() if begins else 0), ""
                    last = (count, kind) if after else None
                    continue
            cognate = re.match(rf"({M})\s*,?\s*(?=[(A-Z1]|⟨)", rest) if p.languages and re.search(r"[A-Z][a-z]?\.\s*$", text[:i]) else None
            if cognate and not re.search(r"[.=' ]", rejoined(cognate.group(1)).replace(", ", "")):       # ``T. M. ⟨ഇരഞ്ഞി⟩ C. Tu. Mimusops``
                p.origin.append(f"{p.languages[-1]}. {cognate.group(1)}")
                i += cognate.end()
                continue
        usual = re.match(rf"(old|gen)\b\.?,?\s*(—\s*)?({M})", rest) if opening and p.forms else None      # ``ചിങ്ങം, old. ⟨ചിങ്കം⟩``; gen. = generally
        if usual and not re.search(r"[.=']", usual.group(3)):
            how = " ".join(filter(None, ["—" if usual.group(2) else "", "obs." if usual.group(1) == "old" else ""]))
            p.more += [(how, word) for word in re.split(r"\s*[,&]\s*", rejoined(usual.group(3))) if word]
            i, pending = i + usual.end(), ""
            continue
        if re.match(r"&\s?(?!⟨)|and (?=[A-Z][a-z]?\.)|—\s?(?=\(|v\. ?[an]\.|[an]\. ?v\.)", rest):
            i += re.match(r"&\s?|and |—\s?", rest).end()
            continue
        slip = re.match(r"([sAp])\.(?=\s?[A-Z⟦(ʽ&=]|\s?(?:and|see) ⟨)", rest)                # typed for S., Ar. and P.
        if slip:
            meant = {"s": "S", "A": "Ar", "p": "P"}[slip.group(1)]
            p.languages.append(meant) if opening else p.remarks.append(meant + ".")
            i += slip.end()
            continue
        bare = re.match(r"(S|T|C|M|H|P|T[eu])(?=[\s,:(⟨]|$)(?!\s?[A-Z]\.)", rest) if opening else None      # ``S (⟨പ്ര⟩) Sent``
        if bare:
            p.languages.append(bare.group(1))
            i += bare.end()
            continue
        if opening and p.languages and p.languages[-1] in DONORS and re.search(r"\.\s*$", text[:i]):
            foreign = re.match(r"([^\s⟨⟩⟦(;,.\d]+(?: [^\s⟨⟩⟦(;,.]+)?)[.,]\s+(?=[A-Z(1])", rest)
            if foreign:                                    # ``Ar. ʽanbar. Amber`` without DSAL's mark
                p.roman.append(foreign.group(1))
                i += foreign.end()
                continue
        origin = ORIGIN.match(rest)
        if origin:
            p.origin.append(origin.group(0).strip()) if opening else p.remarks.append(origin.group(0).strip())
            if "Tdbh" in origin.group(0) and opening:
                p.languages.append("Tdbh")
            i, pending = i + origin.end(), ""
            continue
        refer = REFER.match(rest)
        if refer:
            number, end = numbers(refer.group(3) or ""), refer.end()
            own = re.search(r"(?:^| )1(?:,|$)", number)
            if own and SENSE.search(rest, refer.end(3)):          # ``= X. 1. … 2. …``: the word's own first sense
                number, end = number[:own.start()], refer.start(3) + refer.group(3).index("1")
            p.refers.append((refer.group(1), " ".join(filter(None, (refer.group(2), number)))))
            i, pending = i + end, ""
            continue
        found = label(text, i) if not re.match(r"f\. i\.", rest) else None
        if found and found[1] == "a med" and (re.search(r"⟩\W*$", text[:i]) or re.match(r"\s*⟨", text[found[2]:])):                    # what stands before it is a quotation
            break
        if found and (not (found[0] == "grammar" and re.match(r"\s*(?:of|&|and|in|with)\b(?! ⟨)", text[found[2]:]) and found[1] != "N. pr") or last and KIND.get(found[1]) == last[1]):
            kind, value, end = found
            if kind == "language":
                p.languages.append(value) if opening else p.remarks.append(value + ".")
                pending = ""
            elif kind == "source":
                p.sources.append(text[i:end])
                pending = text[i:end]
                both = re.match(r"\s?(?:&\s?)?2\b\.?(?=\D|$)", text[end:]) if value == "V1" and opening else None      # V1. 2.: both dictionaries
                end += both.end() if both and not re.match(r".*\s3\.\s", text[end:]) else 0
            elif last and KIND.get(value) == last[1]:
                p.more[last[0]:] = [(f"{how} {value}.".strip(), word) for how, word in p.more[last[0]:]]
                pending = value + "."
            else:
                p.labels.append(value)
                pending = value + "."
            since = i = end
            continue
        same = re.match(r"id\.|the same(?=\s*(?:[.,]?\s*⟨|\(|\.|$))|q\. ?v\.|sic\b\.?|do\.", rest)
        if same:
            if rest[0] in "idt":
                p.refers.append(("id.", ""))
            i += same.end()
            continue
        if rest[:1] in "([" and rest:
            j = bracket(text, i)
            inner = text[i + 1:j - 1].strip()
            if j == i:
                break
            if ROMAN.fullmatch(inner):
                if opening and inner[:1].isdigit():
                    p.parent_sense = inner
                i = j
                continue
            more = further(inner)
            if more:
                p.also += more
                i = j
                continue
            words = re.sub(M, "", inner)
            if ETYMOLOGICAL.search(inner) or not re.search(r"[A-Za-z]{2}", words) or re.fullmatch(rf"\s*{M}.*", inner):
                (p.origin if opening else p.remarks).append(inner)
                i = j
                continue
            tag = label(inner, 0) or label(inner + ".", 0)
            if tag and tag[2] >= len(inner):
                p.sources.append(inner) if tag[0] == "source" else p.labels.append(tag[1])
                i = j
                continue
            if not p.literal and re.match(r"\s*(?:N\. ?pr\.|[A-Z][\w']+|[A-Z] |1\.)", text[j:]):
                p.literal = inner
                i = j
                continue
        break
    return i


def enclosed(text: str, i: int) -> bool:
    """Whether ``i`` lies in a bracket that is closed: ``(⟨തായം⟩ 1. 2.) To act presumptuously``."""
    opens = text.rfind("(", max(0, i - 60), i)
    return opens >= 0 and ")" not in text[opens:i] and bracket(text, opens) > i and not re.search("[a-z]{2}", re.sub(M, "", text[opens:i]))


def cuts(text: str) -> list[tuple[int, int, str]]:
    """The numbers 1., 2., 3. … that stand in order, each with its beginning and end."""
    cuts, expected = [], 1
    for match in SENSE.finditer(text):
        before = text[:match.start()]
        if CITED.search(before[-14:]):
            continue
        inside = before.rfind("⟨") > before.rfind("⟩") or before.count("(") > before.count(")") and expected == 1 or enclosed(text, match.start())
        if expected == 1 and match.group(1) == "1" and re.search(rf"(?:=|see|under|i\. ?q\.|comp\.|cfr\.)\s*{M}\s*$", before) and not re.search(r"\s2\.(?=\D)", text[match.end():]):
            continue                                       # ``= X 1.``: the first sense of X
        if expected == 1 and match.group(1) == "2" and not inside and not re.search(r"\bV1\.\s*$|⟩\s*$|\d\s*$", before) and re.search("[a-z]", re.sub(M, "", before)):
            cuts.append((0, 0, "1"))                       # DSAL lost the figure of the first sense
            expected = 2
        if int(match.group(1)) == expected and not inside:
            cuts.append((match.start(), match.end(), match.group(1)))
            expected += 1
    return cuts


def senses(text: str) -> list[Sense]:
    """Split at the numbers of the meanings."""
    numbers, out = cuts(text), []
    if not numbers or text[:numbers[0][0]].strip(" .,;:—"):
        out.append(Sense("", text[:numbers[0][0]] if numbers else text))
    for k, (_, end, number) in enumerate(numbers):
        out.append(Sense(number, text[end:numbers[k + 1][0] if k + 1 < len(numbers) else len(text)]))
    for sense in out:
        define(sense)
    return out


GOES_ON = re.compile(r"(?:of|with|by|for|in|into|on|at|from|as|near|and|&|or|which|who|that|when|than|is|are|used|having|signifying|performing|perform|polishes|belong|given|said|during|even|so"
                     r"|surrounded|dangling|sold|under|against|between|over|through|along|without|like|until|till|if|whilst|while|because|since|made|consisting|containing|called|named|instead)\b|\?")
ASIDE = re.compile(r"(?:also|chiefly|esp|especially|generally|gen|mostly|often|perhaps|perh|prh|prob|probably|only|commonly|usually|rather)\b")


def joint(out: str, rest: str) -> str:
    """The meaning so far with a sign at its end where something was left out: ``middle finger V1. also thumb``."""
    before = out.rstrip()
    if not re.search(r"[^\W\d][\"”)]?$", before) or before.endswith("'s") or not re.match(r"[\w\"“]", rest) or CONNECT.search(before) or LOOSE.search(before) or GOES_ON.match(rest):
        return out
    if rest.startswith("to ") and not re.match(r"(?:\([^)]*\) )?[Tt]o ", before):                     # ``water offered V1. to the Gods``
        return out
    return before + (", " if ASIDE.match(rest) or before[-1] in "\"”" or rest[0] in "\"“" else "; ")


AGAIN = re.compile(rf"(?:\s*[,&]?\s*(?:and\s)?(?:{alternatives([*REGIONS, *USAGE])})\.)*\s*")
BEFORE = re.compile(rf"(?:(?<![\w.])(?:{alternatives([*REGIONS, *USAGE])})\.\s*[,&]?\s*)+$")
WORDS = rf"({M}(?:\s?(?:,|&|or|and)\s?{M})*)"


def spoken(before: str, behind: str, name: str) -> str | None:
    """The words behind ``vu.`` or ``mod.``: ``luck vu. ⟨അതിഷ്ടം⟩``, how people say it; "" if a quotation follows, None if the label is another."""
    match = re.match(r"(= ?)?⟨([^⟩.;:]*)", behind)
    if not match or USAGE.get(name) not in ("colloquial", "modern", "honorific", "archaic") or match.group(1) and name != "vu":
        return None
    words = [rejoined(word).strip() for word in match.group(2).split(",") if word.strip()]
    if not words or any(re.search(r"[ =']", word) for word in words) or re.search(r"\b(?:opp|comp|see)\.?$", before):
        return ""
    return f"{match.group(1) or ''}⟨{', '.join(words)}⟩"


def place(before: str, after: str, said: str, name: str) -> tuple[str, str]:
    """What the label ``name`` inside a meaning belongs to: (kind, text).

    "start": the whole meaning, which follows; "end": the meaning, which is over; "part": the part that begins here;
    "word": the Malayalam word behind it; "beside": it stands behind such a word; "example": only a quotation.
    """
    before, behind = BEFORE.sub("", before).rstrip(" ("), after[AGAIN.match(after).end():]
    said_so = spoken(before, behind, name)
    if said_so:
        return "word", said_so
    word = re.match(rf"(?:(?:often |sometimes )?also |=\s*|for )?{WORDS}\s*(?=[.,;:)&=—]|$|[A-Za-z]+\d?\.|\([A-Z(]|q)", behind)
    if word and all(len(rejoined(w).split()) == 1 and not re.search(r"[.=']", w) for w in re.findall(r"⟨([^⟩]*)⟩", word.group(1))):
        if not behind.startswith("=") and (not re.search(r"[A-Za-z)][.]?$", before) or behind.startswith(("also", "often", "for"))):
            return "word", word.group(1)
    beside = re.search(rf"(=|\balso|\bor|\bin|\bcomp\.|\bopp\.|\bsee|[,;&])\s*{WORDS}\s*,?$", before)
    if beside and len(rejoined(re.findall(r"⟨([^⟩]*)⟩", beside.group(2))[-1]).split()) == 1:
        return "beside", f"{beside.group(1)} {beside.group(2)}"
    if said_so is not None:
        return "example", ""
    if not said.strip(" .,;:(—"):
        return "start", ""
    if said.rstrip(" (").rpartition(";")[0].strip() and not re.match(r"[\"“]?[a-z\d]", behind):          # ``a wrong road; heresy, Nasr.``
        return "part", said.rstrip(" (,;.").rpartition(";")[2].strip()
    if re.match(r"[\"“]?[A-Za-z\d]", behind) and not re.match(r"(?:etc|q\. ?v|see|comp|cfr|opp|also\b|abuse|f\. ?i|V[12]|B|and\b)", behind) and not label(behind, 0):
        return "part", re.match(r"(?:[^;.⟨—(]|(?<=[a-z]{2})\.(?= [a-z])|\([^)]*\))*", behind).group(0).strip(" ,:")
    return "end", ""


def define(sense: Sense) -> None:
    """Read the meaning that stands before the first quotation."""
    text = sense.text
    i = zone(text, 0, _Zone(sense), False)
    sense.places = [(name, "start", "") for name in sense.labels if name in REGIONS or name in USAGE]
    out, taken, gap = "", i, False                         # ``taken``: how far the text is in the meaning; ``gap``: something behind that was left out
    while i < len(text):
        char, gap = text[i], gap or i > taken
        if char == "⟨":
            j = text.index("⟩", i) + 1
            inner = text[i + 1:j - 1]
            before = out.rstrip()
            also = re.search(r"(?:^|[\s,;.(])((?:often |sometimes |vulgarly |commonly )?also|better|or rather)$", before)
            if also and " " not in rejoined(inner) and not re.search(r"[.=']", inner) and not re.match(r"\s*[a-z]", text[j:]):
                sense.also += [("also", word) for word in re.split(r"\s*[,&]\s*", rejoined(inner)) if word]
                out = before[:also.start()].rstrip(" ,;(&") + " "
                i = j
                continue
            how = HOW.search(before)
            if how and how.group(1) not in ("as", "such as"):
                more = re.match(rf"(?:\s?(?:,|&|or|and)\s?{M})+", text[j:])
                end = j + (more.end() if more else 0)
                number = re.match(SENSES, text[end:])
                sense.refers.append((how.group(1), " ".join(filter(None, (how.group(2), text[i:j], number and numbers(number.group(0)))))))
                out = before[:how.start()].rstrip(" ,;(&") + " "
                i = end + (number.end() if number else 0)
                page = re.match(PAGE, text[i:])
                i += page.end() if page else 0
                if text[i:].lstrip()[:1] in ("⟨", ""):
                    break
                continue
            if CONNECT.search(before) and len(inner.split()) <= 3 and not re.search(r"[.,;=?!']", inner) and not (how and not re.match(r"[\s,;]*[a-z(]", text[j:])):
                out = before + " " + text[i:j]
                i = taken = j
                continue
            break
        if char in "([":
            j = bracket(text, i)
            if j > i:
                inner = text[i + 1:j - 1].strip()
                if further(inner):
                    sense.also += further(inner)
                    i = j
                    continue
                tag = label(inner, 0)
                tags = [label(part.strip(), 0) for part in re.split(r"[,&]|\band\b|(?<=\.) (?=[A-Za-z]+\.)", inner) if part.strip()]
                parts = [part.strip() for part in re.split(r"[,&]|\band\b|(?<=\.) (?=[A-Za-z]+\.)", inner) if part.strip()]
                region = tag and tag[0] == "region" and re.fullmatch(r"\.?,? ?(?!abuse|songs?$)([a-z][a-z ,-]+)", inner[tag[2]:])
                if region and len(parts) == 1 and out.strip():                               # ``wood-worm (So. moth)``
                    out, taken = f"{out.rstrip(' ,;')}; {region.group(1)} ", j
                    sense.labels.append(tag[1])
                    sense.places.append((tag[1], "part", region.group(1)))
                    i = j
                    continue
                if tags and all(t and t[0] != "language" for t in tags) or tag and re.fullmatch(r"[\s.,&]*(?:[A-Za-z]+\.[\s,&]*)?", inner[tag[2]:]):
                    behind = text[j:] if text[j:j + 1] in (*".,;:—", "") or out.rstrip()[-1:] in (*";:.—", "") else "." + text[j:]      # ``a bite; (loc.) a cheat``
                    for t in [t for t in tags if t] or [tag]:
                        (sense.sources if t[0] == "source" else sense.labels).append(t[1])
                        if t[0] in ("region", "use"):
                            sense.places.append((t[1], *place(text[:i], behind, out, t[1])))
                elif inner == "?" and re.search(r"[a-z]\W?$", out.rstrip()):                # ``a pheasant (?)``
                    out, taken = out.rstrip(" .,;") + " (?) ", j
                elif ROMAN.fullmatch(inner):
                    pass
                elif ETYMOLOGICAL.search(inner) or "⟨" in inner or re.match(r"(?:with )?(?:Acc|Dat|Loc|Soc|Instr|Abl|Gen)\.", inner):
                    sense.remarks.append(inner)
                elif inner:
                    out, taken = f"{out.rstrip()} ({inner}) ", j
                i = j
                continue
        if char == "—" and re.match(rf"—\s*(?:(?:{CLASS})\.\s*)?{M}", text[i:]):
            break
        same = re.match(r"=\s*(prec|foll)\b\.?(?:\s?([1-9])\b\.?)?", text[i:])
        if same:
            sense.refers.append(("=", " ".join(filter(None, (same.group(1) + ".", same.group(2))))))
            out = re.sub(r"[\s,;]*(?:\b(?:also|or|and))?\s*$", "", out) + "; "
            i += same.end()
            continue
        if char == "√":
            root = re.match(rf"√\s*(?:of\s*)?(?:{M})?\s*\??", text[i:])
            sense.remarks.append(root.group(0).strip())
            out = re.sub(r"(?:^|(?<=[\s,;(]))(?:prh\.?|perhaps|prob\.?|or|adj\.|from|of the|also)?\s*$", "", out)
            i += root.end()
            continue
        if char == "q" and re.match(r"q\. ?v\.", text[i:]):
            i += re.match(r"q\. ?v\.", text[i:]).end()
            continue
        found = label(text, i)
        if found and found[1] == "N. pr":
            before = re.sub(r"(?:^|(?<=\s))an?$", "", out.rstrip())
            sense.labels += ["N. pr"] if not before.strip() else []
            i = skip(text, found[2], " ")
            of = text.startswith("of ", i)
            named = of or re.match(r"[A-Za-z(\"]", text[i:]) and not label(text, i)                    # ``Siva; N. pr. king of No. Mal.``
            taken = i
            if before.endswith(" in") or before.strip() == "in":
                out = before + (" names " if of else " proper names ")
                continue
            if before.strip() and not named:                                                          # ``a great river; N. pr.``
                out = before + " a proper name "
                continue
            out = before + " " + ("name of " if before.strip() or of else "")
            i = taken = i + 3 * of
            if out.endswith("name of ") and re.match(r"(?:king|queen|river|place|temple|Rāja|mountain|town|country|family|desam|Dēšam|tree|God|god|goddess|son|daughter|wife)\b", text[i:]):
                out += "a "
            continue
        if found and found[0] in ("source", "region", "use"):
            before = out.rstrip()
            within = re.search(r"(?:^|\s)(?:in|at|near|from|by|of|to|between|and|or)$", before)
            if within and within.start() and found[0] == "region" and re.match(r"\s*(?:[.,;:)=—(]|and\b|to\b|&|$|(?:[A-Z]{1,4}|V[12])\b\.)", text[found[2]:]):
                out = f"{before} {REGIONS[found[1]]}"                                               # ``a hill-tribe in Trav.``
                i = taken = found[2]
                continue
            if within and (found[0] == "source" or found[0] == "region" and re.match(r"\s*⟨", text[found[2]:])):       # ``in SiPu. called …``
                before = out = re.sub(r"(?:^|[\s,;]+)(?:as )?(?:in|by|from)$", "", before)
            if found[0] != "use" or not before or before[-1] in ".,;)" or found[1] in ("vu", "po", "loc", "obs", "hon", "mod", "med") or re.match(r"\s*(?:[⟨(—;,]|$)", text[found[2]:]):
                (sense.sources if found[0] == "source" else sense.labels).append(text[i:found[2]] if found[0] == "source" else found[1])
                if found[0] != "source":
                    sense.places.append((found[1], *place(text[:i], text[found[2]:], out, found[1])))
                i = found[2]
                both = re.match(r"\s?(?:&\s?)?2\b\.?", text[i:]) if found[1] == "V1" else None        # V1. 2. = both Verapoly dictionaries
                i += both.end() if both else 0
                continue
        if found and found[0] == "language" and not re.match(r"[SEW]\.\s?(?:[EW]\.|of\b|side|coast|wind|India|Canara|Malabar|Arcot)", text[i:]) and not (found[1] == "P" and re.search(r"\d\s*$", out) and re.match(r"P\. ?M\.", text[i:])):
            i, plain = languages(text, i, out, sense)
            out, taken = plain, i if plain != out else taken
            continue
        voice = re.match(r"(?:a\. ?v|v\. ?a|n\. ?v|v\. ?n|v\. ?t|v\. ?i|v\. ?intens|v\. ?freq|a\. ?c)\b\.?(?:\s?(?:&|and)\s?(?:act|n)\.)?", text[i:]) if not re.search(r"\w$", out) else None
        if voice:                                          # ``to be spilled; v. a. to scatter``
            sense.labels.append(voice.group(0).strip("."))
            out = out.rstrip(" (,.;:—–") + ("; " if out.strip(" (,.;:—–") else "")
            i = skip(text, i + voice.end(), " .,;:")
            continue
        if found and found[0] == "grammar" and found[1] in ("part", "VN", "part. pass", "CV", "denV") and out.rstrip()[-1:] in ("", ".", ";", ","):
            sense.labels.append(found[1])
            i = found[2]
            if re.match(rf"\s*{M}", text[i:]):             # the next word of the paragraph
                i -= len(found[1]) + 1
                break
            continue
        if char == "⟦":
            i = text.index("⟧", i) + 1
            continue
        if gap and not char.isspace():
            out, gap = joint(out, text[i:]), False
        out += char
        i += 1
        taken = i
    beside = re.match(r"(.*[^⟩\s,;])[\s,;—]*(?:&|\band\b) ⟨([^⟩]+)⟩[\s.,;:]*$", out)                      # ``Potter & ⟨കുയവൻ⟩``: a synonym
    if beside:
        out, word = beside.group(1), re.sub(r"^(\S{1,4}) (?=\S+$)", lambda m: m.group(1) if len(aksharas(m.group(1))) == 1 else m.group(0), rejoined(beside.group(2)))
        if not re.search(r"[ .=']", word):
            sense.also.append(("also", word))
    sense.meaning = tidy(out)
    sense.rest = text[i:].strip()


NOUN = r"(?:tribe|verse|dictionary|dictionaries|word|words|poem|poet|book|books|name|names|school|usage|race|kings?|people|term|terms|treatise|letters?|alphabet|works?|grammar|grammarians|lexicon|form|forms|plays?|songs?|Brahmans?|women|Christians?)"


def languages(text: str, i: int, out: str, sense: Sense) -> tuple[int, str]:
    """A language label inside a meaning belongs to what follows it, or, at the end, to the whole.

    What a word means only in another language than Malayalam is no meaning here and goes to the remarks.
    """
    names, j, start = [], i, i
    while True:
        found = label(text, j)
        if not found or found[0] != "language":
            break
        names.append(found[1])
        j = skip(text, found[2], " ,&")
        j += 4 if text.startswith("and ", j) and label(text, j + 4) and label(text, j + 4)[0] == "language" else 0
    before, rest = out.rstrip(), text[j:]
    if re.search(r"(?:^|\s)(?:a|an|the|in|of|from|old|some|for|by|this|other|with|as)$", before) or re.match(NOUN, rest):
        return j, f"{before} {' and '.join(LANGUAGES[name] for name in names)} "
    if not rest or rest[0] in "⟨⟦—(;,.[" or re.match(r"\d\.", rest) or re.match(rf"of {M}", rest):
        sense.remarks.append(_behind(text[start:j].strip(), rest) if len(names) == 1 and re.search("[a-z]{3}", before) else text[start:j].strip())
        return j, out
    if {"M", "aM", "S", "Tdbh"} & set(names) or not before:
        sense.remarks.append(text[start:j].strip())
        before = re.sub(r"[\s.,;:]*[—–]$", ";", before)
        return j, (before + ("; " if before[-1] not in ".,;:(" else " ") if before else "")
    end = re.match(r"[^⟨⟦.;—]*(?:[.;]\s*)?" if set(names) <= {"T", "aT", "C", "aC", "Te", "Tu"} else r"(?:\"[^\"]*\"|[^\s⟨⟦]*)[.,;]?\s*", rest).end()
    sense.remarks.append(text[start:j + end].strip())
    return j + end, out


def _behind(label: str, rest: str) -> str:
    """A label behind the meaning with the word that belongs to it: ``S. ⟨ദൂർവ്വ⟩``, the Sanskrit name of the plant.

    ``Tdbh. ⟨X⟩`` names what became of the Sanskrit word before it, ``Tdbh., ⟨X⟩`` the Sanskrit word itself.
    """
    words = re.match(rf"(of )?({M}(?:\s?(?:,|&|or|and)\s?{M})*)", rest)
    if not words or any(re.search(r"[ .=']", rejoined(word)) for form in re.findall(r"⟨([^⟩]*)⟩", words.group(2)) for word in re.split(r"\s*[,&]\s*", form)):
        return label
    if label.startswith("Tdbh") and not words.group(1) and "," not in label:
        return f"whence Tdbh. {words.group(2)}"
    return f"{label.rstrip(' ,&')} {words.group(1) or ''}{words.group(2)}"


class _Zone:
    """Lets ``zone`` write a sense's labels in the sense."""

    def __init__(self, sense: Sense):
        self.sense, self.languages = sense, []
        self.labels, self.sources, self.refers, self.remarks, self.also = sense.labels, sense.sources, sense.refers, sense.remarks, sense.also

    @property
    def literal(self):
        return self.sense.literal

    @literal.setter
    def literal(self, text):
        self.sense.literal = text


OPEN = re.compile(r"[a-z]\s(?:in|with|of|for|to|by|on|at|from|off|upon|against|over)\s*[.;,]\s*$")
LOOSE = re.compile(r"[\s,;:.&—=(*-]+$|(?:^|[\s,;.(])(?i:(?:distinct|different) from|perhaps the same|hence|whence|also|thus|in|with|so|comp|cpds|many cpds|compds|hence also|of whom|generally|from|for|N\. abstr|partic|freq|such|see|kinds|kinds chiefly|and|especially|especially of|there are|others are called|a kind|Tdbh|fr)\.?$|(?:^|[\s,;(])(?:f\. ?i\.?|as|such as|esp\.?|especially|often|also|hence|in|with|chiefly|(?<!in )gen\.?|generally|and|or|etc|opp\. to|opp\.?|thus|al\.?|viz\.?|the|a|of"
                   r"|often adv\.?|adv\.?|adj\.?|see|comp\.?|cfr\.?|for instance|kinds|so|for|to|by|on|at|from|prh\.?|prob\.?|used|used in|of these|Kinds"
                   r"|(?:often |also )?with (?:the )?(?:Acc|Dat|Loc|Soc|Instr|Abl|Gen|Inf)\.?(?:,? ?(?:&|or|and) ?(?:Acc|Dat|Loc|Soc|Instr|Abl|Gen)\.?)*|(?:Voc|Loc|Acc|Dat|Abl|Instr|Gen|Imp|Cond|Neg|VN|CV|denV|pl|part|fem|m|f|n)\.?)$")


KINDS = re.compile(r"[,;]?\s*(?:chiefly |especially |esp\. )?(?<!consisting )(?<!one )(?<!rule )of (?:\d|two|three|four|five|several|many|different|various)(?: kinds)?$")


def tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    closed = OPEN.search(text)                             # ``Clung to.``: the sentence ends with the preposition
    text = re.sub(r"\s+([,;:.)])", r"\1", text)
    text = re.sub(r"([,;:])(?:[\s.]*[,;:.])+", r"\1", text)
    text = re.sub(r"(?<!etc)\.\s*([,;])", r"\1", text)
    text = text.strip(" ,;:.—&=-")
    while not closed:
        shorter = LOOSE.sub("", KINDS.sub("", text))
        if shorter == text or not shorter:
            break
        text, closed = shorter, OPEN.search(shorter)
    depth, kept = 0, ""
    for char in text:                                      # a bracket that closes what this meaning did not open
        depth += {"(": 1, ")": -1}.get(char, 0)
        kept, depth = (kept + char, depth) if depth >= 0 else (kept, 0)
    text = re.sub(r"\s+([,;.])", r"\1", kept).strip(" ,;:.—&=-") if kept != text else text
    if text.count("(") > text.count(")"):
        text = text[:text.rindex("(")].rstrip(" ,;:—") if len(text) - text.rindex("(") < 25 else text + ")"
    if LOOSE.fullmatch(text) or re.fullmatch(r"\W*", text):
        text = ""
    return text.strip(" ,;:—")
