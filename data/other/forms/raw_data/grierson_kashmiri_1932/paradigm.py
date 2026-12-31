"""The nine irregular verbs whose forms the dictionary prints in full: to be, drink, give, take, eat, carry, fall, come and be born.

    Fut. (Gr.Gr. 202) sg. 1 ‹dima› {दिम}; ‹dimay› {दिमय्}, to thee (Śiv. 63); 2 ‹dikh› {दिख्} … pl. 1 ‹dimav› {दिमव्} …

A label holds until the next one of its kind. A form with a pronoun hung on it (``‹dimay›, to thee``) is left to the audit, and so are the
nouns of agency, which are words of their own.
"""
from __future__ import annotations

import re

from lemmas import Form, matching, printed_forms, set_native

FIRST = re.compile(r"[Ii]nf\. and fut\.|\[conj\. part\.|\[inf\. ‹|Its forms are ")
TENSES = [(re.compile(pattern), label) for pattern, label in (
    (r"[Ii]nf\.(?: and fut\. (?:pass\. part\.|p\.p\.))?", "inf."), (r"[Ff]ut\. pass\. part\.", "fut. pass. part."),
    (r"[Pp]res\. part\.", "pres. part."), (r"[Ii]mpers\. fut\. part\.", "impers., fut. part."), (r"[Nn]eg\. conj\. part\.", "neg., conj. part."),
    (r"[Cc]onj\. part\.", "conj. part."), (r"[Ff]req\. part[.,]", "freq. part."), (r"[Aa]dverbial part(?:\.|iciple)", "adverbial part."),
    (r"[Nn]\.ag\.", ""), (r"(?:1 )?[Pp]erf\. part\.(?: is)?", "perf. part."), (r"([123]) p\.p\.", r"\1 p.p."), (r"([234]) Past", r"\1 past."),
    (r"(?:[Cc]ond\. past|[Pp]ast\. cond)\.?", "past. cond."), (r"[Ii]mpve\. pres\.|pres\. impve\.", "impve."), (r"[Pp]ol\.", "pol. impve."),
    (r"[Ff]ut\.", "fut."), (r"[Pp]ast\.?", "past."), (r"Its forms are", "pres."))]
NUMBERS = re.compile(r"(sg|pl)\. and (?:sg|pl)\.|([Ss]ing|[Ss]g|[Pp]l)\.")
GENDERS = re.compile(r"(?:(m)|(f)(?:em)?)\.")
CASES = re.compile(r"(?:nom|acc|dat|ag|abl|gen|instr)\.")
# the sentences about the causal and the passive, and ``the fem. sg. and pl. being as in 2 p.p.``
ASIDE = re.compile(r"[Tt]he (?:causal|passive|fem\.|inf\.|sg\. dat\. of inf\.)[^;¶\]]*|f\. same as f\. of 2 p\.p\.")
# ``, to thee``, `` id.``, ``, his, her``: a pronoun hung on the verb; ``, did he come?``
PRONOUN = re.compile(r"\s*(?:,?\s*(?:(?:to|by|for|of|from|on)\s+)?(?:me|thee|him|her|his|it|us|you|them|I|thou)\b|id\.|,? (?:did|may) )")
STYLES = re.compile(r"(?:poet|vill|m\.\s?c)\.")


def after(text: str, position: int) -> int:
    """The place behind the spellings and references that follow a word."""
    while True:
        found = re.compile(r"\s*(?:\{[^}]*\}|⟨[^⟩]*⟩)").match(text, position)
        bracket = re.compile(r"\s*\(").match(text, position)
        if found:
            position = found.end()
        elif bracket and matching(text, bracket.end() - 1) > 0:
            position = matching(text, bracket.end() - 1)
        else:
            return position


def paradigm(text: str) -> list[Form]:
    """Every plain form of a verb's printed paradigm, labelled in full; nothing for the other articles."""
    begin = FIRST.search(text)
    if not begin or not re.search(r"\bsg\. 1 ‹|\bsing\. 1 ‹", re.sub(r"\([^()‹]*\)\s*", "", text)):
        return []
    done: dict[tuple, tuple[Form, list[str]]] = {}
    tense = gender = number = case = person = style = both = ""          # both: ``2 sg. ‹hĕh›, pl. ‹hĕyiw›``
    skipped = False                                           # the word before was left out: so is ``or ‹…›`` after it
    position = begin.start() + text[begin.start():].startswith("[")
    while position < len(text) and text[position] != "]" and not text.startswith((". The final", "and so on"), position):
        if text[position].isalpha() and text[position - 1].isalpha():
            position += 1                                     # inside a word: ``suff.`` is no ``f.``
            continue
        aside = ASIDE.match(text, position)
        label = next(((m, name) for pattern, name in TENSES if (m := pattern.match(text, position))), None)
        if aside:
            position = aside.end()
        elif label:
            command = "impve" in tense and label[1] in ("fut.", "past.")          # the future and the past of the imperative
            tense = ("impve. " if command else "") + (label[0].expand(label[1]) if "\\" in label[1] else label[1])
            gender = number = case = person = style = both = ""
            position = label[0].end()
        elif found := NUMBERS.match(text, position):
            number, case, person = "sg. and pl." if found[1] else "pl." if found[2].lower() == "pl" else "sg.", "", both
            position = found.end()
        elif found := GENDERS.match(text, position):
            gender, number, case, person = (found[1] or found[2]) + ".", "", "", ""
            position = found.end()
        elif found := CASES.match(text, position):
            case, position = found[0], found.end()
        elif found := STYLES.match(text, position):
            style, position = found[0], found.end()
        elif found := re.compile(r"([123]) ?(?=(?:\([^()]*\)\s*)?‹)").match(text, position):
            person, style, both, position = found[1], "", "", found.end()
        elif found := re.compile(r"([123]) (?=(?:sg|pl)\.)").match(text, position):
            both, style, position = found[1], "", found.end()
        elif text[position] == "(":
            position = max(matching(text, position), position + 1)
        elif text[position] == "‹":
            end = text.index("›", position)
            word = text[position + 1:end]
            if own := re.match(r"([123]) ", word):              # ‹2 cĕyiw›
                person, word = own[1], word[own.end():]
            behind = after(text, end + 1)
            before = text[max(0, position - 24):position]
            hung = bool(PRONOUN.match(text, behind) or re.search(r"(?:suff|inter)\. $", before) or skipped and re.search(r"[^;.] or $", before))
            skipped = hung or not tense
            if not skipped:
                *first, last = tense.split(", ")
                persons = [f"{last} {one} {person}" for one in re.findall(r"(?:sg|pl)\.", number)] if person else []
                others = [x for x in (*first, *(() if person else (last, *number.split(" and "))), gender, case, style) if x]
                forms = printed_forms(word, "", text[:position].count("‹") + 1)
                set_native(forms, (re.search(r"\{([^}]*)\}", text[end:behind]) or ["", ""])[1])
                for form in forms:
                    form.native = "" if "?" in form.native else form.native          # {/?/}: a gap in the text
                    form, known = done.setdefault((form.roman, tense, gender, case, "" if person else number), (form, []))
                    known += persons                          # pl. 1 ‹chih›, 2 ‹chiwa›, 3 ‹chih›: one form for two persons
                    form.labels = list(dict.fromkeys(known)) + others
            position = behind
        else:
            position += 1
    return [form for form, _ in done.values()]
