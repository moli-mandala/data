"""The Nāgarī that Grierson prints beside each word, used as a second witness to its Roman spelling.

Both spellings were typed separately for the DSAL text, so a slip in one of them shows as a letter that
does not agree with the other.  This module pairs the two spellings letter by letter, reads the small
raised vowels back from the Nāgarī, puts lost blanks back, and settles each remaining disagreement by the
same word printed elsewhere in the dictionary.
"""
from __future__ import annotations

import collections
import functools
import itertools
import re
import unicodedata as ud

# ------------------------------------------------------------------- the small raised vowels

# In the DSAL text every raised vowel of a word after its first one is a copy of the first
# (p. 733, entry 11 prints ‹pạlᵃzawunᵘ› {प॑ल्ज़वुनु॒}, the text has ‹pạlᵃzawunᵃ›).  The Nāgarī beside the
# word is right, and it writes each raised vowel in one way only, so they are read back from it.

RAISED = re.compile("[ᵃᵉⁱᵒᵘ][\u0300-\u036f]*")
NAGARI = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "g", "ङ": "n", "च": "c", "छ": "ch", "ज": "j", "झ": "j", "ञ": "ñ", "ट": "ṭ",
    "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍ", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "d", "न": "n", "प": "p", "फ": "ph",
    "ब": "b", "भ": "b", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "ळ": "l", "च\u093c": "ʦ", "छ\u093c": "ʦh", "ज\u093c": "z",
}
ALIKE = [set(x.split()) for x in ("n ñ m", "ñ j", "k kh g", "c ch ʦ ʦh", "t th ṭ d", "ṭ ṭh ḍ", "d ḍ", "p ph b", "s sh ʦh", "j z", "r ḍ", "b v",
                               "h kh th ṭh ph ʦh ch")]


@functools.cache
def native_letters(value: str) -> tuple[tuple[str, str, int, int], ...]:
    """``(consonant, signs, start, end)`` for each Nāgarī letter of the decomposed word; blanks and hyphens too.

    A ``~`` marks what the Roman spelling need not show as a letter: य and व that are part of a
    vowel (क्व॑ is kọ̆, क्य॑ is kẹ̆), and the g of ङ्.
    """
    out: list[tuple[str, str, int, int]] = []
    signs = "[\u0900-\u0903\u093e-\u094d\u0951\u0952]*"
    for m in re.finditer(rf"\u091c\u094d\u091e({signs})|([\u0915-\u0939])(\u093c*)({signs})|([\u0904-\u0914])({signs})|([ -])|([˚°])",
                         ud.normalize("NFD", value)):
        start, end = m.span()
        gy, consonant, dot, marks, vowel, on_vowel, gap, ring = m.groups()
        if consonant:
            letter = NAGARI.get(consonant + dot[:1], NAGARI.get(consonant, "?"))
            if letter in "yv" and out and out[-1][1][-1:] == "\u094d" and not re.search("[\u093e-\u094d]", marks):
                letter += "~"
            if "\u0943" in marks:                               # ‹krĕhna› {कृ॑ह्न}
                out += [(letter, "\u094d", start, m.end(3)), ("r", marks, m.end(3), end)]
            else:
                out.append((letter, marks, start, end))
            if consonant == "ङ" and "\u094d" not in marks:
                out.append(("g~", marks, end, end))
        elif gy is not None:                                  # ज्ञ is gy
            out += [("g", "\u094d", start, start + 2), ("y", gy, start + 2, end)]
        elif vowel:                                           # ‹rĕta› {ऋ॑त}
            out.append(("r" if vowel == "\u090b" else "", vowel + on_vowel, start, end))
        else:
            out.append((gap or "˚", "", start, end))
        if "\u0902" in m[0]:
            out.append(("N", "\u0902", end, end))             # the dot for a nasal before a consonant
        if "\u0903" in m[0]:                                  # ‹antaḥ› {अन्तः}
            out[-1] = (out[-1][0], out[-1][1].replace("\u0903", ""), out[-1][2], end - 1)
            out.append(("ḥ", "", end - 1, end))
    return tuple(out)


@functools.cache
def roman_letters(value: str) -> tuple[tuple[str, int, int], ...]:
    """``(consonant, start, end)`` in the decomposed word; the end takes in the vowel that follows."""
    out: list[tuple[str, int, int]] = []
    pattern = re.compile(r"([ʦcktṭpsgdḍbj]\u0323?h|n\u0303|[^\W\d_aeiouᵃᵉⁱᵒᵘ][\u0307\u0323]?)|((?:[aeiou][\u0300-\u036f]*)+|[ᵃᵉⁱᵒᵘ][\u0300-\u036f]*)|([ -])", re.I)
    for m in pattern.finditer(value):
        if m[1]:
            letter = ud.normalize("NFC", m[1].lower())
            if letter == "ñ" and out and value[m.start() - 1:m.start()].lower() == "j":
                out[-1], letter = ("g",) + out[-1][1:], "y"   # Sanskrit ‹röjñī› {रा॑ज्ञी}, where ज्ञ is else gy
            letter = {"w": "v", "f": "ph", "q": "k", "ḳ": "k", "ṇ": "n", "ṅ": "n", "ṛ": "r", "bh": "b", "gh": "g", "dh": "d",
                      "ḍh": "ḍ", "jh": "j"}.get(letter, letter)
            out.append((letter, m.start(), m.end()))
        elif m[3]:
            out.append((m[3], m.start(), m.end()))
        elif out and out[-1][0] not in ("", " ", "-") and out[-1][2] == m.start():
            out[-1] = (out[-1][0], out[-1][1], m.end())
        else:
            out.append(("", m.start(), m.end()))
    return tuple(out)


@functools.cache
def cost(a: str, b: str) -> int:
    """What it costs to pair a Roman consonant with a Nāgarī one."""
    if a == b or (b == "N" and a in ("n", "m", "ñ", "ṇ", "ṅ", "ṁ")) or (b == "" and a in ("y", "v")):
        return 0                                              # ‹lambukh› {लंबुख्}, ‹öyināh› {आ॑इनाह्}
    if a in " -" and b in " -" and a and b:
        return 1
    if not a or not b:
        return 4
    if b[-1] == "~":
        return 0 if a == b[0] else 5
    return 1 if any(a in group and b in group for group in ALIKE) else 5


def aligned(left, right) -> tuple[int, dict[int, int]]:
    """Cheapest pairing of the letters of a Roman and a Nāgarī word, as ``{left index: right index}``."""
    return cheapest(tuple(x[0] for x in left), tuple(x[0] for x in right))


@functools.cache
def cheapest(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[int, dict[int, int]]:
    skip = lambda x: 0 if x[-1:] == "~" else 1 if x in ("", "y", "v", "N") else 2
    over = [skip(x) for x in right]
    row = [0] * (len(right) + 1)
    for j in range(len(right) - 1, -1, -1):
        row[j] = row[j + 1] + over[j]
    table = [row]                                             # the rows for the last letters of ``left`` first
    for letter in reversed(left):
        below, down, last = row, skip(letter), row[-1] + skip(letter)
        row = [0] * len(right) + [last]
        for j in range(len(right) - 1, -1, -1):
            best = below[j + 1] + cost(letter, right[j])
            if below[j] + down < best:
                best = below[j] + down
            last += over[j]
            if last < best:
                best = last
            row[j] = last = best
        table.append(row)
    table.reverse()
    pairs, i, j = {}, 0, 0
    while i < len(left) and j < len(right):
        if table[i][j] == table[i + 1][j + 1] + cost(left[i], right[j]):
            pairs[i] = j
            i, j = i + 1, j + 1
        elif table[i][j] == table[i + 1][j] + skip(left[i]):
            i += 1
        else:
            j += 1
    return table[0][0], pairs


def raised_vowel(consonant: str, signs: str, following: str) -> str:
    """The raised vowel that Grierson's Nāgarī writes with ``signs``; ``following``: the next letter's signs."""
    for sign, vowel in (("\u0941", "ᵘ"), ("\u0942", "ᵘ̈"), ("\u093f", "ⁱ")):
        if sign in signs:
            return vowel + "\u0303" * ("\u0901" in signs)      # ‹phĕci ʦᵘ̈̃ʦᵘ̈̃› {फ्यचि च़ूँ॒च़ूँ॒}
    if re.search("[\u093e-\u094c]", signs):
        return ""                                             # a full vowel
    soft = consonant in ("ñ", "sh")                           # these keep ᵉ̆ also before ⁱ: ‹mashᵉ̆kⁱ› {मश॒॑कि॒}
    both = "\u0951" in signs and "\u0952" in signs            # {कोत॒॑रू}, with the stroke below the last letter lost, is still ‹kōtᵘ̈rᵘ̈›
    for sign, vowel in (("\u0941", "ᵒ"), ("\u0942", "ᵘ̈"), ("\u093f", "ᵃ̇")):
        if sign in following and ("\u0952" in following or both) and (vowel != "ᵃ̇" or "\u0951" in signs and not soft):
            return vowel
    return "ᵉ̆" if soft else "ᵃ̣" if both else "ᵃ"


def read_raised(value: str, native: str) -> dict[int, str]:
    """``{start: vowel}`` for every raised vowel of the decomposed word that its Nāgarī settles."""
    # a second spelling in brackets is set aside: ‹sọ̆(u)kᵃrôwᵘ› {स्व॑(सु)क्रोवु॒}
    left = roman_letters(re.sub(r"\([^()]*\)", lambda m: "·" * len(m[0]), value))
    native = re.sub("\\s+(?=[\u0901-\u0903\u093c\u093e-\u094d\u0951\u0952])", "", re.sub(r"\([^()]*\)", "", native))
    native = re.sub(r"\s*-\s*", "-", native.strip(" -"))
    if native.count(" ") > value.count(" "):                  # the gloss that follows without its bar
        native = " ".join(native.split(" ")[: value.count(" ") + 1])
    right = native_letters(native)
    price, pairs = aligned(left, right)
    if price > max(3, len(left) // 3):
        return {}
    out = {}
    for index, (letter, start, end) in enumerate(left):
        spot = RAISED.search(value, start, end)
        if not spot or index not in pairs or letter in ("", " ", "-"):
            continue
        place = pairs[index]
        beyond = next((x for x in right[place + 1:] if x[0][-1:] != "~"), (" ", "", 0, 0))
        if beyond[0] == "˚":
            out[spot.start()] = "ᵒ"                           # the ring for "rest of the word", ‹wŏᵒ› {व्व˚}
            continue
        last = beyond[0] in (" ", "-")
        if last and not re.search("[\u093e-\u094c]", right[place][1]):
            continue                                          # no word ends in ‹ᵃ› or ‹ᵉ̆›: the vowel sign is lost
        following = right[place + 1][1] if place + 1 < len(right) and not last else ""
        vowel = raised_vowel(letter, right[place][1], following)
        if vowel == "ᵃ̣" and ud.normalize("NFC", spot[0]) != ud.normalize("NFC", vowel):
            vowel = "ᵃ"                                       # only ‹rᵃ̣ñᵉ̆rāwun› is printed with it
        if "\u0303" not in spot[0]:
            vowel = vowel.replace("\u0303", "")               # ‹ḍǖ̃ṭᵘ̈› {डू॑टूँ॒}: the sign for the nasal one letter too late
        if vowel:
            out[spot.start()] = vowel
    return out


def script_of(native: str) -> str:
    """Nāgarī without the marks printed around it and the blanks that split a letter from its sign."""
    native = re.sub(r"\s+(?=[\u0901-\u0903\u093c\u093e-\u094d\u0951\u0952])", "", ud.normalize("NFC", native))
    return re.sub(r"\s+", " ", re.sub(r"\s*-\s*", "-", re.sub(r"[?।]", " ", native))).strip(" -,;.")


@functools.cache
def apart(value: str, native: str) -> int:
    """How far a Roman spelling and a Nāgarī one are from being the same word, by their consonants."""
    left = roman_letters(ud.normalize("NFD", re.sub(r"\([^()]*\)", "", value)))
    right = native_letters(script_of(re.sub(r"\([^()]*\)", "", native)))
    return aligned(left, right)[0]


def part_bar(value: str, script: str) -> tuple[str, str, str]:
    """{शकन् । र॑टु॒-म॑तु॒ । गृहीतसंशयः} beside ‹shĕkan roṭᵘ-motᵘ›: the spelling, the bar and the Paṇḍits' Sanskrit after it.

    In some places the DSAL text has a bar for a blank or a hyphen of the spelling itself."""
    native, bar, sanskrit = script.partition("।")
    more, end, rest = sanskrit.partition("।")
    before, gaps = len(re.split("[ -]", script_of(native))), re.findall("[ -]", value.strip(" -"))
    if script_of(native) and more.strip(" -") and len(gaps) >= before:
        joined = native.rstrip(" -") + gaps[before - 1] + more.strip(" -")
        if apart(value, joined) <= 1 < apart(value, native):
            return joined, end, rest
    return native, bar, sanskrit


def spellings(native: str) -> list[str]:
    """{शपोश-(शपुशि॒-)त॑लु॒}, with two spellings of a part: every way to read it as one word, the first spelling first."""
    split = re.fullmatch(r"([^()]*)\(([^()]*)\)([^()]*)", native)
    if not split:
        return [native]
    before, inner, after = split.groups()
    member = max(before.rstrip(" -").rfind("-"), before.rstrip(" -").rfind(" ")) + 1
    starts = [before] + [before[:m.start()] + inner.strip(" -") for m in re.finditer("[\u0904-\u0939]", before) if m.start() >= member]
    ways = [start.rstrip(" -") + (joint if after.strip(" -") else "") + after.lstrip(" -") for start in starts for joint in ("", "-", " ")]
    return list(dict.fromkeys(re.sub(r"\s+", " ", way).strip() for way in ways))


def restore_gaps(value: str, native: str) -> str:
    """{ब॑ति॒यिनु॒} beside ‹bȧtⁱ yinᵘ›: a blank that the DSAL text lost after the stroke below a letter."""
    if re.search(r"[()]", value + native) or re.search(r"[˚,।]", native):
        return native
    words, script = value.strip(" -"), script_of(native)
    gaps, spots = re.findall(r"[ -]", words), [m.end() for m in re.finditer("\u0952(?=[\u0904-\u0939])", script)]
    found = []
    for chosen in itertools.combinations(spots, max(0, len(gaps) - len(re.findall(r"[ -]", script)))):
        cut = "".join(part + "\0" * (end in chosen) for end, part in zip((*chosen, 0), (script[a:b] for a, b in zip((0, *chosen), (*chosen, None)))))
        between = re.findall(r"[ \0-]", cut)
        if chosen and all(x in ("\0", y) for x, y in zip(between, gaps)):
            parts = re.split(r"[ \0-]", cut)
            found.append((sum(map(apart, re.split(r"[ -]", ud.normalize("NFD", words)), parts)), "".join(a + b for a, b in zip(parts, gaps + [""]))))
    price, best = min(found, default=(9, ""))
    return ("-" if native.startswith("-") else "") + best if price <= 1 else native


INFINITIVE = re.compile(r"(?:un|[uo]nᵘ|u\u0308n\u0303ᵘ\u0308|a\u0307nⁱ|an\u0303e\u0306)$")


def shift_reph(word: str, native: str) -> str:
    """‹ạbᵃryōv› {अ॑र्ब्योव्}: the r that stands over the following letter, typed one or two letters too early.

    Letters that look alike in print were also taken for one another: त्र or ज for ञ, ञ for त्र, स्व for ख.
    """
    best = (apart(word, native), 0, native)
    for wrong, meant in (("त्र", "ञ"), ("ञ", "त्र"), ("ज", "ञ"), ("स्व", "ख")):
        if wrong in native:
            best = min(best, (apart(word, native.replace(wrong, meant)), 1, native.replace(wrong, meant)))
    for m in re.finditer("\u0930\u094d", native):
        rest = native[m.end():]
        for number, letter in enumerate(re.finditer("[\u0915-\u0939]\u093c*[\u0900-\u0903\u093e-\u094c\u0951\u0952]*\u094d?", rest)):
            if number > 2:
                break
            moved = native[:m.start()] + rest[:letter.end()] + m[0] + rest[letter.end():]
            best = min(best, (apart(word, moved), number + 1, moved))
    return best[2]


FULL_VOWEL = re.compile(r"[aeiou]")


def repair_blanks(form: Form) -> str:
    """Blanks that the DSAL text lost or put inside a word, read back from the Nāgarī."""
    if not form.native or "(" in form.roman or re.search(r"[˚,।]", form.native):
        return ""
    form.native = restore_gaps(form.roman, form.native)
    form.roman = re.sub(r"(?<=\w)([\u0300-\u036f]*)\s+-(?=[^\W\d_])", r"\1-", form.roman)       # ‹phö̆jᵘ̈ -müʦᵘ̈›
    value, native = ud.normalize("NFD", form.roman), script_of(form.native)
    gaps, scripts = re.findall(r"[ -]", value.strip(" -")), re.findall(r"[ -]", native)
    if gaps != scripts and len(gaps) == len(scripts):         # a hyphen that one of the two spellings lost at a line's end
        form.roman, lead = "", re.match(r"[ -]*", value)[0]
        parts = re.split(r"[ -]", value.strip(" -"))
        joined = ["-" if "-" in pair and not (pair[0] == " " and INFINITIVE.search(part)) else " "       # ‹byāli anun› {ब्यालि-अनुन्}
                  for pair, part in zip(zip(gaps, scripts), parts[1:])] + [""]
        form.roman = ud.normalize("NFC", lead + "".join(a + b for a, b in zip(parts, joined)))
        lead = "-" if form.native.startswith("-") else ""
        form.native = lead + "".join(a + b for a, b in zip(re.split(r"[ -]", native), joined))
        printed = ud.normalize("NFC", value)
        return f"{printed} read as {form.roman}, a hyphen restored from the Nāgarī" if form.roman != printed else ""
    if value.count(" ") == native.count(" "):
        return ""
    left, right = roman_letters(value), native_letters(native)
    price, pairs = aligned(left, right)
    if value.count(" ") < native.count(" "):
        blanks = [j for j, x in enumerate(right) if x[0] == " " and j not in pairs.values()]
        if price - 2 * len(blanks) > max(1, len(left) // 5):
            return ""
        found = [left[index][2] for index in range(len(left) - 1)
                 if any(pairs.get(index, 999) < j < pairs.get(index + 1, -1) for j in blanks)
                 and re.match(r"[^\s()-]*[aeiou]", value[left[index][2]:]) and re.search(r"[^\W\d_][\u0300-\u036f]*$", value[:left[index][2]])]
        for position in reversed(found):
            value = value[:position] + " " + value[position:]
        what = "a blank restored from the Nāgarī"
    else:
        blanks = [i for i, x in enumerate(left) if x[0] == " " and i not in pairs]
        if price - 2 * len(blanks) > max(1, len(left) // 6):
            return ""
        found = []
        for i in blanks:                                      # ‹dēv ī› {देवी}, ‹hanga-dü jᵘ̈› {हंग-द॑जू॒}, but ‹kȧrⁱ kȧrⁱ› {क॑रि॒क॑रि॒}
            before, after = re.split(r"[ -]", value[:left[i][1]])[-1], re.split(r"[ -]", value[left[i][2]:])[0]
            if FULL_VOWEL.match(after) or not FULL_VOWEL.search(after) or len(before) == 1:
                found.append(left[i][1:])
        for start, end in reversed(found):
            value = value[:start] + value[end:]
        what = "a blank inside the word taken out with the Nāgarī"
    printed, form.roman = form.roman, ud.normalize("NFC", value)
    return f"{printed} read as {form.roman}, {what}" if found else ""


def members(value: str) -> list[tuple[int, int]]:
    """Where each part of a phrase or compound stands."""
    return [m.span() for m in re.finditer(r"[^\s()-]+", value)]


def learn_members(forms, known: dict[str, collections.Counter]) -> None:
    """Count the spellings of every member, by its letters without raised vowels, that the Nāgarī settles."""
    for form in forms:
        value = ud.normalize("NFD", form.roman)
        if not form.native or not RAISED.search(value):
            continue
        right = read_raised(value, form.native)
        for start, end in members(value):
            spots = list(RAISED.finditer(value, start, end))
            if spots and all(m.start() in right for m in spots):
                known[RAISED.sub("*", value[start:end])][tuple(ud.normalize("NFD", right[m.start()]) for m in spots)] += 1


def by_rule(word: str, position: int, right: dict[int, str], offset: int) -> str | None:
    """A final raised vowel from the vowel before it: ‹ᵒ…ᵘ›, ‹ᵃ̇…ⁱ›, ‹ü…ᵘ̈›, ‹o…ᵘ›, ‹ȧ…ⁱ› (‹ö› takes either)."""
    if re.search(r"\w", re.sub(r"[ᵃᵉⁱᵒᵘ][\u0300-\u036f]*", "", word[position:])):
        return None                                           # not the last letter
    vowels = [(m.start(), m.group(0)) for m in re.finditer(r"[aeiouᵃᵉⁱᵒᵘ][\u0300-\u036f]*", word[:position])]
    if not vowels:
        return None
    start, before = vowels[-1]
    before = ud.normalize("NFC", right.get(offset + start, before))   # as repaired so far
    return {"ᵒ": "ᵘ", "ᵃ̇": "ⁱ", "ᵘ̈": "ᵘ̈", "ü": "ᵘ̈", "ö̆": "ᵘ̈", "ë̆": "ᵘ̈", "o": "ᵘ", "ô": "ᵘ", "ȧ": "ⁱ"}.get(before)


FRONTED = re.compile("(?:[ou]\u0308|a\u0307|i\u0304)[\u0300-\u036f]*[^aeiouᵃᵉⁱᵒᵘ]*$")


def by_gender(votes: collections.Counter, labels: str, before: str) -> str:
    """Of ‹ᵘ› in one spelling and ‹ᵘ̈› in the other the one that the gender or the vowel before it asks for."""
    if set(votes) != {"ᵘ", "ᵘ\u0308"}:
        return ""
    if FRONTED.search(before) or re.search(r"\bf\.", labels):
        return "ᵘ\u0308"
    return "ᵘ" if re.search(r"\b(?:m|adj|p\.p|part)\.", labels) else ""


def repair_raised(form: Form, known: dict[str, collections.Counter], labels: str = "") -> str:
    """Put right the raised vowels of a form; return what was done, or what is left open.

    The Roman letter is evidence only for the first raised vowel of a word.  The Nāgarī, the
    vowel before it and the same word printed elsewhere are the other witnesses.
    """
    value = ud.normalize("NFD", form.roman)
    if not RAISED.search(value):
        return ""
    firsts = {m.start() for w in re.finditer(r"\S+", value) if (m := RAISED.search(value, w.start(), w.end()))}
    right = {k: ud.normalize("NFD", v) for k, v in read_raised(value, form.native).items()} if form.native else {}
    settled, sources, doubts = {}, set(), []
    for start, end in members(value):
        spots = list(RAISED.finditer(value, start, end))
        if not spots:
            continue
        elsewhere = known.get(RAISED.sub("*", value[start:end]), {})
        for number, spot in enumerate(spots):
            here = spot.start()
            printed = spot.group(0) if here in firsts else None
            native = right.get(here)
            rule = by_rule(value[start:end], here - start, settled, start)
            rule = ud.normalize("NFD", rule) if rule else None
            votes = collections.Counter(filter(None, (printed, native, rule)))
            best = votes.most_common(1)[0] if votes else None
            gender = by_gender(votes, labels, value[start:here])
            if best and (len(votes) == 1 or best[1] > 1 or gender):
                choice = gender if best[1] == 1 and gender else best[0]
                if printed and choice == printed:
                    settled[here] = choice
                    continue
                sources.add("from the Nāgarī" if native else "by the spelling rule")
            else:                                             # no witness, or one against another
                common = collections.Counter()
                for spelled, count in elsewhere.items():
                    if all(settled.get(s.start(), spelled[n]) == spelled[n] for n, s in enumerate(spots[:number])):
                        common[spelled[number]] += count
                usual = common.most_common(1)[0] if common else None
                if usual and usual[1] >= 0.8 * sum(common.values()) and (not votes or usual[0] in votes):
                    choice = usual[0]
                    if choice != printed:
                        sources.add("from the same word elsewhere")
                else:
                    choice = printed or native or rule
                    doubts.append(f"{ud.normalize('NFC', value[start:end])}: raised vowel {number + 1} "
                                  + ("not settled" if choice is None else "disputed"))
            if choice:
                settled[here] = choice
    out, position = [], 0
    for spot in RAISED.finditer(value):
        if spot.start() in settled:
            out += [value[position:spot.start()], settled[spot.start()]]
            position = spot.end()
    fixed = ud.normalize("NFC", "".join(out) + value[position:])
    printed, form.roman = form.roman, fixed
    note = [f"{printed} read as {fixed} " + ", ".join(sorted(sources))] if fixed != printed else []
    return "; ".join(note + doubts)


# ------------------------------------------------------------------ every letter of both spellings

# signs with one reading only
FULL = {"\u093e": "ā", "\u093f": "i", "\u0940": "ī", "\u0941": "u", "\u0942": "ū", "\u0947": "ē", "\u0948": "ai", "\u094b": "ō", "\u094c": "au",
        "\u093e\u0951": "ö", "\u0942\u0951": "ǖ", "\u0901\u093e": "ā̃", "\u0901\u0940": "ī̃", "\u0901\u0942": "ū̃", "\u0901\u094b": "ō̃", "\u0901\u0947": "ē̃",
        "\u0901\u093e\u0951": "ö̃", "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ए": "ē", "ऐ": "ai", "ओ": "ō", "औ": "au", "आ\u0951": "ö"}


# rare signs that the book does print for a vowel: ृ and ऋ, ‹hĕndⁱyöñᵘ̈› {ह्य॑न्दि॒या॑ञू॒}, ‹mŏnḍⁱ› {म्वं॑डि॒}, ‹yunᵘ› {यिनु॒},
# ‹dŏhöṭh› {द्वहैठ्}, ‹karañĕ› {कर॑ञ}, ‹aʦūrᵘ̈› {अच़ू॑रू॒}, ‹hishĕr› {हिश्यर्}
AS_PRINTED = re.compile("[\u090b\u0943]|^e\u0306\u094d\\|y~$|^[eo]\u0306.*\u0951|^yu[\u093fइ]|^yu\u0304[\u0940ई]|^o\u0308\u0948|^a\u0951$|^u\u0304\u0303?\u0901?\u0942\u0951$|^o\u094d\\|v~\u0951")

IN_THE_BOOK = re.compile("[\u090b\u0943]|^yu[\u093fइ]|^yu\u0304[\u0940ई]")      # never taken for a slip: ‹smrë̆ʦᵘ̈› {स्मृ॑च़ू॒}, ‹yūtᵘ› {ईतु॒}


class Witness:
    """The Roman and the Nāgarī spelling of every word of the dictionary, compared letter by letter.

    The dictionary itself teaches how each Nāgarī sign is romanised: a reading counts as regular when at
    least one in a hundred words has it.  What is not regular is a slip in one of the two spellings.
    """

    def __init__(self) -> None:
        self.readings: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
        self.writings: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
        self.by_roman: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.by_native: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    @staticmethod
    def words(form) -> list[tuple[str, str]]:
        """The members of a form as ``(roman, nagari)``, where both spellings are divided alike."""
        native = script_of(form.native)
        if "ts" in form.roman and re.search("[चछ]\u093c", ud.normalize("NFD", native)):
            form.roman = form.roman.replace("ts", "ʦ")        # two letters typed for the one
        value = ud.normalize("NFD", form.roman)
        if not native or re.search(r"[˚()]", native + value) or "," in native:
            return []
        left, right = re.split(r"[ -]", value.strip(" -")), re.split(r"[ -]", native)
        return [(a, b) for a, b in zip(left, right) if a and b] if len(left) == len(right) else []

    @staticmethod
    @functools.cache
    def pairs(word: str, native: str) -> tuple[int, list[tuple[int, int, tuple, str]], list[tuple]]:
        """``(price, vowels, consonants)``: each vowel with the Nāgarī signs that stand for it, and what is unlike."""
        left, right = roman_letters(word), native_letters(native)
        price, joined = aligned(left, right)
        taken = set(joined.values())
        vowels, unlike = [], []
        for index, (letter, start, end) in enumerate(left):
            if index not in joined:
                if letter not in ("y", "v"):
                    unlike.append((index, letter, None))
                continue
            place = joined[index]
            if letter != right[place][0] and right[place][0] not in ("N", "", letter + "~") and not (
                    letter == "n" and right[place][0] == "ñ" and right[place][1][-1:] == "\u094d"):      # ‹anjĕ› {अञ्ज्य}
                unlike.append((index, letter, right[place][0]))
            first = start + len(re.match(r"(?:[ʦcktṭpsgdḍbj]\u0323?h|[^\W\d_aeiouᵃᵉⁱᵒᵘ][\u0303\u0307\u0323]?)?", word[start:end], re.I)[0])
            last = end
            following = index + 1
            while following < len(left) and following not in joined and left[following][0] in ("y", "v"):
                last, following = left[following][2], following + 1               # ‹hyuhᵘ› {हिहु॒}
            signs, beyond = "".join(sorted(right[place][1])), place + 1
            while beyond < len(right) and beyond not in taken and right[beyond][0][-1:] in ("~", "N", ""):
                signs, beyond = signs + "|" + right[beyond][0] + "".join(sorted(right[beyond][1])), beyond + 1
            after = right[beyond][1] if beyond < len(right) else ""
            strokes = "\u0952" in after or {"\u0951", "\u0952"} <= set(right[place][1])       # ‹sọ̆kᵒruy› {स्व॑क॒॑रुय्}
            raised = "".join(c for c in after if c in "\u0941\u0942\u093f") if strokes else ""
            kind = "V" if right[place][0] == "" else "P" if right[place][0] in ("ñ", "sh") else "C"      # ञ is ñĕ, श is sha or shĕ
            if first == last and not right[place][1] and place + 1 < len(right) and right[place + 1][0][:1] != "y":
                continue                                      # ‹masjid› {मसजिद्}: inside a word the halant may be left out
            glide = "y" if letter == "y" and word[first:last][:1] == "u" and signs[:1] in tuple("\u093f\u0940इई") else ""     # ‹yunukᵘ› {यिनुकु॒}
            vowels.append((first, last, (kind, signs, raised), glide + word[first:last]))
        unlike += [(None, None, right[place][0]) for place in range(len(right)) if place not in taken and right[place][0][-1:] not in ("~", "")]
        return price, vowels, unlike

    def learn_readings(self, forms) -> None:
        for form in forms:
            for word, native in self.words(form):
                price, vowels, unlike = self.pairs(word, native)
                if not unlike:
                    for _, _, key, vowel in vowels:
                        self.readings[key][vowel] += 1
                        self.writings[key[0], key[2], vowel][key[1].replace("\u0902", "").replace("|N", "")] += 1

    def unusual(self, key: tuple, vowel: str) -> bool:
        """Signs that hardly ever stand for this vowel: {दपुन॒} for {दपुन्}, one small sign typed for another."""
        signs = key[1].replace("\u0902", "").replace("|N", "")
        if AS_PRINTED.search(vowel + signs) or not vowel and "\u0902" in key[1]:
            return False
        ways = self.writings.get((key[0], key[2], vowel), {})
        common = max(ways.values(), default=0)
        return common >= 10 and ways.get(signs, 0) < 0.1 * common

    def regular(self, key: tuple, vowel: str) -> bool:
        if self.unusual(key, vowel):
            return False
        seen = self.readings.get(key, {})
        if seen.get(vowel) and IN_THE_BOOK.search(vowel + key[1]):
            return True
        if vowel == "a" and not key[1] or seen.get(vowel) and sum(seen.values()) < 10 and seen[vowel] == max(seen.values()):
            return True                                       # ‹malⁱñār› {मलि॒ञार्}; a sign too rare to have a rule
        plain = [FULL.get(part, "") for part in key[1].split("|")] if key[0] != "P" or key[1] else []
        return (seen.get(vowel, 0) >= max(3, sum(seen.values()) / 100)
                or (all(plain) and ud.normalize("NFD", "".join(plain)) in (vowel, vowel.lstrip("yv"))))

    def slips(self, word: str, native: str) -> tuple[list, list]:
        """Vowels and consonants on which the two spellings disagree."""
        _, vowels, unlike = self.pairs(word, native)
        return [v for v in vowels if not self.regular(v[2], v[3])], unlike

    def learn_words(self, forms) -> None:
        for form in forms:
            for word, native in self.words(form):
                if not any(self.slips(word, native)):
                    self.by_roman[word][native] += 1
                    self.by_native[native][word] += 1

    def misfit(self, value: str, native: str) -> int:
        """How badly a Nāgarī spelling fits a Roman one; small signs lost or mistyped do not count."""
        if not native:
            return 0
        words, scripts = (re.split(r"[ -]", x) for x in (ud.normalize("NFD", value.strip(" -")), script_of(native)))
        divided = re.findall(r"[ -]", script_of(native)) == re.findall(r"[ -]", value.strip(" -"))
        pairs = [(word, self.small_signs(word, script)[1]) for word, script in zip(words, scripts)] if divided else []
        return 100 * (not divided) + 10 * apart(value, native) + sum(len(x) for pair in pairs for x in self.slips(*pair))

    def choose(self, value: str, options: list[str]) -> str:
        """Of several ways to read the printed Nāgarī the one that spells ``value``."""
        return min(options, key=lambda option: self.misfit(value, option))

    def share_out(self, forms: list) -> list[str]:
        """‹gŏlām, gulām› {ग्वलाम्}: one Nāgarī after several spellings belongs to the spelling that it fits."""
        notes = []
        for earlier, form in itertools.combinations(forms, 2):
            if form.native and not earlier.native and self.misfit(earlier.roman, form.native) < self.misfit(form.roman, form.native):
                notes.append(f"{form.native} belongs to {earlier.roman}, not to {form.roman}")
                earlier.native, form.native = form.native, ""
        return notes

    # -- which of the two spellings slipped

    def settle(self, form) -> list[str]:
        """Put right what the two spellings of a form disagree on; return what was done or left open."""
        members_ = self.words(form)
        if not any(any(self.slips(word, native)) for word, native in members_):
            return []
        notes, fixed = [], []
        for word, native in members_:
            better, script, note = self.judge(word, native)
            fixed.append((better, script))
            notes += filter(None, [note])
        gaps = lambda value: re.findall(r"[ -]", value)
        value, native = ud.normalize("NFD", form.roman).strip(" -"), script_of(form.native)
        join = lambda parts, between: "".join(a + b for a, b in zip(parts, between + [""]))
        form.roman = ud.normalize("NFC", join([x[0] for x in fixed], gaps(value)))
        form.native = ("-" if form.native.startswith("-") else "") + ud.normalize("NFC", join([x[1] for x in fixed], gaps(native)))
        return notes

    def judge(self, word: str, native: str) -> tuple[str, str, str]:
        """``(roman, nagari, note)`` for one word; the word printed elsewhere decides before the kind of slip."""
        vowels, unlike = self.slips(word, native)
        if not vowels and not unlike:
            return word, native, ""
        moved = shift_reph(word, native) if unlike else native
        if moved != native:
            better, script, note = self.judge(word, moved)
            return better, script, ", ".join(filter(None, [f"{native} read as {moved}, letters that look alike or stand over the next one", note]))
        lost_dot = {("ʦ", "c"), ("ʦh", "ch"), ("z", "j")}
        if any(x[1:] in lost_dot for x in unlike):            # the dot below च, छ or ज was left out: ‹ʦhāy› {छाय्}
            better, script = self.by_kind(word, native, [], [x for x in unlike if x[1:] in lost_dot])
            word_, script_, note = self.judge(word, script)
            return word_, script_, ", ".join(filter(None, [f"{native} read as {script}, a dot lost", note]))
        if len(unlike) > max(1, len(roman_letters(word)) // 3):
            return word, native, f"{ud.normalize('NFC', word)} and {native} disagree"
        better, script = self.small_signs(word, native)
        if (better, script) != (word, native) and not any(self.slips(better, script)):
            return better, script, (f"{ud.normalize('NFC', word)} read as {ud.normalize('NFC', better)}, a raised letter and a full one confused" if better != word
                                    else f"{native} read as {script}, one small sign typed for another")
        thus, so = self.by_roman.get(word, {}), self.by_native.get(native, {})
        roman_count, native_count = sum(thus.values()), sum(so.values())
        name = ud.normalize("NFC", word)
        if native_count and native_count >= 5 * roman_count:
            better = max(so, key=so.get)
            return better, native, f"{name} read as {ud.normalize('NFC', better)}, the spelling of {native} elsewhere"
        if roman_count and roman_count >= 5 * native_count:
            better = max(thus, key=thus.get)
            return word, better, f"{native} read as {better}, the spelling of {name} elsewhere"
        better, script = self.by_kind(word, native, vowels, unlike)
        if any(self.slips(better, script)):
            return word, native, f"{name} and {native} disagree"
        changed = [f"{name} read as {ud.normalize('NFC', better)}" if better != word else "",
                   f"{native} read as {script}" if script != native else ""]
        return better, script, ", ".join(filter(None, changed)) + ", a mark lost beside its twin"

    def usual_signs(self, key: tuple, vowel: str) -> str | None:
        """How the Nāgarī nearly always writes this vowel in this place."""
        if "|" in key[1].replace("|N", ""):
            return None
        ways = self.writings.get((key[0], key[2], vowel), {})
        best = max(ways, key=ways.get, default="|")
        return None if "|" in best else best

    def small_signs(self, word: str, native: str) -> tuple[str, str]:
        """{दपुन॒} for {दपुन्}, {अहलु॒} for {अह॑लु॒}, {प॑र्ज़नु॒} for {पर्ज़॑नु॒}: strokes and halants lost, mistyped or set too early.

        Full vowels are left alone, except that a vowel sign may have been lost above the stroke of a raised vowel.
        The last letter comes first, because its raised vowel decides how the one before it is written.
        """
        full = lambda signs: re.sub("[\u0902\u094d\u0951\u0952]", "", signs)
        order = "\u0901\u0902\u0952\u0951"
        passed: set[int] = set()
        for _ in range(12):
            script = ud.normalize("NFD", native)
            left, right = roman_letters(word), native_letters(native)
            _, joined = aligned(left, right)
            spot = lambda first: next((right[joined[i]] for i, x in enumerate(left) if i in joined and x[1] <= first <= x[2] and (first > x[1] or x[0] == "")), None)
            odd = [v for v in self.pairs(word, native)[1] if v[0] not in passed and self.unusual(v[2], v[3])]
            if not odd:
                break
            first, last, key, vowel = odd[-1]
            passed.add(first)
            wanted, place = self.usual_signs(key, vowel), spot(first)
            if wanted is None or place is None:
                continue
            raised = vowel[:1] in tuple("ᵃᵉⁱᵒᵘ")
            final = place[2] == max(x[2] for x in right if x[0][-1:] != "~")
            if raised and place[1] and "\u0952" not in place[1]:
                seen = self.by_native.get(native, {})
                best = max(seen, key=seen.get, default="")
                if best and seen[best] > sum(self.by_roman.get(word, {}).values()):
                    return best, native                       # ‹lagᵘ̈ñᵘ̈› {लग॑ञू॒}: a full letter typed as a raised one
            if final and vowel in ("u", "i", "u\u0308") and "\u0952" in place[1] or final and vowel in ("ᵃ", "ᵉ\u0306") and not place[1]:
                word = word[:first] + {"u": "ᵘ", "i": "ⁱ", "u\u0308": "ᵘ\u0308", "ᵃ": "a", "ᵉ\u0306": "e\u0306"}[vowel] + word[last:]
                continue                                      # ‹phala-wôlu› {-वोलु॒}, ‹pĕṭhᵃ› {प्यठ}
            if not vowel and place[1] not in ("", "\u0952"):
                continue                                      # ‹ʦḍᵘ› {च़॑डु॒}: the Roman lost a vowel
            if vowel == "a" and place[1] == "\u094d" and re.search("[aeo]\u0323\u0306?[^aeiouᵃᵉⁱᵒᵘ]*$", word[:first]):
                word = word[:first] + "ᵃ" + word[last:]                      # ‹pạjarövᵘ̈› {प॑ज्रा॑वू॒}: ạ, ẹ̆ and ọ̆ stand only before raised vowels
                continue
            if full(place[1]) != full(wanted) and not raised:
                continue
            changes = [(place[3] - len(place[1]), place[3], "".join(sorted(set(wanted) | set(place[1]) & {"\u0902"}, key=order.find)))]
            if "\u0951" in wanted and "\u0951" not in place[1]:        # the stroke stands over an earlier letter that has ‹a›
                changes += [(right[place_][3] - 1, right[place_][3], "") for index, place_ in joined.items() if right[place_][1] == "\u0951"
                            and left[index][1] < first and re.match(r"[^\W\d_]\u0323?h?a(?![\u0300-\u036f])", word[left[index][1]:])]
            for start, end, new in sorted(changes, reverse=True):
                script = script[:start] + new + script[end:]
            native = ud.normalize("NFC", script)
        return word, native

    def by_kind(self, word: str, native: str, vowels: list, unlike: list) -> tuple[str, str]:
        """A mark or a letter is lost more often than one is added: the fuller of the two spellings is right."""
        plain = lambda value: "".join(c for c in value if not ud.combining(c))
        left, right = roman_letters(word), native_letters(native)
        _, joined = aligned(left, right)
        back = {place: index for index, place in joined.items()}
        script = ud.normalize("NFD", native)
        to_roman: list[tuple[int, int, str]] = []
        to_native: list[tuple[int, int, str]] = []
        sign_of = {v: k for k, v in reversed(NAGARI.items())}
        for index, letter, other in unlike:
            if index is not None and index in joined:
                start, end = left[index][1], left[index][2]
                spelled = re.match(r"(?:[ʦcktṭpsgdḍbj]\u0323?h|[^\W\d_][\u0303\u0323]?)", word[start:end], re.I)[0]
                place = right[joined[index]]
                if other in (ud.normalize("NFC", letter[0] + "\u0323") + letter[1:], "t" + letter, "ṭ" + letter) or (letter, other) == ("n", "ñ"):
                    to_roman.append((start, start + len(spelled), ud.normalize("NFD", other)))
                elif letter in sign_of and other:
                    to_native.append((place[2], place[2] + len(re.match(r".\u093c*", script[place[2]:])[0]), sign_of[letter]))
        for first, last, key, vowel in vowels:
            seen = self.readings.get(key, {})
            usual = [v for v in sorted(seen, key=seen.get, reverse=True) if self.regular(key, v)]
            fuller = next((v for v in usual if plain(v) == plain(vowel) and len(ud.normalize("NFD", v)) > len(ud.normalize("NFD", vowel))), None)
            if fuller:
                to_roman.append((first, last, fuller))
                continue
            index = next((i for i, x in enumerate(left) if x[1] <= first <= x[2] and i in joined and (first > x[1] or x[0] == "")), None)
            if index is None or vowel[:1] in ("y", "v"):
                continue
            if key[1][-3:] in ("|v~", "|y~") and self.regular((key[0], key[1] + "\u0951", key[2]), vowel):
                glide = right[joined[index] + 1]
                to_native.append((glide[3], glide[3], "\u0951"))      # ‹ʦọ̆kᵒrᵘ› {च़्वक॒॑रु॒}: the stroke over व or य lost
                continue
            place = right[joined[index]]
            wanted = max(((count[vowel], k) for k, count in self.readings.items()
                          if k[0] == key[0] and k[2] == key[2] and "|" not in k[1] and "|" not in key[1] and self.regular(k, vowel)), default=(0, None))[1]
            if wanted is not None:
                order = "\u0901\u0902\u0952\u0951"
                marks = "".join(sorted(set(wanted[1]) | set(place[1]) & {"\u0902"}, key=order.find))
                to_native.append((place[3] - len(place[1]), place[3], marks))
        for start, end, new in sorted(to_roman, reverse=True):
            word = word[:start] + new + word[end:]
        for start, end, new in sorted(to_native, reverse=True):
            script = script[:start] + new + script[end:]
        return word, ud.normalize("NFC", script) if to_native else native
