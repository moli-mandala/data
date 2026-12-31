"""Write out the words that Gundert prints short: ``ഭാഗ്യക്കേടു, — ദോഷം`` stands for ഭാഗ്യക്കേടു and ഭാഗ്യദോഷം."""

from __future__ import annotations

import re

from malayalam import CHILLU, CONSONANTS, SIGNS, VIRAMA

FINAL = "ംൻർൽൾൺൿഃ"
C, V = "".join(CONSONANTS), "".join(SIGNS)
AKSHARA = re.compile(rf"[{C}](?:{VIRAMA}[{C}])*(?:[{V}]|{VIRAMA}(?![{C}]))?[{FINAL}]?|[^\s]")
ENDINGS = {"വാൻ", "വതി", "സ്ഥൻ", "കാരൻ", "കാരി", "ശാലി", "ശീലൻ", "മാൻ", "ആളൻ", "കാർ"}
OPEN = {final: letter for letter, final in CHILLU.items()}
ONE_SYLLABLE = re.compile(rf"[{C}](?:{VIRAMA}[{C}])*(?:[ാീൂേോൈ][{FINAL}]?|[ിുെൊ][ൽൾൻൺ]|[ൽൾ])")      # കൈ, കാൽ, മുൾ, but not ദം
GLIDES = {"യാ": "ആ", "യി": "ഇ", "യീ": "ഈ", "യെ": "എ", "യേ": "ഏ", "യൊ": "ഒ", "യോ": "ഓ", "വു": "ഉ", "വൂ": "ഊ", "വൊ": "ഒ", "വോ": "ഓ"}


def aksharas(word: str) -> list[str]:
    return AKSHARA.findall(word)


def simple(member: str) -> str:
    """The second member of a compound without the doubling of its first consonant."""
    return member[2:] if re.match(rf"(.){VIRAMA}\1", member) else member


def is_member(word: str, known) -> bool:
    """Whether this can be the second member of a compound, its first consonant doubled or after a glide."""
    word = simple(word)
    if len(aksharas(word)) == 1:
        return bool(ONE_SYLLABLE.fullmatch(word)) and word in known
    return word in ENDINGS or word in known or word[:2] in GLIDES and GLIDES[word[:2]] + word[2:] in known


def last_member(word: str, known) -> int:
    """Where the last member of a compound begins: the longest ending that is a word of the dictionary, or 0."""
    starts, i = [], 0
    for part in aksharas(word):
        starts.append(i)
        i += len(part)
    return next((start for start in starts[1:] if is_member(word[start:], known)), 0)


def begin(word: str, part: str) -> str:
    """``word`` with another beginning: തലനാൾ, തലേ — is തലേനാൾ, and പോർക്കൊല്ലി, ശ്രീപോ — is ശ്രീപോർക്കൊല്ലി."""
    pieces, new = aksharas(word), aksharas(part)
    letters = lambda piece: re.sub(rf"[{V}{FINAL}]", "", piece)
    order = sorted(range(min(len(pieces) - 1, len(new) + 1)), key=lambda i: abs(i + 1 - len(new)))
    for same in (lambda a, b: a == b, lambda a, b: letters(a) == letters(b), lambda a, b: letters(a)[-1] == letters(b)[-1]):
        for i in order:
            if same(pieces[i], new[-1]):
                return part + "".join(pieces[i + 1:])
    return part + "".join(pieces[len(new):])


def complete(word: str, part: str, known, first: str = "") -> str:
    """``part`` with the beginning of ``word`` that it was printed without, or "" when that is not clear.

    ``known`` holds the words of the dictionary and ``first`` the word that the compound begins with.
    """
    pieces, tail = aksharas(word), aksharas(part)
    bare = word[:-1] if word[-1] in FINAL else word
    if part in FINAL:                                                   # ഒരുവൻ, — ൾ
        return (bare if bare != word else "".join(pieces[:-1])) + part
    same = next((i for i, (a, b) in enumerate(zip(word, part)) if a != b), min(len(word), len(part)))
    if not re.match(rf"(.){VIRAMA}\1", part) and (same > 1 or same and len(tail) >= len(pieces) - 1 and len(tail) > 1):      # a whole word after all
        return part
    if word[-1] in "ൽൾ" and part[0] in "ലള":                            # ആത്തോൾ, — ലമ്മ
        return bare + part
    if part == "ത്വം":
        return (word[:-1] if word[-1] == "ത" else bare) + part
    if re.search("ക്ക$", word) and re.match(rf"(.){VIRAMA}\1.*ക$", part) and len(tail) < 3:
        return word[:-3] + part                                         # നഷ്ടപ്പെടുക്ക, — ത്തുക
    if re.match(f"[നരലളണ]{VIRAMA}", part):                              # അയൽപക്ഷം, — ല്പക്കം
        word = re.sub(f"([ൻർൽൾൺ])(?=[{C}])", lambda m: OPEN[m.group(1)] + VIRAMA, word)
        pieces = aksharas(word)
    member = is_member(part, known)
    if len(tail) == 1 and pieces[-1][0] == part[0]:                     # താർതാവൽ, — വിൽ
        out = "".join(pieces[:-1]) + part
        if out != word:
            return out
    split = last_member(word, known)
    stem = first.rstrip(FINAL + VIRAMA)
    if not split and len(stem) > 1 and word.startswith(stem) and len(word) > len(stem) + 1:
        split = len(stem)
    if part[0] in SIGNS:                                                # ധൈര്യവാൻ, — ാന്വിതൻ and ചക്കാൻ, — ാത്തി
        if len(tail) < 3 or word[split:split + 1] == part[0]:
            at = word.rfind(part[0]) if len(tail) < 3 else split
            return word[:at] + part if at > 0 else ""
        return word[:split] + part if split and word[split - 1] in CONSONANTS else ""
    while split and word[split] in SIGNS:
        split += 1
    places = []                                                         # where the beginning of ``part`` stands in ``word``
    for i in range(1, len(word)):
        n = 0
        while n < min(len(part), len(word) - i) and part[n] == word[i + n]:
            n += 1
        near = i == split or n > 1 and i > split if member and split else i >= split - 2 or n > 2
        if n and word[i - 1] != VIRAMA and near and word[:i] + part != word:
            places.append((abs(len(aksharas(word[i:])) - len(tail)) > 1, -n, -i))
    at = -min(places)[2] if places else 0
    if at:
        out = word[:at] + part
    elif part in ("ണി", "നി", "ച്ചി") and word[-1] in "ിീ" or part[0] == "യ" and word[-1] in "ിീെേൈ" or part == "ക" and word[-1] == "ു":
        out = word + part                                               # ചിത്രി, — ണി
    elif part in ("കം", "കൻ", "നം") and bare != word:
        out = bare + part
    elif len(tail) == 1 and not member:                                 # മാലാക, — ഹ
        out = "".join(pieces[:-1]) + part
    elif not member and 1 < len(tail) < len(pieces) and tail[-1] == pieces[-1]:     # ചെലവഴിക്ക, — റുക്ക
        out = "".join(pieces[: -len(tail)]) + part
    elif split:
        at, out = split, word[:split] + part
    elif word[-1] == VIRAMA:
        out = f"{word} {part}"
    elif re.match(rf"(.){VIRAMA}\1", part) and bare == word:             # രോമ, — ക്കാരൻ
        out = word + part
    else:
        return ""
    if at and member and re.match(rf"{part[0]}{VIRAMA}{part[0]}", word[at:]) and part[1:2] != VIRAMA:
        out = word[:at] + part[0] + VIRAMA + part                       # കടപ്പാശി, — പായൽ
    return re.sub(rf"([നരലളണ]){VIRAMA}(?![{C}])", lambda m: CHILLU[m.group(1)], out)
