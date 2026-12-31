"""Malayalam words: their transcription, which ones are spellings of each other, and the words that Gundert prints short.

``ഭാഗ്യക്കേടു, — ദോഷം`` stands for ഭാഗ്യക്കേടു and ഭാഗ്യദോഷം, ``തലനാൾ, തലേ —`` for തലനാൾ and തലേനാൾ.
"""

from __future__ import annotations

import re

from malayalam import CHILLU, CONSONANTS, LETTER, SIGNS, VIRAMA, transliterate

FINAL = "ംൻർൽൾൺൿഃ"
C, V = "".join(CONSONANTS), "".join(SIGNS)
AKSHARA = re.compile(rf"[{C}](?:{VIRAMA}[{C}])*(?:[{V}]|{VIRAMA}(?![{C}]))?[{FINAL}]?|[^\s]")
ENDINGS = {"വാൻ", "വതി", "സ്ഥൻ", "കാരൻ", "കാരി", "ശാലി", "ശീലൻ", "മാൻ", "ആളൻ", "കാർ"}
OPEN = {final: letter for letter, final in CHILLU.items()}
ONE_SYLLABLE = re.compile(rf"[{C}](?:{VIRAMA}[{C}])*(?:[ാീൂേോൈ][{FINAL}]?|[ിുെൊ][ൽൾൻൺ]|[ൽൾ])")      # കൈ, കാൽ, മുൾ, but not ദം
UNLIKELY = re.compile(rf"(.){VIRAMA}\1|[{''.join(SIGNS)}ൻർൽൾൺളഴണങ]|[ങഞണനമ]{VIRAMA}[കഗചജടഡതദപബ]")      # what no word begins with
GLIDES = {"യാ": "ആ", "യി": "ഇ", "യീ": "ഈ", "യെ": "എ", "യേ": "ഏ", "യൊ": "ഒ", "യോ": "ഓ", "വു": "ഉ", "വൂ": "ഊ", "വൊ": "ഒ", "വോ": "ഓ"}


def translit(word: str, final: str = "u") -> str:
    """Malayalam in the transcription of the DEDR; ṁ is written as the nasal that it stands for."""
    text = transliterate(word, final)
    for stops, nasal in (("kg", "ṅ"), ("cj", "ñ"), ("ṭḍ", "ṇ"), ("td", "n"), ("pb", "m")):
        text = re.sub(f"ṁ(?=[{stops}])", nasal, text)
    text = re.sub(r"ṁ(?![^\W\d_])", "m", text)
    return re.sub("chś|chch|cch", "cch", text)


def written(word: str, sanskrit: bool = False) -> str:
    """The word as Jambu writes it: with the final half-u, but not a Sanskrit stem that ends in a single consonant (ത്വക്)."""
    return translit(word, "" if sanskrit and re.search(rf"(?<!{VIRAMA})[കചദപഭഷസ]{VIRAMA}$", word) else "u")


LATIN = [(re.compile(pattern), right) for pattern, right in (
    ("t\u0301t\u0301", "ṟṟ"), ("r\u0300", "ṟ"), ("R\u0300", "Ṟ"), ("č", "c"), ("Č", "C"), ("ǰ", "j"), ("ń", "ñ"), ("ǹ", "n"), ("ġ", "g"), ("γ", "k"), ("δ", "t"), ("ϰ", "kh"),
    (r"š(?=[ṭṇpn])|(?<=[Kk])š|(?<=r̥)š(?=i)|(?<=[Pp]uru)š|(?<=Ni)š(?=adh)|(?<=Vi)š(?=u\b)|(?<=Pi)š(?=ār)", "ṣ"), ("š", "ś"), ("Š", "Ś"),
)]


def latin(text: str) -> str:
    """The names that Gundert prints in Latin letters, in the letters used here: ``Kr̥šṇa`` is Kr̥ṣṇa, ``Kur̀umbar`` Kuṟumbar."""
    for pattern, right in LATIN:
        text = pattern.sub(right, text)
    return text


def parted(word: str) -> str:
    """``കലിഇറക്കുക`` is two words: the letters for vowels without a consonant stand only at the beginning of one."""
    return re.sub(rf"(?<=[{C}{V}{FINAL}{VIRAMA}])(?=[അ-ഔ])", " ", word)


def spelled(word: str) -> str:
    """A Malayalam word for comparison: without blanks, the final half-u, and the doubling that Gundert is not firm in."""
    word = re.sub(r"\s+", "", word)
    word = re.sub(f"(?:{VIRAMA}|ു)$", "", word)
    for final, letter in (("ൺ", "ണ"), ("ൻ", "ന"), ("ർ", "ര"), ("ൽ", "ല"), ("ൾ", "ള")):
        word = re.sub(f"{final}(?=[{''.join(CONSONANTS)}])", letter + VIRAMA, word)
    return re.sub(rf"(ര{VIRAMA})(.){VIRAMA}\2", r"\1\2", word)


def skeleton(word: str) -> str:
    """The consonants of a word without length, voice, aspiration and place of the nasals."""
    text = translit(word).replace("h", "")
    for some, one in (("ṅñṇṁ", "n"), ("g", "k"), ("j", "c"), ("ḍ", "ṭ"), ("d", "t"), ("b", "p"), ("śṣ", "s"), ("ṟ", "r"), ("ḷḻ", "l")):
        text = re.sub(f"[{some}]", one, text)
    return re.sub(r"(.)\1", r"\1", re.sub(r"[aiueoāīūēōr̥̄ ]", lambda m: "r" if m.group(0) == "r" else "", text))


GENDER = re.compile(r"(?:[ിീ]|ത്തി|ച്ചി|ിണി|ൾ|ാൾ)$")
PLURAL = re.compile(r"(?:മാർ|ർ|കൾ|ങ്ങൾ)$")
ALIKE = [set(pair) for pair in ("cs", "cy", "sy", "rl", "rn", "ḷr", "ḷl", "mv", "mn", "nñ", "pv", "vy", "kv", "ky", "tṭ", "ct", "nl", "nḷ", "ñy", "hk", "ts", "td")]


def distance(a: str, b: str) -> int:
    """How many consonants differ; one that turns into an unlike one counts twice."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (0 if x == y else 1 if {x, y} in ALIKE else 2))
    return row[-1]


def variant(one: str, other: str) -> bool:
    """Whether two words printed side by side are spellings of one word, not synonyms or a man and a woman."""
    if one[-1] in "ൻർ" and (GENDER.search(other) or PLURAL.search(other)):
        return False
    a, b = skeleton(one), skeleton(other)
    return a[:1] == b[:1] and (a == b or min(len(a), len(b)) > 2 and distance(a, b) <= (2 if min(len(a), len(b)) > 6 else 1))


def joined(text: str) -> str:
    """Close DSAL's blanks at the line ends of the book, where the second part cannot begin a word."""
    return re.sub(rf"(?<=[{LETTER}])\s+(?={UNLIKELY.pattern})", "", text)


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


def plain(piece: str) -> str:
    """The consonants of a syllable."""
    return re.sub(rf"[{V}{FINAL}]", "", piece)


def begin(word: str, part: str) -> str:
    """``word`` with another beginning: തലനാൾ, തലേ — is തലേനാൾ, and പോർക്കൊല്ലി, ശ്രീപോ — is ശ്രീപോർക്കൊല്ലി."""
    pieces, new = aksharas(word), aksharas(part)
    if len(new) == 1:
        first, tail = pieces[0], "".join(pieces[1:])
        end = first[-1] if first[-1] in FINAL and part[-1] not in FINAL else ""
        if part == plain(part) and plain(first) != part and first[0] in CONSONANTS:      # ദായാദി, ത — is തായാദി
            return part + first[len(plain(first)):] + tail
        return part + end + tail                                                         # ചിൽകാരം, ചീ — is ചീൽകാരം
    order = sorted(range(min(len(pieces) - 1, len(new) + 1)), key=lambda i: abs(i + 1 - len(new)))
    for same in (lambda a, b: a == b, lambda a, b: plain(a) == plain(b), lambda a, b: plain(a)[-1:] == plain(b)[-1:] != ""):
        for i in order:
            if same(pieces[i], new[-1]):
                end = pieces[i][-1] if pieces[i][-1] in FINAL and part[-1] not in FINAL else ""
                return part + end + "".join(pieces[i + 1:])
    if pieces[0] == new[0]:                                                              # സിലീന്ധ്രം, സിളീ — is സിളീന്ധ്രം
        return part + "".join(pieces[len(new):])
    return part + word                                                                   # പേരൂർ, തൃശ്ശിവ — is തൃശ്ശിവപേരൂർ


def middle(word: str, part: str) -> str:
    """``word`` with another syllable inside: രാക്കുത്തൻ, — വു — is രാവുത്തൻ."""
    pieces = aksharas(word)
    vowel = lambda piece: re.sub(rf"[{C}{VIRAMA}{FINAL}]", "", piece)
    inner = range(1, len(pieces))
    for same in (lambda a: plain(a) == plain(part), lambda a: plain(a)[-1:] == plain(part)[-1:], lambda a: vowel(a) == vowel(part)):
        for i in inner:
            if same(pieces[i]) and pieces[i] != part:
                end = pieces[i][-1] if pieces[i][-1] in FINAL and i < len(pieces) - 1 and part[-1] not in FINAL else ""
                return "".join(pieces[:i]) + part + end + "".join(pieces[i + 1:])
    return ""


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
