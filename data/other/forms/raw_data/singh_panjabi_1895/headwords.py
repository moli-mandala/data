"""Compare Singh's roman headword with the Gurmukhi printed beside it.

The two spellings say the same thing twice, so each is a check on the other.  `pair` lines them up letter by
letter and `differences` lists every place where they disagree.  Two habits of the printer are put into the
standard Unicode order on the way: the addak is printed over the letter it doubles, and DSAL left a bare
virama where the page has a small r under the letter.
"""
from functools import cache
import unicodedata

NUKTA, VIRAMA, ADDAK, TIPPI, BINDI = '\u0a3c', '\u0a4d', '\u0a71', '\u0a70', '\u0a02'
CONSONANTS = {
    'ਕ': 'k', 'ਖ': 'kh', 'ਗ': 'g', 'ਘ': 'gh', 'ਙ': 'n̄g', 'ਚ': 'ch', 'ਛ': 'chh', 'ਜ': 'j', 'ਝ': 'jh', 'ਞ': 'ñ',
    'ਟ': 'ṭ', 'ਠ': 'ṭh', 'ਡ': 'ḍ', 'ਢ': 'ḍh', 'ਣ': 'ṉ', 'ਤ': 't', 'ਥ': 'th', 'ਦ': 'd', 'ਧ': 'dh', 'ਨ': 'n',
    'ਪ': 'p', 'ਫ': 'ph', 'ਬ': 'b', 'ਭ': 'bh', 'ਮ': 'm', 'ਯ': 'y', 'ਰ': 'r', 'ਲ': 'l', 'ਵ': 'w', 'ਸ': 's', 'ਹ': 'h',
    '\u0a5c': 'ṛ', '\u0a36': 'sh', '\u0a59': 'kh', '\u0a5a': 'g', '\u0a5b': 'z', '\u0a5e': 'f', '\u0a33': 'ḷ',
}
# letters written with a dot below: one code point while we work, base letter + nukta in the output (NFC)
DOTTED = {'ਡ': '\u0a5c', 'ਸ': '\u0a36', 'ਖ': '\u0a59', 'ਗ': '\u0a5a', 'ਜ': '\u0a5b', 'ਫ': '\u0a5e', 'ਲ': '\u0a33'}
VOWELS = {'ਅ': 'a', 'ਆ': 'á', 'ਇ': 'i', 'ਈ': 'í', 'ਉ': 'u', 'ਊ': 'ú', 'ਏ': 'e', 'ਐ': 'ai', 'ਓ': 'o', 'ਔ': 'au'}
SIGNS = {'ਾ': 'á', 'ਿ': 'i', 'ੀ': 'í', 'ੁ': 'u', 'ੂ': 'ú', 'ੇ': 'e', 'ੈ': 'ai', 'ੋ': 'o', 'ੌ': 'au'}
SIGN_OF = {roman: sign for sign, roman in SIGNS.items()}
VOWEL_OF = {roman: letter for letter, roman in VOWELS.items()}
LETTER_OF = {'v': 'ਵ', **{roman: letter for letter, roman in reversed(CONSONANTS.items())}}
UNASPIRATED = {'kh': 'k', 'gh': 'g', 'chh': 'ch', 'jh': 'j', 'ṭh': 'ṭ', 'ḍh': 'ḍ', 'th': 't', 'dh': 'd',
               'ph': 'p', 'bh': 'b', 'sh': 's'}
SUBSCRIPTS = {'ਰ', 'ਹ', 'ਵ', 'ਯ'}
LABIALS = {'ਪ', 'ਫ', 'ਬ', 'ਭ', 'ਮ', 'ਵ', '\u0a5e'}
# roman spellings that one letter may stand for besides its usual one
ALSO = {'ਫ': ('f',), '\u0a5e': ('ph',), 'ਵ': ('v',), '\u0a5b': ('j',), 'ਜ': ('z',), '\u0a33': ('l',),
        'ਙ': ('ng', 'ngg', 'n̄gg', 'ṇg', 'ṇgg')}


class Unit:
    """One Gurmukhi letter with its vowel (C), a free vowel (V), a nasal sign (N) or a space (S)."""
    __slots__ = ('kind', 'letter', 'vowel')

    def __init__(self, kind, letter, vowel=''):
        self.kind, self.letter, self.vowel = kind, letter, vowel


def units(gurmukhi):
    """Cut Gurmukhi into units, and list the addaks by the number of units that stand before each."""
    text = unicodedata.normalize('NFD', gurmukhi)
    for base, dotted in DOTTED.items():
        text = text.replace(base + NUKTA, dotted)
    out, addaks, i = [], [], 0
    while i < len(text):
        ch = text[i]
        i += 1
        if ch in CONSONANTS:
            out.append(Unit('C', ch, 'a'))
        elif ch in VOWELS:
            out.append(Unit('V', ch, VOWELS[ch]))
        elif ch in SIGNS:
            if out and out[-1].kind == 'C' and out[-1].vowel == 'a':
                out[-1].vowel = SIGNS[ch]
            else:
                out.append(Unit('X', ch, SIGNS[ch]))
        elif ch == VIRAMA and out and out[-1].kind == 'C':
            carried, out[-1].vowel = out[-1].vowel, ''
            if i < len(text) and text[i] in SUBSCRIPTS:
                if carried != 'a':  # the vowel sign was typed before the small letter
                    out.append(Unit('C', text[i], carried))
                    i += 1
            else:  # a bare virama is a small r that DSAL lost
                out.append(Unit('C', 'ਰ', carried))
        elif ch in (TIPPI, BINDI):
            out.append(Unit('N', ch, 'ṇ'))
        elif ch == ADDAK:
            addaks.append(len(out))
        elif ch in ' -':
            out.append(Unit('S', ' ', ' '))
        else:
            out.append(Unit('?', ch))
    return out, addaks


def clean_roman(roman):
    """Lower case, one accent per mark: á í ú long, ṇ the nasal signs, ṉ the letter ਣ, n̄g the letter ਙ."""
    text = unicodedata.normalize('NFC', roman).lower()
    for old, new in (('ń', 'n̄'), ('ṅ', 'n̄'), ('ù', 'ú'), ('ó', 'o'), ('-', ' ')):
        text = text.replace(old, new)
    return ' '.join(text.split()).strip(' .,')


PIECES = ('chchh', 'chch', 'kkh', 'ggh', 'jjh', 'ṭṭh', 'ḍḍh', 'tth', 'ddh', 'pph', 'bbh', 'ssh', 'chh', 'kh', 'gh',
          'jh', 'ṭh', 'ḍh', 'th', 'dh', 'ph', 'bh', 'sh', 'ch', 'n̄gg', 'ṇgg', 'ngg', 'n̄g', 'ng', 'ai', 'au')
LONGEST = max(map(len, PIECES))
VOWEL_PIECES = set(SIGN_OF) | {'a'}
CLOSE = {frozenset(pair) for pair in (('a', 'á'), ('i', 'í'), ('u', 'ú'), ('e', 'ai'), ('o', 'au'))}


def pieces(roman, j):
    return _pieces(roman[j:j + LONGEST])


@cache
def _pieces(text):
    found = [piece for piece in PIECES if text.startswith(piece)]
    if text[:1] == text[1:2] or text[1:2] == '\u0304':
        found.append(text[:2])
    return (*found, text[0])


def single(piece):
    """The letter behind a doubled spelling, and whether it was doubled."""
    for full in UNASPIRATED:
        if piece == UNASPIRATED[full] + full:
            return full, True
    if piece == 'chch':
        return 'ch', True
    if len(piece) == 2 and piece[0] == piece[1]:
        return piece[0], True
    return piece, False


@cache
def _pair(gurmukhi, roman):
    row, _ = units(gurmukhi)
    steps = []  # (kind, value, index of the unit)
    for i, unit in enumerate(row):
        if unit.kind == 'C':
            steps += [('C', unit.letter, i), ('v', unit.vowel, i)]
        elif unit.kind in 'VX':
            steps.append(('V', unit.vowel, i))
        else:
            steps.append((unit.kind, unit.letter, i))

    def follows_nasal(i):
        return i > 0 and row[i - 1].kind == 'N'

    @cache
    def go(s, j):
        if s == len(steps) and j == len(roman):
            return 0, ()
        best = (10 ** 6, ())

        def offer(cost, rest, step):
            nonlocal best
            if rest[0] + cost < best[0]:
                best = (rest[0] + cost, (step,) + rest[1])

        if j < len(roman) and roman[j] == ' ':
            offer(0, go(s, j + 1), (None, ' ', False, True))
        if s < len(steps):
            kind, value, i = steps[s]
            if kind == 'v' and value in ('a', ''):
                offer(0, go(s + 1, j), (s, '', False, True))
            elif kind == 'S':
                offer(0, go(s + 1, j), (s, '', False, True))
            else:
                offer(1 if kind == '?' else 2, go(s + 1, j), (s, '', False, False))
            if j < len(roman):
                for piece in pieces(roman, j):
                    rest = go(s + 1, j + len(piece))
                    if kind in 'vV' and piece in VOWEL_PIECES:
                        same = piece == value or (value == '' and piece == 'a')
                        near = frozenset((value, piece)) in CLOSE or value in ('a', '')
                        offer(0 if same else 1 if near else 1.5, rest, (s, piece, False, same))
                    elif kind == 'C' and piece not in VOWEL_PIECES and piece != ' ':
                        base, doubled = single(piece)
                        same = base == CONSONANTS[value] or base in ALSO.get(value, ())
                        if follows_nasal(i):
                            doubled = False  # a stop doubled after a nasal (-ṇgg-, -ṇjj-) is only a spelling
                        offer(0 if same else 1.2, rest, (s, piece, doubled, same))
                    elif kind == 'N':
                        labial = i + 1 < len(row) and row[i + 1].letter in LABIALS
                        same = piece == 'ṇ' or (piece == 'm' and labial)
                        if same or piece in ('n', 'ṉ', 'm', 'n̄'):
                            offer(0 if same else 1, rest, (s, piece, False, same))
        if j < len(roman) and roman[j] != ' ':
            for piece in pieces(roman, j):
                offer(2, go(s, j + len(piece)), (None, piece, False, False))
        return best

    cost, path = go(0, 0)
    return tuple(steps), cost, path


def pair(gurmukhi, roman):
    """(steps, cost, path): cost 0 means that the two spellings agree."""
    return _pair(gurmukhi, clean_roman(roman))


def differences(gurmukhi, roman):
    """[(what the Gurmukhi has, what the roman has)], empty where the two agree"""
    steps, _, path = pair(gurmukhi, roman)
    return [('' if s is None else steps[s][1], piece) for s, piece, _, same in path if not same]


def write(row, doubled):
    """Gurmukhi in standard order: the addak stands before the letter it doubles."""
    text = ''
    for unit, twice in zip(row, doubled):
        if twice:
            text += ADDAK
        if unit.kind == 'C':
            text += unit.letter + ('' if unit.vowel == 'a' else VIRAMA if unit.vowel == '' else SIGN_OF[unit.vowel])
        else:
            text += unit.letter
    return unicodedata.normalize('NFC', text)


def standard(gurmukhi, roman):
    """The Gurmukhi as printed, in standard order; letters that the roman contradicts are left as they are.

    A letter counts as doubled where the roman doubles it.  An addak that has no doubled letter in the roman is
    kept before the letter that it is printed over, except after a nasal, where it says nothing.
    """
    row, addaks = units(gurmukhi)
    steps, _, path = pair(gurmukhi, roman)
    doubled = [False] * len(row)
    for s, _, twice, _ in path:
        if s is not None and twice:
            doubled[steps[s][2]] = True
    from_roman = list(doubled)
    for after in addaks:
        over = after - 1 if after > 1 else after
        near = {i for i in (after - 1, after) if 0 <= i < len(row)}
        if any(from_roman[i] for i in near) or over >= len(row):
            continue
        if row[over].kind == 'N' and over > 0:
            over -= 1
        while over > 0 and row[over - 1].kind == 'C' and row[over - 1].vowel == '':
            over -= 1  # printed over a letter that carries another below it
        if row[over].kind == 'C' and (over == 0 or row[over - 1].kind != 'N'):
            doubled[over] = True
    return write(row, doubled)
