"""Roman transliteration of Mewaram's Sindhi.

`roman(word)` gives a transliteration that keeps every Sindhi letter apart: implosives are b̤ d̤ j̈ g̤ in
Mewaram's own preface, here ḇ ḍ̠ j̄ g̠ as in Turner; the letters that Sindhi keeps only in Persian and Arabic
words are s̱ ḥ ẕ ṣ ż t̤ ẓ ʿ ġ.  The sound profile conversion/mewaram-sindhi.txt turns this into Jambu's letters.

A short vowel that the print does not show comes out as '?', so that nothing is supplied silently.
"""
import re
import unicodedata
from functools import cache

FATHA, KASRA, DAMMA, SHADDA, SUKUN, SUPER_ALEF = '\u064e', '\u0650', '\u064f', '\u0651', '\u0652', '\u0670'
MARKS = '\u064b\u064c\u064d' + FATHA + DAMMA + KASRA + SHADDA + SUKUN + '\u0654' + SUPER_ALEF
CONSONANTS = {
    'ب': 'b', 'ٻ': 'ḇ', 'ڀ': 'bh', 'ت': 't', 'ٿ': 'th', 'ٽ': 'ṭ', 'ٺ': 'ṭh', 'ث': 's̱', 'پ': 'p', 'ج': 'j', 'ڄ': 'j̄',
    'ڃ': 'ñ', 'چ': 'c', 'ڇ': 'ch', 'ح': 'ḥ', 'خ': 'x', 'د': 'd', 'ڌ': 'dh', 'ڏ': 'ḍ̠', 'ڊ': 'ḍ', 'ڎ': 'ḍ̠', 'ڍ': 'ḍh',
    'ذ': 'ẕ', 'ر': 'r', 'ڙ': 'ṛ', 'ز': 'z', 'س': 's', 'ش': 'ś', 'ص': 'ṣ', 'ض': 'ż', 'ط': 't̤', 'ظ': 'ẓ', 'ع': 'ʿ',
    'غ': 'ġ', 'ف': 'f', 'ڦ': 'ph', 'ق': 'q', 'ڪ': 'k', 'ک': 'kh', 'گ': 'g', 'ڳ': 'g̠', 'ڱ': 'ṅ', 'ل': 'l', 'م': 'm',
    'ن': 'n', 'ڻ': 'ṇ', 'و': 'v', 'ه': 'h', 'ہ': 'h', 'ي': 'y',
}
SHORT = {FATHA: 'a', KASRA: 'i', DAMMA: 'u'}
TANWIN = {'\u064b': 'an', '\u064c': 'un', '\u064d': 'in'}
HOMORGANIC = {
    'k': 'ṅ', 'kh': 'ṅ', 'g': 'ṅ', 'gh': 'ṅ', 'g̠': 'ṅ', 'c': 'ñ', 'ch': 'ñ', 'j': 'ñ', 'jh': 'ñ', 'j̄': 'ñ',
    'ṭ': 'ṇ', 'ṭh': 'ṇ', 'ḍ': 'ṇ', 'ḍh': 'ṇ', 'ḍ̠': 'ṇ', 't': 'n', 'th': 'n', 'd': 'n', 'dh': 'n', 't̤': 'n',
    'p': 'm', 'ph': 'm', 'b': 'm', 'bh': 'm', 'ḇ': 'm',
}
TILDE = '\u0303'
SHORT_VOWELS, LONG_VOWELS = ('a', 'i', 'u'), ('ā', 'ī', 'ū', 'e', 'o', 'ai', 'au')
ALEF, HAMZA = 'اآ', 'ءئؤٴ'
# Letters that were keyed with another code point for the same printed letter.
SAME_LETTER = {
    '\u0679': 'ڻ', '\u06cc': 'ي', '\u0649': 'ي', '\u0643': 'ڪ', '\u0676': 'ؤ', '\u06c0': 'ہ', '\u06d5': 'ہ', '\u0629': 'ت',
}


@cache
def clean(text):
    """The printed spelling with one code point per letter; ۇ is the letter و with its damma."""
    text = unicodedata.normalize('NFKC', text)
    text = re.sub('[\u200b-\u200f\u0640\ufeff]', '', text).replace('ۇ', 'و' + DAMMA)
    for wrong, right in SAME_LETTER.items():
        text = text.replace(wrong, right)
    text = unicodedata.normalize('NFC', text)
    text = re.sub('([%s])\\1+' % MARKS, r'\1', text)
    text = re.sub('[%s]{2,}' % MARKS, one_vowel, text)
    text = re.sub(r'\s+', ' ', re.sub('([۾۽])', r' \1 ', text)).strip()
    text = re.sub('\u064b\u0627(?=[ -]|$)', '\u0627\u064b', text)                  # مصلحتًا and مصلحتاً
    return re.sub('([^%s])([%s]+)(?=(.?))' % (MARKS, MARKS), single, text)


def single(found):
    """A double vowel mark stands only in Arabic adverbs in -an and in ءٍ -ĩ; elsewhere it was keyed for the single one."""
    letter, marks, after = found.groups()
    double = [m for m in marks if m in TANWIN]
    if not double:
        return letter + marks
    if after in ('', ' ', '-') and (letter == 'ا' and double[0] == '\u064b' or letter in 'ءئ' and double[0] == '\u064d'):
        return letter + double[0]
    marks = ''.join(m for m in marks if m not in TANWIN)
    return letter + marks + ('' if short(marks) else {'an': FATHA, 'un': DAMMA, 'in': KASRA}[TANWIN[double[0]]])


def one_vowel(marks):
    """of two different short vowels keyed on one letter, the one above the line stays"""
    marks = marks.group(0)
    vowels = [m for m in marks if m in SHORT]
    if len(vowels) < 2:
        return marks
    keep = next((m for m in vowels if m != KASRA), KASRA)
    return ''.join(m for m in marks if m not in SHORT) + keep


def clusters(word):
    """[[letter, marks]]; ۇ is split into its letter and mark."""
    out = []
    for letter, marks in re.findall('([^%s])([%s]*)' % (MARKS, MARKS), word):
        if letter == 'ۇ':
            letter, marks = 'و', DAMMA + marks
        out.append([letter, ''.join(dict.fromkeys(marks))])
    return out


def short(marks):
    for mark in marks:
        if mark in SHORT:
            return SHORT[mark]
        if mark in TANWIN:
            return TANWIN[mark]
    return None


def once(cl):
    """ڀانِئِڻُ bhā̃iṇu, وِهانِئِتو vihā̃ito: the vowel after n and a hamza was keyed twice; پُتْليِوُن putliyū̃."""
    for i in range(1, len(cl) - 1):
        if cl[i][0] == 'ي' and cl[i][1] == KASRA and cl[i + 1][0] == 'و' and DAMMA in cl[i + 1][1] and short(cl[i - 1][1]) in (None, 'i') \
                and cl[i - 1][0] in CONSONANTS and cl[i - 1][0] not in 'وي':
            cl[i - 1][1], cl[i][1] = cl[i - 1][1].replace(KASRA, '') + KASRA, ''
    if len(cl) > 2 and cl[-1] == ['و', ''] and cl[-2] == ['ي', KASRA] and not short(cl[-3][1]) and cl[-3][0] in CONSONANTS and cl[-3][0] not in 'وي':
        cl[-3][1], cl[-2][1] = cl[-3][1].replace(SUKUN, '') + KASRA, ''        # پوتيِو potiyo
    for i in range(2, len(cl) - 1):
        if cl[i][0] == 'ن' and cl[i + 1][0] == 'ئ' and short(cl[i][1]) == short(cl[i + 1][1]) == 'i' and cl[i - 1][0] in 'اآوي':
            cl[i][1] = ''.join(m for m in cl[i][1] if m not in SHORT)
    return cl


def seated(cl):
    """ي with a hamza over it or after it at the end of a word: گانيِٴ gā̃i, کَيِٴ khai, هانيٴُ hā̃u; but زوريِءَ zorīa."""
    out = []
    size = len(cl)
    for i, (letter, marks) in enumerate(cl):
        last = i + 1 == size or cl[i + 1][0] in ' -'
        if letter in 'ءٴ' and last and len(out) > 1 and out[-1][0] == 'ي' and short(out[-1][1]) in ('a', 'u'):
            mine, other = short(out[-1][1]), short(marks)
            if other == mine:                                                  # سَجهيُءُ sajhīu
                out[-1][1] = KASRA
            elif other is None:                                                # کِنيَٴ khĩa, ويِيُٴ vīu
                out.append(['ئ', out.pop()[1]])
                continue
        elif letter in 'ءٴ' and last and len(out) > 1 and out[-1][0] == 'ي' and short(out[-1][1]) in (None, 'i'):
            before, own = out[-2], short(marks)
            nasal = before[0] == 'ن' and not short(before[1]) and len(out) > 2 and (out[-3][0] in 'اآوي' or short(out[-3][1]))
            if nasal or short(before[1]) in ('a', 'u') or before[0] == 'ي':
                kasra = out.pop()[1]
                out.append(['ئ', marks if own else kasra or KASRA])
                continue
        out.append([letter, marks])
    return out


def spelled(word):
    """Undo spelling habits that hide the sound: the silent final ہ and marks set one letter early before ه."""
    word = re.sub('ا([%s]*)ل[%s]*ل[%s]*ه' % (MARKS, MARKS, MARKS), 'ا\\1ل' + SUKUN + 'ل' + SUPER_ALEF + 'ه', word)
    cl = clusters(word)
    cl = once(seated(cl))
    # final ہ only shows that a short vowel closes the word
    if len(cl) > 1 and cl[-1][0] == 'ہ':
        last = cl.pop()
        if short(last[1]) and not short(cl[-1][1]):
            cl[-1][1] += last[1]
        # ڳالِهہ: the vowel belongs after the aspirated consonant
        if cl[-1][0] == 'ه' and not cl[-1][1] and len(cl) > 2 and short(cl[-2][1]) and cl[-2][0] not in ALEF + 'وي':
            cl[-1][1], cl[-2][1] = cl[-2][1], ''
    # پڙَهڻُ, کَنَهڻُ: before the infinitive ending the vowel follows ه
    if len(cl) > 3 and cl[-1][0] == 'ڻ' and cl[-2] == ['ه', ''] and cl[-3][0] in 'ڙنملجگ' and short(cl[-3][1]) == 'a' \
            and (any(short(m) for _, m in cl[:-3]) or cl[-3][0] in 'ڙنمل' and cl[-4][0] not in ALEF + 'وي -'):
        cl[-2][1], cl[-3][1] = FATHA, cl[-3][1].replace(FATHA, '')
    return aspirated(cl)


# Words in which a vowel does stand between ڙ ل ن and ه.
APART = re.compile('آڙه|ڇڙه|الهڻ|الهند(?:يو|و)|اوله|اولهيو|لهله.*|دوله|ڪله|ٻلهار|نڪولهڻڻ|دانه|سونهري|[گڳ]ورنهاري')


def aspirated(cl):
    """چاڙُهو cāṛho, ميڙِه meṛhi, ڳالَهُ g̠ālhu, ٻانِهيِ ḇānhī: the mark over the first letter of ṛh, lh and nh is
    the vowel that follows the aspirate, or only repeats it."""
    size = len(cl)
    for k in range(1, size - 1):
        letter, marks = cl[k]
        if letter not in 'ڙلن' or cl[k + 1][0] != 'ه' or not short(marks) or cl[k - 1][0] in ' -':
            continue
        if letter == 'ن' and (k < 2 or cl[k - 1][0] not in 'اوي' or short(cl[k - 1][1]) == 'a' or cl[k - 2][0] in ' -'):
            continue
        if letter == 'ل' and SUKUN in cl[k + 1][1]:                              # بَلَهْزيِرُ
            continue
        start = max([j + 1 for j in range(k) if cl[j][0] in ' -'], default=0)
        end = min([j for j in range(k, size) if cl[j][0] in ' -'], default=size)
        if APART.fullmatch(''.join(x for x, _ in cl[start:end])):
            continue
        after = cl[k + 2][0] if k + 2 < end else ''
        vowel = ''.join(m for m in marks if m in SHORT)
        cl[k][1] = ''.join(m for m in marks if m not in SHORT)
        if not short(cl[k + 1][1]) and (after not in ('ا', 'و', 'ي') or after == 'ي' and vowel == KASRA):
            cl[k + 1][1] = vowel
    return cl


def segments(word):
    """[[consonant, vowel]] of a cleaned word; '?' is a vowel the print leaves open, '' none."""
    cl = spelled(word)
    size = len(cl)
    out = []

    def letter(j):
        return cl[j][0] if 0 <= j < size else ''

    def marks(j):
        return cl[j][1] if 0 <= j < size else ''

    def ends(j):
        """does the word end at j, or only the n of a nasal vowel follow?"""
        return letter(j) in ('', ' ', '-') or letter(j) == 'ن' and not marks(j) and letter(j + 1) in ('', ' ', '-')

    def following(j, vowel, closed):
        """The vowel of the consonant before j, taking in the vowel letter at j; and the next index."""
        x, m = letter(j), marks(j)
        own = vowel if vowel else ('' if closed else '?')
        if x == 'ا':
            if vowel is None and m[:1] in TANWIN:
                return TANWIN[m[:1]], j + 1
            if short(m):                                                       # بداِخلاق: a second word begins here
                return vowel or '', j
            return 'ā', j + 1
        if x == 'آ':
            return 'ā', j + 1
        after = letter(j + 1)
        if x == 'و':
            mine = short(m)
            if SHADDA in m or mine in ('a', 'i'):
                return own, j
            if mine == 'u':
                if vowel in (None, 'u'):                                       # ذوُاَلْفَقارِ: a second word begins at اَ
                    return (vowel or '?', j) if after and after in ALEF and not short(marks(j + 1)) else ('ū', j + 1)
                inside = after and after not in ' -' and not (after == 'ن' and letter(j + 2) in ('', ' ', '-'))
                if vowel == 'i' and inside:                                    # چاپلِوُسيِ cāplūsī; but شِوُ śivu, نِوُن nivũ
                    return 'ū', j + 1
                if vowel == 'a' and after and after not in ' -':               # هيڪَوُڻائيِ hekaūṇāī
                    return 'aū', j + 1
                return vowel, j
            if after and after in ALEF:
                return own, j
            if after == 'ي' and (SUPER_ALEF in marks(j + 1) or KASRA in marks(j + 1) and not (letter(j + 2) and letter(j + 2) in ALEF)):
                return own, j
            if after == 'ي' and short(marks(j + 1)) not in ('a', 'u') and letter(j + 2) not in ('', ' ', '-', 'و', 'ء', 'ئ', 'ا', 'آ'):
                return own, j                                                  # اَويرَ avera, ڇانويرو chā̃vero
            if vowel == 'a':
                return 'au', j + 1
            if vowel == 'u':
                return 'ū', j + 1
            if vowel == 'i':
                return 'i', j
            return ('', j) if closed else ('o', j + 1)
        if x == 'ي':
            mine = short(m)
            if SUPER_ALEF in m:
                return 'ā', j + 1
            if SHADDA in m or mine in ('a', 'u'):
                return own, j
            if mine == 'i':
                if after and after in ALEF:
                    return (vowel or '?'), j
                if vowel == 'a' and SUKUN in m:
                    return 'ai', j + 1
                return 'ī', j + 1                                              # آلوُدگَيِ ālūdagī, يَتَيِمُ yatīmu
            if after and after in ALEF:
                return own, j
            if after == 'و' and short(marks(j + 1)) is None and not closed and (
                    letter(j + 2) in ('', ' ', '-') or letter(j + 2) == 'ن' and letter(j + 3) in ('', ' ', '-')) and vowel in ('i', 'a', None):
                return own, j
            if after == 'و' and DAMMA in marks(j + 1):
                return own, j
            if vowel == 'a':
                if after == 'و' and not marks(j + 1) and CONSONANTS.get(letter(j + 2)) and letter(j + 2) not in 'وي':
                    return own, j                                              # پَرِساڻَيوگِيَتا parisāṇayogiyatā
                return 'ai', j + 1
            if vowel == 'i':
                return 'ī', j + 1
            if vowel == 'u':
                return 'u', j
            return ('', j) if closed else ('e', j + 1)
        return vowel, j

    i = 0
    while i < size:
        x, m = cl[i]
        if x in ' -':
            out.append([x, ''])
            i += 1
            continue
        if x == '۾':
            out += ([[' ', '']] if out and out[-1][0] != ' ' else []) + [['m', 'e' + TILDE]]
            if letter(i + 1) not in ('', ' ', '-'):
                out.append([' ', ''])
            i += 1
            continue
        if x == '۽':
            out.append(['', 'ai' + TILDE])
            if letter(i + 1) not in ('', ' ', '-'):
                out.append([' ', ''])
            i += 1
            continue
        if x == 'آ':
            out.append(['', 'ā'])
            i += 1
            continue
        if x == 'ا':
            if i == 0 or letter(i - 1) in ' -' or short(m):
                vowel = short(m)
                if out and out[-1][1]:                                         # نااُميد nā-ummed
                    out.append(['-', ''])
                if letter(i + 1) in ('و', 'ي'):
                    v, j = following(i + 1, vowel, False)
                    if j > i + 1:
                        out.append(['', v])
                        i = j
                        continue
                out.append(['', vowel or ('' if SUKUN in m else '?')])
            else:
                out.append(['', 'ā'])
            i += 1
            continue
        if x in HAMZA:
            vowel = short(m)
            after = letter(i + 1)
            if '\u064d' in m:                                                  # ساءٍ sāĩ
                out.append(['', 'i' + TILDE])
                i += 1
                continue
            if x == 'ؤ':
                before = out[-1] if out else None
                if after and after in ALEF and vowel in (None, 'u'):          # جُؤا juā, ڪنؤارو kũāro: only a glide
                    if before is not None:
                        nasal = before[0] == 'n' and before[1] in ('?', '') and len(out) > 1
                        if nasal:
                            out.pop()
                            before = out[-1]
                        if before[1] in ('?', ''):
                            before[1] = 'u'
                        if nasal:
                            before[1] += TILDE
                    i += 1
                    continue
                if vowel in (None, 'u'):
                    if before is not None and before[1] == '?' and before[0] != 'n':
                        before[1] = 'a'                                        # ؤ is only written after a
                    out.append(['', 'u'])
                    i += 1
                    continue
                out.append(['', vowel])
                i += 1
                continue
            if vowel == 'a' and after == 'ي' and short(marks(i + 1)) == 'i' and letter(i + 2) in ('', ' ', '-'):
                if out and out[-1][1] in ('?', ''):                            # بَٽَئَيِ baṭaī
                    out[-1][1] = 'a'
                elif not out or out[-1][1] != 'a':
                    out.append(['', 'a'])
                out.append(['', 'ī'])
                i += 2
                continue
            if vowel == 'a' and after and after in 'وي' and not marks(i + 1) and ends(i + 2):
                out.append(['', 'o' if after == 'و' else 'e'])                 # مُئَو muo, سانئَون sā̃õ, ٿِئَي thie
                i += 2
                continue
            if after and after in ALEF + 'وي':
                v, j = following(i + 1, vowel, False)
                if j > i + 1:
                    out.append(['', v])
                    i = j
                    continue
            if vowel and out and out[-1] == ['', vowel]:
                i += 1
                continue
            out.append(['', vowel or ('' if SUKUN in m else 'a' if x == 'ٴ' else 'i' if x == 'ئ' and not after and out and out[-1][1] not in ('?', '') else '?')])
            i += 1
            continue
        consonant = CONSONANTS.get(x)
        if consonant and SUPER_ALEF in m and x not in 'وي':
            out.append([consonant, 'ā'])
            i += 1
            continue
        if consonant is None:
            out.append([x, ''])
            i += 1
            continue
        vowel, closed, j = short(m), SUKUN in m, i + 1
        if letter(j) == 'ه' and consonant in ('g', 'j') and not closed:
            consonant += 'h'
            vowel = short(marks(j)) or vowel
            closed = SUKUN in marks(j)
            m += marks(j)
            j += 1
        if SHADDA in m:
            out.append([consonant, ''])
        # ٻانهو, ڳالهيِ, پڙهڻُ: inside a word ن م ل ڙ and ه make one aspirated consonant; ڻ does so only in ماڻهوُ
        if letter(j) == 'ه' and not vowel and i and letter(i - 1) not in ' -' and (
                consonant in ('n', 'm', 'l', 'ṛ') or consonant == 'ṇ' and letter(i - 2) + letter(i - 1) == 'ما'):
            closed = True
        if vowel == 'a' and letter(j) == 'و' and not marks(j) and ends(j + 1) and i and letter(i - 1) not in ' -':
            out.append([consonant, 'o'])                                       # ڀَڳَو bhag̠o, مُجِرَو mujiro; but نَوْ nau, جَهو jhau
            i = j + 1
            continue
        if letter(j) and letter(j) in ALEF + 'وي':
            v, k = following(j, vowel, closed)
            out.append([consonant, v if v is not None else ('' if closed else '?')])
            i = k
            continue
        out.append([consonant, vowel if vowel else '' if closed else '?'])
        i = j
    return out


def nasals(seg):
    """A bare n is the nasal of the following stop after a short vowel, and nasalises a long or a final vowel."""
    out = []
    size = len(seg)

    def ends_nasal(i):
        """does the word that holds segment i end in a nasal vowel?"""
        k = i
        while k + 1 < size and seg[k + 1][0] not in (' ', '-'):
            k += 1
        return seg[k][0] == 'n' and seg[k][1] == '?' and k > i

    for i, (consonant, vowel) in enumerate(seg):
        after = seg[i + 1] if i + 1 < size else None
        before = out[-1][1] if out else ''
        if consonant == 'n' and vowel in ('?', '') and before and not before.endswith(TILDE):
            if after is None or after[0] in (' ', '-'):
                if vowel == '?':
                    out[-1][1] = before + TILDE
                    continue
            elif after[0] == '':                                               # n before hiatus
                out[-1][1] = before + TILDE
                continue
            elif after[0] == 'h':
                if ends_nasal(i):
                    out[-1][1] = before + TILDE
                    continue
            elif after[0] in HOMORGANIC:
                if before in LONG_VOWELS:
                    out[-1][1] = before + TILDE
                else:
                    out.append([HOMORGANIC[after[0]], ''])
                continue
            elif after[0] in ('s', 'v', 'ś', 'y', 'r', 'l') and before in LONG_VOWELS:
                out[-1][1] = before + TILDE
                continue
        out.append([consonant, vowel])
    return out


def join(seg):
    out = ''
    for k, (consonant, vowel) in enumerate(seg):
        before = seg[k - 1][1] if k else ''
        if not consonant and vowel.startswith('u') and before in ('a', 'a' + TILDE) and not (k == 1 and seg[0][0] == 'c'):
            vowel = 'ü' + vowel[1:]                                             # bhaü, paüṇo; but cau- 'four'
        if vowel in ('ai' + TILDE, 'au' + TILDE):
            vowel = 'a' + TILDE + vowel[1] + TILDE
        out += consonant + vowel
    return unicodedata.normalize('NFC', out)


@cache
def roman(text):
    """the transliteration of a word or phrase, word by word"""
    return ''.join(part if part in ' -' else join(nasals(segments(part))) for part in re.split('([ -])', clean(text).rstrip('؟')) if part)
