"""Read the body of one entry: senses, dialect and origin labels, cross-references, compounds and phrases.

An entry of the book looks like this (words in the local language and all labels are in italics):

    HEADWORD <class>. Sense; sense;—<class>. (M.) Sense; i. q. OTHER:—compound, <class>. Sense:—saying. Sense.

`parse(html)` returns {'groups': [...], 'runs': [...]}.  A group is one stretch of senses under one word class and
one dialect; a run is what follows a `:—`: a compound with a class of its own, or a phrase or proverb without one.
"""
import html as entities
import re

# ---------------------------------------------------------------- text and its italics

def flat(markup):
    """The text of an entry without its tags, and a string of the same length with `i` under italics."""
    text, style, now = '', '', '.'
    for part in re.split(r'(<[^>]*>)', markup):
        if part in ('<i>', '<pan>'):
            now = part[1]
        elif part in ('</i>', '</pan>'):
            now = '.'
        elif not re.fullmatch(r'<[^>]*>', part):
            part = entities.unescape(part)
            text, style = text + part, style + now * len(part)
    keep = [i for i, ch in enumerate(text) if not (ch.isspace() and (i == 0 or text[i - 1].isspace()))]
    return ''.join(' ' if text[i].isspace() else text[i] for i in keep), ''.join(style[i] for i in keep)


# ---------------------------------------------------------------- word classes

CLASS = (r'(?:s|m|f|n|a|v|u|def|ad|adv|adj|pl|pron|proṉ|prep|pṛep|[iíI]nt(?:er)?j?|conj|Conj|con|part|particle|[Vv]oc|num|pt|postp|sing|'
         r'fut(?=\.\s+[A-Z])|obl(?=[.\s]*\(\s*(?:M|K|Po[tṭ])\b))')
CLASSES = re.compile(r'(?:' + CLASS + r'(?![\w])[\s.,;:]*(?:(?:or|and|&)\s+(?=' + CLASS + r'(?![\w])))?)+')
WORDS = [
    (re.compile(r'(?:postposition|Postposition)\b\s*[.,;]?\s*'), 'postp'),
    (re.compile(r'(?:[Nn]egative adv?(?:erb)?)\b\s*[.,;]?\s*'), 'ad'),
    (re.compile(r'(?:[Ii]nter|[Ii]ntj|íntj)\b\s*[.,;]?\s*'), 'intj'),
    (re.compile(r'(?:past|pres|Past|Pres)(?:ent)?\.? (?:part(?:iciple)?|p)\b\s*[.,;]?\s*'), 'part'),
]


def classes_at(text, style, start):
    """(labels, end) of the word-class label that stands at `start`, or ('', start)."""
    start = re.compile(r'[\s.,;—]*').match(text, start).end()
    found = CLASSES.match(text, start)
    if found and found.end() > start:
        label, end = found[0], found.end()
        after = text[end:end + 1]
        closed = re.search(r'[.,;:]\s*$', label) or after in ('(', '—', '') or after.isupper()
        if closed and (style[start:start + 1] == 'i' or re.match(r'\w+\s*\.', label)):
            return re.sub(r'[\s.,;:]+', ' ', label).strip(), end
    for pattern, name in WORDS:
        found = pattern.match(text, start)
        if found:
            return name, found.end()
    return '', start


# ---------------------------------------------------------------- dialect and origin labels

REGION = {'M': 'M', 'K': 'K', 'Pot': 'Pot', 'Poṭ': 'Pot'}
ORIGIN = {'A': 'Arabic', 'P': 'Persian', 'S': 'Sanskrit', 'H': 'Hindi'}
LABEL = re.compile(r'\(\s*((?:M|K|Po[tṭ]|A|P|S|H)\b\s*[.,]*\s*(?:(?:&|or|and)?\s*(?:M|K|Po[tṭ]|A|P|S|H)\b\s*[.,]*\s*)*)\)\s*\.?')


def labels(text):
    """(dialects, origins, rest) for labels in brackets at the start of a sense."""
    dialects, origins = [], []
    while True:
        text = text.lstrip(' .,;')
        found = LABEL.match(text)
        if not found:
            return dialects, origins, text
        for name in re.findall(r'Po[tṭ]|[MKAPSH]', found[1]):
            (dialects if name in REGION else origins).append(REGION.get(name) or ORIGIN[name])
        text = text[found.end():]


# ---------------------------------------------------------------- statements about where a word comes from

LANGUAGE = (r'(?:Arabic|Persian|Sanskrit|Sanskirit|Sanscrit|Sankrit|T[aá]t[aá]r[ií]?|Prakrit|Hind[iíì]|Hindustan[ií]|English|Eng\.|Turkish|Turk[ií]|Portuguese|Port\.|Hebrew|Greek|'
            r'Pashto|Pushto|Kashmir[ií]|Urd[uú]|Syriac|Latin|French)')
DONOR = r'(' + LANGUAGE + r'(?:\s*(?:and|or|&|,)\s*(?:the\s+)?' + LANGUAGE + r')*)'
KIND = r'(?:\s*,?\s*(?:words?|work|ward|name|term|compound|phrase|verb)\b\.?)?(?:\s+(?:an?|the)\b)?\s*,?\s*'
CHANGED = r'(?:[Cc]orrupt(?:ed|ion)?(?:\s+(?:form|version|pronunciation))?|[Cc]ontract(?:ed|ion)|[Dd]erived|[Aa]bbreviat(?:ed|ion)|[Cc]or\.|[Ff]orm|[Ff]rom)'
FROM = re.compile(r'\(?\s*(?:[Aa]lso\s+)?(?:\b(?:[Aa]n?|[Tt]he|[Pp]robably|[Ii]rreg\w*\.?)\s+)?\b' + CHANGED + r'\s*,?\s*(?:(?:from|of|form)\s+)?'
                  r'(?:the\s+|a\s+|an\s+)?(?:old\s+)?' + DONOR + KIND)
NO_DONOR = re.compile(r'\(?\s*(?:\b(?:[Aa]n?|[Tt]he)\s+)?\b[Cc]orrupt(?:ed|ion)?\s+(?:from|of)\s+(?:the\s+)?()(?:word\s+)?')
BARE = re.compile(DONOR + r'(?:\s+words?)?\s+(?=\S)')


def names_at(text, style, start, stop=None):
    """(names, end): the words in italics that follow `start`, up to the next words in roman type.

    A full stop ends them, unless it is in italics too and `stop` matches what comes after it.
    """
    end, i = start, start
    while i < len(text):
        found = re.compile(r"[\w'’\u0300-\u036f-]+").match(text, i)
        if found:
            word = found[0]
            if style[i] in 'ip':
                if re.match(r'(?:lit|met|meṭ|viz|Nat|[iceqsv])$', word) and text[found.end():found.end() + 1] == '.':
                    break
                end = i = found.end()
            elif word in ('or', 'and', 'in', 'under') and re.match(r'\s*[(“"]*', text[found.end():]) and \
                    style[min(len(text) - 1, re.compile(r'[\s(“"]*').match(text, found.end()).end())] in 'ip':
                i = found.end()
            else:
                break
        elif text[i] in ' ,;()&“”"-/' or (text[i] == '.' and end > start and (
                text[i + 1:i + 3].strip()[:1] in ',;)' or stop and style[i:i + 3] == 'iii' and stop.match(text, i + 1))):
            if text[i] == ';' and not re.match(r'\s*[\w]', text[i + 1:]):
                break
            i += 1
        else:
            break
    return text[start:end].strip(' ,;.()'), end


def cut(text, style, start, end):
    """Take text[start:end] out, and the punctuation that would be left hanging."""
    left, right = text[:start], text[end:]
    ls, rs = style[:start], style[end:]
    if re.search(r'\(\s*$', left) and re.match(r'\s*\.?\s*\)', right):
        n = re.match(r'\s*\.?\s*\)', right).end()
        right, rs = right[n:], rs[n:]
        left = left.rstrip()[:-1]
        ls = ls[:len(left)]
    if re.search(r'\(\s*$', left):
        n = re.match(r'[\s.,;:]*', right).end()
        right, rs = right[n:], rs[n:]
    elif re.match(r'\s*[.,;:)]', right) or not right.strip():
        left = re.sub(r'[\s,;:.—]+$', '', left)
        ls = ls[:len(left)]
        if not left:
            n = re.match(r'[\s.,;:]*', right).end()
            right, rs = right[n:], rs[n:]
    joint = '' if not left or not right or right[0] in '.,;:) ' or left[-1] in ' (' else ' '
    return left + joint + right, ls + ('.' if joint else '') + rs


SAME = re.compile(r'\(?\s*\b(?:[iIí1t]\s?\.\s*[qg]|e\s?\.\s*q|i q)\b\s*\.?\s*')
WITH = re.compile(r'\(?\s*\b[cev]\s?[.:]?\s*w\b\s*\.?\s*')
SEE = re.compile(r'\(?\s*(?:\b[Aa]lso\s+|\bwhich\s+)?\b(?:[Ss]ee|Vide Supra)\b\s*(?:also\s+|(?:in\s+)?(?:it\s+)?in\s+|under\s+)?')
THE_SAME = re.compile(r'\b(?:[Tt]he\s+)?[Ss]ame\s+as\s+(?=\S)(?![^\s.;:]+ but\b)|\b[Ss]ynonymous\s+with\s+')
GRAMMAR = {'dim': 'diminutive', 'caus': 'causative', 'causal': 'causative', 'fem': 'feminine', 'mas': 'masculine', 'masc': 'masculine',
           'sing': 'singular', 'pl': 'plural', 'plur': 'plural', 'nom': 'nominative', 'gen': 'genitive', 'obl': 'oblique', 'instr': 'instrumental', 'ínstr': 'instrumental',
           'voc': 'vocative', 'abl': 'ablative', 'pres': 'present', 'fut': 'future', 'indic': 'indicative', 'imper': 'imperative', 'imp': 'imperative',
           'imperf': 'imperfect', 'indef': 'indefinite', 'irreg': 'irregular', 'part': 'participle', 'partíciple': 'participle', 'tense': 'tense',
           'pret': 'past', 'inst': 'instrumental', 'intr': 'instrumental', 'emphat': 'emphatic', 'cont': 'contraction', 'contr': 'contraction',
           'per': 'person', 'pers': 'person', 'first': '1st', 'second': '2nd', 'third': '3rd', 'form': 'form', 'case': '', 'cases': '', 'a': '',
           **{name: name for name in ('past', 'abbreviated', 'contracted', 'affectionate', 'double')}}
GRAMMAR |= {name: name for name in GRAMMAR.values() if name}
NO_LABEL = {'a', 'part', 'form', 'double', 'case', 'cases', 'tense', 'per', 'person', 'first', 'second', 'third', '1st', '2nd', '3rd'}     # when alone
TERM = rf"\b(?:{'|'.join(sorted(GRAMMAR, key=len, reverse=True))})\b"
FORM_OF = re.compile(rf'(?:^|(?<=[.;,:()—!?]))\s*(?:(also\s+)\(?|\(?\s*)(?:\b(?:an?|the)\s+)?(?:\bsign of (?:the )?)?({TERM}(?:[\s.,]+(?:(?:and|or)\s+)?{TERM})*)[\s.,:]*\(?'
                     r'(?:(?:of|from)\s+|(?=(?-i:[A-ZÁÍÚ])\w+\.\)))(?:v\.\s*(?:[an]\b\.?\s*)+)?', re.I)
MADE = re.compile(r'(?:\(\s*(?:([Pp]art)\.\s+|[Dd]erived\s+)?|(?:^|(?<=\.\s))(?=From))([Ff]rom|[Ff]or)\s+(?:v\.\s*[an]\.\s*)?(?=\S)')    # (from Jáṉá), (for kis from kauṉ)
PARTS = re.compile(r'(?:—\s*)?\b((?:[Pp]res(?:ent)?|[Pp]ast)\.? [Pp]ar[tṭ][ií]ciple|[Ff]uture|Passive|Fem)\s*[:;.]?\s*')
BASE_MEANS = re.compile(r',\s+(?!a small)(?:an?|to|we)\b[^;.()]*')     # Past tense of Barsná, to rain
WHICH_SEE = re.compile(r',?\s*\bwhich see\b', re.I)


def form_label(found):
    """What a word is of another one, in full words: `obl. cases pl. of` is `oblique plural`."""
    terms = re.findall(r'\w+', found[2].lower())
    if NO_LABEL.issuperset(terms):
        return ''
    if terms == ['irreg']:
        terms.append('form')
    return ' '.join(filter(None, [(found[1] or '').strip().lower(), *(GRAMMAR.get(term, term) for term in terms)]))


def sense(text, style):
    """One stretch of senses: its labels, cross-references and origin taken out, and the meaning that is left."""
    out = {'dialects': [], 'origins': [], 'from': [], 'made': [], 'same': [], 'see': [], 'form': [], 'with': [], 'parts': ''}
    n = len(text) - len(text.lstrip(' .,;'))
    text, style = text[n:], style[n:]
    out['dialects'], out['origins'], rest = labels(text)
    style = style[len(text) - len(rest):]
    text = rest
    for found in reversed(list(WHICH_SEE.finditer(text))):
        text, style = cut(text, style, *found.span())
    found = participles(text, style)
    if found:
        out['parts'] = text[found[0]:found[1]].strip(' .—;:,')
        text, style = cut(text, style, *found)
    start = 0
    while True:  # Corrupted from the Arabic word X.
        found = FROM.search(text, start) or NO_DONOR.search(text, start) or (start == 0 and BARE.match(text)) or None
        if not found:
            break
        word, end = names_at(text, style, found.end())
        if not word and found[1] and found.re is FROM:      # the word is not in italics: English word "order", Persian word Az
            roman = re.compile(r'[“"\']?([A-Z][\w-]*|(?<=[“"\'])[a-z]+)(?=[.,;:”"\')\s]|$)[.,]?[”"\']?' if 'English' not in found[1] else
                               r'[“"\']?([A-Za-z][\w-]*(?:, [A-Z][\w-]*)?)[.,]?[”"\']?').match(text, found.end())
            if roman:
                word, end = roman[1], roman.end()
        if not word and not (found.re is FROM and re.match(r'[\s.]*(?:\)|$)', text[found.end():])):       # a bottle (Corrupted from the English.)
            start = found.end()
            if start == 0:
                break
            if found.re is BARE:
                found = None
                start = 1
            continue
        means = re.match(r'\s*\(to [^()]*\)(?=\. \S)', text[end:])          # the meaning of the older word
        end += means.end() if means else 0
        end += len(re.match(r'\s*[).,:;]*' if not means else r'[\s.]*', text[end:])[0])
        out['from'].append((found[1], word, text[found.start():end].strip(' (.,;:' + ')' * (not means))))
        a = found.start()
        left, right = text[:a].rstrip(' ('), text[end:].lstrip()
        joint = '' if not left else text[end - 1] + ' ' if left[-1].isalnum() and text[end - 1] in ',;' and right else ' '
        text, style = left + joint + right, style[:len(left)] + '.' * len(joint) + style[len(text) - len(right):]
        start = max(0, a - 1)
        if a == 0 and text.startswith('and '):  # from the Persian word X and Sanskrit word Y
            text, style = text[4:], style[4:]
        if start == 0 and not text:
            break
    for found in reversed([m for m in MADE.finditer(text) if m.end() < len(style) and style[m.end()] == 'i']):       # made from another word of Panjabi
        close = re.compile(r'\)' if found[0][0] == '(' else r'\.\s+(?=[A-Z(])|\.?$').search(text, found.end())
        names, end = names_at(text, style, found.end())
        if not close or not names or re.search(TERM + r'[\s.,]*$', text[:found.start()], re.I):
            continue
        if re.sub(r'^to [\w ]+$', '', text[end:close.start()].strip(' .,;')):
            out['made'].insert(0, text[found.start():close.start()].strip(' (.,;'))
        else:
            out['form'].insert(0, f"{'participle' if found[1] else found[2].lower()} of {names}")
        left, right = text[:found.start()].rstrip(' ,'), text[close.end():].lstrip()
        right = right if left else right.lstrip(' .,;')
        joint = '' if not left or right[:1] in tuple('.,;:)') else '. ' if right[:1].isupper() and left[-1].isalnum() else ' '
        text, style = left + joint + right, style[:len(left)] + '.' * len(joint) + style[len(text) - len(right):]
    for kind, pattern in (('form', FORM_OF), ('same', SAME), ('with', WITH), ('same', THE_SAME), ('see', SEE)):
        stop = re.compile(r' [^\W\d_]' if kind in ('same', 'see') else r' [a-záíúḍṭ]' if kind == 'with' else '(?!)')
        start = 0
        while True:
            found = pattern.search(text, start)
            if not found:
                break
            label = form_label(found) if kind == 'form' else ''
            names, end = names_at(text, style, found.end(), stop) if label or kind != 'form' else ('', 0)
            roman = re.compile(r'[A-Z][\w\u0300-\u036f-]+(?=[.,;)\s]|$)').match(text, found.end())
            if not names and (label or kind == 'same' and found.re is SAME) and roman:
                names, end = roman[0], roman.end()
            if not names:
                start = found.end()
                continue
            end = BASE_MEANS.match(text, end).end() if label and BASE_MEANS.match(text, end) else end
            out[kind].append(f'{label} of {names}' if label else names)
            a = found.start()
            if '(' in found[0] and not (label and (found[1] or found.start(2) < found.start() + found[0].index('('))):
                a += found[0].index('(') + 1
            text, style = cut(text, style, a, end)
            start = max(0, a - 1)
    out['with'] += [name for name in out['same'] if name.lower() in ('karná', 'hoṉá')]              # Pleasure, joy; i. q. karná
    out['same'] = [name for name in out['same'] if name.lower() not in ('karná', 'hoṉá')]
    out['text'] = tidy(text)
    return out


def participles(text, style):
    """(start, end) of the list of a verb's participles and future, each a label and some words in italics."""
    labels = [m for m in PARTS.finditer(text) if style[m.start(1)] == 'i']
    if not labels or not re.search(r'[:;.]\s*$', labels[0][0]):
        return None
    end = labels[0].start()
    for label, after in zip(labels, labels[1:] + [None]):
        stop = after.start() if after else len(text)
        names, last = names_at(text[:stop], style[:stop], label.end())
        if not names or text[end:label.start()].strip(' .,;:—') and end != labels[0].start():
            break
        end = last
    return labels[0].start(), end


def balance(text):
    """Close a bracket that is left open at the end, and drop one that was never opened."""
    depth, out = 0, []
    for ch in text:
        depth += (ch == '(') - (ch == ')')
        if depth < 0:
            depth = 0
        else:
            out.append(ch)
    text = ''.join(out)
    return text + ')' if depth == 1 and ')' not in text[text.rindex('('):] else text


def tidy(text):
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r';\s*—\s*(?=[A-Z(])', '; ', text)
    text = re.sub(r'\(\s*[.,;]*\s*\)', '', text)
    text = re.sub(r'\s+([.,;:)])', r'\1', text)
    text = re.sub(r'([;,:])(?:\s*[;,:])+', r'\1', text)
    text = re.sub(r'^[\s.,;:—-]+|[\s,;:—-]+$', '', text)
    text = re.sub(r'(?<=[^\W\d_])\.$|(?<=\))\.$', '', text) if not text.endswith('&c.') else text
    return balance(re.sub(r'\s+', ' ', text).strip())


# ---------------------------------------------------------------- cutting an entry at its dashes

RUN_CLASS = re.compile(
    r'(?:(?<=[\s.,;)])|^)(?=(?:s\s*[.,]?\s*[mfnaw]|v\s*[.,]?\s*(?:[anmu]|def)|a|ad|pron|prep|[iíI]nt(?:er)?j?|conj|pl|part|f|m|n)(?:\s*[.,;]|\s*(?=\(|[A-Z]|lit\b|met\b)))'
    r'(' + CLASSES.pattern + r')(?=[(\[“"A-Z—\d]|$|lit\b|met\b|me[tṭ]\b|[iíI]\. ?[qg]|c\. ?w|[a-z\u00c0-\u024f\u1e00-\u1eff]{2})')


def phrase_at(text, style, start, stop):
    """A run: (words, classes, end).  Its words are in italics, and so is its class."""
    def italic(a, b):
        for word in re.finditer(r'[\w\u0300-\u036f]+', text[a:b]):
            if 'i' not in style[a + word.start():a + word.end()] and word[0] not in ('or', 'and'):
                return False
        return True

    for found in RUN_CLASS.finditer(text, start, stop):
        words = text[start:found.start()].strip(' ,.;:')
        if not italic(start, found.start()):
            break
        if found[1].strip(' .,') == 'part' and style[min(found.end(), len(style) - 1)] == 'i':
            continue  # a word that looks like a label
        stop_before = re.search(r'[.;:!?]\s*$', text[start:found.start()].rstrip(' ,'))
        labelled = style[found.start(1)] == 'i' or re.match(r'(?:[sv]\s*\.\s*[mfna]|ad?)\s*\.', found[1])
        if words and labelled and not (stop_before and words.count(' ') > 5):
            return words, re.sub(r'[\s.,;:]+', ' ', found[1]).strip(), found.end()
    end = start
    for word in re.finditer(r'[\w\u0300-\u036f]+', text[start:stop]):
        if not italic(start + word.start(), start + word.end()) or text[start + word.end():].startswith('.') and \
                re.match(r'(?:lit|met|meṭ|Nat|i|c)$', word[0]):
            break
        end = start + word.end()
    return text[start:end].strip(' ,.;:'), '', end


def pieces(text, style):
    """Cut an entry at its dashes: (kind, start) with kind head, class, dialect, run or saying."""
    cuts = [('head', 0)]
    for found in re.finditer(r'(:?)\s*—\s*', text):
        start = found.end()
        if start >= len(text) or found.start() == 0:
            continue
        colon = bool(found[1])
        rest = text[start:]
        if re.match(r'Prov|Pro\.|Song|Saying|Riddle|Story|Imprec|Proverb', rest):
            continue
        label, end = classes_at(text, style, start)
        if label and style[start] == 'i' or label and re.match(r'[.\s]*[A-Z(]', text[end:]) and not colon:
            cuts.append(('class', start))
            continue
        if LABEL.match(rest):
            cuts.append(('dialect', start))
            continue
        if style[start] == 'i':
            words, label, end = phrase_at(text, style, start, len(text))
            if label:
                cuts.append(('run', start))
            elif colon or (' ' in words and re.match(r'\s*[.,;?!]+\s+["“A-Z]', text[end:])):
                cuts.append(('saying', start))
            continue
        if colon:
            cuts.append(('saying', start))
        elif FROM.match(rest):
            cuts.append(('dialect', start))
    return undashed(text, style, cuts)


def undashed(text, style, cuts):
    """Add the compounds, and the second word classes, that are given without a dash."""
    first = classes_at(text, style, 0)[1]
    known = [(a, phrase_at(text, style, a, len(text))[2]) for kind, a in cuts if kind == 'run']
    more = []
    for found in RUN_CLASS.finditer(text, first):
        label = found.start(1)
        if style[label] != 'i' or label == 0 or not re.search(r'[.,]\s*$', found[1]) or \
                re.fullmatch(r'(?:(?:pl|part|m|f|n)[\s.,;]*)+', found[1]) or any(a <= label < b for a, b in known):
            continue
        start = label
        for word in reversed(list(re.finditer(r"[\w'’\u0300-\u036f-]+", text[first:label]))):
            a, b = first + word.start(), first + word.end()
            if ('i' not in style[a:b] and word[0] not in ('or', 'and')) or \
                    re.search(r'[()—]' if start == label else r'[.:;()!?—]', text[b:start]):
                break
            start = a
        words, before = text[start:label].strip(' ,.;:'), text[:start].rstrip()
        if before.count('(') > before.count(')') or re.search(r'\d\.$|\b(?:of|from|see|See|q)\.?$', before):
            continue
        if words and re.search(r'\w$', before) and re.search(r'[;.]\s*$', text[start:label]):
            words, start = '', label  # Coloured with Bakam; v. n. To bleat
        if words and not re.match(r'(?:or|and)\b', words):
            if not any(a <= start <= a + 2 for _, a in cuts):
                more.append(('run', start))
        elif not words and (start != label or re.search(r'[;.]$', before) or before[-1:].isalpha()) and \
                not any(a == start for _, a in cuts) and text[found.end():found.end() + 1].isupper():
            more.append(('class', start))
    return sorted(cuts + more, key=lambda cut: cut[1])


TAIL = re.compile(r'[;:,.]?\s*[(“"]?\s*(?:(?P<same>\b(?:[ií1t]\s?\.\s*[qg]|e\s?\.\s*q|i q)\b\s*\.?|\bThe same as\b)|(?P<with>\b[cev]\s?[.:]?\s*w\b\s*\.?)|(?P<see>\b(?:See|see)\b\s*(?:also\s+|(?:in\s+)?(?:it\s+)?in\s+|under\s+)?))\s*')


def tail(text, style):
    """Cross-references at the very end of a proverb: (rest of the proverb, {'same': [...], 'see': [...], 'with': [...]})."""
    found_names = {}
    for found in TAIL.finditer(text):
        kind = found.lastgroup
        names, end = names_at(text, style, found.end())
        if not names or text[end:].strip(' .,;:)') or (kind == 'see' and re.search(r'[\w)]\s*$', text[:found.start()] + found[0][:1].strip())):
            continue
        found_names[kind] = [names]
        rest = text[:found.start()].rstrip()
        more, others = tail(rest + '.', style[:len(rest)] + '.')
        return (more if others else rest), {**others, **found_names}
    return text, {}


INNER = re.compile(r'(?<=[;,.):])\s*(?=\(\s*(?:M|K|Po[tṭ])\b\s*[.,]*\s*(?:[,&]?\s*(?:M|K|Po[tṭ])\b\s*[.,]*\s*)*\))')


def parse(markup):
    text, style = flat(markup)
    cuts = pieces(text, style)
    groups, runs, references = [], [], {}
    for n, (kind, start) in enumerate(cuts):
        stop = cuts[n + 1][1] if n + 1 < len(cuts) else len(text)
        chunk, marks = text[start:stop], style[start:stop]
        chunk = re.sub(r'[:;,]?\s*—\s*$', '', chunk)
        marks = marks[:len(chunk)]
        if kind == 'saying':
            lead = len(chunk) - len(chunk.lstrip(' :—'))
            chunk, marks = chunk[lead:].rstrip(), marks[lead:]
            if n + 1 == len(cuts):
                chunk, references = tail(chunk, marks[:len(chunk)])
            words, _, end = phrase_at(chunk, marks, 0, len(chunk))
            reference = re.match(r'[\s.,;]*(?:[Ss]ee|[Tt]he same as)\s', chunk[end:])
            if words and words.count(' ') < 5 and reference:
                runs.append({'words': words, 'classes': '', **sense(chunk[end:], marks[end:])})
            elif chunk and chunk != 'as':
                runs.append({'words': '', 'classes': '', 'text': chunk, 'style': marks[:len(chunk)]})
            continue
        if kind == 'run':
            words, label, end = phrase_at(chunk, marks, 0, len(chunk))
            chunk, marks = chunk[end:], marks[end:]
            inner = [0] + [m.end() for m in INNER.finditer(chunk) if tidy(chunk[:m.start()])] + [len(chunk)]
            for a, b in zip(inner, inner[1:]):
                runs.append({'words': words, 'classes': label, **sense(chunk[a:b], marks[a:b])})
            continue
        label, end = classes_at(chunk, marks, 0)
        chunk, marks = chunk[end:], marks[end:]
        if label.endswith('pl') and re.match(r'of [A-ZÁÍÚ]', chunk):            # s. m. pl. of Káṉá
            chunk, marks = 'pl. ' + chunk, 'iii.' + marks
        inner = [0] + [m.end() for m in INNER.finditer(chunk) if m.start() > 0 and tidy(chunk[:m.start()])] + [len(chunk)]
        for a, b in zip(inner, inner[1:]):
            part = sense(chunk[a:b], marks[a:b])
            again, end = classes_at(part['text'], 'i' * len(part['text']), 0) if part['dialects'] or not label else ('', 0)
            if again and (part['dialects'] or part['origins']) and not label:
                part['text'] = tidy(part['text'][end:])  # (M.) v. a. To rinse
            else:
                again = ''
            in_run = bool(runs)
            target = {'classes': again or label, 'after_runs': len(runs), 'kind': kind if a == 0 else 'inner', **part}
            if kind == 'class' and in_run and not target['dialects']:
                runs.append({'words': '', 'classes': label, 'continues': True, **part})  # a second class of the compound
            else:
                groups.append(target)
    return {'groups': groups, 'runs': runs, 'references': references}
