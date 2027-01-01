"""Turn the printed English of an article into glosses."""
import re

# labels printed in italics between brackets, spelled out
SUBJECT = {
    'naut': 'nautical', 'sea term': 'nautical', 'gram': 'grammar', 'com': 'commerce', 'hind': 'Hindu', 'mah': 'Muslim', 'med': 'medicine',
    'arch': 'architecture', 'geom': 'geometry', 'law': 'law', 'bot': 'botany', 'math': 'mathematics', 'astr': 'astronomy',
    'arith': 'arithmetic', 'survey': 'surveying', 'surv': 'surveying', 'logic': 'logic', 'mil': 'military', 'hind phil': 'Hindu philosophy',
    'surg': 'surgery', 'alg': 'algebra', 'anat': 'anatomy', 'mus': 'music', 'hunt': 'hunting', 'ironic': 'ironic', 'ironically': 'ironic',
    'mech': 'mechanics', 'mach': 'mechanics', 'carp': 'carpentry', 'print': 'printing', 'agric': 'agriculture', 'agr': 'agriculture',
    'phil': 'philosophy', 'embr': 'embroidery',
    'physiol': 'physiology', 'phys': 'physics', 'chem': 'chemistry', 'geog': 'geography', 'myth': 'mythology', 'rhet': 'rhetoric',
    'pros': 'prosody', 'liter': 'literally', 'lit': 'literally', 'indic': 'indicative', 'ind': 'indicative', 'inter': 'interrogative',
    'in comp': 'in compounds', 'in pl': 'in the plural', 'obl': 'oblique', 'in oblique': 'oblique', 'homely': 'homely', 'gen': 'general',
    'corr': 'correlative', 'voc': 'vocative', 'emph': 'emphatic', 'weaving': 'weaving', 'in weaving': 'weaving', 'chess': 'chess', 'in chess': 'chess',
    'at chess': 'chess', 'sewing': 'sewing', 'masonry': 'masonry', 'jewelry': 'jewellery', 'book-keeping': 'book-keeping',
    'in contempt': 'contemptuous', 'liturgy': 'liturgy', 'plural': 'in the plural', 'pl': 'in the plural', 'plu': 'in the plural',
    'slang': 'slang', 'colloq': 'colloquial', 'fig': 'figurative', 'poet': 'poetic', 'poetic': 'poetic', 'vulg': 'vulgar', 'obs': 'obsolete',
}
STYLE = {'colloq': 'colloquial', 'fig': 'figurative', 'poet': 'poetic', 'poetic': 'poetic', 'vulg': 'vulgar', 'obs': 'archaic', 'slang': 'colloquial'}
REGION = {'up s': 'upper', 'upper s': 'upper', 'u s': 'upper', 'up sind': 'upper', 'upper sind': 'upper', 'l s': 'lower', 'lower s': 'lower', 'l sind': 'lower',
          'lower sind': 'lower'}
ABBREVIATION = re.compile(
    r"(?:^|[\s(])(?:&c|sq|St|etc|i\. ?e|e\. ?g|[NS]\. ?[EW]|esp|opp|lit|viz|Mr|Mrs|Dr|St|No|ft|lb|lbs|oz|cf|a\. ?m|p\. ?m|Rs|Re|sq|yds|A\. ?D|B\. ?C|A\. ?H|"
    r"vol|gen|pl|sing|nom|fem|inter|per cent|Mah|Hind|Up|S|L)$")
# words that keep their capital at the start of a meaning
NAMES = set('''God God's Muslim Muslims Prakrit Italian Italy Pentapetes Mysore Roman Psalms Eden Brahm Calophyllum Arcturus Cocculus
Madras Blanco Carthamus Sirius Deo Guinea Nazareth Nazarenes Jerusalem Nyctanthes Grecian Budha Brahminy Abyssinia Aden Alleppo
Atlantic Egiceras Embden Govindsing Gobindsing Ganges' Jacquin's Jonas Plato Portland Titan Phlomis Antichrist Hindudom
Shah Shah's Shah-jo-Risalo Risalo Supreme Persian Persians Persia Arab Arabs Arabic Arabia Arabian Hindu Hindus Hinduism
Hindi Hindustan Hindustani Indian Indians India English Englishman England French France Chinese China Turkish Turk Turkey Turks Greek
Greeks Greece Hebrew Jew Jews Jewish Christian Christians Christianity Christ Christmas Bible Koran Quran Mahomed Mahomed's Mahomedan
Mahomedans Mahommedan Mahommedans Mahammad Muhammad Moslem Moslems Islam Mecca Medina Kaaba Allah Satan Adam Eve Abraham Moses Jesus
Joseph Jacob David Solomon Noah Noah's Ali Ali's Hasan Hussain Husain Sikh Sikhs Jain Jains Brahmin Brahmins Brahmin's Brahman Brahmans
Brahma Vishnu Shiva Siva Shiva's Vishnu's Krishna Krishna's Rama Ram Ramchandra Durga Kali Lakshmi Sita Hanuman Ganesh Ganesh's Ganges
Indra Indra's Cupid Kama Jupiter Saturn Mars Venus Mercury Pluto Neptune Sind Sindh Sindhi Sindhis Punjab Punjabi Panjab Gujarat Gujerat
Cutch Kutch Kathiawar Karachi Hyderabad Shikarpur Sukkur Larkana Thar Lar Multan Bombay Calcutta Delhi Lahore Baluch Baluchi Baluchis
Baluchistan Beluch Beluchi Biluchi Biluch Afghan Afghans Afghanistan Pathan Pathans Mogul Moguls Moghul Marwar Marwari Rajput Rajputs
Rajpoot Rajputana Europe European Europeans Africa African Africans Asia Asiatic America American Egypt Egyptian Syria Bagdad Basra Tartar
Abyssinian Sunday Monday Tuesday Wednesday Thursday Friday Saturday January February March April May June July August September October
November December Aries Taurus Gemini Cancer Leo Virgo Libra Scorpio Sagittarius Capricorn Capricornus Aquarius Pisces Pleiades Orion
Orion's Ursa Crœsus Spanish Portuguese Dutch German Russian Russia Dravidian Sanskrit Urdu Latin Lent Easter Divali Holi Id Ramzan Ramazan
Muharram Mohurrum Vedas Veda Shastras Purana Puranas Sufi Sufis Sufism Shia Shias Sunni Sunnis Sayad Sayed Syed Lal Nanak Nanik Guru
Almighty Omnipotent Providence Creator Lord Messiah Gabriel Azrael Israel Israelites Pharaoh Zoroaster Zoroastrian Parsi Parsee Parsees
Prussian Colombo Ceylon Malabar Bengal Bengali Kashmir Cashmere Kabul Kandahar Khorasan Bokhara Balkh Herat Mekran Makran Kelat Indus
Swadeshi Benares Prophet Prophet's Nubian Scind Bania Banias Jogi Jogis Sanyasi Mussalman Mussalmans Musalman Musalmans Lilaram Jack
Kshatriya Kshatriyas Vaishya Sudra Sudras Lakhmi Mahadev Mahadeva Bikaner Jeysulmere Jaisalmer Umarkot Omerkot Crœsus Tatta Thatta Sehwan Halla
Hala Rohri Kotri Jherruck Nasarpur Bhakar Bukkur Uch Prussian Ireland Irish Scotch Scotland London Andropogon O I'''.split())


ABBREVIATED = {'etc', 'esp', 'opp', 'mah', 'hind', 'mus', 'per', 'pro', 'conj', 'part', 'past', 'sing', 'lbs', 'chap', 'corr', 'cor', 'caus',
               'fem', 'dim', 'abs', 'obl', 'plu', 'pron', 'adv', 'imp', 'imper', 'naut', 'indic', 'lit', 'viz', 'prep', 'obs', 'pres'}


LABEL = re.compile(r'\((?:%s|[Ii]n [a-z]+|firework|Nanakpanthi)\)' % '|'.join(sorted(set(SUBJECT.values()) | set(STYLE.values()), key=len, reverse=True)))


def bracket(m):
    """'(water.) To earn': a full stop is missing after the bracket; 'thorn (surveying) An arrow': one is missing before it"""
    if LABEL.fullmatch(m.group(2)):
        return m.group(1).strip(' ,;') + '; ' + m.group(2) + ' '
    return m.group(1).rstrip(' ,') + ' ' + m.group(2) + '. '


def punctuated(text):
    """The print often drops the full stop at a line end ('or rock A fragment'), or sets one for a comma ('Public. well-known')"""
    text = re.sub(r'(["“‘\'])([^"“”‘’\']+)([.,])(["”’\'])(?=\s|$)', r'\1\2\4\3', text)            # '"Virgo."' -> '"Virgo".'
    text = re.sub(r"([a-z0-9,;.)] )(\([^()]*\)) (?=(?:A|An|The|To) (?!and\b|to\b|in\b)[a-z])", bracket, text)
    text = re.sub(r"([a-z0-9,;.)] )(%s) (?=[A-Z][a-z]+ [a-z])" % LABEL.pattern, bracket, text)
    text = re.sub(r"((?:etc|&c)\.? )(%s) (?=[A-Z][a-z]+\.?$)" % LABEL.pattern, r'\1; \2 ', text)
    text = re.sub(r"(?<=[a-z]), (?=(?:A|An|The|To) [a-z])", '; ', text)
    text = re.sub(r"(etc|&c),(?=\))", r'\1.', re.sub(r"\.,(?=\))", '.', text))
    text = re.sub(r",(?=\))", '', text)
    text = re.sub(r"(?<=[a-z])\. (?=&c|etc)", ', ', text)
    text = re.sub(r"(^|[.;] )A\. (?=[a-z])", r'\1A ', text)
    text = re.sub(r"(?<=[a-z])\((?=[a-z])", ' (', text)
    text = re.sub(r"(i\. ?e_?\._?) (The|A|An|To|One)(?= )", lambda m: m.group(1) + ' ' + m.group(2).lower(), text)
    text = re.sub(r"([a-z]_?) (?=(?:A|An|The|To) (?!and\b|to\b|in\b)[a-z])", r'\1. ', text)
    text = re.sub(r"([a-z)]_?) (?=([A-Z][a-z]{2,}ing)\b)", lambda m: m.group(1) + (' ' if m.group(2) in NAMES else '. '), text)
    text = re.sub(r"(?:,\.|(?<=[a-z]\))\.|(?<=\b(?:it|so))\.) (?=[a-z]{3})", ', ', text)
    return re.sub(r'\b([A-Za-z]{3,})\. (?=[a-z])', lambda m: m.group(0) if m.group(1).lower() in ABBREVIATED else m.group(1) + ', ', text)


L, R = r'(?<![A-Za-z])', r'(?![A-Za-z])'                       # word limits that see through the underscores of italic type
EXPANDED = [(re.compile(L + a), b) for a, b in [
    (r'(Up|Upper)\.? ?S(ind' + R + r'|\.|' + R + ')', 'Upper Sind'), (r'L\. ?S(ind' + R + r'|\.|' + R + ')', 'Lower Sind'), (r'Mah\.(?=[ _])', 'Muslim'),
    (r'Hind\. phil' + R + r'\.?', 'Hindu philosophy'), (r'Hind\.? myth' + R + r'\.?', 'Hindu mythology'), (r'Hind\.(?=[ _])', 'Hindu'),
    (r'esp\.?(?=[ _])', 'especially'), (r'(?<=[Ii]n )_?comp\.?_?(?=[ ,;)])', 'compounds'), (r'poss\.(?=[ _])', 'possessive'), (r'(?<=, )_?gen\._?(?= [a-z])', 'generally'),
    (r'N\.(?= India)', 'North'), (r'imper\.(?=[ ;)_]|$)', 'imperative'), (r'plu?\.(?=[ ;,)_]|$)', 'plural'),
    (r'fem' + R + r'\.?', 'feminine'), (r'mas\.?(?=[ ;,)_]|$)', 'masculine'), (r'nom\.(?=[ _])', 'nominative'), (r'per\. (?=sing|pl|pro)', 'person '),
    (r'pro\.(?=[ _])', 'pronoun'), (r'obl\.(?=[ ;,)_]|$)', 'oblique'), (r'indic\.(?=[ ;,)_]|$)', 'indicative'), (r'(?:(?<=_)|(?<=per\. )|(?<=person )|(?<=pronoun )|(?<=oblique )|(?<=nom\. )|(?<=nominative ))sing\.?(?=[ ;,)_]|$)', 'singular'), (r'mus\.(?=[ _])', 'musical'), (r'relat\.(?=[ _])', 'relative'),
    (r'chap\.(?=[ _])', 'chapter'), (r'lit' + R + r'\.?(?=[ _])', 'literally'), (r'v\. ?t\.', 'transitive verb'), (r'v\. ?i\.', 'intransitive verb'),
    (r'p\. ?p\.', 'past participle')]]


def expanded(text):
    """The abbreviations of the running English, written out"""
    text = re.sub(r'_(i\. ?e|e\. ?g)_(?!\.)', r'_\1_.', text)
    text = re.sub(r'_([^_]*)_\.(?= [a-z,;)])', r'_\1._', text)
    for pattern, full in EXPANDED:
        text = pattern.sub(full, text)
    return text


def senses(text):
    """Split running English at the full stops that end a sense."""
    text = punctuated(re.sub(r'\s+', ' ', text).strip())
    out, start, depth = [], 0, 0
    for i, c in enumerate(text):
        if c in '([':
            depth += 1
        elif c in ')]':
            depth = max(0, depth - 1)
        elif c in '.;' and depth == 0:
            before, after = text[start:i], text[i + 1:].lstrip()
            if c == '.' and re.search(r'(?:^|[\s(_])[A-Z]$', before) and re.match(r'[A-Z]_?\.', after):                 # "A. D."
                continue
            if c == '.' and ABBREVIATION.search(before.replace('_', '')) and not (re.search(r'(&c|etc)$', before) and after[:1].isupper()):
                continue
            if c == ';' or not after or after[0].isupper() or after[0] in '_("“‘\'[⟦¼½¾⅛' or re.match(r'\d+(st|nd|rd|th)\b', after):
                out.append(before + ('.' if c == '.' and re.search(r'(&c|etc)$', before) else ''))
                start = i + 1
        elif c in '?!' and depth == 0 and re.match(r' [A-Z]', text[i + 1:]):                                         # "Alas! Woe!"
            out.append(text[start:i + 1])
            start = i + 1
    out.append(text[start:])
    return [s.strip(' ;,') for s in out if re.search(r'[A-Za-z0-9]', s)]


def lower_first(sense):
    """'A nod' -> 'a nod', but names, 'I' and Latin plant names in italics keep their capital."""
    m = re.match(r'^\(([A-Z][a-z]*)\b(?!\.)', sense)
    if m and m.group(1) not in NAMES and not re.match(r'\((Upper|Lower) Sind', sense):
        sense = '(' + sense[1].lower() + sense[2:]
    sense = re.sub(r'^_(Semen|Membrum|Pudendum)\b', lambda m: '_' + m.group(1).lower(), sense)
    m = re.match(r'^((?:\([^)]*\)\s*)*["“‘\']?)([A-Za-z](?:[A-Za-zæœ-]|[\'’](?=[a-z]))*)', sense)
    if not m or sense[m.end(1) - 1:m.end(1)] == '_':
        return sense
    word = m.group(2)
    if word in NAMES or word.split('-')[0] in NAMES and '-' in word or re.sub(r"['’]s$", '', word) in NAMES or (word.isupper() and len(word) > 1) or \
            re.match(r'[A-Z]\.|St\.', sense[m.start(2):]):
        return sense
    return sense[:m.end(1)] + word[0].lower() + word[1:] + sense[m.end():]
